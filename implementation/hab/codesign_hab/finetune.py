"""Bounded warm-start adapter around the official ManiSkill-HAB RL drivers.

Usage: python -m codesign_hab.finetune --spec /absolute/path/arm.json [--resume]
No environments are constructed on import. Original learner/network code stays
unchanged. Native continuous training episodes and SAC truncation-step omission
are retained for all reward arms. All omitted transitions are nevertheless paid.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


class BoundedStop(RuntimeError):
    pass


def run(spec, resume=False, target_transitions=None):
    if not spec.get("engineering_smoke", False) and spec.get("production_ready") is not True:
        raise RuntimeError("Production arm is not frozen/ready; use explicit bounded engineering_smoke spec for checks")
    # Imports intentionally delayed so preparing/auditing specs needs no GPU.
    import gymnasium as gym
    import torch
    from omegaconf import OmegaConf
    from codesign_hab.reward import ResourceReward, RewardSpec
    torch.set_num_threads(int(spec.get("torch_threads", 4)))

    output = Path(spec["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "arm_spec.json"
    encoded = json.dumps(spec, sort_keys=True, default=str).encode()
    fingerprint = hashlib.sha256(encoded).hexdigest()
    if frozen.exists() and json.loads(frozen.read_text()) != spec:
        raise RuntimeError("Output already belongs to a different frozen specification")
    atomic_json(frozen, spec)
    state_path = output / "costs.json"
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    if previous and not resume:
        raise RuntimeError("Existing work requires explicit --resume; never overwrite it")
    counter = dict(
        previous,
        spec_sha256=fingerprint,
        status="preparing",
        train_transitions_reserved=int(previous.get("train_transitions_reserved", 0)),
        train_transitions_confirmed=int(previous.get("train_transitions_confirmed", 0)),
        gradient_steps=dict(previous.get("gradient_steps", {})),
        sac_replay_transitions_stored=int(previous.get("sac_replay_transitions_stored", 0)),
        sac_truncation_transitions_omitted=int(previous.get("sac_truncation_transitions_omitted", 0)),
        attempt=int(previous.get("attempt", -1)) + 1,
        resume_semantics="weights/optimizers warm continuation; simulator and SAC replay restarted",
        torch_num_threads=torch.get_num_threads(),
    )
    cap = int(spec.get("train_cap", 2_000_000))
    target = int(target_transitions if target_transitions is not None else spec.get("initial_train_target", cap))
    if not 0 < target <= cap:
        raise ValueError("Requested target must be positive and within frozen train_cap")
    counter["current_target_transitions"] = target
    remaining = target - counter["train_transitions_reserved"]
    if remaining <= 0:
        counter["status"] = "cap_already_reached"
        atomic_json(state_path, counter)
        return counter
    attempt = output / f"attempt_{counter['attempt']:03d}"
    config = OmegaConf.load(spec["parent_config"])
    algo_name = str(config.algo.name)
    if algo_name not in {"ppo", "sac"}:
        raise ValueError("Only released PPO/SAC component policies are supported")
    module = importlib.import_module(f"mshab.train_{algo_name}")
    config.seed = int(spec.get("seed", 300))
    config.env.num_envs = int(spec.get("num_envs", 63))
    config.env.max_episode_steps = int(spec.get("horizon", 100))
    config.env.continuous_task = True
    config.env.record_video = False
    config.env.info_on_video = False
    config.eval_env.num_envs = config.env.num_envs
    config.eval_env.record_video = False
    config.algo.eval_freq = None
    config.logger.workspace = str(output)
    config.logger.exp_name = attempt.name
    config.logger.clear_out = False
    config.logger.checkpoint_logger = False
    config.logger.wandb = False
    config.logger.tensorboard = False
    config.logger.best_stats_cfg = {}
    if spec.get("task_plan_fp"):
        config.env.task_plan_fp = str(spec["task_plan_fp"])
    if spec.get("spawn_data_fp"):
        config.env.spawn_data_fp = str(spec["spawn_data_fp"])
    # Paths in released configs point at ~/.maniskill. Resolve them explicitly.
    assets = spec.get("asset_dir", os.environ.get("MS_ASSET_DIR"))
    if assets:
        for environment in (config.env, config.eval_env):
            for key in ("task_plan_fp", "spawn_data_fp"):
                old = str(environment.get(key, ""))
                if old.startswith("~/.maniskill/"):
                    environment[key] = str(Path(assets) / old[len("~/.maniskill/"):])
    if algo_name == "ppo":
        config.algo.num_steps = int(spec.get("rollout_steps", config.env.max_episode_steps))
        config.algo.learning_rate = float(spec.get("learning_rate", 1e-4))
        config.algo.num_minibatches = int(spec.get("num_minibatches", 16))
        quantum = int(config.env.num_envs * config.algo.num_steps)
    else:
        replay_quantum = int(config.env.num_envs * config.env.max_episode_steps)
        requested_capacity = int(spec.get("replay_capacity", 100_000))
        config.algo.replay_buffer_capacity = (requested_capacity // replay_quantum) * replay_quantum
        if config.algo.replay_buffer_capacity < replay_quantum:
            raise ValueError("Replay must hold at least one synchronized episode batch")
        counter["sac_replay_capacity_requested"] = requested_capacity
        counter["sac_replay_capacity_aligned"] = int(config.algo.replay_buffer_capacity)
        config.algo.init_steps = int(spec.get("replay_warmup", 20_000))
        config.algo.actor_lr = float(spec.get("actor_lr", 1e-4))
        config.algo.critic_lr = float(spec.get("critic_lr", 1e-4))
        config.algo.alpha_lr = float(spec.get("alpha_lr", 1e-4))
        quantum = int(config.env.num_envs)
    config.algo.total_timesteps = (remaining // quantum) * quantum
    if config.algo.total_timesteps <= 0:
        counter["status"] = "completed_aligned_cap"
        atomic_json(state_path, counter)
        return counter
    config.algo.save_freq = int(spec.get("save_freq", 100_000))
    config.algo.log_freq = int(spec.get("log_freq", 25_000))
    owned_ckpt = output / "latest.pt"
    config.model_ckpt = str(owned_ckpt if resume and owned_ckpt.exists() else Path(spec["parent_checkpoint"]).resolve())
    config.resume_logdir = None
    module.PASSED_CONFIG_PATH = str(Path(spec["parent_config"]).resolve())
    cfg = module.get_mshab_train_cfg(config)
    reward_spec = RewardSpec(**spec.get("reward", {"variant": "original"}))
    atomic_json(output / f"resolved_attempt_{counter['attempt']:03d}.json", OmegaConf.to_container(config, resolve=True))

    started = time.monotonic()
    deadline = float(spec.get("wall_seconds", 24 * 3600))
    stop = {"requested": False}
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda _s, _f: stop.update(requested=True))
    created_envs = []
    created_agents = []
    loaded_agent_states = []
    reset_observations = []
    real_make_env = module.make_env
    real_agent = module.Agent

    def make_checked_agent(*args, **kwargs):
        agent = real_agent(*args, **kwargs)
        created_agents.append((agent, args, kwargs))
        return agent

    module.Agent = make_checked_agent

    def check_initial_identity():
        if counter.get("initial_identity_checked_this_attempt") == counter["attempt"]:
            return
        if not created_agents or not loaded_agent_states or not reset_observations:
            raise RuntimeError("Cannot audit initial parent identity before first interaction")
        agent, args, kwargs = created_agents[0]
        expected = loaded_agent_states[-1]
        actual = agent.state_dict()
        if set(actual) != set(expected) or any(
            not torch.equal(actual[key].detach().cpu(), expected[key].detach().cpu())
            for key in actual
        ):
            raise RuntimeError("Warm-start parameters differ from requested checkpoint")
        from mshab.utils.array import to_tensor
        observation = to_tensor(reset_observations[-1], device=next(agent.parameters()).device, dtype="float")

        def deterministic_action(policy):
            if algo_name == "ppo":
                return policy.get_action(observation, deterministic=True)
            return policy.actor(observation["pixels"], observation["state"],
                                compute_pi=False, compute_log_pi=False)[0]

        # Fork RNG so auditing a separately loaded reference cannot alter training.
        devices = [next(agent.parameters()).device.index] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            reference = real_agent(*args, **kwargs)
            reference.load_state_dict(expected)
            reference.to(next(agent.parameters()).device)
            reference.eval()
            was_training = agent.training
            agent.eval()
            first, second = deterministic_action(agent), deterministic_action(reference)
            agent.train(was_training)
            difference = float((first - second).abs().max().cpu())
            if not torch.equal(first, second):
                raise RuntimeError(f"Initial deterministic action mismatch: {difference}")
        counter["initial_identity_checked_this_attempt"] = counter["attempt"]
        counter["initial_actor_action_max_abs_difference"] = difference
        counter["initial_checkpoint_tensor_identity"] = True
        del reference

    class MeteredEnv(gym.Wrapper):
        def __getattr__(self, name):
            # Gymnasium 1.x no longer delegates arbitrary wrapper attributes.
            if name == "env":
                raise AttributeError(name)
            return getattr(self.env, name)

        def reset(self, *args, **kwargs):
            # Pinned ManiSkill's vector reset assumes a dict, unlike Gym's None.
            if kwargs.get("options") is None:
                kwargs["options"] = {}
            result = self.env.reset(*args, **kwargs)
            reset_observations[:] = [result[0]]
            return result

        def step(self, action):
            n = int(self.unwrapped.num_envs)
            check_initial_identity()
            if stop["requested"] or time.monotonic() - started >= deadline:
                raise BoundedStop("Wall deadline or stop request")
            if counter["train_transitions_reserved"] + n > min(cap, target):
                raise BoundedStop("Hard physical interaction cap")
            # Durable reservation counts uncertain in-flight work after a crash.
            counter["train_transitions_reserved"] += n
            counter["status"] = "training"
            counter["elapsed_seconds"] = time.monotonic() - started
            atomic_json(state_path, counter)
            result = self.env.step(action)
            counter["train_transitions_confirmed"] += n
            atomic_json(state_path, counter)
            return result

    def make_metered(env_cfg, video_path=None, wrappers=None):
        wrappers = list(wrappers or [])
        wrappers.append(lambda env: ResourceReward(env, reward_spec))
        env = MeteredEnv(real_make_env(env_cfg, video_path=video_path, wrappers=wrappers))
        created_envs.append(env)
        return env

    module.make_env = make_metered
    if algo_name == "sac":
        real_store = module.store_batch

        def metered_store(buffer, trunc, *args):
            n = int(cfg.env.num_envs)
            if bool(trunc.any()):
                if not bool(trunc.all()):
                    raise RuntimeError("Stock SAC replay requires synchronized truncations")
                counter["sac_truncation_transitions_omitted"] += n
            else:
                counter["sac_replay_transitions_stored"] += n
            return real_store(buffer, trunc, *args)

        module.store_batch = metered_store

    real_adam = torch.optim.Adam
    labels = ["ppo"] if algo_name == "ppo" else ["actor", "critic", "alpha"]
    created_optimizers = []

    class MeteredAdam(real_adam):
        def __init__(self, *args, **kwargs):
            self.counter_label = labels[len(created_optimizers)] if len(created_optimizers) < len(labels) else "alpha_reloaded"
            self.requested_lr = kwargs.get("lr", 1e-3)
            super().__init__(*args, **kwargs)
            created_optimizers.append(self)

        def load_state_dict(self, state):
            if not spec.get("reset_optimizers", False):
                super().load_state_dict(state)
            # Loading the released state must not silently undo requested LR.
            for group in self.param_groups:
                group["lr"] = self.requested_lr

        def step(self, *args, **kwargs):
            result = super().step(*args, **kwargs)
            key = "alpha" if self.counter_label == "alpha_reloaded" else self.counter_label
            counter["gradient_steps"][key] = counter["gradient_steps"].get(key, 0) + 1
            return result

    torch.optim.Adam = MeteredAdam
    real_save = torch.save
    real_load = torch.load
    checkpoint_callbacks = []
    real_logger = module.Logger

    def checked_load(*args, **kwargs):
        # Official local checkpoints include optimizers; PyTorch >=2.6 changed
        # torch.load's default. Only explicitly trusted owned/official files load.
        kwargs.setdefault("weights_only", False)
        value = real_load(*args, **kwargs)
        if args and isinstance(args[0], (str, Path)) and Path(args[0]).resolve() == Path(cfg.model_ckpt).resolve():
            loaded_agent_states.append(value["agent"])
            loaded_metadata = value.get("codesign_metadata", {})
            counter["loaded_checkpoint_paid_transitions"] = int(loaded_metadata.get("train_transitions_confirmed", 0))
            counter["paid_work_after_loaded_checkpoint_at_resume"] = max(
                0, counter["train_transitions_confirmed"] - counter["loaded_checkpoint_paid_transitions"]
            )
        return value

    def owned_save(value, path, *args, **kwargs):
        target = Path(path).resolve()
        if output not in target.parents:
            raise RuntimeError(f"Refusing checkpoint write outside owned output: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, dict) and "agent" in value:
            metadata = dict(counter)
            if target.name in {"latest.pt", "final_ckpt.pt"}:
                metadata["checkpoint_saved_at_paid_transitions"] = counter["train_transitions_confirmed"]
            value = dict(value, codesign_metadata=metadata)
        temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
        real_save(value, temporary, *args, **kwargs)
        temporary.replace(target)
        if target.name in {"latest.pt", "final_ckpt.pt"}:
            temporary_owned = owned_ckpt.with_name(f"latest.{os.getpid()}.tmp")
            # Store separately rather than symlinking into an attempt directory.
            real_save(value, temporary_owned)
            temporary_owned.replace(owned_ckpt)
            counter["checkpoint_saved_at_paid_transitions"] = counter["train_transitions_confirmed"]
            atomic_json(state_path, counter)

    class OwnedLogger(real_logger):
        def __init__(self, logger_cfg, save_fn=None):
            super().__init__(logger_cfg, save_fn)
            if save_fn is not None:
                checkpoint_callbacks.append(save_fn)

        def log(self, step, local_only=False):
            result = super().log(step, local_only)
            # Keep costs current after updates as well as environment calls.
            atomic_json(state_path, counter)
            return result

    torch.load = checked_load
    torch.save = owned_save
    module.Logger = OwnedLogger
    try:
        module.train(cfg)
        counter["status"] = "completed"
    except BoundedStop as exc:
        if checkpoint_callbacks:
            checkpoint_callbacks[-1](owned_ckpt)
        counter["status"] = "bounded_stop"
        counter["stop_reason"] = str(exc)
    except BaseException as exc:
        counter["status"] = "failed"
        counter["error"] = repr(exc)
        raise
    finally:
        counter["elapsed_seconds"] = time.monotonic() - started
        counter["unconfirmed_reserved_transitions"] = counter["train_transitions_reserved"] - counter["train_transitions_confirmed"]
        atomic_json(state_path, counter)
        for env in created_envs:
            try:
                env.close()
            except Exception:
                pass
        torch.optim.Adam = real_adam
        torch.save, torch.load = real_save, real_load
        module.make_env, module.Logger, module.Agent = real_make_env, real_logger, real_agent
        if algo_name == "sac":
            module.store_batch = real_store
    return counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--target-transitions", type=int, default=None,
                        help="Optional staged target within the immutable spec's train_cap")
    args = parser.parse_args()
    run(json.loads(args.spec.read_text()), resume=args.resume,
        target_transitions=args.target_transitions)


if __name__ == "__main__":
    main()
