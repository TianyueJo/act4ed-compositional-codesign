"""Actual single-simulator component and chain evaluations; no skill resets.

Run ``python -m codesign_hab.evaluate --spec SPEC.json``. Every parallel
simulation step is charged, including padding after a lane finishes. Metrics stop
at that lane's first native success/failure. Final-panel selection is external.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


def load_policy(config_path, checkpoint_path, obs, obs_space, action_space, device):
    import torch
    from gymnasium import spaces
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(config_path).algo
    if cfg.name == "ppo":
        from mshab.agents.ppo import Agent
        agent = Agent(obs, action_space.shape)
        act = lambda x: agent.get_action(x, deterministic=True)
    elif cfg.name == "sac":
        from mshab.agents.sac import Agent
        pixel_spaces = {}
        for key, sp in obs_space["pixels"].items():
            shape, lo, hi = sp.shape, sp.low, sp.high
            if len(shape) == 4:
                shape = (shape[0] * shape[1], shape[-2], shape[-1])
                lo = lo.reshape(shape)
                hi = hi.reshape(shape)
            pixel_spaces[key] = spaces.Box(lo, hi, shape, sp.dtype)
        agent = Agent(
            spaces.Dict(pixel_spaces), obs_space["state"].shape, action_space.shape,
            actor_hidden_dims=list(cfg.actor_hidden_dims),
            critic_hidden_dims=list(cfg.critic_hidden_dims),
            critic_layer_norm=cfg.critic_layer_norm, critic_dropout=cfg.critic_dropout,
            encoder_pixels_feature_dim=cfg.encoder_pixels_feature_dim,
            encoder_state_feature_dim=cfg.encoder_state_feature_dim,
            cnn_features=list(cfg.cnn_features), cnn_filters=list(cfg.cnn_filters),
            cnn_strides=list(cfg.cnn_strides), cnn_padding=cfg.cnn_padding,
            log_std_min=cfg.actor_log_std_min, log_std_max=cfg.actor_log_std_max,
            device=device,
        )
        act = lambda x: agent.actor(x["pixels"], x["state"], compute_pi=False,
                                    compute_log_pi=False)[0]
    else:
        raise ValueError(f"Unsupported algorithm {cfg.name}")
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    agent.load_state_dict(state["agent"], strict=True)
    agent.to(device).eval()
    with torch.no_grad():
        initial = act(obs)
    if not bool(torch.isfinite(initial).all()):
        raise RuntimeError("Nonfinite released/restored policy action")
    return agent, act


def fresh_case_metadata(spec, hook):
    """Validate the opt-in one-process case before importing simulator modules.

    The external, pinned driver supplies the read-only state-capture/comparison
    hook. This option neither implements that comparison nor certifies pairing.
    """
    if "fresh_process_case" not in spec:
        return None
    if spec.get("initialization_comparison_mode") != "randomized_blocked_distribution":
        raise ValueError("Explicit randomized_blocked_distribution initialization protocol required")
    case = spec["fresh_process_case"]
    if not isinstance(case, dict) or set(case) - {"original_repeat", "spawn_selection_idxs"}:
        raise ValueError("fresh_process_case must be an explicit supported-field mapping")
    repeat = case.get("original_repeat")
    if type(repeat) is not int or repeat < 0:
        raise ValueError("fresh original_repeat must be a nonnegative plain integer")
    if type(spec.get("repeats")) is not int or spec["repeats"] != 1:
        raise ValueError("fresh mode requires exactly one repeat")
    if type(spec.get("num_envs")) is not int or spec["num_envs"] != 16:
        raise ValueError("fresh mode requires exactly sixteen frozen lanes")
    combinations = spec.get("combinations")
    if not isinstance(combinations, list) or len(combinations) != 1:
        raise ValueError("fresh mode requires exactly one original combination")
    if not isinstance(combinations[0], dict) or not combinations[0].get("combination_id"):
        raise ValueError("fresh mode requires an original combination identity")
    if not isinstance(spec.get("policies"), dict) or not spec["policies"]:
        raise ValueError("fresh mode requires the full original policy library")
    if not callable(hook):
        raise ValueError("fresh mode requires the external read-only state verification hook")
    seed = spec.get("seed", 88000)
    if type(seed) is not int or not 0 <= seed + repeat < 2**32:
        raise ValueError("fresh effective seed must fit the NumPy seed range")
    mode = spec.get("mode", "chain")
    env_id = spec.get("env_id", "SequentialTask-v0")
    if mode not in {"standalone", "chain"}:
        raise ValueError("fresh mode supports only standalone or chain evaluation")
    if mode == "chain" and env_id not in {"SequentialTask-v0", "LocalDrawerRetrieval-v0"}:
        raise ValueError("fresh chain requires a supported native full/local environment")
    spawn_required = mode == "standalone" or env_id == "LocalDrawerRetrieval-v0"
    if spawn_required:
        spawn = case.get("spawn_selection_idxs")
        if not spec.get("spawn_data_fp"):
            raise ValueError("fresh native/local initialization requires its original spawn bank")
        if (not isinstance(spawn, list) or len(spawn) != 16
                or any(type(x) is not int or x < 0 for x in spawn)):
            raise ValueError("fresh native/local spawn selection requires sixteen nonnegative plain integers")
        spawn = list(spawn)
    else:
        if "spawn_selection_idxs" in case:
            raise ValueError("fresh full-chain initialization forbids explicit spawn selection")
        if spec.get("spawn_data_fp") is not None:
            raise ValueError("fresh full-chain initialization forbids a premade spawn bank")
        spawn = None
    return dict(protocol="statistical_fresh_process_case_v1",
                comparison_mode="randomized_blocked_distribution", original_seed=seed,
                original_repeat=repeat, effective_seed=seed + repeat,
                combination_id=combinations[0]["combination_id"], num_envs=16,
                mode=mode, env_id=env_id, spawn_selection_idxs=spawn,
                policy_library_order=list(spec["policies"]),
                constructor_initialization_unchanged=True, selected_reset_count=1)


def fresh_case_capture(hook, phase, *, env, unwrapped, observation, spec, case):
    """Request evidence from the outer driver; never infer or relax equality."""
    receipt = hook(phase=phase, env=env, unwrapped=unwrapped,
                   observation=observation, spec=spec, case=case)
    if not isinstance(receipt, dict):
        raise RuntimeError("Fresh state hook must return an evidence receipt mapping")
    # Reject non-JSON receipts rather than silently stringify tensors/snapshots.
    json.dumps(receipt, allow_nan=False)
    if receipt.get("comparison_mode") != "randomized_blocked_distribution" or receipt.get("phase") != phase:
        raise RuntimeError("Explicit phase-specific statistical initialization receipt required")
    if phase == "before_policy_load":
        if (receipt.get("initialization_valid") is not True
                or type(receipt.get("cross_process_allclose")) is not bool
                or "unchanged" in receipt):
            raise RuntimeError("Native initialization is invalid/unverified or a strict pairing PASS was invented")
    elif phase == "after_policy_load":
        if receipt.get("unchanged") is not True:
            raise RuntimeError("Strict within-child policy-load invariance failed")
    else:
        raise RuntimeError("Unknown fresh hook phase")
    return receipt


def run(spec, fresh_case_hook=None):
    fresh = fresh_case_metadata(spec, fresh_case_hook)
    import numpy as np
    import torch
    from mshab.envs.make import EnvConfig, make_env
    from mshab.envs.planner import plan_data_from_file
    from mshab.utils.array import recursive_slice, to_tensor

    torch.set_num_threads(int(spec.get("torch_threads", 4)))
    out = Path(spec["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frozen = out / "evaluation_spec.json"
    if frozen.exists() and json.loads(frozen.read_text()) != spec:
        raise RuntimeError("Refusing to mutate an existing evaluation specification")
    atomic_json(frozen, spec)
    cost_path = out / "costs.json"
    costs = json.loads(cost_path.read_text()) if cost_path.exists() else dict(
        physical_transitions_reserved=0, physical_transitions_confirmed=0,
        gradient_updates=0, finished_combinations=[], status="preparing")
    if costs.get("error"):
        costs.setdefault("previous_errors",[]).append(costs.pop("error"))
    cap = int(spec["transition_cap"])
    started = time.monotonic()
    device = torch.device("cuda")
    plan_data = plan_data_from_file(spec["task_plan_fp"])
    n = int(spec.get("num_envs", len(plan_data.plans)))
    mode = spec.get("mode", "chain")
    requested_env_id=spec.get("env_id","SequentialTask-v0")
    if requested_env_id=="LocalDrawerRetrieval-v0":
        from codesign_hab.local_env import register_local_env
        register_local_env()
    horizon = int(spec.get("horizon", 3000 if mode == "chain" else 200))
    cfg = EnvConfig(
        env_id=requested_env_id,
        num_envs=n, max_episode_steps=horizon, continuous_task=True,
        record_video=False, render_mode="rgb_array", task_plan_fp=spec["task_plan_fp"],
        spawn_data_fp=spec.get("spawn_data_fp"),
        env_kwargs=dict(require_build_configs_repeated_equally_across_envs=False,
                        **spec.get("env_kwargs", {})),
    )
    if fresh is not None:
        # Process-level RNG setup precedes the unavoidable native constructor
        # initialization as well as the single selected full reset below.
        import random
        random.seed(fresh["effective_seed"])
        np.random.seed(fresh["effective_seed"])
        torch.manual_seed(fresh["effective_seed"])
    statistics_wrapper = make_env(cfg)
    # Do not step through the stock statistics wrapper: it aliases native
    # info['success'] and clears completed entries, which destroys the success
    # flag when auto-reset is disabled. Our own counters provide all statistics.
    env = statistics_wrapper.env
    # ManiSkillVectorEnv. Keep observations/frame history and
    # physical state across handoffs; do not auto-reset completed lanes.
    vector = env
    vector.auto_reset = False
    vector.ignore_terminations = False
    u = env.unwrapped
    seed = int(spec.get("seed", 88000))
    # Each lane is assigned an explicit frozen plan. Sorted-scene defaults can
    # otherwise silently omit scenes or overweight the first ones.
    lane_plans = [plan_data.plans[i % len(plan_data.plans)] for i in range(n)]
    build_indices = [u.scene_builder.build_config_names_to_idxs[p.build_config_name]
                     for p in lane_plans]
    grouped = {}
    for plan in plan_data.plans:
        grouped.setdefault(plan.build_config_name, []).append(plan)
    plan_indices = [next(j for j,p in enumerate(grouped[q.build_config_name])
                         if p.init_config_name == q.init_config_name)
                    for q in lane_plans]
    options = dict(reconfigure=True, build_config_idxs=build_indices,
                   task_plan_idxs=torch.tensor(plan_indices, device=device))
    if fresh is not None and fresh["spawn_selection_idxs"] is not None:
        options["spawn_selection_idxs"] = list(fresh["spawn_selection_idxs"])
    obs, _ = env.reset(seed=seed if fresh is None else fresh["effective_seed"], options=options)
    if list(u.build_config_idxs) != build_indices or u.task_plan_idxs.tolist() != plan_indices:
        raise RuntimeError("Frozen lane scenario assignment was not respected")
    atomic_json(out / "lane_scenarios.json", [dict(lane=i, build_config_name=p.build_config_name,
                 init_config_name=p.init_config_name, build_index=build_indices[i],
                 task_plan_index=plan_indices[i]) for i,p in enumerate(lane_plans)])
    if fresh is None:
        options["reconfigure"] = False
        options.pop("build_config_idxs")
    else:
        if (fresh["spawn_selection_idxs"] is not None
                and list(u.spawn_selection_idxs) != fresh["spawn_selection_idxs"]):
            raise RuntimeError("Explicit fresh spawn selection was not respected")
        fresh["build_indices"] = list(build_indices)
        fresh["task_plan_indices"] = list(plan_indices)
        fresh_raw_observation = obs
        fresh["before_policy_load"] = fresh_case_capture(
            fresh_case_hook, "before_policy_load", env=env, unwrapped=u,
            observation=fresh_raw_observation, spec=spec, case=dict(fresh))
        fresh["after_policy_load"] = None
        atomic_json(out / "fresh_case.json", fresh)
    obs = to_tensor(obs, device=device, dtype="float")
    library = {}
    agents = []
    for candidate, entry in spec["policies"].items():
        agent, act = load_policy(entry["config"], entry["checkpoint"], obs,
                                 u.single_observation_space, u.single_action_space, device)
        agents.append(agent)
        library[candidate] = act
    if fresh is not None:
        fresh["after_policy_load"] = fresh_case_capture(
            fresh_case_hook, "after_policy_load", env=env, unwrapped=u,
            observation=fresh_raw_observation, spec=spec, case=dict(fresh))
        atomic_json(out / "fresh_case.json", fresh)
    fields = ["split", "combination_id", "episode_id", "success", "duration_steps",
              "duration_s", "contact_cost", "failed_stage", "stages_completed",
              "module_id", "candidate_id", "seed", "native_fail"]
    csv_path = out / "episodes.csv"
    commit_dir = out / "episode_commits"
    commit_dir.mkdir(exist_ok=True)
    def rebuild_tables():
        table_rows, stage_rows, handoffs = [], [], []
        for file in sorted(commit_dir.glob("*.json")):
            data = json.loads(file.read_text())
            table_rows.extend(data["episodes"])
            stage_rows.extend(data["stages"])
            handoffs.extend(data["handoffs"])
        for dest, names, rows in [
            (csv_path,fields,table_rows),
            (out/"stages.csv",["split","combination_id","episode_id","stage_id","stage_type","duration_steps","contact_cost","completed"],stage_rows)]:
            temporary = dest.with_suffix(".tmp")
            with temporary.open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=names)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(dest)
        temporary=out/"handoffs.tmp"
        temporary.write_text("".join(json.dumps(x)+"\n" for x in handoffs))
        temporary.replace(out/"handoffs.jsonl")
    rebuild_tables()
    committed = {(x["combination_id"],int(x["repeat"])) for x in
                 (json.loads(p.read_text()) for p in commit_dir.glob("*.json"))}
    finished = set()
    force_samples = {x: [] for x in ["open", "pick", "place", "close", "navigate"]}
    start_path=out/"initial_states.json"
    reference_starts=json.loads(start_path.read_text()) if start_path.exists() else {}
    try:
        for combination in spec["combinations"]:
            cid = combination["combination_id"]
            if cid in finished:
                continue
            for repeat in ((fresh["original_repeat"],) if fresh is not None
                           else range(int(spec.get("repeats", 1)))):
                if (cid,repeat) in committed:
                    continue
                if fresh is None:
                    torch.manual_seed(seed + repeat)
                    np.random.seed(seed + repeat)
                    obs, _ = env.reset(seed=seed + repeat, options=options)
                if list(u.build_config_idxs) != build_indices or u.task_plan_idxs.tolist() != plan_indices:
                    raise RuntimeError("Lane scenario changed between candidate combinations")
                state_parts=[u.agent.robot.qpos,u.agent.robot.qvel,u.agent.tcp.pose.raw_pose]
                state_parts.extend(x.pose.raw_pose for x in u.subtask_objs if x is not None)
                physical_start=torch.cat(state_parts,dim=-1).detach().cpu().numpy()
                key=str(repeat)
                if key in reference_starts:
                    if not np.allclose(physical_start,np.asarray(reference_starts[key]),rtol=1e-5,atol=5e-5):
                        raise RuntimeError("Paired physical initial states differ beyond declared tolerance")
                else:
                    reference_starts[key]=physical_start.tolist()
                    atomic_json(start_path,reference_starts)
                obs = to_tensor(obs, device=device, dtype="float")
                handoff_records=[]
                completed_stage_records=[]
                done = torch.zeros(n, device=device, dtype=torch.bool)
                succeeded = torch.zeros_like(done)
                failed = torch.zeros_like(done)
                elapsed = torch.zeros(n, device=device, dtype=torch.int64)
                # Accounting telemetry only: retain float32 measured forces but
                # accumulate in float64 to avoid stage-reset reassociation noise.
                burden = torch.zeros(n, device=device, dtype=torch.float64)
                failed_stage = torch.full((n,), -1, device=device, dtype=torch.int64)
                stages_completed = torch.zeros(n, device=device, dtype=torch.int64)
                stage_t = torch.zeros(n, device=device, dtype=torch.int64)
                stage_c = torch.zeros(n, device=device, dtype=torch.float64)
                for step in range(horizon):
                    if time.monotonic() - started > int(spec.get("wall_seconds", 7200)):
                        raise RuntimeError("Bounded evaluation wall limit")
                    if costs["physical_transitions_reserved"] + n > cap:
                        raise RuntimeError("Evaluation physical transition cap")
                    pointer = u.subtask_pointer.clone()
                    active = ~done
                    action = torch.zeros((n, *u.single_action_space.shape), device=device)
                    with torch.no_grad():
                        if mode == "standalone":
                            candidate = combination["candidate_id"]
                            action[active] = library[candidate](recursive_slice(obs, active))
                        else:
                            stage_ids = u.task_ids[pointer.clamp(max=len(u.task_plan)-1)]
                            for type_id, name in enumerate(["pick", "place", "navigate", "open", "close"]):
                                mask = active & (stage_ids == type_id)
                                if bool(mask.any()):
                                    candidate = combination["choices"][name]
                                    action[mask] = library[candidate](recursive_slice(obs, mask))
                    costs["physical_transitions_reserved"] += n
                    costs["status"] = "running"
                    atomic_json(cost_path, costs)
                    obs, _, term, trunc, info = env.step(action)
                    costs["physical_transitions_confirmed"] += n
                    obs = to_tensor(obs, device=device, dtype="float")
                    force = info["robot_force"].float()
                    elapsed[active] += 1
                    burden[active] += force[active]
                    stage_t[active] += 1
                    stage_c[active] += force[active]
                    new_pointer = u.subtask_pointer.clone()
                    if mode == "chain":
                        moved = active & (new_pointer > pointer)
                        for idx in torch.where(moved)[0].tolist():
                            old = int(pointer[idx])
                            record = dict(combination_id=cid, repeat=repeat, lane=idx,
                                          stage=old, stage_type=u.task_plan[old].type,
                                          next_stage=int(new_pointer[idx]),
                                          duration_steps=int(stage_t[idx]), contact_cost=float(stage_c[idx]),
                                          total_duration_steps=int(elapsed[idx]), total_contact_cost=float(burden[idx]),
                                          reset_between_skills=False,
                                          tcp_pose=u.agent.tcp.pose.raw_pose[idx].detach().cpu().tolist(),
                                          robot_qpos=u.agent.robot.qpos[idx].detach().cpu().tolist(),
                                          robot_qvel=u.agent.robot.qvel[idx].detach().cpu().tolist())
                            # Read existing state/checker tensors; never call
                            # evaluate() here because it mutates native counters.
                            record["telemetry_version"] = 2
                            record["observation_history_reset"] = False
                            record["native_checkers"] = {
                                key: info[key][idx].detach().cpu().tolist()
                                for key in ("is_grasped", "articulation_open", "articulation_closed",
                                            "ee_rest", "robot_rest", "is_static",
                                            "cumulative_force_within_limit", "obj_at_goal")
                                if key in info and isinstance(info[key], torch.Tensor)
                                and info[key].ndim > 0 and info[key].shape[0] == n
                            }
                            art = u.subtask_articulations[old]
                            if art is not None:
                                record["articulation"] = dict(
                                    qpos_all=art.qpos[idx].detach().cpu().tolist(),
                                    qvel_all=art.qvel[idx].detach().cpu().tolist(),
                                    qlimits_all=art.qlimits[idx].detach().cpu().tolist())
                                descriptor = u.task_plan[old]
                                joint = getattr(descriptor, "articulation_handle_active_joint_idx", None)
                                if joint is None and getattr(descriptor, "articulation_config", None) is not None:
                                    joint = descriptor.articulation_config.articulation_handle_active_joint_idx
                                if joint is not None:
                                    q = float(art.qpos[idx, joint])
                                    limits = art.qlimits[idx, joint].detach().cpu().tolist()
                                    span = limits[1] - limits[0]
                                    record["articulation"].update(
                                        joint_index=int(joint), qpos=q,
                                        qvel=float(art.qvel[idx, joint]), qlimits=limits,
                                        opening_fraction=(q-limits[0])/span if span > 0 else None)
                            obj = u.subtask_objs[old]
                            if obj is not None:
                                record["target_object"] = dict(
                                    pose=obj.pose.raw_pose[idx].detach().cpu().tolist(),
                                    linear_velocity=obj.linear_velocity[idx].detach().cpu().tolist(),
                                    angular_velocity=obj.angular_velocity[idx].detach().cpu().tolist())
                            handoff_records.append(record)
                            completed_stage_records.append((idx,old,u.task_plan[old].type,
                                                            int(stage_t[idx]),float(stage_c[idx]),True))
                        stages_completed[moved] = new_pointer[moved]
                        stage_t[moved] = 0
                        stage_c[moved] = 0
                    # Calibration force samples only, never final-panel fitting.
                    if spec["split"] in {"calibration", "development", "engineering"}:
                        for idx in torch.where(active)[0].tolist():
                            name = u.task_plan[min(int(pointer[idx]),len(u.task_plan)-1)].type
                            if len(force_samples[name]) < 100000:
                                force_samples[name].append(float(force[idx]))
                    success = info["success"].bool() & active
                    fail = info.get("fail", torch.zeros_like(done)).bool() & active
                    terminal = (term | trunc).bool() & active
                    if mode == "standalone":
                        terminal |= success
                    newly_done = success | fail | terminal
                    succeeded |= success
                    failed |= fail
                    failed_stage[newly_done & ~success] = pointer[newly_done & ~success]
                    done |= newly_done
                    if bool(done.all()):
                        break
                rows = []
                task_plan_idxs = u.task_plan_idxs.detach().cpu().tolist()
                for idx in range(n):
                    rows.append(dict(
                        split=spec["split"], combination_id=cid,
                        episode_id=f"{seed+repeat}:{idx}:{u.build_config_idxs[idx]}:{task_plan_idxs[idx]}",
                        success=int(succeeded[idx]), duration_steps=int(elapsed[idx]),
                        duration_s=float(elapsed[idx])*float(u.control_timestep),
                        contact_cost=float(burden[idx]), failed_stage=int(failed_stage[idx]),
                        stages_completed=int(stages_completed[idx]), module_id=spec.get("module_id", ""),
                        candidate_id=combination.get("candidate_id", ""), seed=seed+repeat,
                        native_fail=int(failed[idx])))
                # Include the final incomplete stage on failed/timed-out lanes;
                # otherwise additive totals would incorrectly omit failure cost.
                for idx in range(n):
                    if int(stage_t[idx]) > 0:
                        stage=int(u.subtask_pointer[idx])
                        stage=min(stage,len(u.task_plan)-1)
                        completed_stage_records.append((idx,stage,u.task_plan[stage].type,
                                                        int(stage_t[idx]),float(stage_c[idx]),
                                                        bool(succeeded[idx]) if mode=="standalone" else False))
                stages=[dict(split=spec["split"],combination_id=cid,
                             episode_id=rows[i]["episode_id"],stage_id=stage,stage_type=name,
                             duration_steps=t,contact_cost=c,completed=complete)
                        for i,stage,name,t,c,complete in completed_stage_records]
                token=hashlib.sha256(f"{cid}:{repeat}".encode()).hexdigest()[:24]
                atomic_json(commit_dir/f"{token}.json",dict(combination_id=cid,repeat=repeat,
                            episodes=rows,stages=stages,handoffs=handoff_records))
                committed.add((cid,repeat))
                rebuild_tables()
            finished.add(cid)
            costs["finished_combinations"] = sorted(finished)
            atomic_json(cost_path, costs)
            print(json.dumps(dict(combination_id=cid,completed=True,costs=costs)),flush=True)
        costs["status"] = "completed"
    except BaseException as exc:
        costs["status"] = "failed"
        costs["error"] = repr(exc)
        raise
    finally:
        costs["wall_seconds"] = time.monotonic()-started
        costs["unconfirmed_reserved"] = costs["physical_transitions_reserved"]-costs["physical_transitions_confirmed"]
        atomic_json(cost_path, costs)
        if spec["split"] != "test":
            atomic_json(out / "force_calibration.json", {
                k:dict(n=len(x), p50=float(np.percentile(x,50)), p95=float(np.percentile(x,95)),
                       p99=float(np.percentile(x,99))) for k,x in force_samples.items() if x})
        env.close()
    return costs


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    args=p.parse_args()
    run(json.loads(Path(args.spec).read_text()))


if __name__ == "__main__":
    main()
