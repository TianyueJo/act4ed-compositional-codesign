"""Freeze metadata-only panels, paired warm-start arms, and policy catalogues.

This command never imports a simulator, loads an outcome cache, or trains a
policy. Paths are derived from --root so the same source works on either host.
Pending reward scales deliberately produce non-production-ready specifications.
Use a NEW output directory with --force-scales after TRAIN calibration is frozen.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any


MODULES = (("open", "kitchen_counter", "ppo"),
           ("pick", "024_bowl", "sac"),
           ("place", "024_bowl", "sac"),
           ("close", "kitchen_counter", "ppo"))
SEEDS = (7000, 7001, 7002)
STAGES = ("navigate", "open", "navigate", "pick",
          "navigate", "place", "navigate", "close")
PROTOCOL = "set-table-bowl-first8-v1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze_bytes(path: Path, value: bytes) -> None:
    """Idempotent identical writes only; an existing frozen file is immutable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != value:
            raise RuntimeError(f"Refusing to replace frozen file: {path}")
        return
    with path.open("xb") as stream:
        stream.write(value)


def freeze_json(path: Path, value: Any) -> None:
    freeze_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def plan_id(plan: dict[str, Any]) -> str:
    # init_config_name is shared by sequential and individual-skill metadata.
    return str(plan["init_config_name"])


def deterministic_balanced_order(plans: list[dict[str, Any]], salt: str) -> list[int]:
    """Round-robin scenes, with hash-ranked scenes and plans; no reward access."""
    groups: dict[str, list[int]] = {}
    for index, plan in enumerate(plans):
        groups.setdefault(str(plan["build_config_name"]), []).append(index)
    rank = lambda value: hashlib.sha256((salt + "|" + value).encode()).hexdigest()
    scenes = sorted(groups, key=rank)
    for scene, indices in groups.items():
        indices.sort(key=lambda index: rank(scene + "|" + plan_id(plans[index])))
    out = []
    for depth in range(max(map(len, groups.values()))):
        out.extend(groups[scene][depth] for scene in scenes if depth < len(groups[scene]))
    assert len(out) == len(plans) and len(set(out)) == len(plans)
    return out


def bowl_prefix(plan: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(plan)
    result["subtasks"] = result["subtasks"][:8]
    if tuple(step["type"] for step in result["subtasks"]) != STAGES:
        raise ValueError(f"Unexpected first-eight-stage order: {plan_id(plan)}")
    if not str(result["subtasks"][3].get("obj_id", "")).startswith("024_bowl"):
        raise ValueError(f"Prefix is not the bowl task: {plan_id(plan)}")
    if result["subtasks"][1].get("articulation_type") != "kitchen_counter":
        raise ValueError("Prefix must start with the kitchen-counter drawer")
    if result["subtasks"][7].get("remove_obj_id") is not None:
        raise ValueError("Sequential Close must retain the previously placed bowl")
    return result


def load_scales(path: Path | None) -> tuple[dict[str, float], dict[str, Any]]:
    if path is None:
        return {m: 100.0 for m, _, _ in MODULES}, {
            "status": "PENDING", "production_ready": False,
            "reason": "100 is a preparation placeholder; collect and freeze TRAIN calibration first"}
    data = json.loads(path.read_text())
    if data.get("status") != "FROZEN":
        raise ValueError("Force-scale file must explicitly declare status FROZEN")
    if data.get("selection_split") not in {"calibration", "development"}:
        raise ValueError("Force scales must come from TRAIN calibration/development only")
    scales = {}
    for mid, _, _ in MODULES:
        entry = data["modules"][mid]
        value = float(entry["force_scale"] if isinstance(entry, dict) else entry)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid scale for {mid}")
        scales[mid] = value
    return scales, {"status": "FROZEN", "production_ready": True,
                    "source": str(path.resolve()), "source_sha256": sha(path),
                    "selection_split": data["selection_split"]}


def prepare(root: Path, asset_dir: Path | None = None,
            checkpoint_root: Path | None = None, output_dir: Path | None = None,
            force_scales: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    assets = (asset_dir or root / "work/assets").resolve()
    checkpoints = (checkpoint_root or root / "work/checkpoints").resolve()
    output = (output_dir or root / "outputs/prepared_pending_v2").resolve()
    task_root = assets / "data/scene_datasets/replica_cad_dataset/rearrange/task_plans/set_table"
    rearrange = task_root.parents[1]
    scales, scale_provenance = load_scales(force_scales)
    train_path = task_root / "sequential/train/all.json"
    val_path = task_root / "sequential/val/all.json"
    train = json.loads(train_path.read_text())
    val = json.loads(val_path.read_text())
    nav_dir = checkpoints / "rl/set_table/navigate/all"
    navigation = {"candidate_id": "navigate_original", "variant": "original",
                  "checkpoint": str(nav_dir / "policy.pt"),
                  "config": str(nav_dir / "config.yml"),
                  "checkpoint_sha256": sha(nav_dir / "policy.pt"),
                  "config_sha256": sha(nav_dir / "config.yml"),
                  "trainable_in_this_study": False,
                  "execution": "released learned navigation; no teleport or free transition"}
    if len({plan_id(p) for p in train["plans"]}) != len(train["plans"]):
        raise ValueError("Duplicate TRAIN initial-task IDs")
    if len({plan_id(p) for p in val["plans"]}) != len(val["plans"]):
        raise ValueError("Duplicate VAL initial-task IDs")
    train_scenes = {p["build_config_name"] for p in train["plans"]}
    val_scenes = {p["build_config_name"] for p in val["plans"]}
    if train_scenes & val_scenes:
        raise ValueError("Expected official TRAIN and VAL scenes to be disjoint")
    train_order = deterministic_balanced_order(train["plans"], PROTOCOL + "-TRAIN")
    val_order = deterministic_balanced_order(val["plans"], PROTOCOL + "-VAL")
    if len(train_order) < 80 or len(val_order) < 64:
        raise ValueError("Insufficient source plans for the frozen panel sizes")
    choices = {"calibration": (train, train_path, train_order[:16]),
               "development": (train, train_path, train_order[16:80]),
               "final": (val, val_path, val_order[:64])}
    panel_manifest: dict[str, Any] = {
        "protocol": PROTOCOL,
        "selection_rule": "metadata-only SHA256-ranked scene round-robin; no simulator/outcome access",
        "training_and_development_overlap": "TRAIN fine-tuning uses all official TRAIN plans; calibration/development are disjoint from each other, not held out from training",
        "final_policy": "VAL scenes/plans; freeze policy catalogue and query decisions before outcomes",
        "stage_order": list(STAGES), "learned_module_order": [m for m, _, _ in MODULES],
        "navigation": navigation,
        "all_train_scene_count": len(train_scenes), "all_val_scene_count": len(val_scenes),
        "panels": {}}
    for split, (source, source_path, indices) in choices.items():
        selected = [bowl_prefix(source["plans"][i]) for i in indices]
        path = output / "panels" / f"{split}.json"
        freeze_json(path, {"dataset": source["dataset"], "plans": selected})
        batches = []
        for begin in range(0, len(selected), 16):
            batch_plans = selected[begin:begin + 16]
            batch_path = output / "panels/batches" / f"{split}_{begin // 16:03d}.json"
            freeze_json(batch_path, {"dataset": source["dataset"], "plans": batch_plans})
            batches.append({"batch_index": begin // 16, "begin_order": begin,
                            "path": str(batch_path), "sha256": sha(batch_path),
                            "count": len(batch_plans),
                            "scene_count": len({p["build_config_name"] for p in batch_plans})})
        panel_manifest["panels"][split] = {
            "path": str(path), "sha256": sha(path), "source": str(source_path),
            "source_sha256": sha(source_path), "dataset": source["dataset"],
            "count": len(selected), "scene_count": len({p["build_config_name"] for p in selected}),
            "batches": batches,
            "plans": [{"order": order, "source_index": index,
                       "task_id": plan_id(plan), "init_config_name": plan["init_config_name"],
                       "build_config_name": plan["build_config_name"],
                       "first_subtask_uid": plan["subtasks"][0]["uid"],
                       "subtask_uids": [p["uid"] for p in plan["subtasks"]]}
                      for order, (index, plan) in enumerate(zip(indices, selected))]}
    calibration_ids = {p["task_id"] for p in panel_manifest["panels"]["calibration"]["plans"]}
    development_ids = {p["task_id"] for p in panel_manifest["panels"]["development"]["plans"]}
    assert not calibration_ids & development_ids
    freeze_json(output / "panels_manifest.json", panel_manifest)

    parents: dict[str, Any] = {}
    for mid, object_name, algorithm in MODULES:
        model_dir = checkpoints / "rl/set_table" / mid / object_name
        checkpoint = model_dir / "policy.pt"
        config = model_dir / "config.yml"
        source_plan = task_root / mid / "train" / f"{object_name}.json"
        source_data = json.loads(source_plan.read_text())
        scenes = {p["build_config_name"] for p in source_data["plans"]}
        if len(scenes) != 63:
            raise ValueError(f"Expected 63 official TRAIN build configurations for {mid}")
        frozen_plan = output / "training" / f"{mid}.json"
        freeze_bytes(frozen_plan, source_plan.read_bytes())
        spawn = rearrange / "spawn_data/set_table" / mid / "train/spawn_data.pt"
        if not checkpoint.is_file() or not config.is_file() or not spawn.is_file():
            raise FileNotFoundError(f"Missing checkpoint/config/spawn data for {mid}")
        parents[mid] = {
            "module_id": mid, "algorithm": algorithm,
            "parent_checkpoint": str(checkpoint), "parent_checkpoint_sha256": sha(checkpoint),
            "parent_config": str(config), "parent_config_sha256": sha(config),
            "task_plan_fp": str(frozen_plan), "task_plan_sha256": sha(frozen_plan),
            "task_plan_source": str(source_plan), "spawn_data_fp": str(spawn),
            "spawn_data_sha256": sha(spawn), "training_plan_count": len(source_data["plans"]),
            "training_scene_count": len(scenes),
            "pretraining_replication": "One released pretrained checkpoint reused across three paired fine-tuning RNG seeds; not three independent pretrained policies"}
    freeze_json(output / "parents_manifest.json", parents)

    arms = []
    for seed in SEEDS:
        for mid, _, algorithm in MODULES:
            for variant in ("control", "fast", "gentle"):
                aid = f"{mid}_{variant}_s{seed}"
                spec = {
                    "protocol": PROTOCOL, "arm_id": aid, "module_id": mid,
                    "seed": seed, "asset_dir": str(assets), **parents[mid],
                    "output_dir": str(root / "outputs/training" / aid),
                    "num_envs": 63, "horizon": 100, "rollout_steps": 100,
                    "train_cap": 4_000_000, "initial_train_target": 2_000_000,
                    "wall_seconds": 24 * 3600, "learning_rate": 1e-4,
                    "actor_lr": 1e-4, "critic_lr": 1e-4, "alpha_lr": 1e-4,
                    "replay_capacity": 100_000, "replay_warmup": 20_000,
                    "num_minibatches": 16, "save_freq": 100_000, "log_freq": 25_000,
                    "reset_optimizers": False,
                    "reward": {"variant": variant, "time_weight": 0.05,
                               "force_weight": 0.20, "force_scale": scales[mid], "force_clip": 5.0},
                    "production_ready": scale_provenance["production_ready"],
                    "force_scale_status": scale_provenance["status"],
                    "force_scale_provenance": scale_provenance,
                    "checkpoint_reporting": "final retained checkpoint only; no test-dependent selection",
                    "retry_accounting": "all real transitions, including lost/in-flight work, count toward the same cap",
                    "success_contract": "native physical success/failure, continuous episodes, and handoff conditions unchanged",
                }
                path = output / "arms" / f"{aid}.json"
                freeze_json(path, spec)
                arms.append({"arm_id": aid, "seed": seed, "module_id": mid,
                             "variant": variant, "algorithm": algorithm,
                             "spec": str(path), "spec_sha256": sha(path)})
        modules = []
        for mid, _, algorithm in MODULES:
            original = {"candidate_id": f"{mid}_original", "variant": "original",
                        "algorithm": algorithm, "checkpoint": parents[mid]["parent_checkpoint"],
                        "config": parents[mid]["parent_config"],
                        "checkpoint_sha256": parents[mid]["parent_checkpoint_sha256"]}
            candidates = [original]
            for variant in ("control", "fast", "gentle"):
                aid = f"{mid}_{variant}_s{seed}"
                candidates.append({"candidate_id": aid, "variant": variant,
                                   "algorithm": algorithm, "seed": seed,
                                   "checkpoint": str(root / "outputs/training" / aid / "latest.pt"),
                                   "config": parents[mid]["parent_config"],
                                   "arm_spec": str(output / "arms" / f"{aid}.json"),
                                   "availability": "pending completed training; missing files are never silently replaced"})
            modules.append({"module_id": mid, "candidates": candidates})
        combinations = []
        for entries in itertools.product(*(m["candidates"] for m in modules)):
            ids = [e["candidate_id"] for e in entries]
            combinations.append({"combination_id": "|".join(ids),
                                 "choices": dict(zip([m["module_id"] for m in modules], ids))})
        assert len(combinations) == 256
        freeze_json(output / "catalogues" / f"seed_{seed}.json", {
            "protocol": PROTOCOL, "seed": seed, "modules": modules,
            "navigation": navigation,
            "combinations": combinations,
            "compatibility_status": "UNMEASURED; a Cartesian-product entry is not a compatibility claim",
            "pretraining_replication": "Same official parent per module for all paired fine-tuning seeds"})
    manifest = {"protocol": PROTOCOL, "root": str(root), "output_dir": str(output),
                "production_ready": scale_provenance["production_ready"],
                "force_scale_provenance": scale_provenance,
                "panels_manifest": str(output / "panels_manifest.json"),
                "parents_manifest": str(output / "parents_manifest.json"),
                "seeds": list(SEEDS), "arm_count": len(arms), "arms": arms,
                "initial_new_training_cap": len(arms) * 2_000_000,
                "maximum_new_training_cap": len(arms) * 4_000_000,
                "environment_interactions_from_preparation": 0,
                "catalogues": {str(seed): str(output / "catalogues" / f"seed_{seed}.json") for seed in SEEDS}}
    assert len(arms) == 36
    freeze_json(output / "PREPARED.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--asset-dir", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--force-scales", type=Path)
    args = parser.parse_args()
    result = prepare(args.root, args.asset_dir, args.checkpoint_root,
                     args.output_dir, args.force_scales)
    print(json.dumps({key: result[key] for key in
                      ("protocol", "output_dir", "production_ready", "arm_count",
                       "initial_new_training_cap", "maximum_new_training_cap")}, indent=2))


if __name__ == "__main__":
    main()
