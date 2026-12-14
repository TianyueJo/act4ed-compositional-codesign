"""Freeze metadata-only, previously unused VAL initializations for WP9.

This module uses the Python standard library only. It never opens outcome CSVs,
imports an environment, constructs a simulator, or creates evaluation tasks.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = "wp9_prospective_val_20261207_v1"
BASE_SEED = 589927000
SALT = "wp9-prospective-val-20261207-v1"
ASSET = "work/assets/data/scene_datasets/replica_cad_dataset/rearrange"
SOURCE = ASSET + "/task_plans/set_table/sequential/val/all.json"
NATIVE = ASSET + "/task_plans/set_table/open/val/kitchen_counter.json"
BANK = ASSET + "/spawn_data/set_table/open/val/spawn_data.pt"
OLD = "outputs/prepared_frozen/panels/final.json"
TRAIN = "outputs/prepared_frozen/panels/calibration.json"
PREVIOUS = "outputs/next_plan_20261207_v1/close_center/PANELS_MANIFEST.json"
SCENES = "work/ManiSkill/mani_skill/utils/scene_builder/replicacad/metadata/scene_configs.json"
AUDIT = "work/wp9_prospective_val_20261207_v1/SPAWN_BANK_METADATA_AUDIT.json"
EXPECTED = {
    SOURCE: "de761e4478b2298f3dd7292e9ecf08c80299611edf3d2f8026a3d6ce88049f61",
    NATIVE: "5132c5888d86c24b2fb9eaeb78cbec8b15b8b70a0dfad452cbe82c18b611b8b7",
    BANK: "4c80f345e9132c663924f673f062162906d078fee84e3d4245dd74b29788f703",
    OLD: "375016ad3b31cc90b7c2bf7e53027544153019418c7200ac3bf31e467eb80154",
    TRAIN: "02cefa6da99f82cc199d80925a240228aeb46d5c0d9e1a5f73f922f1d53aedf7",
    PREVIOUS: "a80bb307c6586fce7185e70395d52b43fc4bf86d64f117340e586444e925d63a",
    SCENES: "0c89998a5fc0eda41610c1cb4f0224b583efa3d4f1efdec60d67a9750458c75b",
    AUDIT: "a437490c948060b610a9dca610e23c990d2a2b431f60e201a790c87b12a4727c",
    "work/ManiSkill/mani_skill/utils/scene_builder/scene_builder.py":
        "edc98ffc49b55e2de1865b6baafb4b752be4f1e1e43048239047ea12ea9e7296",
    "work/ManiSkill/mani_skill/utils/scene_builder/replicacad/scene_builder.py":
        "645462054e11805cd796afb9be63349ce591b3b3aacf727d471910b877c6118d",
    "work/ManiSkill/mani_skill/utils/scene_builder/replicacad/rearrange/scene_builder.py":
        "badc7ab3cc690e7adf293d14aef2f5fa9fda4057bd68e16809988f097b8a6bd9",
    "work/evaluation_statistical_case_candidate_20261206_v1/evaluation_source/codesign_hab/evaluate.py":
        "fb3596c9576f068f8827d7588976f753f91ea1bd35b71d24213959e69e307cbf",
    "work/source_v1/codesign_hab/local_env.py":
        "f654e6f9443914ed467e6322f81d98b5fffc4dae00dc44ed094b7bd79c758966",
}
STAGES = ["navigate", "open", "navigate", "pick", "navigate", "place", "navigate", "close"]
ART = ("articulation_type", "articulation_id", "articulation_handle_link_idx",
       "articulation_handle_active_joint_idx")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read_json(path):
    return json.loads(Path(path).read_text())


def key(plan):
    return (plan["build_config_name"], plan["init_config_name"])


def root_path(root, value):
    path = Path(value)
    path = path if path.is_absolute() else root / path
    path = path.resolve()
    require(path.is_relative_to(root), f"Metadata path escapes study root: {value}")
    return path


def checked(root, relative, expected, inputs):
    path = root_path(root, relative)
    actual = sha(path)
    require(actual == expected, f"Metadata/source SHA mismatch: {relative}")
    inputs[str(path.relative_to(root))] = actual
    return path


def bowl_prefix(plan):
    result = copy.deepcopy(plan)
    result["subtasks"] = result["subtasks"][:8]
    tasks = result["subtasks"]
    require([x.get("type") for x in tasks] == STAGES, "Unexpected bowl-prefix stages")
    op, pk, close = tasks[1], tasks[3], tasks[7]
    require(op.get("articulation_type") == "kitchen_counter", "Expected kitchen drawer")
    require(op.get("obj_id") == pk.get("obj_id") and "024_bowl" in pk.get("obj_id", ""),
            "Open and Pick must target the same bowl")
    require(tuple(op.get(x) for x in ART) == tuple(pk.get("articulation_config", {}).get(x) for x in ART),
            "Open/Pick articulation mismatch")
    require(close.get("remove_obj_id") is None, "Physical chain must retain bowl")
    return result


def descriptor(task):
    return {k: v for k, v in task.items() if k not in ("uid", "composite_subtask_uids")}


def native_lookup(native):
    result = {}
    for plan in native["plans"]:
        tasks = plan["subtasks"]
        require(len(tasks) == 1 and tasks[0].get("type") == "open", "Native plan is not one Open")
        require(key(plan) not in result, "Ambiguous native scene/init match")
        result[key(plan)] = plan
    return result


def localize(plan, lookup):
    prefix = bowl_prefix(plan)
    require(key(plan) in lookup, "Missing native Open scene/init match")
    native_task = lookup[key(plan)]["subtasks"][0]
    require(descriptor(native_task) == descriptor(prefix["subtasks"][1]),
            "Native Open physical descriptor differs from source")
    op = copy.deepcopy(native_task)
    require(isinstance(op.get("uid"), str) and bool(op["uid"]), "Missing native UID")
    op["composite_subtask_uids"] = [op["uid"]]
    return {"build_config_name": plan["build_config_name"],
            "init_config_name": plan["init_config_name"],
            "subtasks": [op, copy.deepcopy(prefix["subtasks"][3])]}


def choose(available, count=64, salt=SALT):
    """Fixed metadata SHA order within scenes, then scene-balanced round robin."""
    groups = defaultdict(list)
    for item in available:
        groups[item[1]["build_config_name"]].append(item)
    order = sorted(groups, key=lambda s: hashlib.sha256(f"{salt}|scene|{s}".encode()).hexdigest())
    for scene in order:
        groups[scene].sort(key=lambda x: hashlib.sha256(
            f"{salt}|init|{scene}|{x[1]['init_config_name']}".encode()).hexdigest())
    chosen = []
    depth = 0
    while len(chosen) < count and any(depth < len(groups[s]) for s in order):
        for scene in order:
            if depth < len(groups[scene]) and len(chosen) < count:
                chosen.append(groups[scene][depth])
        depth += 1
    require(len(chosen) == count, f"Only {len(chosen)} unused configurations; need {count}")
    require(len({key(p) for _, p in chosen}) == count, "Chosen configuration duplicate")
    return chosen


def used_rng_metadata(root, inputs):
    """Only frozen task *specifications*, never result/episode/test tables."""
    records, seeds = [], set()
    for path in sorted((root / "outputs/pipeline").glob("*/specs/*.json")):
        if path.name.endswith(".raw_plan.json"):
            continue
        data = read_json(path)
        require(type(data.get("seed")) is int and type(data.get("repeats")) is int,
                f"Evaluation spec lacks integer seed/repeats: {path}")
        require(0 < data["repeats"] <= 1000, "Invalid frozen repeat count")
        relative = str(path.relative_to(root))
        actual = sha(path)
        inputs[relative] = actual
        effective = list(range(data["seed"], data["seed"] + data["repeats"]))
        records.append({"path": relative, "sha256": actual, "seed": data["seed"],
                        "repeats": data["repeats"], "effective_seeds": effective})
        seeds.update(effective)
    return records, seeds


def inventory(root):
    root = Path(root).resolve()
    inputs = {}
    for relative, expected in EXPECTED.items():
        checked(root, relative, expected, inputs)
    source, native = read_json(root / SOURCE), read_json(root / NATIVE)
    require(source["dataset"] == native["dataset"] == "ReplicaCADSetTableVal", "Wrong VAL dataset")
    require(len(source["plans"]) == len({key(p) for p in source["plans"]}), "Source duplicate scene/init")
    require(all(p["init_config_name"].startswith("val/set_table/") for p in source["plans"]), "Non-VAL plan")
    lookup = native_lookup(native)
    audit = read_json(root / AUDIT)
    require(audit["status"] == "PASS_CPU_SPAWN_METADATA_ONLY"
            and audit["bank_sha256"] == EXPECTED[BANK]
            and audit["native_plans_sha256"] == EXPECTED[NATIVE], "Spawn metadata audit mismatch")
    for plan in source["plans"]:
        loc = localize(plan, lookup)
        uid = loc["subtasks"][0]["uid"]
        row = audit["records"].get(uid)
        require(row is not None and row["rows"] > 0 and row["all_finite"]
                and row["loaded_device"] == "cpu", f"Missing/invalid audited spawn UID: {uid}")
        require(row["keys"] == ["robot_pos", "robot_qpos"]
                and row["shapes"] == {"robot_pos": [row["rows"], 3], "robot_qpos": [row["rows"], 15]},
                f"Spawn shape mismatch: {uid}")
    excluded = defaultdict(list)
    old_keys = set()
    for label, relative in (("old_local_and_full_VAL64", OLD), ("TRAIN_screen_refine16", TRAIN)):
        data = read_json(root / relative)
        for plan in data["plans"]:
            excluded[key(plan)].append(label)
            if relative == OLD:
                old_keys.add(key(plan))
    previous = read_json(root / PREVIOUS)
    require(sorted(p[1] for p in old_keys) == sorted(previous["old64_excluded"]), "Old64 exclusion manifest mismatch")
    used_val_keys = set(old_keys)
    for label in ("close_center", "local_supplement"):
        entries = previous["new_panels"][label]
        require(sorted(e["batch"] for e in entries) == list(range(4)), "Missing prior panel batch")
        label_keys = set()
        for entry in entries:
            path = checked(root, entry["path"], entry["sha256"], inputs)
            data = read_json(path)
            require(len(data["plans"]) == 16, "Prior panel must have 16 plans")
            require([p["init_config_name"] for p in data["plans"]] == entry["initial_ids"], "Prior initial_ids mismatch")
            for plan in data["plans"]:
                k = key(plan)
                require(k not in label_keys, "Prior panel duplicated initialization")
                label_keys.add(k)
                excluded[k].append(label + "_VAL64")
        require(len(label_keys) == 64 and not used_val_keys.intersection(label_keys), "Prior VAL groups overlap")
        used_val_keys.update(label_keys)
    require(len(used_val_keys) == 192, "Expected exactly 192 previously used VAL configurations")
    source_keys = {key(p) for p in source["plans"]}
    require(used_val_keys <= source_keys, "Prior VAL configuration absent from official pool")
    available = [(i, p) for i, p in enumerate(source["plans"]) if key(p) not in excluded]
    rng_records, used_seeds = used_rng_metadata(root, inputs)
    cfg = read_json(root / SCENES)
    build_names = cfg["scenes"] + cfg["staging_scenes"]
    require(len(build_names) == len(set(build_names)), "Duplicate global build name")
    build_map = {s: i for i, s in enumerate(build_names)}
    require(all(p["build_config_name"] in build_map for p in source["plans"]), "Scene not in native builder map")
    public = {"protocol": PROTOCOL, "source_pool_size": len(source["plans"]),
              "source_scene_count": len({key(p)[0] for p in source["plans"]}),
              "excluded_VAL_configurations": len(used_val_keys),
              "excluded_TRAIN_configurations": len(set(excluded) - source_keys),
              "remaining_VAL_configurations": len(available),
              "remaining_scene_count": len({key(p)[0] for _, p in available}),
              "exclusions": [{"scene": s, "init": i, "sources": labels}
                             for (s, i), labels in sorted(excluded.items())],
              "input_sha256": inputs, "existing_evaluation_rng_specs": rng_records,
              "existing_effective_evaluation_seeds": sorted(used_seeds),
              "outcomes_read": False, "environment_imports": False,
              "new_scene_or_OOD_claim": False}
    return public, source, lookup, available, build_map


def _write_new(path, payload):
    data = encoded(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def prepare(root, output_dir=None, episode_seed_base=BASE_SEED, selection_salt=SALT):
    """Create four shared 16-lane source/local panels, manifest last; no task launch."""
    root = Path(root).resolve()
    out = root_path(root, output_dir or f"outputs/{PROTOCOL}/panels")
    require(type(episode_seed_base) is int and 0 <= episode_seed_base < 2**31 - 3000, "Invalid RNG base")
    require(isinstance(selection_salt, str) and bool(selection_salt), "Empty selection salt")
    require(not out.exists() or not any(out.iterdir()), "Refusing existing panel output; no overwrite")
    inv, source, lookup, available, build_map = inventory(root)
    seeds = [episode_seed_base + 1000 * b for b in range(4)]
    require(not set(seeds).intersection(inv["existing_effective_evaluation_seeds"]), "New RNG collides with frozen evaluation")
    chosen = choose(available, 64, selection_salt)
    batches, payloads = [], []
    for batch in range(4):
        group = chosen[batch * 16:(batch + 1) * 16]
        src = {"dataset": source["dataset"], "plans": [bowl_prefix(p) for _, p in group]}
        loc = {"dataset": source["dataset"], "plans": [localize(p, lookup) for _, p in group]}
        grouped = defaultdict(list)
        for p in loc["plans"]:
            grouped[p["build_config_name"]].append(p)
        layout = []
        for lane, ((source_index, p), local) in enumerate(zip(group, loc["plans"])):
            # Exact evaluator algorithm: global builder index, per-scene panel plan index.
            tpi = next(i for i, q in enumerate(grouped[p["build_config_name"]])
                       if q["init_config_name"] == p["init_config_name"])
            layout.append({"scene": p["build_config_name"], "build_config_name": p["build_config_name"],
                           "init": p["init_config_name"], "init_config_name": p["init_config_name"],
                           "batch": batch, "lane": lane, "source_index": source_index,
                           "build_index": build_map[p["build_config_name"]], "task_plan_index": tpi,
                           "native_open_uid": local["subtasks"][0]["uid"], "evaluation_seed": seeds[batch]})
        sp, lp = out / f"source_batch_{batch}.json", out / f"local_batch_{batch}.json"
        ss, ls = (hashlib.sha256(encoded(x)).hexdigest() for x in (src, loc))
        lm = {"protocol": PROTOCOL, "batch": batch, "source_panel_sha256": ss, "panel_sha256": ls,
              "native_open_plans_sha256": EXPECTED[NATIVE], "spawn_bank_sha256": EXPECTED[BANK],
              "env_id": "LocalDrawerRetrieval-v0", "native_open_spawn_at_initialization_only": True,
              "intermediate_resets_or_teleports": False, "native_success_gates_unchanged": True,
              "records": layout}
        mp = out / f"local_batch_{batch}.manifest.json"
        batches.append({"batch": batch, "seed": seeds[batch], "num_envs": 16,
                        "source_panel_path": str(sp), "source_panel_sha256": ss,
                        "local_panel_path": str(lp), "local_panel_sha256": ls,
                        "local_manifest_path": str(mp),
                        "local_manifest_sha256": hashlib.sha256(encoded(lm)).hexdigest(), "layout": layout})
        payloads.extend(((sp, src), (lp, loc), (mp, lm)))
    manifest = {**inv, "prepared_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "selection_salt": selection_salt, "episode_seed_base": episode_seed_base,
                "selection_rule": "SHA256 within-scene order and SHA256 scene order; scene round robin; no outcomes",
                "shared_across_study_seeds": [7000, 7001], "batches": batches,
                "selected_configurations": 64, "selected_scene_count": len({key(p)[0] for _, p in chosen}),
                "per_scene_counts": dict(sorted(Counter(key(p)[0] for _, p in chosen).items())),
                "horizon": 400, "num_envs": 16, "split": "val", "env_id": "LocalDrawerRetrieval-v0",
                "pairing_scope": "same declared native scenario/spawn RNG; not bitwise physical trajectory equality",
                "scope_limit": "Unused initial configurations in 21 previously represented VAL scenes; no OOD scene claim",
                "spawn_bank_path": str(root / BANK), "spawn_bank_sha256": EXPECTED[BANK],
                "source_sha256": sha(Path(__file__)), "tasks_created": False,
                "environment_transitions": 0, "policy_loads": 0, "gradient_updates": 0}
    for path, payload in payloads:
        _write_new(path, payload)
    _write_new(out / "PANELS_MANIFEST.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.prepare:
        result = prepare(args.root, args.output_dir)
    else:
        result = inventory(args.root)[0]
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
