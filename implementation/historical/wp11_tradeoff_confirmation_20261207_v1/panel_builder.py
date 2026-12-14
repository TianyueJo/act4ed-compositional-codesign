"""WP11 prospective panels: metadata only, no environment or outcome reads.

The official 1000-plan VAL source is the sampling pool, not a used panel.
All previously declared selected-panel metadata, including canceled/archive
panels, conservatively excludes its (scene, episode file) identities.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import posixpath
from collections import Counter, defaultdict
from pathlib import Path

PROTOCOL = "wp11_tradeoff_confirmation_20261207_v1"
BASE_REL = "work/wp9_prospective_val_20261207_v1/panels.py"
BASE_SHA = "7b2ae9b954d7aeffcf4a8c460dba5f04e6e9a9c977dd6f05ce03b8d040d0f9d1"
MAIN_SEEDS = list(range(211000, 219000, 1000))
SMOKE_SEED = 219000
PANEL_SPEC = dict(main_initializations=128, smoke_initializations=16, num_envs=16,
                  main_seeds=MAIN_SEEDS, smoke_seed=SMOKE_SEED)
SALT = "wp11-prospective-128-plus-independent-smoke16-20261207-v1"
MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_METADATA_FILES = 10000
SKIP_DIRS = {"results", "reports", "test", "calibration", "remote_audits", "__pycache__",
             ".git", "assets", "env", "venv", "ManiSkill", "mshab", "evaluation_source"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def timestamp(value):
    result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.tzinfo is not None, "Timezone is required")
    return result


def episode_file(value):
    require(isinstance(value, str) and value, "Missing episode file")
    value = value.replace("\\", "/")
    for marker in ("val/set_table/", "train/set_table/"):
        if marker in value:
            value = value[value.index(marker):]
            break
    require(".." not in value.split("/"), "Episode file path traversal")
    return posixpath.normpath(value)


def _base(root):
    path = root / BASE_REL
    require(sha(path) == BASE_SHA, "Reviewed native panel utility changed")
    spec = importlib.util.spec_from_file_location("wp11_reviewed_panel_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _key(scene, initial):
    require(isinstance(scene, str) and scene, "Missing scene identity")
    return scene, episode_file(initial)


def metadata_paths(root):
    """Only plans/specs/panel manifests; never episodes, scores or result tables."""
    paths = set()
    for top in (root / "outputs", root / "work"):
        if not top.exists():
            continue
        for directory, dirs, files in os.walk(top):
            rel = Path(directory).relative_to(root)
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS
                             and not d.startswith(("source_v", "figures", "wp10_pair_delivery"))
                             and not (rel in (Path("outputs"), Path("work")) and d == PROTOCOL))
            for name in files:
                lower = name.lower()
                if not lower.endswith(".json"):
                    continue
                panel = "panels" in rel.parts or "panel" in lower
                spec = bool({"specs", "remote_specs"} & set(rel.parts)) or lower == "spec.json"
                plan = lower.startswith("plan")
                # Generic result/report manifests are not panel metadata.
                if not (panel or spec or plan):
                    continue
                path = Path(directory) / name
                require(not path.is_symlink() and path.stat().st_size <= MAX_METADATA_BYTES,
                        "Unsafe/oversized metadata: " + str(path))
                paths.add(path)
    require(len(paths) <= MAX_METADATA_FILES, "Metadata inventory file cap exceeded")
    return sorted(paths)


def _extract(value, source_by_init, keys, seeds):
    if isinstance(value, dict):
        scene = value.get("build_config_name", value.get("scene"))
        initial = value.get("init_config_name", value.get("episode_file", value.get("init")))
        if isinstance(scene, str) and isinstance(initial, str):
            keys.add(_key(scene, initial))
        for key, child in value.items():
            if "seed" in key.lower():
                if type(child) is int:
                    seeds.add(child)
                elif isinstance(child, list) and all(type(x) is int for x in child):
                    seeds.update(child)
            _extract(child, source_by_init, keys, seeds)
        if type(value.get("seed")) is int and type(value.get("repeats")) is int:
            require(0 < value["repeats"] <= 1000, "Invalid spec repeat count")
            seeds.update(range(value["seed"], value["seed"] + value["repeats"]))
    elif isinstance(value, list):
        for child in value:
            _extract(child, source_by_init, keys, seeds)
    elif isinstance(value, str) and "val/set_table/" in value and value.endswith(".json"):
        initial = episode_file(value)
        if initial in source_by_init:
            require(len(source_by_init[initial]) == 1, "Ambiguous scene for init-only metadata")
            keys.update(source_by_init[initial])


def collect_host_metadata(root, host):
    """Read-only host-local inventory. Caller may persist returned JSON verbatim."""
    root = Path(root).resolve()
    require(host in ("wulab1", "wulab2"), "Canonical host required")
    base = _base(root)
    source = read(root / base.SOURCE)
    by_init = defaultdict(set)
    for p in source["plans"]:
        by_init[episode_file(p["init_config_name"])].add(_key(*base.key(p)))
    records = []
    for path in metadata_paths(root):
        value = read(path)
        keys, seeds = set(), set()
        _extract(value, by_init, keys, seeds)
        records.append(dict(path=str(path.relative_to(root)), sha256=sha(path),
                            bytes=path.stat().st_size, selected_config_keys=[list(k) for k in sorted(keys)],
                            seeds=sorted(seeds)))
    return dict(protocol="wp11-prior-host-panel-metadata-v1", host=host, root=str(root),
                generated_utc=dt.datetime.now(dt.timezone.utc).isoformat(), metadata=records,
                scope="outputs/work declared panels, panel manifests and immutable plans/specs; outcomes excluded",
                official_source_pool_is_not_prior_usage=True, VAL_outcomes_read=False,
                environment_imports=False, source_sha256=sha(Path(__file__)))


def _validate_history(snapshot, host):
    require(snapshot.get("host") == host and snapshot.get("VAL_outcomes_read") is False,
            "Wrong host or outcome-reading history inventory")
    require(isinstance(snapshot.get("metadata"), list) and snapshot["metadata"], "Empty history inventory")
    paths = set()
    for item in snapshot["metadata"]:
        path = Path(item["path"])
        require(not path.is_absolute() and ".." not in path.parts and str(path) not in paths,
                "Unsafe/duplicate history metadata path")
        paths.add(str(path))
        require(len(item.get("sha256", "")) == 64, "History item lacks SHA")
        require(isinstance(item.get("selected_config_keys"), list) and isinstance(item.get("seeds"), list),
                "History item lacks identities/seeds")
    return snapshot


def audit_history(root, remote_history_path, remote_history_sha256):
    """Current W1 inventory + externally pinned W2 inventory, without panel writes."""
    root = Path(root).resolve()
    base = _base(root)
    inv, source, lookup, _, builds = base.inventory(root)
    local = _validate_history(collect_host_metadata(root, "wulab1"), "wulab1")
    remote_path = base.root_path(root, remote_history_path)
    require(sha(remote_path) == remote_history_sha256, "External W2 history SHA changed")
    remote = _validate_history(read(remote_path), "wulab2")
    age = dt.datetime.now(dt.timezone.utc) - timestamp(remote["generated_utc"])
    require(dt.timedelta(seconds=-60) <= age <= dt.timedelta(hours=2), "W2 history snapshot stale/future; refresh metadata only")
    source_keys = {_key(*base.key(p)) for p in source["plans"]}
    excluded, seeds, reasons = set(), set(), defaultdict(list)
    for host_snapshot in (local, remote):
        for item in host_snapshot["metadata"]:
            seeds.update(item["seeds"])
            for scene, initial in item["selected_config_keys"]:
                key = _key(scene, initial)
                excluded.add(key)
                reasons[key].append(dict(host=host_snapshot["host"], path=item["path"], sha256=item["sha256"]))
    # Base's signed historical groups also include legacy init-only records.
    for row in inv["exclusions"]:
        excluded.add(_key(row["scene"], row["init"]))
    seeds.update(inv["existing_effective_evaluation_seeds"])
    collisions = sorted(set(MAIN_SEEDS + [SMOKE_SEED]) & seeds)
    require(not collisions, "Proposed environment seed collision: " + str(collisions))
    available = [(i, p) for i, p in enumerate(source["plans"]) if _key(*base.key(p)) not in excluded]
    require(len(available) >= 144 and len({base.key(p)[0] for _, p in available}) == 21,
            "Insufficient unused configurations across the familiar21 VAL scenes")
    public = dict(protocol=PROTOCOL, source_pool_size=len(source["plans"]), source_scene_count=21,
                  excluded_VAL_configurations=len(excluded & source_keys),
                  excluded_nonVAL_configurations=len(excluded - source_keys),
                  remaining_VAL_configurations=len(available), proposed_main_seeds=MAIN_SEEDS,
                  proposed_smoke_seed=SMOKE_SEED, proposed_seed_collisions=collisions,
                  hosts=["wulab1", "wulab2"], host_metadata_counts={x["host"]: len(x["metadata"]) for x in(local,remote)},
                  W1_history=local, W2_history_path=str(remote_path), W2_history_sha256=remote_history_sha256,
                  exclusions=[dict(scene=k[0], episode_file=k[1], sources=reasons[k]) for k in sorted(excluded)],
                  existing_environment_and_conservative_plan_seed_values=sorted(seeds),
                  input_sha256=inv["input_sha256"], official_pool_is_not_used_panel=True,
                  freshness_unit="scene plus canonical episode file; lane/seed changes do not create a new init",
                  outcomes_read=False, environment_imports=False)
    return public, base, source, lookup, available, builds


def _gate(root, plan_path, plan_sha256):
    root = Path(root).resolve()
    path = Path(plan_path).resolve()
    require(path == root / f"outputs/{PROTOCOL}/PLAN.json", "Canonical frozen WP11 PLAN required")
    require(sha(path) == plan_sha256, "External frozen PLAN SHA differs")
    plan = read(path)
    require(plan.get("panel_spec") == PANEL_SPEC, "Frozen panel_spec differs from128+independent16 protocol")
    created = plan.get("frozen_utc", plan.get("created_utc"))
    require(created and timestamp(created) <= dt.datetime.now(dt.timezone.utc), "PLAN freeze timestamp absent/future")
    return dict(path=str(path), sha256=plan_sha256, frozen_utc=created)


def _write_new(path, value):
    blob = encode(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(blob)


def prepare(root, plan_path, plan_sha256, *, remote_history_path, remote_history_sha256, output_dir=None):
    """Create29 new metadata files only after external PLAN and W2-history pins."""
    root = Path(root).resolve()
    gate = _gate(root, plan_path, plan_sha256)  # Before every write and history traversal.
    history, base, source, lookup, available, builds = audit_history(root, remote_history_path, remote_history_sha256)
    out = base.root_path(root, output_dir or f"outputs/{PROTOCOL}/panels")
    require(not out.exists() or not any(out.iterdir()), "Refusing nonempty panel output")
    selected = base.choose(available, 144, SALT)
    keys = [_key(*base.key(p)) for _, p in selected]
    require(len(set(keys)) == 144, "Main/smoke initialization overlap")
    payloads, batches = [], []
    for batch in range(9):
        smoke = batch == 8
        group = selected[batch * 16:(batch + 1) * 16]
        seed = SMOKE_SEED if smoke else MAIN_SEEDS[batch]
        label = "smoke" if smoke else f"main_{batch}"
        source_doc = dict(dataset=source["dataset"], plans=[base.bowl_prefix(p) for _, p in group])
        local_doc = dict(dataset=source["dataset"], plans=[base.localize(p, lookup) for _, p in group])
        grouped = defaultdict(list)
        for p in local_doc["plans"]:
            grouped[p["build_config_name"]].append(p)
        layout = []
        for lane, ((index, p), local) in enumerate(zip(group, local_doc["plans"])):
            tpi = next(i for i, q in enumerate(grouped[p["build_config_name"]]) if q["init_config_name"] == p["init_config_name"])
            layout.append(dict(scene=p["build_config_name"], build_config_name=p["build_config_name"],
                               init=p["init_config_name"], init_config_name=p["init_config_name"],
                               episode_file=episode_file(p["init_config_name"]), batch=0 if smoke else batch,
                               lane=lane, source_index=index, build_index=builds[p["build_config_name"]],
                               task_plan_index=tpi, native_open_uid=local["subtasks"][0]["uid"], evaluation_seed=seed))
        sp, lp, mp = (out / f"source_{label}.json", out / f"local_{label}.json", out / f"local_{label}.manifest.json")
        ss, ls = (hashlib.sha256(encode(x)).hexdigest() for x in(source_doc, local_doc))
        metadata = dict(protocol=PROTOCOL, role="independent_smoke" if smoke else "primary128", batch=0 if smoke else batch,
                        source_panel_sha256=ss, panel_sha256=ls, records=layout, frozen_plan_sha256=plan_sha256,
                        native_open_plans_sha256=base.EXPECTED[base.NATIVE], spawn_bank_sha256=base.EXPECTED[base.BANK],
                        native_open_spawn_at_initialization_only=True, intermediate_resets_or_teleports=False,
                        native_success_gates_unchanged=True)
        batches.append(dict(role=metadata["role"], batch=metadata["batch"], seed=seed, num_envs=16,
                            source_panel_path=str(sp), source_panel_sha256=ss, local_panel_path=str(lp), local_panel_sha256=ls,
                            local_manifest_path=str(mp), local_manifest_sha256=hashlib.sha256(encode(metadata)).hexdigest(), layout=layout))
        payloads.extend(((sp, source_doc), (lp, local_doc), (mp, metadata)))
    main_keys, smoke_keys = set(keys[:128]), set(keys[128:])
    freshness = dict(history, prepared_utc=dt.datetime.now(dt.timezone.utc).isoformat(), frozen_plan=gate,
                     selected_main_keys=[list(k) for k in sorted(main_keys)], selected_smoke_keys=[list(k) for k in sorted(smoke_keys)],
                     main_count=128, independent_smoke_count=16, overlap_main_smoke=[], overlap_with_history=[],
                     proposed_seed_collisions=[], actual_prepare_creates_tasks=False)
    fp = out / "PANEL_FRESHNESS.json"
    manifest = dict(protocol=PROTOCOL, prepared_utc=freshness["prepared_utc"], frozen_plan=gate,
                    main_batches=batches[:8], smoke_batch=batches[8], selected_configurations=128,
                    independent_smoke_configurations=16, selected_scene_count=len({k[0] for k in main_keys}),
                    per_scene_counts=dict(sorted(Counter(k[0] for k in main_keys).items())),
                    common_evaluation_seeds=MAIN_SEEDS, smoke_evaluation_seed=SMOKE_SEED,
                    spawn_bank_path=str(root / base.BANK), spawn_bank_sha256=base.EXPECTED[base.BANK],
                    source_sha256=sha(Path(__file__)), reviewed_base_source_sha256=BASE_SHA,
                    freshness_path=str(fp), freshness_sha256=hashlib.sha256(encode(freshness)).hexdigest(),
                    native_success_gates_unchanged=True, horizon=400, num_envs=16, env_id="LocalDrawerRetrieval-v0",
                    split="val", shared_across_both_frozen_combinations=True,
                    pairing_scope="same declared scene/init/spawn RNG; not bitwise physical trajectories",
                    new_scene_or_OOD_claim=False, tasks_created=False, outcomes_read=False, environment_transitions=0)
    for path, value in payloads:
        _write_new(path, value)
    _write_new(fp, freshness)
    _write_new(out / "VAL_PANEL_MANIFEST.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--remote-history", type=Path)
    parser.add_argument("--remote-history-sha256")
    args = parser.parse_args()
    if not args.prepare:
        print(json.dumps(dict(status="SOURCE_ONLY_NO_PANELS_CREATED", panel_spec=PANEL_SPEC, outcomes_read=False, new_Env=0)))
    else:
        require(all((args.plan,args.plan_sha256,args.remote_history,args.remote_history_sha256)), "Explicit PLAN/history SHA inputs required")
        print(json.dumps(prepare(args.root,args.plan,args.plan_sha256,remote_history_path=args.remote_history,
                                 remote_history_sha256=args.remote_history_sha256), indent=2))
