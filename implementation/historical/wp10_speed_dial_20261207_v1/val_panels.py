"""Future WP10 VAL metadata only; no panels before externally pinned P4 choices.

Excludes old192, WP9new64 and WP10Anew64 initial configurations. The latter
manifest must exist and be externally SHA-pinned; no speculative or reused VAL.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

PROTOCOL = "wp10_speed_dial_20261207_v1"
BASE_REL = "work/wp9_prospective_val_20261207_v1/panels.py"
BASE_SHA = "7b2ae9b954d7aeffcf4a8c460dba5f04e6e9a9c977dd6f05ce03b8d040d0f9d1"
WP9_REL = "outputs/wp9_prospective_val_20261207_v1/panels/PANELS_MANIFEST.json"
WP9_SHA = "3f12e6d210235a465d4ffc938ecf00cee91287f6d04c800d1c54c130240a125d"
POOLED_REL = "outputs/wp10a_pooled_catalogue_20261207_v1/panels/PANELS_MANIFEST.json"
POOLED_SOURCE_SHA = "00f93ebb5f08bc497e3b223b34e21f77e1aaefd9df56597d49115130dbf1ccae"
SEEDS = [103000, 104000, 105000, 106000]
SALT = "wp10-speed-dial-disjoint-val-20261207-v1"


def require(condition, message):
    if not condition:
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
    require(isinstance(value, str), "Missing freeze timestamp")
    result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.tzinfo is not None, "Timestamp must include timezone")
    return result


def _base(root):
    path = root / BASE_REL
    require(sha(path) == BASE_SHA, "Reviewed native metadata utility changed")
    spec = importlib.util.spec_from_file_location("speed_reviewed_wp9_metadata", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _excluded_manifest(root, base, path, expected_sha, expected_source, source_by_key, lookup, inputs):
    path = base.root_path(root, path)
    require(sha(path) == expected_sha, "Previously frozen panel manifest SHA differs")
    data = read(path)
    require(data["selected_configurations"] == 64 and data["source_sha256"] == expected_source,
            "Previous panel count/source differs")
    require([b["batch"] for b in data["batches"]] == list(range(4)), "Previous batches incomplete")
    inputs[str(path.relative_to(root))] = expected_sha
    result = set()
    for batch in data["batches"]:
        docs = {}
        for label, fp, hs in (("source", "source_panel_path", "source_panel_sha256"),
                              ("local", "local_panel_path", "local_panel_sha256"),
                              ("manifest", "local_manifest_path", "local_manifest_sha256")):
            p = base.root_path(root, batch[fp])
            require(p.parent == path.parent and sha(p) == batch[hs], "Previous panel referenced bytes differ")
            inputs[str(p.relative_to(root))] = batch[hs]
            docs[label] = read(p)
        require(len(docs["source"]["plans"]) == len(docs["local"]["plans"]) == len(batch["layout"]) == 16,
                "Previous panel lane count differs")
        require(docs["manifest"]["panel_sha256"] == batch["local_panel_sha256"], "Previous local binding differs")
        for lane, (sp, lp, row) in enumerate(zip(docs["source"]["plans"], docs["local"]["plans"], batch["layout"])):
            k = base.key(sp)
            require(k in source_by_key and k not in result, "Previous init missing/duplicated")
            require(sp == base.bowl_prefix(source_by_key[k]) and lp == base.localize(sp, lookup),
                    "Previous physical/native UID descriptors differ")
            require((row["scene"], row["init"]) == k and row["batch"] == batch["batch"] and row["lane"] == lane,
                    "Previous lane layout differs")
            require(row["native_open_uid"] == lp["subtasks"][0]["uid"], "Previous native spawn UID differs")
            result.add(k)
    require(len(result) == 64, "Previous64 exclusion count differs")
    return result


def inventory(root, wp10a_manifest_path, wp10a_manifest_sha256):
    root = Path(root).resolve()
    require(Path(wp10a_manifest_path).resolve() == root / POOLED_REL, "Canonical actual WP10A manifest required")
    require(isinstance(wp10a_manifest_sha256, str) and len(wp10a_manifest_sha256) == 64, "External WP10A manifest SHA required")
    base = _base(root)
    inv, source, lookup, available, builds = base.inventory(root)
    by_key = {base.key(p): p for p in source["plans"]}
    sets = []
    for label, path, digest, source_sha in (("WP9_prospective_VAL64", root / WP9_REL, WP9_SHA, BASE_SHA),
                                          ("WP10A_pooled_VAL64", Path(wp10a_manifest_path), wp10a_manifest_sha256, POOLED_SOURCE_SHA)):
        keys = _excluded_manifest(root, base, path, digest, source_sha, by_key, lookup, inv["input_sha256"])
        require(keys <= {base.key(p) for _, p in available}, "Newer VAL panel overlaps old excluded configurations")
        require(not any(keys & old for old in sets), "WP9 and WP10A VAL panels overlap")
        sets.append(keys)
        inv["exclusions"] += [{"scene": s, "init": i, "sources": [label]} for s, i in sorted(keys)]
    newer = set.union(*sets)
    available = [(i, p) for i, p in available if base.key(p) not in newer]
    require(len(available) == 680, "Expected680 unused initializations after192+64+64")
    require(not set(SEEDS) & set(inv["existing_effective_evaluation_seeds"]), "Speed VAL RNG already used")
    inv.update(protocol=PROTOCOL, excluded_WP9_new_VAL_configurations=64, excluded_WP10A_new_VAL_configurations=64,
               total_excluded_VAL_configurations=320, remaining_VAL_configurations=680,
               remaining_scene_count=len({base.key(p)[0] for _, p in available}),
               common_evaluation_seeds=list(SEEDS))
    inv["input_sha256"][BASE_REL] = BASE_SHA
    return base, inv, source, lookup, available, builds


def choices_gate(root, frozen_choices_path, frozen_choices_sha256, plan_p4_sha256):
    root = Path(root).resolve()
    p4 = root / f"outputs/{PROTOCOL}/PLAN_P4.json"
    choice = Path(frozen_choices_path).resolve()
    require(choice == root / f"outputs/{PROTOCOL}/FROZEN_CHOICES.json", "Canonical speed choices required")
    require(len(plan_p4_sha256 or "") == len(frozen_choices_sha256 or "") == 64, "External P4 and choices SHA required")
    require(sha(p4) == plan_p4_sha256 and sha(choice) == frozen_choices_sha256, "P4/choices SHA differs")
    plan, frozen = read(p4), read(choice)
    bindings = [frozen[key] for key in ("plan_p4_sha256", "plan_sha256") if key in frozen]
    require(bindings and all(value == plan_p4_sha256 for value in bindings), "Choices P4 binding differs")
    created, frozen_time = timestamp(plan["created_utc"]), timestamp(frozen["frozen_utc"])
    require(created <= frozen_time <= dt.datetime.now(dt.timezone.utc), "Choices freeze timestamp outside P4/now interval")
    return {"path": str(choice), "sha256": frozen_choices_sha256, "frozen_utc": frozen["frozen_utc"],
            "plan_p4_path": str(p4), "plan_p4_sha256": plan_p4_sha256}


def write_new(path, value):
    data = encode(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def prepare(root, frozen_choices_path, frozen_choices_sha256, *, plan_p4_sha256,
            wp10a_manifest_path, wp10a_manifest_sha256, output_dir=None):
    root = Path(root).resolve()
    frozen = choices_gate(root, frozen_choices_path, frozen_choices_sha256, plan_p4_sha256)
    base, inv, source, lookup, available, builds = inventory(root, wp10a_manifest_path, wp10a_manifest_sha256)
    out = base.root_path(root, output_dir or f"outputs/{PROTOCOL}/panels")
    require(not out.exists() or not any(out.iterdir()), "Refusing existing speed panel output")
    selected = base.choose(available, 64, SALT)
    payloads, batches = [], []
    for batch in range(4):
        group = selected[16*batch:16*(batch+1)]
        source_doc = {"dataset": source["dataset"], "plans": [base.bowl_prefix(p) for _, p in group]}
        local_doc = {"dataset": source["dataset"], "plans": [base.localize(p, lookup) for _, p in group]}
        grouped = defaultdict(list)
        for plan in local_doc["plans"]:
            grouped[plan["build_config_name"]].append(plan)
        layout = []
        for lane, ((index, plan), local) in enumerate(zip(group, local_doc["plans"])):
            tpi = next(j for j, p in enumerate(grouped[plan["build_config_name"]]) if p["init_config_name"] == plan["init_config_name"])
            layout.append(dict(scene=plan["build_config_name"], build_config_name=plan["build_config_name"],
                               init=plan["init_config_name"], init_config_name=plan["init_config_name"], batch=batch, lane=lane,
                               source_index=index, build_index=builds[plan["build_config_name"]], task_plan_index=tpi,
                               native_open_uid=local["subtasks"][0]["uid"], evaluation_seed=SEEDS[batch]))
        sp, lp = out / f"source_batch_{batch}.json", out / f"local_batch_{batch}.json"
        ss, ls = (hashlib.sha256(encode(v)).hexdigest() for v in (source_doc, local_doc))
        mp = out / f"local_batch_{batch}.manifest.json"
        metadata = dict(protocol=PROTOCOL, batch=batch, source_panel_sha256=ss, panel_sha256=ls,
                        native_open_plans_sha256=base.EXPECTED[base.NATIVE], spawn_bank_sha256=base.EXPECTED[base.BANK],
                        env_id="LocalDrawerRetrieval-v0", native_open_spawn_at_initialization_only=True,
                        intermediate_resets_or_teleports=False, native_success_gates_unchanged=True,
                        frozen_choices_sha256=frozen_choices_sha256, records=layout)
        batches.append(dict(batch=batch, seed=SEEDS[batch], num_envs=16, source_panel_path=str(sp), source_panel_sha256=ss,
                            local_panel_path=str(lp), local_panel_sha256=ls, local_manifest_path=str(mp),
                            local_manifest_sha256=hashlib.sha256(encode(metadata)).hexdigest(), layout=layout))
        payloads.extend(((sp, source_doc), (lp, local_doc), (mp, metadata)))
    result = {**inv, "prepared_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "frozen_choices": frozen,
              "selection_salt": SALT, "batches": batches, "selected_configurations": 64,
              "selected_scene_count": len({base.key(p)[0] for _, p in selected}),
              "per_scene_counts": dict(sorted(Counter(base.key(p)[0] for _, p in selected).items())),
              "horizon": 400, "num_envs": 16, "split": "val", "env_id": "LocalDrawerRetrieval-v0",
              "new_scene_or_OOD_claim": False, "source_sha256": sha(Path(__file__)),
              "spawn_bank_path": str(root / base.BANK), "spawn_bank_sha256": base.EXPECTED[base.BANK],
              "pairing_scope": "Same declared native scenario/spawn RNG, not bitwise trajectory equality",
              "tasks_created": False, "environment_transitions": 0, "policy_loads": 0, "gradient_updates": 0}
    for path, value in payloads:
        write_new(path, value)
    write_new(out / "PANELS_MANIFEST.json", result)
    return result


def inspect(root):
    root = Path(root).resolve()
    required = [root / f"outputs/{PROTOCOL}/{name}" for name in ("PLAN_P4.json", "FROZEN_CHOICES.json")]
    required.append(root / POOLED_REL)
    missing = [str(p) for p in required if not p.is_file()]
    return {"status": "WAIT_REQUIRED_FROZEN_METADATA" if missing else "READY_FOR_EXTERNAL_SHA_PINNED_PREPARE",
            "missing": missing, "actual_prepare_executed": False, "outcomes_read": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--frozen-choices", type=Path)
    parser.add_argument("--frozen-choices-sha256")
    parser.add_argument("--plan-p4-sha256")
    parser.add_argument("--wp10a-manifest", type=Path)
    parser.add_argument("--wp10a-manifest-sha256")
    args = parser.parse_args()
    if args.prepare:
        require(all(v is not None for v in (args.frozen_choices, args.frozen_choices_sha256, args.plan_p4_sha256,
                                            args.wp10a_manifest, args.wp10a_manifest_sha256)), "All explicit frozen SHA inputs required")
        result = prepare(args.root, args.frozen_choices, args.frozen_choices_sha256, plan_p4_sha256=args.plan_p4_sha256,
                         wp10a_manifest_path=args.wp10a_manifest, wp10a_manifest_sha256=args.wp10a_manifest_sha256)
    else:
        result = inspect(args.root)
    print(json.dumps(result, indent=2, sort_keys=True))
