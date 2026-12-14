"""Metadata-only WP10A fresh VAL panels, created only after choices freeze.

Reuses the reviewed WP9 metadata selection/identity utility without changing it.
No outcomes, environment/simulator imports, evaluation tasks, or GPU operations.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = "wp10a_pooled_catalogue_20261207_v1"
SALT = "wp10a-pooled-catalogue-new-val-20261207-v1"
SEEDS = [107000, 108000, 109000, 110000]
BASE_REL = "work/wp9_prospective_val_20261207_v1/panels.py"
BASE_SHA = "7b2ae9b954d7aeffcf4a8c460dba5f04e6e9a9c977dd6f05ce03b8d040d0f9d1"
WP9_REL = "outputs/wp9_prospective_val_20261207_v1/panels/PANELS_MANIFEST.json"
WP9_SHA = "3f12e6d210235a465d4ffc938ecf00cee91287f6d04c800d1c54c130240a125d"
PLAN_REL = "outputs/wp10a_pooled_catalogue_20261207_v1/PLAN.json"
PLAN_SHA = "e45cb82545a09d66c864d960de9e11b78e0a4acc95d4fd1d50332b8c05ff1dd0"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def timestamp(value):
    require(isinstance(value, str), "Missing freeze timestamp")
    result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.tzinfo is not None, "Freeze timestamp must include timezone")
    return result


def base_module(root):
    path = Path(root) / BASE_REL
    require(sha(path) == BASE_SHA, "Reviewed panel utility changed")
    spec = importlib.util.spec_from_file_location("wp10a_reviewed_wp9_panels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inventory(root):
    """Inspect only original inputs, old panel metadata, and task specifications."""
    root = Path(root).resolve()
    base = base_module(root)
    inv, source, lookup, available, build_map = base.inventory(root)
    require(sha(root / PLAN_REL) == PLAN_SHA, "WP10A PLAN changed")
    require(sha(root / WP9_REL) == WP9_SHA, "Frozen WP9 new64 manifest changed")
    plan, previous = read(root / PLAN_REL), read(root / WP9_REL)
    require(plan["common_new_val_seeds"] == SEEDS and plan["horizon"] == 400
            and plan["num_envs"] == 16 and plan["batches"] == 4, "WP10A panel settings differ")
    require(previous["protocol"] == base.PROTOCOL and previous["selected_configurations"] == 64,
            "Unexpected WP9 panel protocol/count")
    require(previous["source_sha256"] == BASE_SHA, "WP9 panel source binding differs")
    inputs = inv["input_sha256"]
    inputs[BASE_REL], inputs[WP9_REL], inputs[PLAN_REL] = BASE_SHA, WP9_SHA, PLAN_SHA
    source_by_key = {base.key(p): p for p in source["plans"]}
    prior_keys = set()
    batches = previous["batches"]
    require([x["batch"] for x in batches] == list(range(4)), "WP9 batches missing/duplicated")
    for batch in batches:
        docs = {}
        for name, path_field, hash_field in (("source", "source_panel_path", "source_panel_sha256"),
                                            ("local", "local_panel_path", "local_panel_sha256"),
                                            ("manifest", "local_manifest_path", "local_manifest_sha256")):
            path = base.root_path(root, batch[path_field])
            require(path.parent == (root / WP9_REL).parent, "WP9 panel reference outside frozen directory")
            actual = sha(path)
            require(actual == batch[hash_field], "WP9 referenced panel SHA differs")
            inputs[str(path.relative_to(root))] = actual
            docs[name] = read(path)
        require(len(docs["source"]["plans"]) == len(docs["local"]["plans"]) == len(batch["layout"]) == 16,
                "WP9 batch incomplete")
        require(docs["manifest"]["panel_sha256"] == batch["local_panel_sha256"], "WP9 local manifest binding differs")
        for lane, (sp, lp, row) in enumerate(zip(docs["source"]["plans"], docs["local"]["plans"], batch["layout"])):
            k = base.key(sp)
            require(k in source_by_key and k not in prior_keys, "WP9 configuration missing/duplicated")
            require(sp == base.bowl_prefix(source_by_key[k]) and lp == base.localize(sp, lookup),
                    "WP9 source/native panel metadata differs")
            require((row["scene"], row["init"]) == k and row["batch"] == batch["batch"] and row["lane"] == lane,
                    "WP9 lane mapping differs")
            require(row["native_open_uid"] == lp["subtasks"][0]["uid"], "WP9 native UID differs")
            prior_keys.add(k)
    require(len(prior_keys) == 64, "WP9 exclusion count differs")
    require(prior_keys <= {base.key(p) for _, p in available}, "WP9 new64 overlaps previously excluded configurations")
    available = [(i, p) for i, p in available if base.key(p) not in prior_keys]
    require(len(available) == 744, "Expected exactly 744 unused VAL initializations")
    require(not set(SEEDS).intersection(inv["existing_effective_evaluation_seeds"]), "WP10A RNG seed already used")
    inv["protocol"] = PROTOCOL
    inv["excluded_WP9_new_VAL_configurations"] = 64
    inv["remaining_VAL_configurations"] = len(available)
    inv["remaining_scene_count"] = len({base.key(p)[0] for _, p in available})
    inv["exclusions"] += [{"scene": s, "init": i, "sources": ["WP9_prospective_new_VAL64"]}
                          for s, i in sorted(prior_keys)]
    inv["common_evaluation_seeds"] = list(SEEDS)
    return base, inv, source, lookup, available, build_map


def choices_gate(root, path, expected_sha256, now=None):
    root = Path(root).resolve()
    path = Path(path).resolve()
    require(path == root / f"outputs/{PROTOCOL}/FROZEN_CHOICES.json", "Unexpected pooled choices path")
    require(isinstance(expected_sha256, str) and len(expected_sha256) == 64, "External choices SHA required")
    require(sha(root / PLAN_REL) == PLAN_SHA, "WP10A PLAN changed")
    require(sha(path) == expected_sha256, "Pooled choices SHA differs")
    choices = read(path)
    require(choices.get("plan_sha256") == PLAN_SHA, "Pooled choices PLAN binding differs")
    frozen = timestamp(choices.get("frozen_utc"))
    now = now or dt.datetime.now(dt.timezone.utc)
    require(timestamp(read(root / PLAN_REL)["created_utc"]) <= frozen <= now, "Choices freeze time outside PLAN/now interval")
    return {"path": str(path), "sha256": expected_sha256, "frozen_utc": choices["frozen_utc"],
            "plan_sha256": PLAN_SHA}


def write_new(path, payload):
    data = encode(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def prepare(root, frozen_choices_path, frozen_choices_sha256, output_dir=None):
    """Write four new64 panels only after externally pinned pooled choices freeze."""
    root = Path(root).resolve()
    # Gate precedes inventory and every mkdir/write; a missing freeze creates nothing.
    frozen = choices_gate(root, frozen_choices_path, frozen_choices_sha256)
    base, inv, source, lookup, available, build_map = inventory(root)
    out = base.root_path(root, output_dir or f"outputs/{PROTOCOL}/panels")
    require(not out.exists() or not any(out.iterdir()), "Refusing existing panel output; no overwrite")
    chosen = base.choose(available, 64, SALT)
    payloads, batches = [], []
    for batch in range(4):
        group = chosen[batch * 16:(batch + 1) * 16]
        source_doc = {"dataset": source["dataset"], "plans": [base.bowl_prefix(p) for _, p in group]}
        local_doc = {"dataset": source["dataset"], "plans": [base.localize(p, lookup) for _, p in group]}
        grouped = defaultdict(list)
        for p in local_doc["plans"]:
            grouped[p["build_config_name"]].append(p)
        layout = []
        for lane, ((source_index, p), local) in enumerate(zip(group, local_doc["plans"])):
            tpi = next(i for i, q in enumerate(grouped[p["build_config_name"]])
                       if q["init_config_name"] == p["init_config_name"])
            layout.append({"scene": p["build_config_name"], "build_config_name": p["build_config_name"],
                           "init": p["init_config_name"], "init_config_name": p["init_config_name"],
                           "batch": batch, "lane": lane, "source_index": source_index,
                           "build_index": build_map[p["build_config_name"]], "task_plan_index": tpi,
                           "native_open_uid": local["subtasks"][0]["uid"], "evaluation_seed": SEEDS[batch]})
        sp, lp = out / f"source_batch_{batch}.json", out / f"local_batch_{batch}.json"
        ss, ls = (hashlib.sha256(encode(x)).hexdigest() for x in (source_doc, local_doc))
        mp = out / f"local_batch_{batch}.manifest.json"
        metadata = {"protocol": PROTOCOL, "batch": batch, "source_panel_sha256": ss, "panel_sha256": ls,
                    "native_open_plans_sha256": base.EXPECTED[base.NATIVE], "spawn_bank_sha256": base.EXPECTED[base.BANK],
                    "env_id": "LocalDrawerRetrieval-v0", "native_open_spawn_at_initialization_only": True,
                    "intermediate_resets_or_teleports": False, "native_success_gates_unchanged": True,
                    "frozen_choices_sha256": frozen_choices_sha256, "records": layout}
        batches.append({"batch": batch, "seed": SEEDS[batch], "num_envs": 16,
                        "source_panel_path": str(sp), "source_panel_sha256": ss,
                        "local_panel_path": str(lp), "local_panel_sha256": ls,
                        "local_manifest_path": str(mp), "local_manifest_sha256": hashlib.sha256(encode(metadata)).hexdigest(),
                        "layout": layout})
        payloads.extend(((sp, source_doc), (lp, local_doc), (mp, metadata)))
    manifest = {**inv, "prepared_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "frozen_choices": frozen, "selection_salt": SALT,
                "selection_rule": "SHA256 within-scene/scene ordering, then round robin; metadata only",
                "batches": batches, "selected_configurations": 64,
                "selected_scene_count": len({base.key(p)[0] for _, p in chosen}),
                "per_scene_counts": dict(sorted(Counter(base.key(p)[0] for _, p in chosen).items())),
                "shared_across_all_pooled_candidates": True, "horizon": 400, "num_envs": 16, "split": "val",
                "env_id": "LocalDrawerRetrieval-v0", "new_scene_or_OOD_claim": False,
                "scope_limit": "Unused init configurations/RNG in the same21 previously represented VAL scenes",
                "pairing_scope": "Same declared native scenario/spawn RNG; not bitwise trajectory equality",
                "spawn_bank_path": str(root / base.BANK), "spawn_bank_sha256": base.EXPECTED[base.BANK],
                "source_sha256": sha(Path(__file__)), "reviewed_base_source_sha256": BASE_SHA,
                "tasks_created": False, "outcomes_read": False, "environment_transitions": 0,
                "policy_loads": 0, "gradient_updates": 0}
    for path, payload in payloads:
        write_new(path, payload)
    write_new(out / "PANELS_MANIFEST.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--frozen-choices", type=Path)
    parser.add_argument("--frozen-choices-sha256")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.prepare:
        require(args.frozen_choices is not None and args.frozen_choices_sha256 is not None,
                "Explicit frozen choices path/SHA required")
        result = prepare(args.root, args.frozen_choices, args.frozen_choices_sha256, args.output_dir)
    else:
        result = inventory(args.root)[1]
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
