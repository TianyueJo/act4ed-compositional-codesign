"""Localized physical drawer retrieval with a single native Open initialization.

This is a declared benchmark slice, NOT a full SetTable evaluation. The robot is
initialized once from the native Open spawn bank, then Open and Pick run in one
continuous simulator without a reset/teleport between skills. Both native
success predicates are unchanged. The base remains actuated as in the originals.

No torch/ManiSkill imports or environment construction occur merely on import;
metadata-only panel generation can run without a GPU. Runtime evaluator must call
``register_local_env()`` before gym.make('LocalDrawerRetrieval-v0', ...).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

ENV_ID = "LocalDrawerRetrieval-v0"
_ENV_CLASS = None


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _articulation_signature(task: Mapping[str, Any]) -> tuple[Any, ...]:
    """Only stable physical identity fields; no empirical outcomes or UID guesses."""
    art = task if task.get("type") == "open" else task.get("articulation_config")
    if art is None:
        raise ValueError("Drawer retrieval task requires articulation identity")
    return tuple(art.get(key) for key in (
        "articulation_type", "articulation_id", "articulation_handle_link_idx",
        "articulation_handle_active_joint_idx"))


def _open_match_key(plan: Mapping[str, Any], task: Mapping[str, Any]) -> tuple[Any, ...]:
    return (plan["build_config_name"], plan["init_config_name"], task.get("obj_id"),
            *_articulation_signature(task))


def _write_new(path: Path, data: Any) -> None:
    encoded = json.dumps(data, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != encoded:
            raise RuntimeError(f"Refusing to overwrite a different frozen panel: {path}")
        return
    path.write_text(encoded)


def make_local_panel(source_panel_fp: str | Path, native_open_plan_fp: str | Path,
                     output_panel_fp: str | Path, limit: int = 8,
                     manifest_fp: str | Path | None = None) -> dict[str, Any]:
    """Choose the first N source plans and match native Open spawn-bank UIDs.

    Only task metadata are read. Missing/ambiguous matches are errors: do not
    change scene support based on observed parent successes. Source may contain
    complete SetTable or already bowl-sliced eight-stage plans. The first matching
    Open/Pick physical pair must occur at original indices1 and3; this prevents
    accidentally choosing the fridge/apple half by generic name.
    """
    if limit <= 0:
        raise ValueError("limit must be positive")
    source_path, native_path = Path(source_panel_fp), Path(native_open_plan_fp)
    source = json.loads(source_path.read_text())
    native = json.loads(native_path.read_text())
    if source["dataset"] != native["dataset"]:
        raise ValueError("Source/native Open plans must refer to the same dataset split")
    if len(source["plans"]) < limit:
        raise ValueError(f"Requested first {limit} plans, source has only {len(source['plans'])}")
    native_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for plan in native["plans"]:
        tasks = plan.get("subtasks", [])
        if len(tasks) != 1 or tasks[0].get("type") != "open":
            raise ValueError("native_open_plan_fp must contain one-Open-subtask plans")
        native_by_key.setdefault(_open_match_key(plan, tasks[0]), []).append(plan)
    selected, records = [], []
    for index, plan in enumerate(source["plans"][:limit]):
        tasks = plan["subtasks"]
        if len(tasks) < 4 or tasks[1].get("type") != "open" or tasks[3].get("type") != "pick":
            raise ValueError(f"Source plan {index} has no expected Open/Pick at indices1,3")
        open_task, pick_task = tasks[1], tasks[3]
        if _articulation_signature(open_task)[0] != "kitchen_counter":
            raise ValueError(f"Source plan {index} first Open is not the drawer")
        if open_task.get("obj_id") != pick_task.get("obj_id"):
            raise ValueError(f"Source plan {index} Open/Pick target different objects")
        if "024_bowl" not in str(pick_task.get("obj_id", "")):
            raise ValueError(f"Source plan {index} Pick does not target024_bowl")
        if _articulation_signature(open_task) != _articulation_signature(pick_task):
            raise ValueError(f"Source plan {index} Open/Pick articulation mismatch")
        matches = native_by_key.get(_open_match_key(plan, open_task), [])
        if not matches:
            raise ValueError(f"No native Open metadata match for source plan {index}: {_open_match_key(plan, open_task)}")
        signatures = {(m["subtasks"][0]["uid"],
                       tuple(m["subtasks"][0].get("articulation_relative_handle_pos", [])))
                      for m in matches}
        if len(signatures) != 1:
            raise ValueError(f"Ambiguous native Open UID/handle pose for source plan {index}")
        # Exact native Open descriptor preserves the real spawn-bank key and
        # constructor semantics; no invented relation between sequential UIDs.
        native_task = copy.deepcopy(matches[0]["subtasks"][0])
        native_task["composite_subtask_uids"] = [native_task["uid"]]
        local = {"build_config_name": plan["build_config_name"],
                 "init_config_name": plan["init_config_name"],
                 "subtasks": [native_task, copy.deepcopy(pick_task)]}
        selected.append(local)
        records.append({"source_plan_index": index,
                        "build_config_name": plan["build_config_name"],
                        "init_config_name": plan["init_config_name"],
                        "source_open_uid": open_task["uid"],
                        "native_open_spawn_uid": native_task["uid"],
                        "pick_uid": pick_task["uid"], "obj_id": pick_task["obj_id"],
                        "articulation_signature": list(_articulation_signature(open_task))})
    panel = {"dataset": source["dataset"], "plans": selected}
    output = Path(output_panel_fp)
    _write_new(output, panel)
    manifest = {"env_id": ENV_ID, "source_sha256": _sha(source_path),
                "native_open_plans_sha256": _sha(native_path),
                "panel_sha256": _sha(output), "selection_rule": f"first {limit} input plans by source order; metadata only",
                "physical_goal": "native stable bowl grasp after real drawer opening",
                "initialization": "native Open premade spawn applied once at episode reset",
                "intermediate_resets_or_teleports": False,
                "navigation_included": False,
                "base_control": "original active base retained",
                "benchmark_scope": "localized SetTable drawer/bowl slice, not full SetTable",
                "records": records}
    _write_new(Path(manifest_fp) if manifest_fp else output.with_suffix(".manifest.json"), manifest)
    return manifest


def register_local_env():
    """Register runtime environment lazily; does not instantiate or touch a GPU."""
    global _ENV_CLASS
    if _ENV_CLASS is not None:
        return _ENV_CLASS
    import torch
    from mani_skill.utils.registration import register_env
    from mshab.envs.planner import OpenSubtask, PickSubtask
    from mshab.envs.sequential_task import SequentialTaskEnv
    from mshab.envs.subtask import SubtaskTrainEnv

    @register_env(ENV_ID, max_episode_steps=400)
    class LocalDrawerRetrievalEnv(SequentialTaskEnv):
        """Native Open spawn at initialization; ordinary physical Open→Pick after."""

        def __init__(self, *args, task_plans=None, spawn_data_fp=None,
                     open_spawn_data_fp=None, **kwargs):
            plans = list(task_plans or [])
            if not plans:
                raise ValueError("Explicit frozen local task plans are required")
            for plan in plans:
                if len(plan.subtasks) != 2 or not isinstance(plan.subtasks[0], OpenSubtask) or not isinstance(plan.subtasks[1], PickSubtask):
                    raise ValueError("Local plans must be exactly Open→Pick")
                opened, picked = plan.subtasks
                if opened.articulation_type != "kitchen_counter" or "024_bowl" not in picked.obj_id:
                    raise ValueError("Localized task must open the kitchen drawer and retrieve024_bowl")
                if opened.obj_id != picked.obj_id or picked.articulation_config is None:
                    raise ValueError("Open/Pick must refer to the same bowl and drawer")
                art = picked.articulation_config
                for key in ("articulation_type", "articulation_id", "articulation_handle_link_idx", "articulation_handle_active_joint_idx"):
                    if getattr(opened, key) != getattr(art, key):
                        raise ValueError(f"Open/Pick handoff mismatch in{key}")
            if spawn_data_fp and open_spawn_data_fp and Path(spawn_data_fp).resolve() != Path(open_spawn_data_fp).resolve():
                raise ValueError("Conflicting native Open spawn banks")
            resolved = open_spawn_data_fp or spawn_data_fp
            if not resolved or not Path(resolved).is_file():
                raise FileNotFoundError("A real native Open spawn bank is required")
            self.spawn_data_fp = Path(resolved).resolve()
            self.local_initialization_events = {}
            super().__init__(*args, task_plans=plans, **kwargs)

        def _after_reconfigure(self, options):
            self.spawn_data = torch.load(self.spawn_data_fp, map_location=self.device,
                                         weights_only=False)
            self.spawn_selection_idxs = [None] * self.num_envs
            return super()._after_reconfigure(options)

        def _initialize_episode(self, env_idx, options):
            # Native Sequential initializes scene and both real skill descriptors.
            super()._initialize_episode(env_idx, options)
            current = self.task_plan[0]
            for lane in env_idx.tolist():
                uid = current.composite_subtask_uids[lane]
                if uid not in self.spawn_data:
                    raise KeyError(f"Native Open UID{uid} absent from spawn bank; panel mapping must be fixed before execution")
                if not self.spawn_data[uid]:
                    raise ValueError(f"Empty native Open spawn record for{uid}")
            # Reuse the exact native training initialization implementation. This
            # is intentionally ONLY in _initialize_episode, never a handoff hook.
            SubtaskTrainEnv._apply_premade_spawns(self, env_idx, options)
            for lane in env_idx.tolist():
                self.local_initialization_events[int(lane)] = {
                    "event": "declared_initial_native_open_spawn",
                    "source_uid": current.composite_subtask_uids[lane],
                    "spawn_selection_idx": int(self.spawn_selection_idxs[lane]),
                    "build_config_idx": int(self.build_config_idxs[lane]),
                    "task_plan_idx": int(self.task_plan_idxs[lane]),
                    "initialization_only": True,
                    "intermediate_reset_or_teleport": False}

    _ENV_CLASS = LocalDrawerRetrievalEnv
    return _ENV_CLASS


def metadata_self_test():
    """Bounded metadata-only tests. No simulator/GPU/import of torch required."""
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        op = {"type": "open", "uid": "seq-open", "obj_id": "024_bowl-1",
              "articulation_type": "kitchen_counter", "articulation_id": "counter0",
              "articulation_handle_link_idx": 7, "articulation_handle_active_joint_idx": 5,
              "articulation_relative_handle_pos": [0.26, 0, 0]}
        pk = {"type": "pick", "uid": "seq-pick", "obj_id": "024_bowl-1",
              "articulation_config": {k: op[k] for k in (
                  "articulation_type", "articulation_id", "articulation_handle_link_idx",
                  "articulation_handle_active_joint_idx")}}
        plan = {"build_config_name": "scene0", "init_config_name": "train/episode0",
                "subtasks": [{"type": "navigate"}, op, {"type": "navigate"}, pk]}
        native = copy.deepcopy(op)
        native["uid"] = "native-open-uid"
        for name, data in (("source.json", {"dataset": "train", "plans": [plan]}),
                           ("native.json", {"dataset": "train", "plans": [{**plan, "subtasks": [native]}]})):
            (root / name).write_text(json.dumps(data))
        result = make_local_panel(root/"source.json", root/"native.json", root/"local.json", limit=1)
        assert result["records"][0]["native_open_spawn_uid"] == "native-open-uid"
        assert result["records"][0]["source_open_uid"] == "seq-open"
        panel = json.loads((root/"local.json").read_text())
        assert [t["type"] for t in panel["plans"][0]["subtasks"]] == ["open", "pick"]
        assert panel["plans"][0]["subtasks"][0]["composite_subtask_uids"] == ["native-open-uid"]
        # Identical preparation is idempotent; missing/ambiguous matches fail.
        make_local_panel(root/"source.json", root/"native.json", root/"local.json", limit=1)
        raw = json.loads((root/"native.json").read_text())
        raw["plans"][0]["subtasks"][0]["obj_id"] = "024_bowl-other"
        (root/"wrong.json").write_text(json.dumps(raw))
        try:
            make_local_panel(root/"source.json", root/"wrong.json", root/"wrong-local.json", limit=1)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing metadata match was silently skipped")
    return {"status": "passed", "checks": ["exact physical metadata matching",
        "native spawn UID differs from sequential UID", "first-N input order",
        "two-stage Open→Pick descriptors", "idempotent frozen files",
        "unmatched scene error"], "gpu_or_simulator_tested": False}


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    panel = sub.add_parser("panel")
    panel.add_argument("--source-panel", required=True)
    panel.add_argument("--native-open-plans", required=True)
    panel.add_argument("--output", required=True)
    panel.add_argument("--limit", type=int, default=8)
    args = parser.parse_args(argv)
    if args.command == "self-test":
        print(json.dumps(metadata_self_test(), indent=2))
    else:
        manifest = make_local_panel(args.source_panel, args.native_open_plans,
                                    args.output, limit=args.limit)
        print(json.dumps({"env_id": ENV_ID, "plans": len(manifest["records"]),
                          "output": args.output, "gpu_or_simulator_tested": False}))


if __name__ == "__main__":
    main()
