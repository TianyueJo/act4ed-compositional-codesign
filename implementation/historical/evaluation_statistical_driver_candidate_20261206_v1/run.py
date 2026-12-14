"""Prepared fresh-process evaluation adapter. Default inspection never imports a simulator.

One original combination/repeat per child, the full policy library in every child,
one cumulative parent allowance, and original atomic commits. No reset/action/gate
implementation is copied here. Production requires a separately adopted runtime.
"""
from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PROTOCOL = "ev6"
DEADLINE = "2026-12-13T09:34:27.239513+00:00"
DECISION_REL = "outputs/operational_updates/statistical_protocol_decision_20261206/DECISION.json"
DECISION_SHA = "a973df49509c7b2da255df1862c1d59e61fe87dba76170815310c4fba60390e7"
EVALUATION_REL = "work/evaluation_statistical_case_candidate_20261206_v1/evaluation_source"
HELPERS_SHA = "812261ebc35f3bfa44eb33c439a4a8b511dd0d61c3f9132b854d753b078f966b"
PINS = {
 "raw": ("work/evaluation_protocol_runtime_candidate_20261206_v3/raw_helpers.py", "4f7b12fd1be2a51d6246df262d0f504909f16ecf5dc82e7fcd62e0898a294165"),
 "capture": ("work/evaluation_family_runner_20261206_v2/capture_state.py", "ed01b217b37c2f7ad8d862970f5046fbc6cdb86364e084d5591b7a38c7599af1"),
 "diagnostic": ("work/initial_state_diagnostic_v3_20261206/diagnose.py", "cace196992a5ee4efa49f198c8f1093d388998fd016f5265b9856e6b501ae5c8"),
 "snapshot": ("work/initial_state_fresh_process_candidate_20261206_v2/run.py", "975cf933ddef7c192b765cb7b0dbea2a2e3785fb787dd9173eef004a669ea814"),
}
SITES = {
 "work/ManiSkill/mani_skill/utils/scene_builder/replicacad/rearrange/scene_builder.py": [339],
 "work/ManiSkill/mani_skill/utils/scene_builder/replicacad/scene_builder.py": [314],
 EVALUATION_REL + "/mshab/envs/subtask.py": [151],
}
TEMPLATE_ROOT = '/data/tianyuez/category_theory/mshab_research_20261206'
TEMPLATE_SHA = {'native_open': 'eb7f3306b43d8c543aa4d044d72c52d668bf292e681f79d1f82aa8941c7bd616', 'native_pick': 'c74343b8678b112c81f47c4fa6dbb88681f77361b33cf39c9fbea09c089602d6', 'native_place': 'a21121af4f92e0b09fd545c802c9ef4882c06c02685438641db16590ba22ffb9', 'native_close': '0a73ee186d577950913d42b5019cf4e78a6416b5747954d0d1ae232d349538e9', 'local': '08ba25226745f5faa3304c56bc665cffc3f7f171bc09b0e6c0c9f153153144bd', 'full': '584ac2168598fe7c0f6f6801ed03bd9a0e23d3362f6af5534900fd8906773d2f'}
FIELDS = ("components", "full_sim_state", "agent_state", "controller", "drive_targets", "frame_history", "wrapped_observation")
CHILD_RAW_CAP = 16 * 8 * 2  # Two native resets; <=8 metered initialization calls/reset, finite guard.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    value = json.loads(Path(path).read_text())
    require(isinstance(value, dict), "Expected JSON object: " + str(path))
    return value


def atomic(path, value, sort_keys=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".%s.tmp" % os.getpid())
    with temp.open("w") as stream:
        json.dump(value, stream, sort_keys=sort_keys, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def helper():
    require(sha(HERE / "case_helpers.py") == HELPERS_SHA, "Frozen case helper changed")
    return module("fresh_case_helpers", HERE / "case_helpers.py")


def scope_for(spec):
    if spec["mode"] == "standalone":
        require(spec["module_id"] in ("open", "pick", "place", "close"), "Unknown native skill")
        return "native_" + spec["module_id"]
    require(spec["mode"] == "chain" and spec["env_id"] in ("LocalDrawerRetrieval-v0", "SequentialTask-v0"), "Unknown chain")
    return "local" if spec["env_id"] == "LocalDrawerRetrieval-v0" else "full"


def pinned_path(root, relative):
    root, path = Path(root).resolve(), Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, "Source pins must be root-relative without parent traversal")
    resolved = (root / path).resolve()
    require(root in resolved.parents, "Pinned path escapes study root")
    return resolved


def prospective_spawns(spec):
    """NEW metadata-only common spawn draws; all official rows remain eligible."""
    if scope_for(spec) == "full":
        require(not spec.get("spawn_data_fp"), "Full SequentialTask forbids premade spawns")
        return {}
    import torch  # Explicit prepare/runtime only; never CUDA or simulator imports.
    bank = torch.load(spec["spawn_data_fp"], map_location="cpu", weights_only=False)
    panel = read(spec["task_plan_fp"])
    require(len(panel["plans"]) == 16, "Exactly16 frozen lanes required")
    uids, counts = [], []
    for plan in panel["plans"]:
        require(plan["init_config_name"].startswith("train/") or spec["split"] == "test", "Unrecognized scenario partition")
        uid = plan["subtasks"][0]["uid"]
        rows = bank[uid]
        shapes = [int(x.shape[0]) for x in rows.values()]
        require(shapes and min(shapes) > 0 and len(set(shapes)) == 1, "Inconsistent official spawn rows")
        uids.append(uid)
        counts.append(shapes[0])
    indices = {}
    for repeat in range(spec["repeats"]):
        chosen = []
        for lane, (uid, count) in enumerate(zip(uids, counts)):
            # Rejection removes modulo bias; no outcome or policy enters this draw.
            nonce, limit = 0, (1 << 256) // count * count
            while True:
                token = json.dumps([spec["seed"], repeat, lane, uid, nonce], separators=(",", ":"))
                integer = int.from_bytes(hashlib.sha256(token.encode()).digest(), "big")
                if integer < limit:
                    chosen.append(integer % count)
                    break
                nonce += 1
        indices[str(repeat)] = chosen
    return {"rule": "sha256-rejection-uniform-v1(base_seed,original_repeat,lane,native_uid,nonce)",
            "declaration": "NEW prospective common draws; not the old CUDA random trajectory", "uids": uids,
            "row_counts": counts, "by_repeat": indices, "bank_sha256": sha(spec["spawn_data_fp"])}


def execution_schedule(spec, cases):
    """Prospective seeded Latin rotations; no outcome, process state or training RNG.

    Canonical cases/IDs stay unchanged. Each repeat is a block, with a seeded
    candidate permutation cyclically rotated so aliases balance order over repeats.
    """
    combinations = spec["combinations"]
    ranked = sorted(range(len(combinations)), key=lambda i: hashlib.sha256(json.dumps(
        ["ev6-execution-schedule-v1", spec["seed"], combinations[i]["combination_id"]],
        separators=(",", ":")).encode()).digest())
    by_identity = {(c["combination_index"], c["original_repeat"]): c for c in cases}
    keys, references, positions = [], {}, []
    counts = {c["combination_id"]:[0]*len(ranked) for c in combinations}
    for repeat in range(spec["repeats"]):
        shift = repeat % len(ranked)
        order = ranked[shift:] + ranked[:shift]
        block = [by_identity[(i, repeat)]["key"] for i in order]
        keys.extend(block)
        references[str(repeat)] = block[0]
        for position,i in enumerate(order):
            c = by_identity[(i,repeat)]
            positions.append(dict(case_key=c["key"],cid=c["cid"],original_repeat=repeat,
                within_repeat_position=position,execution_order_index=len(positions)))
            counts[c["cid"]][position] += 1
    require(len(keys) == len(cases) and set(keys) == {c["key"] for c in cases}, "Schedule must contain every case exactly once")
    return dict(execution_case_keys=keys, reference_case_by_repeat=references,
        execution_position_rows=positions, execution_position_counts_by_cid=counts,
        execution_order_rule="sha256-seeded-candidate-permutation-with-repeat-block-Latin-rotation-v1",
        execution_order_seed=spec["seed"], execution_order_uses_outcomes=False)


def source_pins(root, spec, evaluation_source):
    root, evaluation_source = Path(root), Path(evaluation_source)
    result = {str(p): sha(p) for p in evaluation_source.rglob("*.py")}
    for rel in SITES:
        result[str(root / rel)] = sha(root / rel)
    for rel, expected in PINS.values():
        path = root / rel
        require(expected is None or sha(path) == expected, "Reviewed helper changed: " + rel)
        result[str(path)] = sha(path)
    require(sha(root / DECISION_REL) == DECISION_SHA, "Frozen statistical-protocol decision changed")
    for scope,digest in TEMPLATE_SHA.items():
        require(sha(HERE / "templates" / (scope + ".json")) == digest, "Engineering template changed")
    for path in [HERE / "run.py", HERE / "case_helpers.py", Path(spec["task_plan_fp"]), root / DECISION_REL] + list((HERE / "templates").glob("*.json")):
        result[str(path)] = sha(path)
    if spec.get("spawn_data_fp"):
        result[spec["spawn_data_fp"]] = sha(spec["spawn_data_fp"])
    for policy in spec["policies"].values():
        for key in ("checkpoint", "config"):
            result[policy[key]] = sha(policy[key])
    return {str(Path(path).resolve().relative_to(root.resolve())): digest for path, digest in result.items()}


def build_plan(root, phase, tid, spec_path, main_plan):
    """Drop-in metadata-only raw-plan factory for a NEW coordinator namespace."""
    root, spec_path = Path(root).resolve(), Path(spec_path).resolve()
    spec = read(spec_path)
    require(phase.startswith("ev6_") and tid.startswith("ev6_"), "New ev6 phase/task required")
    require(spec_path == root / f"outputs/pipeline/{phase}/specs/{tid}.json", "Canonical NEW spec required")
    require(spec["output_dir"] == str(root / f"outputs/pipeline/{phase}/results/{tid}"), "Canonical NEW output required")
    return common_plan(root, phase, tid, spec_path, main_plan, "production")


def common_plan(root, phase, tid, spec_path, main_plan, kind):
    spec = read(spec_path)
    cases = helper().build_cases(spec)
    require(spec.get("initialization_comparison_mode") == "randomized_blocked_distribution", "Explicit new statistical protocol required")
    schedule = execution_schedule(spec, cases)
    source = Path(main_plan["evaluation_source"])
    require(source == Path(root) / EVALUATION_REL, "Only reviewed narrow fresh-case evaluator")
    require(sha(source / "codesign_hab/evaluate.py") == "fb3596c9576f068f8827d7588976f753f91ea1bd35b71d24213959e69e307cbf", "Fresh evaluator changed")
    return dict(protocol=PROTOCOL, kind=kind, root=str(root), phase=phase, task_id=tid,
        scope=scope_for(spec), spec=str(spec_path), spec_sha256=sha(spec_path), output_dir=spec["output_dir"],
        driver_sha256=sha(__file__), evaluation_source=str(source),
        main_runtime=main_plan.get("operational_script"), main_runtime_sha256=main_plan.get("operational_sha256"),
        source_sha256=source_pins(root, spec, source), raw_initialization_call_sites=SITES,
        raw_initialization_lane_step_cap=CHILD_RAW_CAP * len(cases) * 3, child_raw_initialization_cap=CHILD_RAW_CAP,
        raw_allowance_basis="Conservative original raw cap:16 lanes x8 calls/reset x2 resets/child x all cases x3; engineering admits one parent attempt, production retains original at-most3; paid attempts summed without refill",
        env_step_transition_cap=spec["transition_cap"],
        cases=cases, num_envs=16, prospective_spawn=prospective_spawns(spec),
        comparison_mode="randomized_blocked_distribution", **schedule,
        original_admission_deadline_utc=DEADLINE, max_parent_attempts=1 if kind == "engineering" else 3,
        rtol=1e-5, atol=5e-5, snapshot_byte_cap_per_case=134217728,
        all_scene_physics_required=True, all_scene_physics_comparison="diagnostic_only_cross_process_original_tolerance",
        native_initialization_validity_required=True, within_child_load_invariance_required=True, complete_policy_library_required=True,
        fixed_reference="first preregistered scheduled case, per original repeat, before policy loading and any action",
        paid_failed_attempts_preserved=True, raw_ticks_not_added_to_environment_transitions=True,
        engineering_adoption=False if kind == "engineering" else None,
        fresh_driver_relative=str((HERE / "run.py").relative_to(Path(root))),
        external_dependency_sha256=main_plan.get("external_dependency_sha256", {}))


def engineering_spec_for_root(scope, root):
    """Metadata-only host rebase of frozen six engineering templates, not a remote plan."""
    require(scope in TEMPLATE_SHA, "Unknown engineering template")
    path = HERE / "templates" / (scope + ".json")
    require(sha(path) == TEMPLATE_SHA[scope], "Frozen engineering template changed")
    def rebase(value):
        if isinstance(value, dict):return {k:rebase(v) for k,v in value.items()}
        if isinstance(value, list):return [rebase(v) for v in value]
        if isinstance(value, str) and (value == TEMPLATE_ROOT or value.startswith(TEMPLATE_ROOT + "/")):
            return str(Path(root)) + value[len(TEMPLATE_ROOT):]
        return value
    return rebase(read(path))


def prepare_engineering(scope, root=None):
    require(scope in ("native_open", "native_pick", "native_place", "native_close", "local", "full"), "Unknown engineering scope")
    root = Path(root if root is not None else ROOT).resolve()
    require(root == ROOT.resolve(), "Prepare must run from this host-native copied source root; cannot pretend remote preparation")
    spec = engineering_spec_for_root(scope, root)
    require(spec["split"] == "engineering", "TRAIN engineering only")
    panel = read(spec["task_plan_fp"])
    require(len(panel["plans"]) == 16 and all(p["init_config_name"].startswith("train/") for p in panel["plans"]), "Frozen16TRAIN plans required")
    spec["initialization_comparison_mode"] = "randomized_blocked_distribution"
    if scope.startswith("native_"):
        spec["horizon"], spec["transition_cap"] = 200, 25600
    spec["output_dir"] = str(root / ("outputs/engineering/statistical_driver_" + scope + "_v1"))
    directory = HERE / "engineering" / scope
    directory.mkdir(parents=True, exist_ok=True)
    spec_path = directory / "spec.json"
    if spec_path.exists():
        require(read(spec_path) == spec, "Prepared engineering spec immutable")
    else:
        atomic(spec_path, spec)
    plan = common_plan(root, "engineering", "statistical_driver_" + scope, spec_path,
                       {"evaluation_source": str(root / EVALUATION_REL)}, "engineering")
    path = directory / "PLAN.json"
    if path.exists():
        require(read(path) == plan, "Prepared engineering plan immutable")
    else:
        atomic(path, plan)
    return path


def verify(root, plan_path, expected, admission=True):
    root, plan_path = Path(root).resolve(), Path(plan_path).resolve()
    require(len(expected or "") == 64 and sha(plan_path) == expected, "External frozen plan SHA required")
    plan = read(plan_path)
    require(plan["protocol"] == PROTOCOL and plan["root"] == str(root) and plan["driver_sha256"] == sha(__file__), "Wrong root/driver/protocol")
    require(plan["raw_initialization_call_sites"] == SITES and plan["rtol"] == 1e-5 and plan["atol"] == 5e-5, "Raw sites/tolerance changed")
    require(sha(plan["spec"]) == plan["spec_sha256"], "Frozen parent spec changed")
    spec = read(plan["spec"])
    cases = helper().build_cases(spec)
    require(plan["cases"] == cases and plan["num_envs"] == 16 and plan["scope"] == scope_for(spec), "Canonical cases changed")
    require(plan["comparison_mode"] == spec.get("initialization_comparison_mode") == "randomized_blocked_distribution", "Wrong initialization protocol")
    schedule = execution_schedule(spec, cases)
    require(all(plan[k] == v for k, v in schedule.items()), "Frozen prospective execution order changed")
    require(plan["output_dir"] == spec["output_dir"] and plan["env_step_transition_cap"] == spec["transition_cap"]
            and plan["raw_initialization_lane_step_cap"] == CHILD_RAW_CAP * len(cases) * 3
            and plan["child_raw_initialization_cap"] == CHILD_RAW_CAP, "Parent allowance changed")
    require(plan["max_parent_attempts"] == (1 if plan["kind"] == "engineering" else 3)
        and plan["original_admission_deadline_utc"] == DEADLINE, "Retries/deadline changed")
    for path, digest in plan["source_sha256"].items():
        require(sha(pinned_path(root, path)) == digest, "Pinned source/input changed: " + path)
    for path, digest in plan["external_dependency_sha256"].items():
        require(sha(pinned_path(root, path)) == digest, "Runtime external dependency changed: " + path)
    require(dt.datetime.now(dt.timezone.utc) < dt.datetime.fromisoformat(DEADLINE), "Original admission expired")
    if plan["kind"] == "production":
        require(plan_path == root / f"outputs/pipeline/{plan['phase']}/specs/{plan['task_id']}.raw_plan.json", "Canonical NEW raw plan required")
        require(plan["phase"].startswith("ev6_") and plan["task_id"].startswith("ev6_"), "Old routes refused")
        if admission:
            require(sha(plan["main_runtime"]) == plan["main_runtime_sha256"], "Adopted runtime changed")
            main = module("fresh_adopted_main", plan["main_runtime"])
            adopted = main.require_adoption(root)
            require(adopted["main_runtime_sha256"] == plan["main_runtime_sha256"], "Runtime not adopted")
            require(main.gate_supports(root, plan["scope"]), "Actual adopted gate required for this scope only; no promotion of other families")
    else:
        require(plan["kind"] == "engineering" and spec["split"] == "engineering" and plan["engineering_adoption"] is False, "Engineering only")
        require(plan_path == HERE / "engineering" / plan["scope"] / "PLAN.json", "Prepared engineering path required")
        require(len(spec["combinations"]) == 2 and all(p["init_config_name"].startswith("train/") for p in read(spec["task_plan_fp"])["plans"]), "Original dual aliases and TRAIN only")
        expected = (200,4,25600) if plan["scope"].startswith("native_") else ((400,1,12800) if plan["scope"] == "local" else (5000,1,160000))
        require((spec["horizon"],spec["repeats"],spec["transition_cap"]) == expected, "Fixed complete alias-quality engineering scope changed")
    return plan, spec


def tick(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        return int(text[text.rfind(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def identity(pid):
    proc = Path("/proc") / str(pid)
    try:
        text = (proc / "stat").read_text()
        fields = text[text.rfind(")") + 2:].split()
        return dict(pid=pid, ticks=int(fields[19]), ppid=int(fields[1]), pgid=int(fields[2]),
            state=fields[0], uid=proc.stat().st_uid,
            argv=(proc / "cmdline").read_bytes().split(b"\0")[:-1],
            cuda=dict(x.split(b"=", 1) for x in (proc / "environ").read_bytes().split(b"\0") if b"=" in x).get(b"CUDA_VISIBLE_DEVICES", b"").decode())
    except (OSError, ValueError, IndexError):
        return None


def matches(pid, saved, parent_pid=None):
    actual = identity(pid)
    if actual is None or actual["state"] == "Z":
        return False
    return all(actual[k] == saved[k] for k in ("pid", "ticks", "pgid", "uid", "cuda", "argv")) and (parent_pid is None or actual["ppid"] == parent_pid)


def stop_owned(child, saved, grace=15):
    """Signal one previously confirmed own child, never other users or process groups."""
    if child.poll() is not None:
        return
    require(saved is not None and matches(child.pid, saved, os.getpid()), "Unknown child identity; refusing signals")
    os.kill(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        require(matches(child.pid, saved, os.getpid()), "Child identity changed before own-only KILL")
        os.kill(child.pid, signal.SIGKILL)
        child.wait(timeout=5)


class StopRequested(Exception):
    pass


@contextlib.contextmanager
def stop_handler():
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    def stop(signum, frame):
        raise StopRequested("Own driver received signal %s" % signum)
    for s in old:
        signal.signal(s, stop)
    try:
        yield
    finally:
        for s, previous in old.items():
            signal.signal(s, previous)


def initial_costs():
    return dict(status="preparing", physical_transitions_reserved=0, physical_transitions_confirmed=0,
                gradient_updates=0, policy_loads=0, finished_combinations=[])


def initial_raw():
    return dict(status="preparing", raw_physics_lane_steps_reserved=0, raw_physics_lane_steps_confirmed=0,
                raw_physics_by_phase={})


def aggregate(out, state, plan, status="running"):
    paths = [a["costs_path"] for a in state["attempts"]]
    value = helper().aggregate_attempt_costs(paths, plan["env_step_transition_cap"])
    value.update(status=status, protocol=PROTOCOL, task_id=plan["task_id"], plan_sha256=state["plan_sha256"],
        spec_sha256=plan["spec_sha256"], finished_combinations=[], policy_loads=0, policy_loads_attempted=0,
        parent_attempts=len(state["parent_attempts"]), wall_seconds=state.get("elapsed_seconds", 0),
        counting_note="One canonical parent cost; all registered failed and uncertain child attempts remain paid")
    raw = initial_raw()
    raw.update(status=status, raw_cap=plan["raw_initialization_lane_step_cap"], attempts=[], raw_ticks_not_added_to_environment_transitions=True,
        protocol=PROTOCOL, task_id=plan["task_id"], plan_sha256=state["plan_sha256"], spec_sha256=plan["spec_sha256"])
    for attempt in state["attempts"]:
        item = read(attempt["raw_path"])
        r, c = item["raw_physics_lane_steps_reserved"], item["raw_physics_lane_steps_confirmed"]
        require(type(r) is int and type(c) is int and 0 <= c <= r, "Invalid registered raw work")
        raw["raw_physics_lane_steps_reserved"] += r
        raw["raw_physics_lane_steps_confirmed"] += c
        raw["attempts"].append(dict(path=attempt["raw_path"], sha256=sha(attempt["raw_path"]), reserved=r, confirmed=c, status=item["status"]))
        for phase, counts in item["raw_physics_by_phase"].items():
            target = raw["raw_physics_by_phase"].setdefault(phase, {"reserved": 0, "confirmed": 0})
            for key in target:
                target[key] += counts[key]
        loads = Path(attempt["directory"]) / "POLICY_LOADS.json"
        if loads.exists():
            loaded = read(loads)
            value["policy_loads"] += loaded["confirmed"]
            value["policy_loads_attempted"] += loaded["attempted"]
    require(raw["raw_physics_lane_steps_reserved"] <= raw["raw_cap"] and value["gradient_updates"] == 0, "Actual cap/update violation")
    raw["unconfirmed_reserved"] = raw["raw_physics_lane_steps_reserved"] - raw["raw_physics_lane_steps_confirmed"]
    atomic(Path(out) / "costs.json", value)
    atomic(Path(out) / "raw_initialization_costs.json", raw)
    return value, raw


def completion_map(case, attempts, plan):
    winners = [a for a in attempts if a["case_key"] == case["key"] and (Path(a["directory"]) / "SUCCESS.json").exists()]
    require(len(winners) == 1, "No unique complete physical case")
    directory = Path(winners[0]["directory"])
    success = read(directory / "SUCCESS.json")
    return dict(case=case, commit_path=success["commit_path"],
        cost_paths=[a["costs_path"] for a in attempts if a["case_key"] == case["key"]],
        complete_receipt_path=str(directory / "SUCCESS.json"), lane_scenarios_path=success["lane_scenarios_path"],
        expected_parent_spec_sha256=plan["spec_sha256"])


def validate_existing_case(case, state, plan):
    item = completion_map(case, state["attempts"], plan)
    success = read(item["complete_receipt_path"])
    for stem in ("commit", "costs", "raw", "hooks", "lane_scenarios"):
        require(sha(success[stem + "_path"]) == success[stem + "_sha256"], "Completed case evidence changed")
    require(success["parent_spec_sha256"] == plan["spec_sha256"] and success["case_key"] == case["key"], "Complete case belongs to another run")
    require(success["status"] == "completed" and success["cid"] == case["cid"]
            and success["original_repeat"] == case["original_repeat"]
            and sha(Path(item["complete_receipt_path"]).parent / "spec.json") == success["child_spec_sha256"], "Complete-case identity/spec changed")
    raw = read(success["raw_path"])
    require(raw["status"] == "completed" and 0 < raw["raw_physics_lane_steps_reserved"]
            == raw["raw_physics_lane_steps_confirmed"] <= plan["child_raw_initialization_cap"], "Complete case has missing or uncertain initialization work")
    hooks = read(success["hooks_path"])
    validate_hook_receipts(hooks)
    for value in hooks["phases"].values():
        for name in ("snapshot", "counters"):
            require(sha(value[name + "_path"]) == value[name + "_sha256"], "Paired full-state evidence changed")
    before = hooks["phases"]["before_policy_load"]
    require(sha(before["reference_path"]) == before["reference_sha256"], "Fixed reference receipt changed")
    reference = read(before["reference_path"])
    require(reference["parent_spec_sha256"] == plan["spec_sha256"] and reference["created_before_any_policy_load_or_action"] is True
        and reference["reference_case_key"] == plan["reference_case_by_repeat"][str(case["original_repeat"])]
        and reference["reference_original_repeat"] == case["original_repeat"], "Fixed reference provenance differs")
    for name in ("snapshot", "counters", "metadata"):
        require(sha(reference[name + "_path"]) == reference[name + "_sha256"], "Fixed reference physical evidence changed")
    return item


def monitor_child(child, directory, pass_fds, emit, deadline):
    """Keep the child in this PGID; READY/ACK prevents imports before identity verification."""
    saved = None
    try:
        until = min(deadline, time.monotonic() + 30)
        while child.poll() is None and not (directory / "READY.json").exists() and time.monotonic() < until:
            emit()
            time.sleep(.05)
        require((directory / "READY.json").exists(), "Child did not reach identity-only admission")
        ready = read(directory / "READY.json")
        saved = identity(child.pid)
        require(saved is not None and saved["pid"] == child.pid and saved["ticks"] == ready["ticks"]
                and saved["ppid"] == os.getpid() and saved["pgid"] == os.getpgrp()
                and saved["uid"] == os.getuid() and saved["cuda"] == os.environ.get("CUDA_VISIBLE_DEVICES", "")
                and b"--child" in saved["argv"], "Own same-PGID child identity mismatch")
        atomic(directory / "ACK.json", dict(parent_pid=os.getpid(), parent_ticks=tick(os.getpid()), child_pid=child.pid, child_ticks=saved["ticks"]))
        while child.poll() is None:
            require(time.monotonic() < deadline, "Cumulative parent wall deadline")
            emit()
            time.sleep(.25)
        emit()
        return child.returncode, saved
    finally:
        if child.poll() is None:
            # A child cannot run physics before ACK. If it never became READY,
            # a complete direct-child identity is still required for cleanup.
            if saved is None:
                candidate = identity(child.pid)
                if candidate and candidate["ppid"] == os.getpid() and candidate["pgid"] == os.getpgrp() and candidate["uid"] == os.getuid() and b"--child" in candidate["argv"]:
                    saved = candidate
            stop_owned(child, saved)


def execute(root, plan_path, expected):
    plan, spec = verify(root, plan_path, expected)
    root, out = Path(root), Path(plan["output_dir"])
    require(os.getpid() == os.getpgrp(), "Parent must be its frozen Worker's session/process-group leader")
    raw_helper = module("fresh_raw", root / PINS["raw"][0])
    lock = raw_helper.existing_lock_receipt(root, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "DRIVER.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "DRIVER_DONE.json").exists():
            done = read(out / "DRIVER_DONE.json")
            require(done["plan_sha256"] == expected and done["costs_sha256"] == sha(out / "costs.json")
                    and done["raw_sha256"] == sha(out / "raw_initialization_costs.json"), "Stale DRIVER_DONE")
            require(done["all_planned_cases"] == len(plan["cases"]), "Incomplete case set cannot be idempotently accepted")
            for filename, digest in done["merged"]["output_sha256"].items():
                require(sha(out / filename) == digest, "Merged original result table changed")
            completed_state = read(out / "DRIVER_STATE.json")
            for case in plan["cases"]:
                item = validate_existing_case(case, completed_state, plan)
                token = hashlib.sha256((case["cid"] + ":" + str(case["original_repeat"])).encode()).hexdigest()[:24]
                require(sha(out / "episode_commits" / (token + ".json")) == sha(item["commit_path"]), "Parent original atomic commit differs")
            return
        state_path = out / "DRIVER_STATE.json"
        if state_path.exists():
            state = read(state_path)
            require(state["plan_sha256"] == expected and state["spec_sha256"] == plan["spec_sha256"], "Cannot splice another driver state")
            require(not any(tick(a.get("child_pid", 0)) == a.get("child_ticks") and a.get("child_ticks") is not None for a in state["attempts"]), "Prior exact child is still alive")
        else:
            require(not (out / "fresh_cases").exists(), "Unregistered previous child work")
            if (out / "costs.json").exists():
                require(read(out / "costs.json")["physical_transitions_reserved"] == 0, "Existing nonzero unregistered parent work")
            state = dict(protocol=PROTOCOL, plan_sha256=expected, spec_sha256=plan["spec_sha256"], attempts=[], parent_attempts=[], elapsed_seconds=0)
        require(len(state["parent_attempts"]) < plan["max_parent_attempts"], "Original parent attempt limit; no fourth refill")
        started = time.monotonic()
        remaining_wall = float(spec.get("wall_seconds", 7200)) - state["elapsed_seconds"]
        require(remaining_wall > 0, "Cumulative parent wall exhausted")
        deadline = min(started + remaining_wall, started + max(0, (dt.datetime.fromisoformat(DEADLINE) - dt.datetime.now(dt.timezone.utc)).total_seconds()))
        state["parent_attempts"].append(dict(pid=os.getpid(), ticks=tick(os.getpid()), started_utc=now(), uuid_lock=lock))
        atomic(state_path, state)
        def emit(status="running"):
            state["elapsed_seconds"] = float(state["parent_attempts"][-1].get("elapsed_before", 0)) + time.monotonic() - started
            atomic(state_path, state)
            return aggregate(out, state, plan, status)
        state["parent_attempts"][-1]["elapsed_before"] = state["elapsed_seconds"]
        original_error = None
        try:
            with stop_handler():
                by_case_key = {c["key"]: c for c in plan["cases"]}
                for case_key in plan["execution_case_keys"]:
                    case = by_case_key[case_key]
                    winners = [a for a in state["attempts"] if a["case_key"] == case["key"] and (Path(a["directory"]) / "SUCCESS.json").exists()]
                    if winners:
                        validate_existing_case(case, state, plan)
                        continue
                    costs, raw = emit()
                    available = plan["env_step_transition_cap"] - costs["physical_transitions_reserved"]
                    raw_available = plan["raw_initialization_lane_step_cap"] - raw["raw_physics_lane_steps_reserved"]
                    require(available >= 16 and raw_available >= 16 and time.monotonic() < deadline, "Actual remaining allowance insufficient")
                    attempts = sum(a["case_key"] == case["key"] for a in state["attempts"])
                    directory = out / "fresh_cases" / case["key"] / ("attempt_%04d" % (attempts + 1))
                    directory.mkdir(parents=True, exist_ok=False)
                    evaluation = directory / "evaluation"
                    evaluation.mkdir()
                    child_spec = helper().make_child_spec(spec, case, evaluation, available,
                        plan["prospective_spawn"].get("by_repeat", {}).get(str(case["original_repeat"])))
                    child_spec["wall_seconds"] = max(1, int(deadline - time.monotonic()))
                    atomic(directory / "spec.json", child_spec, sort_keys=False)  # Preserve the full original library iteration order.
                    atomic(evaluation / "costs.json", initial_costs())
                    atomic(directory / "raw_initialization_costs.json", initial_raw())
                    position = next(p for p in plan["execution_position_rows"] if p["case_key"] == case["key"])
                    attempt = dict(case_key=case["key"], execution_order_index=position["execution_order_index"],
                        within_repeat_position=position["within_repeat_position"], directory=str(directory), costs_path=str(evaluation / "costs.json"),
                        raw_path=str(directory / "raw_initialization_costs.json"), raw_cap=min(CHILD_RAW_CAP, raw_available) // 16 * 16,
                        child_pid=None, child_ticks=None, status="registered_before_popen", child_spec_sha256=sha(directory / "spec.json"))
                    state["attempts"].append(attempt)
                    atomic(state_path, state)  # Registered cost/raw zero files exist BEFORE Popen.
                    argv = [sys.executable, "-B", str(HERE / "run.py"), "--child", "--root", str(root), "--plan", str(plan_path),
                        "--plan-sha256", expected, "--case-key", case["key"], "--attempt-dir", str(directory),
                        "--parent-pid", str(os.getpid()), "--parent-ticks", str(tick(os.getpid()))]
                    with (directory / "child.log").open("ab", buffering=0) as log:
                        child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=False,
                                                 pass_fds=tuple(lock["inherited_fds"]))
                        attempt.update(child_pid=child.pid, child_ticks=tick(child.pid), status="child_started")
                        atomic(state_path, state)
                        rc, saved = monitor_child(child, directory, lock["inherited_fds"], emit, deadline)
                    attempt.update(status="child_exited", returncode=rc, ended_utc=now())
                    atomic(state_path, state)
                    require(rc == 0 and (directory / "SUCCESS.json").exists(), "Fresh case failed; no partial result may be called complete")
                    validate_existing_case(case, state, plan)
                maps = [validate_existing_case(case, state, plan) for case in plan["cases"]]
                require(len(maps) == len(plan["cases"]), "All declared cases required")
                merged = helper().merge_complete_commits(maps, out)
                costs, raw = emit("completed")
                costs["finished_combinations"] = [c["combination_id"] for c in spec["combinations"]]
                atomic(out / "costs.json", costs)
                atomic(out / "DRIVER_DONE.json", dict(status="completed", plan_sha256=expected,
                    spec_sha256=plan["spec_sha256"], costs_sha256=sha(out / "costs.json"), raw_sha256=sha(out / "raw_initialization_costs.json"),
                    merged=merged, all_planned_cases=len(plan["cases"]), references="fixed first-preregistered-scheduled-case/per-repeat before actions",
                    comparison_mode=plan["comparison_mode"], execution_case_keys=plan["execution_case_keys"],
                    no_production_claim=plan["kind"] == "engineering"))
        except BaseException as error:
            original_error = repr(error)
            atomic(out / ("ERROR_parent_%03d.json" % len(state["parent_attempts"])), dict(error=original_error, utc=now(), plan_sha256=expected))
            try:
                emit("failed_or_partial")
            except BaseException as accounting_error:
                atomic(out / ("ACCOUNTING_ERROR_parent_%03d.json" % len(state["parent_attempts"])),
                    dict(original_error=original_error, accounting_error=repr(accounting_error), costs_unknown_not_zero=True))
            raise
        finally:
            state["parent_attempts"][-1].update(ended_utc=now(), error=original_error)
            atomic(state_path, state)


def validate_hook_receipts(hooks):
    require(set(hooks["phases"]) == {"before_policy_load", "after_policy_load"}, "Both phase-specific hooks required")
    before, after = (hooks["phases"][k] for k in ("before_policy_load", "after_policy_load"))
    require(all(x.get("comparison_mode") == "randomized_blocked_distribution"
        and x.get("original_tolerance") == {"rtol":1e-5,"atol":5e-5} for x in (before, after)), "Wrong hook protocol/tolerance")
    require(before.get("phase") == "before_policy_load" and before.get("initialization_valid") is True
        and type(before.get("cross_process_allclose")) is bool and "unchanged" not in before
        and before.get("check") == "native_initialization_validity_with_cross_process_diagnostic"
        and before["comparison"]["allclose"] == before["cross_process_allclose"]
        and before.get("hard_checks") == {k:True for k in ("scenario_seed_library","actual_build_task_spawn","full_snapshot_finite", "native_counters_finite_and_source_legal","no_native_goal_outcome_filter")}, "Initialization validity cannot fake strict pairing")
    require(after.get("phase") == "after_policy_load" and after.get("unchanged") is True
        and after.get("check") == "within_child_policy_load_side_effect_invariance"
        and after["comparison"]["allclose"] is True, "Strict within-child policy-load invariance required")


def initialization_checks(u, metadata, child_spec, case, parent_plan, counters):
    """Native reset recipe + finite/legal counters; never step or evaluate again."""
    import torch
    required = dict(original_seed=child_spec["seed"], original_repeat=case["original_repeat"],
        effective_seed=case["effective_seed"], num_envs=16, mode=child_spec["mode"], env_id=child_spec["env_id"],
        policy_library_order=list(child_spec["policies"]), selected_reset_count=1)
    require(all(metadata.get(k) == v for k, v in required.items()), "Native scenario/seed/library metadata invalid")
    plans = read(child_spec["task_plan_fp"])["plans"]
    require(len(plans) == 16, "Exactly16 frozen native scenarios required")
    expected_builds = [u.scene_builder.build_config_names_to_idxs[p["build_config_name"]] for p in plans]
    require(list(u.build_config_idxs) == metadata["build_indices"] == expected_builds, "Actual native build assignment changed")
    require(u.task_plan_idxs.detach().cpu().tolist() == metadata["task_plan_indices"], "Actual native task assignment changed")
    # The original evaluator resolves each frozen init within the full native
    # grouped plan_data before reset and verifies these exact task indices.
    groups = {}
    for p in plans:groups.setdefault(p["build_config_name"], []).append(p)
    expected_tasks = [next(i for i,p in enumerate(groups[q["build_config_name"]])
        if p["init_config_name"] == q["init_config_name"]) for q in plans]
    require(metadata["task_plan_indices"] == expected_tasks, "Frozen native init assignment changed")
    spawn = parent_plan["prospective_spawn"].get("by_repeat", {}).get(str(case["original_repeat"]))
    if scope_for(child_spec) == "full":
        require(spawn is None and metadata["spawn_selection_idxs"] is None, "Full native initialization forbids premade spawn")
    else:
        require(metadata["spawn_selection_idxs"] == spawn == list(u.spawn_selection_idxs), "Actual native spawn assignment changed")
    for name,t in counters.items():
        require(isinstance(t,torch.Tensor) and tuple(t.shape)==(16,) and bool(torch.isfinite(t).all()), "Malformed/nonfinite native counter:"+name)
    pointer, steps, force, elapsed = (counters[k] for k in ("subtask_pointer","subtask_steps_left","robot_cumulative_force","_elapsed_steps"))
    require(all(t.dtype in (torch.int32,torch.int64) for t in (pointer,steps,elapsed))
        and force.is_floating_point(), "Discrete/force counter dtypes changed")
    require(bool((elapsed==0).all()) and bool((force>=0).all()), "Native initialization elapsed/force invalid")
    # BaseEnv.reset performs exactly one native get_info/evaluate after initialize:
    # steps_left decrements once, and a successful first chain stage can advance
    # once. SubtaskTrainEnv then resets only its pointer to zero. Contact may be
    # nonzero from initialization; it is never outcome-filtered here.
    if child_spec["mode"] == "standalone":
        require(bool((pointer==0).all()), "Native standalone reset pointer invalid")
        expected_steps = torch.full_like(steps, int(u.task_horizons[0])-1)
    else:
        require(bool(((pointer==0)|(pointer==1)).all()) and len(u.task_plan)>=2, "Native chain reset pointer invalid")
        horizons = u.task_horizons.detach().cpu()
        expected_steps = torch.where(pointer==0, torch.full_like(steps,int(horizons[0])-1), horizons[pointer.long()].to(steps.dtype))
    require(bool((steps==expected_steps).all()), "Native reset steps-left inconsistent with original reset semantics")
    return dict(scenario_seed_library=True, actual_build_task_spawn=True, full_snapshot_finite=True,
        native_counters_finite_and_source_legal=True, no_native_goal_outcome_filter=True)


def hook_factory(root, parent_plan, case, directory):
    """Capture unchanged native state; never reset, step, or evaluate the environment."""
    capture = module("fresh_capture", root / PINS["capture"][0])
    diagnostic = module("fresh_diagnostic", root / PINS["diagnostic"][0])
    validator = module("fresh_snapshot_validator", root / PINS["snapshot"][0])
    snapshots = directory / "snapshots"
    snapshots.mkdir()
    record = dict(case_key=case["key"], phases={})
    previous = {}
    def hook(**values):
        import torch
        phase, metadata, u = values["phase"], values["case"], values["unwrapped"]
        require(phase in ("before_policy_load", "after_policy_load") and phase not in record["phases"], "Unexpected/duplicate hook")
        frame = types.SimpleNamespace(f_locals={"u": u, "env": values["env"], "obs": values["observation"], "n": 16, "spec": values["spec"]})
        basic, full = capture.capture(frame, snapshots, phase, atomic, sha, diagnostic, parent_plan["snapshot_byte_cap_per_case"])
        validator.validate_snapshot(full, 16)
        counters = {name: getattr(u, name).detach().cpu().clone() for name in ("subtask_pointer", "subtask_steps_left", "robot_cumulative_force", "_elapsed_steps")}
        full["native_counters"] = counters
        actual = {k: full[k] for k in FIELDS + ("native_counters",)}
        path = snapshots / (phase + ".pt")
        counter_path = snapshots / (phase + ".counters.pt")
        temporary = counter_path.with_suffix(".tmp")
        remaining = parent_plan["snapshot_byte_cap_per_case"] - sum(p.stat().st_size for p in snapshots.glob("*"))
        with temporary.open("wb") as stream:
            torch.save(counters, capture.BoundedSnapshotWriter(stream, remaining))
        temporary.replace(counter_path)
        receipt = dict(phase=phase, snapshot_path=str(path), snapshot_sha256=sha(path), counters_path=str(counter_path),
            counters_sha256=sha(counter_path), original_repeat=case["original_repeat"], effective_seed=case["effective_seed"],
            original_tolerance={"rtol": 1e-5, "atol": 5e-5}, comparison_mode="randomized_blocked_distribution")
        if phase == "before_policy_load":
            receipt["hard_checks"] = initialization_checks(u, metadata, values["spec"], case, parent_plan, counters)
            receipt["initialization_valid"] = True
            refs = Path(parent_plan["output_dir"]) / "references"
            refs.mkdir(exist_ok=True)
            reference_path = refs / ("repeat_%04d.json" % case["original_repeat"])
            metadata_path = snapshots / "scenario_metadata.json"
            stable = {k: metadata[k] for k in ("original_seed", "original_repeat", "effective_seed", "num_envs", "mode", "env_id",
                "spawn_selection_idxs", "policy_library_order", "selected_reset_count", "build_indices", "task_plan_indices")}
            atomic(metadata_path, stable)
            if not reference_path.exists():
                require(case["key"] == parent_plan["reference_case_by_repeat"][str(case["original_repeat"])], "Reference must be first preregistered scheduled case")
                atomic(reference_path, dict(snapshot_path=str(path), snapshot_sha256=sha(path), counters_path=str(counter_path),
                    counters_sha256=sha(counter_path), metadata_path=str(metadata_path), metadata_sha256=sha(metadata_path),
                    parent_spec_sha256=parent_plan["spec_sha256"], reference_case_key=case["key"],
                    reference_original_repeat=case["original_repeat"], created_before_any_policy_load_or_action=True))
                receipt["reference_created"] = True
            else:
                receipt["reference_created"] = False
            reference = read(reference_path)
            require(reference["parent_spec_sha256"] == parent_plan["spec_sha256"] and reference["created_before_any_policy_load_or_action"] is True
                and reference["reference_case_key"] == parent_plan["reference_case_by_repeat"][str(case["original_repeat"])]
                and reference["reference_original_repeat"] == case["original_repeat"], "Reference provenance differs")
            for name in ("snapshot", "counters", "metadata"):
                require(sha(reference[name + "_path"]) == reference[name + "_sha256"], "Fixed reference changed")
            require(read(reference["metadata_path"]) == stable, "Scenario/library metadata not paired")
            target_full = torch.load(reference["snapshot_path"], map_location="cpu", weights_only=False)
            validator.validate_snapshot(target_full, 16)
            target_full["native_counters"] = torch.load(reference["counters_path"], map_location="cpu", weights_only=False)
            target = {k: target_full[k] for k in FIELDS + ("native_counters",)}
            previous["state"] = actual
            receipt["check"] = "native_initialization_validity_with_cross_process_diagnostic"
            receipt["reference_path"] = str(reference_path)
            receipt["reference_sha256"] = sha(reference_path)
        else:
            require("state" in previous, "Before hook missing")
            target = previous["state"]
            receipt["reference_created"] = False
            receipt["check"] = "within_child_policy_load_side_effect_invariance"
        comparison = capture.compare_values(actual, target, rtol=1e-5, atol=5e-5)
        receipt["comparison"] = comparison
        if phase == "before_policy_load":
            receipt["cross_process_allclose"] = comparison["allclose"] is True
        else:
            receipt["unchanged"] = comparison["allclose"] is True
        record["phases"][phase] = receipt
        atomic(directory / "HOOKS.json", record)  # Persist all original-tolerance differences, never relabel a diagnostic FAIL.
        if phase == "after_policy_load":
            require(receipt["unchanged"] is True, "Strict within-child policy-load invariance failed")
        return receipt
    return hook


def child(root, plan_path, expected, case_key, directory, parent_pid, parent_ticks):
    plan, spec = verify(root, plan_path, expected)
    root, directory = Path(root), Path(directory)
    cases = [c for c in plan["cases"] if c["key"] == case_key]
    require(len(cases) == 1 and directory.parent.name == case_key and directory.is_relative_to(Path(plan["output_dir"]) / "fresh_cases"), "Unknown case/attempt")
    case = cases[0]
    require(tick(parent_pid) == parent_ticks and os.getppid() == parent_pid and os.getpgrp() == parent_pid, "Parent identity/group changed")
    raw_helper = module("child_raw_helper", root / PINS["raw"][0])
    raw_helper.existing_lock_receipt(root, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    state = read(Path(plan["output_dir"]) / "DRIVER_STATE.json")
    rows = [a for a in state["attempts"] if a["directory"] == str(directory)]
    require(len(rows) == 1, "Child attempt was not durably registered")
    attempt = rows[0]
    child_spec = read(directory / "spec.json")
    require(sha(directory / "spec.json") == attempt["child_spec_sha256"], "Child spec changed")
    expected_spec = helper().make_child_spec(spec, case, directory / "evaluation", child_spec["transition_cap"],
        plan["prospective_spawn"].get("by_repeat", {}).get(str(case["original_repeat"])))
    expected_spec["wall_seconds"] = child_spec["wall_seconds"]
    require(child_spec == expected_spec, "Child spec mutated frozen physical schedule/library")
    atomic(directory / "READY.json", dict(pid=os.getpid(), ticks=tick(os.getpid()), parent_pid=parent_pid, parent_ticks=parent_ticks, pgid=os.getpgrp()))
    until = time.monotonic() + 30
    while not (directory / "ACK.json").exists():
        require(time.monotonic() < until and tick(parent_pid) == parent_ticks and os.getppid() == parent_pid, "No living parent admission; no simulator import")
        time.sleep(.05)
    ack = read(directory / "ACK.json")
    require(ack == dict(parent_pid=parent_pid, parent_ticks=parent_ticks, child_pid=os.getpid(), child_ticks=tick(os.getpid())), "Wrong admission ACK")
    raw_path = directory / "raw_initialization_costs.json"
    raw = read(raw_path)
    require(raw["raw_physics_lane_steps_reserved"] == raw["raw_physics_lane_steps_confirmed"] == 0, "New child attempt cannot splice old raw work")
    require(sys.gettrace() is None, "An active trace cannot be replaced")
    counter = raw_helper.RawPhysicsCounter({str(root / rel): rows for rel, rows in SITES.items()}, 16, raw,
        lambda: atomic(raw_path, raw), attempt["raw_cap"])
    counter.phase = "native_episode_initialization"
    loads = dict(attempted=0, confirmed=0, library_order=list(spec["policies"]))
    load_path = directory / "POLICY_LOADS.json"
    atomic(load_path, loads)
    try:
        with stop_handler():
            sys.path.insert(0, plan["evaluation_source"])
            sys.settrace(counter.global_trace)
            evaluator = module("fresh_case_evaluator", Path(plan["evaluation_source"]) / "codesign_hab/evaluate.py")
            original_load = evaluator.load_policy
            def counted_load(*args, **kwargs):
                loads["attempted"] += 1
                atomic(load_path, loads)
                value = original_load(*args, **kwargs)
                loads["confirmed"] += 1
                atomic(load_path, loads)
                return value
            evaluator.load_policy = counted_load  # Same exact loader call; telemetry only.
            evaluator.run(child_spec, fresh_case_hook=hook_factory(root, plan, case, directory))
            require(not counter.pending and 0 < raw["raw_physics_lane_steps_confirmed"] == raw["raw_physics_lane_steps_reserved"] <= attempt["raw_cap"], "Missing/uncertain raw initialization accounting")
            require(loads["confirmed"] == loads["attempted"] == len(spec["policies"]), "Full policy library was not loaded")
            hooks = read(directory / "HOOKS.json")
            validate_hook_receipts(hooks)
            costs = read(directory / "evaluation/costs.json")
            require(costs["status"] == "completed" and costs["gradient_updates"] == 0 and costs["finished_combinations"] == [case["cid"]]
                    and costs["physical_transitions_confirmed"] == costs["physical_transitions_reserved"] <= child_spec["transition_cap"], "Original evaluator completion invalid")
            raw["status"] = "completed"
            atomic(raw_path, raw)
            token = hashlib.sha256((case["cid"] + ":" + str(case["original_repeat"])).encode()).hexdigest()[:24]
            receipt = dict(status="completed", case_key=case["key"], cid=case["cid"], original_repeat=case["original_repeat"],
                parent_spec_sha256=plan["spec_sha256"], child_spec_sha256=sha(directory / "spec.json"),
                commit_path=str(directory / "evaluation/episode_commits" / (token + ".json")), costs_path=str(directory / "evaluation/costs.json"),
                raw_path=str(raw_path), hooks_path=str(directory / "HOOKS.json"), lane_scenarios_path=str(directory / "evaluation/lane_scenarios.json"))
            for name in ("commit", "costs", "raw", "hooks", "lane_scenarios"):
                receipt[name + "_sha256"] = sha(receipt[name + "_path"])
            atomic(directory / "SUCCESS.json", receipt)
    except BaseException as error:
        raw.update(status="failed_or_partial", error=repr(error))
        atomic(directory / "ERROR.json", dict(error=repr(error), utc=now(), case_key=case_key))
        raise
    finally:
        sys.settrace(None)
        atomic(raw_path, raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--scope", choices=("native_open", "native_pick", "native_place", "native_close", "local", "full"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--case-key")
    parser.add_argument("--attempt-dir", type=Path)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--parent-ticks", type=int)
    args = parser.parse_args()
    if args.prepare:
        require(args.scope is not None and not args.execute and not args.child, "One explicit engineering scope required")
        path = prepare_engineering(args.scope, args.root)
        print(json.dumps({"status": "PREPARED_NOT_EXECUTED", "plan": str(path), "sha256": sha(path), "environment_transitions": 0}))
        return
    if not args.execute and not args.child:
        print(json.dumps({"status": "CANDIDATE_NOT_ADOPTED", "environment_transitions": 0, "production_ready": False}))
        return
    require(args.root is not None and args.plan is not None and args.plan_sha256, "Explicit root/frozen plan/SHA required")
    if args.child:
        require(args.case_key and args.attempt_dir and args.parent_pid and args.parent_ticks, "Child identity required")
        child(args.root, args.plan, args.plan_sha256, args.case_key, args.attempt_dir, args.parent_pid, args.parent_ticks)
    else:
        execute(args.root, args.plan, args.plan_sha256)


if __name__ == "__main__":
    main()
