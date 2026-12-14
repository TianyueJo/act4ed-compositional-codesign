"""Pure metadata helpers for isolated evaluation cases; no simulator imports."""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

EPISODE_FIELDS = ["split", "combination_id", "episode_id", "success", "duration_steps",
    "duration_s", "contact_cost", "failed_stage", "stages_completed", "module_id",
    "candidate_id", "seed", "native_fail"]
STAGE_FIELDS = ["split", "combination_id", "episode_id", "stage_id", "stage_type",
    "duration_steps", "contact_cost", "completed"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, "Invalid integer " + label)
    return value


def _number(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "Invalid finite nonnegative " + label)
    return value


def _read(path):
    path = Path(path)
    require(path.is_file(), "Missing registered evidence: " + str(path))
    value = json.loads(path.read_text())
    require(isinstance(value, dict), "Expected JSON object: " + str(path))
    return value


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".%s.tmp" % os.getpid())
    with temporary.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def build_cases(spec):
    """Preserve the original combination-major, repeat-minor ordering."""
    require(spec.get("num_envs") == 16, "The frozen production panel has16lanes")
    repeats = _integer(spec.get("repeats"), "repeats", 1)
    seed = _integer(spec.get("seed"), "base seed")
    combinations = spec.get("combinations")
    require(isinstance(combinations, list) and combinations, "Missing combinations")
    seen, result = set(), []
    for index, combination in enumerate(combinations):
        cid = combination.get("combination_id")
        require(isinstance(cid, str) and cid and cid not in seen, "Missing/duplicate combination ID")
        seen.add(cid)
        for repeat in range(repeats):
            key = hashlib.sha256((cid + ":" + str(repeat)).encode()).hexdigest()[:20]
            result.append(dict(key=key, case_key=key, combination_index=index, cid=cid,
                combination_id=cid, original_repeat=repeat, effective_seed=seed + repeat,
                num_envs=16, split=spec["split"]))
    require(len({x["key"] for x in result}) == len(result), "Case-key collision")
    return result


def make_child_spec(spec, case, output_dir, remaining_cap, spawn_indices=None):
    """A child draws only the remaining parent allowance; it gets no new budget."""
    planned = [c for c in build_cases(spec) if c["key"] == case.get("key")]
    require(len(planned) == 1 and all(case.get(k) == v for k, v in planned[0].items()),
            "Case does not belong to the frozen parent")
    n, horizon = spec["num_envs"], _integer(spec.get("horizon"), "horizon", 1)
    remaining = _integer(remaining_cap, "remaining parent cap")
    cap = min(n * horizon, remaining) // 16 * 16
    require(cap >= 16, "Less than one paid vector step remains")
    env_id = spec.get("env_id")
    uses_spawn = spec.get("mode") == "standalone" or env_id == "LocalDrawerRetrieval-v0"
    require(uses_spawn or (spec.get("mode") == "chain" and env_id == "SequentialTask-v0"),
            "Unknown physical family")
    if uses_spawn:
        require(isinstance(spawn_indices, list) and len(spawn_indices) == 16
                and all(type(i) is int and i >= 0 for i in spawn_indices), "16 explicit native spawn indices required")
    else:
        require(spawn_indices is None, "Full SequentialTask has no premade spawn selector")
    child = copy.deepcopy(spec)
    child.update(output_dir=str(output_dir), combinations=[copy.deepcopy(spec["combinations"][case["combination_index"]])],
                 repeats=1, transition_cap=cap)
    child["fresh_process_case"] = {"original_repeat": case["original_repeat"]}
    if uses_spawn:
        child["fresh_process_case"]["spawn_selection_idxs"] = list(spawn_indices)
    # Keep the original base seed and the complete ordered policy library.
    return child


def aggregate_attempt_costs(paths, cap):
    """Sum every registered physical attempt, including failed/uncertain work."""
    _integer(cap, "parent cap")
    require(isinstance(paths, (list, tuple)), "Explicit attempt-cost paths required")
    seen, attempts, reserved, confirmed, updates = set(), [], 0, 0, 0
    for value in paths:
        path = Path(value).resolve()
        require(path not in seen, "Duplicate physical attempt path")
        seen.add(path)
        cost = _read(path)  # A registered but missing file is never zero work.
        r = _integer(cost.get("physical_transitions_reserved"), "reserved transitions")
        c = _integer(cost.get("physical_transitions_confirmed"), "confirmed transitions")
        u = _integer(cost.get("gradient_updates"), "gradient updates")
        require(c <= r, "Confirmed transitions exceed their reservation")
        reserved += r
        confirmed += c
        updates += u
        attempts.append(dict(path=str(path), sha256=_sha(path), status=cost.get("status", "unknown"),
                             reserved=r, confirmed=c, unconfirmed_reserved=r-c, gradient_updates=u))
    require(reserved <= cap, "Cumulative actual parent cap exceeded; no refill")
    return dict(physical_transitions_reserved=reserved, physical_transitions_confirmed=confirmed,
                unconfirmed_reserved=reserved-confirmed, gradient_updates=updates,
                has_uncertain_work=reserved != confirmed, attempts=attempts)


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)


def _validate_commit(commit, case, scenarios, mode):
    """Validate original rows and additive resource accounting without relabeling."""
    cid, repeat, seed, n = case["cid"], case["original_repeat"], case["effective_seed"], case["num_envs"]
    require(n == 16 and commit.get("combination_id") == cid and commit.get("repeat") == repeat,
            "Commit case identity differs")
    require(isinstance(scenarios, list) and len(scenarios) == n, "Missing actual16lane scenarios")
    lane_ids = {}
    for row in scenarios:
        lane = _integer(row.get("lane"), "scenario lane")
        require(lane < n and lane not in lane_ids, "Duplicate/invalid scenario lane")
        build = _integer(row.get("build_index"), "actual build index")
        task = _integer(row.get("task_plan_index"), "actual task-plan index")
        lane_ids[lane] = f"{seed}:{lane}:{build}:{task}"
    episodes, stages, handoffs = (commit.get(k) for k in ("episodes", "stages", "handoffs"))
    require(all(isinstance(v, list) for v in (episodes, stages, handoffs)) and len(episodes) == n,
            "A partial case is not a complete16episode commit")
    by_id, by_lane = {}, {}
    for row in episodes:
        require(set(row) == set(EPISODE_FIELDS), "Original episode schema changed")
        eid = row["episode_id"]
        require(eid in lane_ids.values() and eid not in by_id, "Duplicate/wrong seeded episode ID")
        lane = next(k for k, v in lane_ids.items() if v == eid)
        require(row["combination_id"] == cid and row["seed"] == seed and row["split"] == case["split"],
                "Episode lineage differs")
        require(type(row["success"]) is int and row["success"] in (0, 1)
                and type(row["native_fail"]) is int and row["native_fail"] in (0, 1), "Invalid native outcome flags")
        _integer(row["duration_steps"], "episode duration", 1)
        _number(row["duration_s"], "episode seconds")
        _number(row["contact_cost"], "episode contact")
        _integer(row["stages_completed"], "completed stage count")
        require(type(row["failed_stage"]) is int and row["failed_stage"] >= -1, "Invalid failed stage")
        by_id[eid], by_lane[lane] = row, row
    indexed = {}
    for row in stages:
        require(set(row) == set(STAGE_FIELDS), "Original stage schema changed")
        sid = _integer(row["stage_id"], "stage ID")
        key = (row["episode_id"], sid)
        require(row["combination_id"] == cid and row["split"] == case["split"]
                and key[0] in by_id and key not in indexed, "Duplicate/foreign stage")
        _integer(row["duration_steps"], "stage duration")
        _number(row["contact_cost"], "stage contact")
        require(type(row["completed"]) is bool, "Stage completion must be native boolean")
        indexed[key] = row
    for eid, episode in by_id.items():
        rows = [row for (e, _), row in indexed.items() if e == eid]
        require(sorted(row["stage_id"] for row in rows) == list(range(len(rows))),
                "Original stages must be contiguous from the initial stage")
        require(rows and sum(x["duration_steps"] for x in rows) == episode["duration_steps"],
                "Stage durations do not exactly sum to episode (including failed stage)")
        require(_close(sum(x["contact_cost"] for x in rows), episode["contact_cost"]),
                "Stage contact does not sum under original numeric audit tolerance")
    seen_handoffs = set()
    for row in handoffs:
        lane = _integer(row.get("lane"), "handoff lane")
        sid = _integer(row.get("stage"), "handoff stage")
        next_stage = _integer(row.get("next_stage"), "next stage")
        key = (lane, sid)
        require(lane in by_lane and key not in seen_handoffs and next_stage > sid
                and row.get("combination_id") == cid and row.get("repeat") == repeat,
                "Duplicate/foreign handoff")
        seen_handoffs.add(key)
        require(row.get("reset_between_skills") is False and row.get("observation_history_reset") is False,
                "A physical handoff cannot reset simulation or history")
        stage = indexed.get((lane_ids[lane], sid))
        require(stage is not None and stage["completed"] is True
                and row.get("stage_type") == stage["stage_type"], "Handoff has no completed native stage")
        require(row.get("duration_steps") == stage["duration_steps"]
                and _close(_number(row.get("contact_cost"), "handoff contact"), stage["contact_cost"]),
                "Handoff stage resources differ")
        prefix = [v for (eid, s), v in indexed.items() if eid == lane_ids[lane] and s <= sid]
        require(row.get("total_duration_steps") == sum(v["duration_steps"] for v in prefix)
                and _close(_number(row.get("total_contact_cost"), "handoff total contact"),
                           sum(v["contact_cost"] for v in prefix)), "Handoff cumulative resources differ")
    if mode == "chain":
        expected = {(lane, sid) for lane in by_lane for (eid, sid), stage in indexed.items()
                    if eid == lane_ids[lane] and stage["completed"]}
        require(seen_handoffs == expected, "Completed chain stages need their actual handoff telemetry")
    else:
        require(mode == "standalone" and not handoffs, "Standalone cannot invent chain handoffs")
    return episodes, stages, handoffs


def merge_complete_commits(case_map, dest):
    """Merge only verified complete cases; failed-attempt costs remain separately paid."""
    require(isinstance(case_map, list) and case_map, "Explicit complete-case map required")
    seen, paid_paths = set(), set()
    episode_rows, stage_rows, handoff_rows, commits, sources = [], [], [], [], []
    for item in case_map:
        case, path = item["case"], Path(item["commit_path"]).resolve()
        identity = (case["cid"], case["original_repeat"])
        require(identity not in seen, "Duplicate case cannot be merged")
        seen.add(identity)
        token = hashlib.sha256((identity[0] + ":" + str(identity[1])).encode()).hexdigest()[:24]
        require(path.name == token + ".json" and len(list(path.parent.glob("*.json"))) == 1,
                "Each isolated case needs its one original atomic commit")
        receipt = _read(item["complete_receipt_path"])
        require(receipt.get("status") == "completed" and receipt.get("case_key") == case["key"]
                and receipt.get("cid") == identity[0] and receipt.get("original_repeat") == identity[1],
                "Case has no matching actual completion receipt")
        for stem in ("commit", "costs", "raw", "hooks", "lane_scenarios"):
            evidence = Path(receipt[stem + "_path"]).resolve()
            require(_sha(evidence) == receipt[stem + "_sha256"], "Completion evidence SHA differs: " + stem)
        require(Path(receipt["commit_path"]).resolve() == path, "Completion points to another commit")
        paths = [Path(p).resolve() for p in item["cost_paths"]]
        require(paths and Path(receipt["costs_path"]).resolve() in paths, "Completed cost missing from all-attempt history")
        require(not paid_paths.intersection(paths), "A physical cost path belongs to multiple cases")
        paid_paths.update(paths)
        # There is no new allowance: the caller applies its actual parent cap.
        paid = aggregate_attempt_costs(paths, sum(_read(p)["physical_transitions_reserved"] for p in paths))
        current_cost = _read(receipt["costs_path"])
        require(current_cost.get("status") == "completed"
                and current_cost["physical_transitions_reserved"] == current_cost["physical_transitions_confirmed"],
                "Partial/uncertain current attempt is not a completed case")
        if "expected_parent_spec_sha256" in item:
            require(receipt.get("parent_spec_sha256") == item["expected_parent_spec_sha256"], "Parent spec lineage differs")
        child_spec_path = Path(item["complete_receipt_path"]).resolve().parent / "spec.json"
        require(_sha(child_spec_path) == receipt.get("child_spec_sha256"), "Actual child spec SHA differs")
        child_spec = _read(child_spec_path)
        require(child_spec.get("num_envs") == 16 and child_spec.get("repeats") == 1
                and len(child_spec.get("combinations", [])) == 1
                and child_spec["combinations"][0].get("combination_id") == identity[0]
                and child_spec.get("fresh_process_case", {}).get("original_repeat") == identity[1]
                and child_spec.get("seed", -1) + identity[1] == case["effective_seed"], "Actual child spec case differs")
        scenarios_path = Path(item.get("lane_scenarios_path", receipt["lane_scenarios_path"])).resolve()
        require(scenarios_path == Path(receipt["lane_scenarios_path"]).resolve(), "Scenario lineage differs")
        scenarios = json.loads(scenarios_path.read_text())
        commit = _read(path)
        episodes, stages, handoffs = _validate_commit(commit, case, scenarios, child_spec.get("mode"))
        require(max(row["duration_steps"] for row in episodes) <= child_spec.get("horizon", -1),
                "An episode exceeds its frozen child horizon")
        require(current_cost["physical_transitions_confirmed"] == 16 * max(row["duration_steps"] for row in episodes)
                and current_cost["gradient_updates"] == 0
                and current_cost.get("finished_combinations") == [identity[0]],
                "Single-case physical vector-step accounting or evaluation completion differs")
        episode_rows.extend(episodes)
        stage_rows.extend(stages)
        handoff_rows.extend(handoffs)
        commits.append((token, path.read_bytes()))
        sources.append(dict(case_key=case["key"], cid=identity[0], original_repeat=identity[1],
                            commit_path=str(path), commit_sha256=_sha(path), paid_attempts=paid["attempts"]))
    dest = Path(dest)
    require(not {p.name for p in (dest / "episode_commits").glob("*.json")}
            .difference(token + ".json" for token, _ in commits), "Unknown parent commits cannot be spliced")
    for token, content in commits:
        target = dest / "episode_commits" / (token + ".json")
        require(not target.exists() or target.read_bytes() == content, "Existing parent commit differs")
    # Validation above precedes all writes; each source commit preserves its atomic resource bundle.
    for token, content in commits:
        target = dest / "episode_commits" / (token + ".json")
        if not target.exists():
            _atomic_bytes(target, content)
    for filename, fields, rows in (("episodes.csv", EPISODE_FIELDS, episode_rows), ("stages.csv", STAGE_FIELDS, stage_rows)):
        text = io.StringIO(newline="")
        writer = csv.DictWriter(text, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        _atomic_bytes(dest / filename, text.getvalue().encode())
    _atomic_bytes(dest / "handoffs.jsonl", "".join(json.dumps(row, allow_nan=False) + "\n" for row in handoff_rows).encode())
    return dict(cases=len(case_map), episodes=len(episode_rows), stages=len(stage_rows), handoffs=len(handoff_rows),
                sources=sources, output_sha256={name: _sha(dest / name) for name in ("episodes.csv", "stages.csv", "handoffs.jsonl")})
