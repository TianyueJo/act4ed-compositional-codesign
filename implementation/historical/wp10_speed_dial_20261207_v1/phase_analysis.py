"""WP10 P1/P2 native summaries, fixed gates, and degree-two sparse design.

Pure offline CPU functions. No files, simulator, training, query/model fitting,
or VAL inputs are opened. All means retain failed native episodes.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

P1_PARAMETERS = {
    "episodes_per_dial": 32,
    "time_reduction_min": .15,
    "success_gain_min": .10,
    "contact_reduction_min": .15,
    "alias_ci": .95,
    "alias_bootstrap_B": 2000,
    "alias_bootstrap_seed": 107100,
    "alias_mean_resource_ratio_bounds": [.5, 2.0],
    "alias_gate_interpretation": "Broad low-power implementation check; never equivalence certification",
}
P2_PARAMETERS = {"episodes_per_dial": 64, "success_drop_max": .20,
                 "absolute_relative_resource_change_strict_min": .15, "max_nonbaseline_dials": 3}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def candidate_ids(module):
    require(module in ("open", "pick"), "WP10 supports Open/Pick only")
    return [f"{module}_original__{suffix}" for suffix in
            ("scale0.6", "scale0.8", "scale1.0", "scale1.25", "smooth0.5")]


def _bool(value):
    require(value in (False, True, 0, 1, "0", "1", "false", "true", "False", "True"), "Invalid binary flag")
    return value in (True, 1, "1", "true", "True")


def _number(row, first, second):
    require(first in row or second in row, f"Missing {first}/{second}")
    value = float(row[first] if first in row else row[second])
    require(math.isfinite(value) and value >= 0, f"Invalid {first}/{second}")
    if first in row and second in row:
        require(math.isclose(float(row[first]), float(row[second]), rel_tol=1e-6, abs_tol=1e-5), "Duplicate resource fields disagree")
    return value


def normalized(rows, expected_n=None, candidate_id=None):
    rows = list(rows)
    require(bool(rows) and (expected_n is None or len(rows) == expected_n), "Missing/incomplete native episodes")
    result, ids = [], set()
    for row in rows:
        eid = row.get("episode_id", row.get("sample_id"))
        require(isinstance(eid, str) and bool(eid) and eid not in ids, "Missing/duplicate native episode ID")
        ids.add(eid)
        if candidate_id is not None:
            observed = row.get("candidate_id", row.get("combination_id", row.get("cid")))
            require(observed == candidate_id, "Native candidate identity mismatch")
        t, c = _number(row, "total_t", "duration_steps"), _number(row, "total_c", "contact_cost")
        require(t.is_integer(), "Native duration must count actual integer Env.step transitions")
        # Metadata context pairing, never a physical bitwise trajectory assertion.
        scene = row.get("scene", row.get("build_config_name"))
        if scene is None:
            pieces = eid.split(":")
            require(len(pieces) == 4, "Scene metadata required for cluster uncertainty")
            scene = "native_build_index:" + pieces[2]
        init = row.get("init", row.get("init_config_name"))
        result.append({"episode_id": eid, "scene": str(scene), "init": init,
                       "success": _bool(row["success"]), "t": t, "c": c,
                       "timeout_failure": None if row.get("timeout_failure") is None else _bool(row["timeout_failure"]),
                       "contact_failure": None if row.get("contact_failure") is None else _bool(row["contact_failure"]),
                       "native_fail": None if row.get("native_fail") is None else _bool(row["native_fail"])})
    return result


def native_summary(rows, expected_n=None, candidate_id=None):
    values = normalized(rows, expected_n, candidate_id)
    n, success = len(values), sum(r["success"] for r in values)
    reason_counts, coverage = {}, {}
    for field in ("timeout_failure", "contact_failure", "native_fail"):
        known = [r for r in values if r[field] is not None]
        require(not any(r["success"] and r[field] for r in known), "Successful episode marked as failed")
        coverage[field] = len(known)
        reason_counts[field] = sum(r[field] for r in known) if len(known) == n else None
    both = (sum(r["timeout_failure"] and r["contact_failure"] for r in values)
            if coverage["timeout_failure"] == coverage["contact_failure"] == n else None)
    return {"candidate_id": candidate_id, "n": n, "successes": success, "failures": n - success,
            "success_rate": success / n, "mean_t": float(np.mean([r["t"] for r in values])),
            "mean_c": float(np.mean([r["c"] for r in values])),
            "all_episode_joint_samples": [[int(r["success"]), int(r["t"]), r["c"]] for r in values],
            "scene_clusters": len({r["scene"] for r in values}), "failure_counts": reason_counts,
            "failure_reason_coverage": coverage, "timeout_and_contact_failure": both,
            "failure_reason_note": "Flags may overlap; missing native terminal telemetry stays null. Never infer timeout from T==200.",
            "resource_mean_conditioning": "all episodes including failure; actual measured stopping time/contact"}


def _dominates(a, b):
    weak = a["mean_t"] <= b["mean_t"] and a["mean_c"] <= b["mean_c"] and a["success_rate"] >= b["success_rate"]
    strict = a["mean_t"] < b["mean_t"] or a["mean_c"] < b["mean_c"] or a["success_rate"] > b["success_rate"]
    return weak and strict


def pilot_gate(native_by_module, expected_n=32):
    """Attached-plan effect-size gate, not a significance or VAL-based choice."""
    require(set(native_by_module) == {"open", "pick"}, "Both native modules required")
    summaries, witnesses = {}, []
    for module, groups in native_by_module.items():
        order = candidate_ids(module)
        require(set(groups) == set(order), "P1 requires the fixed five dials, raw aliases excluded")
        summaries[module] = {cid: native_summary(groups[cid], expected_n, cid) for cid in order}
        for a_id in order:
            a = summaries[module][a_id]
            for b_id in order:
                b = summaries[module][b_id]
                faster = b["mean_t"] > 0 and a["mean_t"] <= (1 - .15) * b["mean_t"]
                success_gain = b["success_rate"] - a["success_rate"] >= .10
                contact_gain = a["mean_c"] > 0 and b["mean_c"] <= (1 - .15) * a["mean_c"]
                incomparable = not _dominates(a, b) and not _dominates(b, a)
                if a_id != b_id and faster and (success_gain or contact_gain) and incomparable:
                    witnesses.append({"module": module, "faster": a_id, "more_reliable_or_lower_contact": b_id,
                                      "time_reduction": 1 - a["mean_t"] / b["mean_t"],
                                      "success_gain": b["success_rate"] - a["success_rate"],
                                      "contact_reduction": 1 - b["mean_c"] / a["mean_c"] if a["mean_c"] else None,
                                      "success_condition_met": success_gain, "contact_condition_met": contact_gain})
    return {"passed": bool(witnesses), "status": "P1_TRADEOFF_GATE_PASS" if witnesses else "PILOT_NEGATIVE",
            "parameters": dict(P1_PARAMETERS), "summaries": summaries, "all_witness_pairs": witnesses,
            "interpretation": "Observed native effect-size criterion only; no prediction of chain dominance or VAL benefit"}


def alias_diagnostic(identity_rows, raw_rows, *, effective_action_identity_passed=False,
                     B=2000, rng_seed=107100, ratio_bounds=(.5, 2.0), expected_n=32):
    """Broad P1 implementation gate, scene-cluster approximate 95% interval.

    Both inputs must be newly measured common16 smoke/common32 full metadata configurations. This is
    not a historical Original comparison, not an equivalence test, and cannot
    establish identical simulator trajectories from failure to reject zero.
    """
    require(expected_n in (16, 32), "Alias check requires fixed smoke16/full32")
    left, right = normalized(identity_rows, expected_n), normalized(raw_rows, expected_n)
    by_key = {r["episode_id"]: r for r in right}
    require({r["episode_id"] for r in left} == set(by_key), "Alias controls are not metadata-paired")
    differences, scenes = [], []
    for row in left:
        other = by_key[row["episode_id"]]
        require((row["scene"], row["init"]) == (other["scene"], other["init"]), "Alias scenario metadata differs")
        differences.append(int(row["success"]) - int(other["success"]))
        scenes.append(row["scene"])
    require(type(B) is int and B >= 100 and ratio_bounds[0] > 0 and ratio_bounds[0] < ratio_bounds[1], "Invalid fixed alias uncertainty settings")
    names = sorted(set(scenes))
    require(len(names) >= 2, "At least two scene clusters required; do not assert pass from no information")
    sums = np.array([sum(v for v, s in zip(differences, scenes) if s == name) for name in names], dtype=float)
    counts = np.array([scenes.count(name) for name in names], dtype=float)
    draws = np.random.default_rng(rng_seed).integers(0, len(names), size=(B, len(names)))
    samples = sums[draws].sum(1) / counts[draws].sum(1)
    interval = np.quantile(samples, [.025, .975]).tolist()
    mean_identity = [float(np.mean([r[k] for r in left])) for k in ("t", "c")]
    mean_raw = [float(np.mean([r[k] for r in right])) for k in ("t", "c")]
    ratio, ratio_pass = {}, {}
    for name, a, b in zip(("t", "c"), mean_identity, mean_raw):
        ratio[name] = a / b if b > 0 else (1.0 if a == 0 else None)
        ratio_pass[name] = ratio[name] is not None and ratio_bounds[0] <= ratio[name] <= ratio_bounds[1]
    interval_contains_zero = interval[0] <= 0 <= interval[1]
    passed = bool(effective_action_identity_passed and interval_contains_zero and all(ratio_pass.values()))
    return {"passed": passed, "status": "PASS_BROAD_IMPLEMENTATION_CHECK_ONLY" if passed else "STOP_REVIEW_REQUIRED",
            "effective_action_identity_passed": bool(effective_action_identity_passed),
            "identity_n": expected_n, "raw_n": expected_n, "scene_clusters": len(names),
            "success_rate_difference": float(np.mean(differences)), "approximate_scene_cluster95": interval,
            "interval_contains_zero": interval_contains_zero, "mean_identity_over_raw_ratio": ratio,
            "ratio_bounds": list(ratio_bounds), "ratio_checks": ratio_pass,
            "B": B, "rng_seed": rng_seed,
            "limitations": "Broad low-power check, not equality/equivalence; only1 smoke or2 full process blocks. Same metadata does not imply bitwise physical pairing."}


def smoke_gate(native_banks, *, effective_action_identity_passed=False, B=2000, rng_seed=107100):
    """Two modules' raw16/scale1_16 checks, already part of the full P1 counts."""
    require(set(native_banks) == {"open", "pick"}, "Both smoke modules required")
    checks = {}
    for module in ("open", "pick"):
        require(set(native_banks[module]) == {"raw", "identity"}, "Smoke banks require raw and identity only")
        checks[module] = alias_diagnostic(native_banks[module]["identity"], native_banks[module]["raw"],
                                         effective_action_identity_passed=effective_action_identity_passed,
                                         B=B, rng_seed=rng_seed, expected_n=16)
    passed = all(check["passed"] for check in checks.values())
    return {"passed": passed, "status": "P1_SMOKE_GATE_PASS" if passed else "STOP_REVIEW_REQUIRED",
            "checks": checks, "new_episodes_beyond_original_P1": 0,
            "quality_or_equivalence_claim": False}


def _relative_change(value, baseline):
    return (value - baseline) / baseline if baseline > 0 else None


def select_library(module, groups, expected_n=64):
    """Original scale1.0 plus at most three predeclared eligible dials."""
    order = candidate_ids(module)
    require(set(groups) == set(order), "P2 requires all fixed five dials, with no raw aliases")
    summaries = {cid: native_summary(groups[cid], expected_n, cid) for cid in order}
    baseline_id = f"{module}_original__scale1.0"
    baseline = summaries[baseline_id]
    front = [cid for cid in order if not any(_dominates(summaries[other], summaries[cid]) for other in order if other != cid)]
    assessments, eligible = {}, []
    for cid in order:
        row = summaries[cid]
        dt, dc = _relative_change(row["mean_t"], baseline["mean_t"]), _relative_change(row["mean_c"], baseline["mean_c"])
        # A zero original resource mean leaves its percentage change undefined;
        # that resource cannot silently supply the 15% eligibility criterion.
        time_change = abs(dt) > .15 if dt is not None else False
        contact_change = abs(dc) > .15 if dc is not None else False
        retention = row["success_rate"] >= baseline["success_rate"] - .20
        allowed = cid != baseline_id and retention and (time_change or contact_change)
        assessments[cid] = {"relative_mean_t_change": dt, "relative_mean_c_change": dc,
                            "zero_denominator": {"t": baseline["mean_t"] == 0, "c": baseline["mean_c"] == 0},
                            "success_retention": retention, "eligible": allowed, "on_native_3D_front": cid in front}
        if allowed:
            eligible.append(cid)
    eligible.sort(key=lambda cid: (cid not in front,
                  -abs(assessments[cid]["relative_mean_t_change"]) if assessments[cid]["relative_mean_t_change"] is not None else 0,
                  order.index(cid)))
    selected = [baseline_id] + eligible[:3]
    return {"module": module, "baseline_candidate_id": baseline_id, "selected_candidate_ids": selected,
            "parameters": dict(P2_PARAMETERS), "all_summaries": summaries, "eligibility": assessments,
            "native_3D_front_all_ties": front, "eligible_ranked": eligible,
            "tie_rule": "Native front first, descending absolute relative meanT change, then fixed P1 candidate order",
            "does_not_establish_chain_compatibility": True}


def sparse_graph(open_ids, pick_ids):
    """Two cyclic matchings, or the smallest rectangular degree-two analogue."""
    require(len(open_ids) == len(set(open_ids)) and len(pick_ids) == len(set(pick_ids)), "Duplicate candidate IDs")
    require(1 <= len(open_ids) <= 4 and 1 <= len(pick_ids) <= 4, "Expected at most four candidates/module")
    require(open_ids[0] == "open_original__scale1.0" and pick_ids[0] == "pick_original__scale1.0", "Baseline must be first")
    if min(len(open_ids), len(pick_ids)) < 2:
        return {"status": "UNSUPPORTED_DEGREE_TWO_SINGLETON_CATALOGUE", "edges": [],
                "reason": "Cannot pair each candidate with two distinct successors/predecessors when either library is singleton; requires explicit phase amendment or stop"}
    edges = set()
    if len(open_ids) >= len(pick_ids):
        for i in range(len(open_ids)):
            edges.update(((i, i % len(pick_ids)), (i, (i + 1) % len(pick_ids))))
    else:
        for j in range(len(pick_ids)):
            edges.update(((j % len(open_ids), j), ((j + 1) % len(open_ids), j)))
    rows = [{"open_candidate_id": open_ids[i], "pick_candidate_id": pick_ids[j], "pair": [i, j],
             "combination_id": open_ids[i] + "|" + pick_ids[j]} for i, j in sorted(edges)]
    od, pd = Counter(i for i, _ in edges), Counter(j for _, j in edges)
    require(min(od.values()) >= 2 and min(pd.values()) >= 2 and (0, 0) in edges and len(edges) <= 8,
            "Sparse design violates distinct degree-two/baseline/cap requirement")
    return {"status": "FIXED_METADATA_DESIGN", "edges": rows, "combinations": len(edges),
            "open_degrees": {open_ids[i]: od[i] for i in range(len(open_ids))},
            "pick_degrees": {pick_ids[j]: pd[j] for j in range(len(pick_ids))},
            "selection_uses_chain_outcomes": False}
