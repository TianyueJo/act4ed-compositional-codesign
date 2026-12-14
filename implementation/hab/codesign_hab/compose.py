"""Select and audit real ManiSkill-HAB skill compositions from episode outcomes.

Only complete-chain observed episodes determine system success: no multiplication
of skill rates or addition of marginal cost quantiles. Standard-library only.
Run ``python -m codesign_hab.compose self-test`` for bounded offline checks.

Catalog schema:
  {"modules":[{"module_id":"open","candidates":[
    {"candidate_id":"open_original","variant":"original"}, ...]}, ...],
   "combinations":[{"combination_id":"c0","choices":{"open":"...",...}}]}
Combinations can be omitted, in which case their IDs are candidate IDs joined
with '|', in module order. Optional edges:
  {"edges":[{"from_module":"open","from_candidate":"...",
    "to_module":"pick","to_candidate":"...","compatible":true}]}
Episode CSV columns: split,combination_id,episode_id,success,duration_steps,
contact_cost. duration_s instead of duration_steps is supported, but one unit
must be used consistently and recorded in the query file. Optional local CSV:
  split,module_id,candidate_id,episode_id,success,duration_steps,contact_cost.
All failures require measured finite costs, so missing failure rows cannot be
silently dropped and inflate the success rate. A group with invalid rows is
excluded. Missing groups remain unavailable, never zero-valued observations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Episode:
    episode_id: str
    success: bool
    duration: float
    contact: float


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if str(value).strip().lower() in {"1", "true", "yes"}:
        return True
    if str(value).strip().lower() in {"0", "false", "no"}:
        return False
    raise ValueError(f"Not a boolean: {value!r}")


def _finite(value: Any) -> float:
    out = float(value)
    if not math.isfinite(out) or out < 0:
        raise ValueError(f"Expected finite nonnegative cost: {value!r}")
    return out


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_catalog(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text())
    modules = raw.get("modules", [])
    if not modules:
        raise ValueError("Catalog must contain modules")
    ids: list[str] = []
    candidates: dict[str, dict[str, dict[str, Any]]] = {}
    for module in modules:
        mid = str(module["module_id"])
        if mid in candidates:
            raise ValueError(f"Duplicate module: {mid}")
        ids.append(mid)
        cand = {str(c["candidate_id"]): c for c in module["candidates"]}
        if not cand or len(cand) != len(module["candidates"]):
            raise ValueError(f"Empty/duplicate candidate IDs in {mid}")
        candidates[mid] = cand
    combinations: dict[str, dict[str, Any]] = {}
    combos = raw.get("combinations")
    if combos is None:
        combos = [{"combination_id": "|".join(choices),
                   "choices": dict(zip(ids, choices))}
                  for choices in itertools.product(*(candidates[m] for m in ids))]
    for combo in combos:
        cid = str(combo["combination_id"])
        if cid in combinations:
            raise ValueError(f"Duplicate combination: {cid}")
        choices = {str(k): str(v) for k, v in combo["choices"].items()}
        if set(choices) != set(ids):
            raise ValueError(f"Combination {cid} must specify every module")
        for mid, pid in choices.items():
            if pid not in candidates[mid]:
                raise ValueError(f"Unknown candidate {mid}/{pid}")
        combinations[cid] = {**combo, "choices": choices}
    return {"raw": raw, "module_ids": ids, "candidates": candidates,
            "combinations": combinations, "sha256": _sha(path)}


def load_episodes(path: str | Path, split: str,
                  local: bool = False) -> tuple[dict[str, list[Episode]], dict[str, Any]]:
    groups: dict[str, list[Episode]] = {}
    invalid: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    duration_unit: str | None = None
    ignored = 0
    with Path(path).open(newline="") as stream:
        for line_num, row in enumerate(csv.DictReader(stream), 2):
            # Discard other splits before parsing any outcome values.
            if row.get("split") != split:
                ignored += 1
                continue
            gid = (f"{row.get('module_id')}\x1f{row.get('candidate_id')}" if local
                   else str(row.get("combination_id", "")))
            eid = str(row.get("episode_id", ""))
            if not gid or not eid:
                raise ValueError(f"Missing ID at CSV line {line_num}")
            if (gid, eid) in seen:
                raise ValueError(f"Duplicate episode {gid}/{eid}; not a new replicate")
            seen.add((gid, eid))
            try:
                unit = "steps" if row.get("duration_steps", "") != "" else "seconds"
                duration = row.get("duration_steps") if unit == "steps" else row.get("duration_s")
                if duration_unit is not None and duration_unit != unit:
                    raise ValueError("Mixed duration units")
                ep = Episode(eid, _bool(row["success"]), _finite(duration),
                             _finite(row["contact_cost"]))
                duration_unit = unit
                groups.setdefault(gid, []).append(ep)
            except (KeyError, TypeError, ValueError) as error:
                invalid.setdefault(gid, []).append(f"line {line_num}: {error}")
    for gid in invalid:
        groups.pop(gid, None)
    return groups, {"split": split, "duration_unit": duration_unit,
                    "ignored_other_split_rows": ignored,
                    "invalid_groups_excluded": invalid,
                    "source_sha256": _sha(path)}


def load_edges(path: str | Path | None) -> dict[tuple[str, str, str, str], bool]:
    if path is None:
        return {}
    raw = json.loads(Path(path).read_text())
    out = {}
    for edge in raw.get("edges", []):
        key = tuple(str(edge[k]) for k in
                    ("from_module", "from_candidate", "to_module", "to_candidate"))
        if key in out:
            raise ValueError(f"Duplicate edge: {key}")
        out[key] = _bool(edge["compatible"])
    return out


def compatibility(catalog: Mapping[str, Any], combo: Mapping[str, Any],
                  edges: Mapping[tuple[str, str, str, str], bool],
                  require_edges: bool = False) -> tuple[bool, list[str]]:
    reasons = []
    if "compatible" in combo and not _bool(combo["compatible"]):
        reasons.append("catalog marks combination incompatible")
    mids = catalog["module_ids"]
    for left, right in zip(mids, mids[1:]):
        key = (left, combo["choices"][left], right, combo["choices"][right])
        if key in edges and not edges[key]:
            reasons.append(f"incompatible edge: {key}")
        elif require_edges and key not in edges:
            reasons.append(f"unmeasured edge: {key}")
    return not reasons, reasons


@lru_cache(maxsize=32768)
def binomial_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson lower bound, no SciPy dependency."""
    if not 0 <= k <= n or not 0 < alpha < 1:
        raise ValueError("Invalid binomial bound input")
    if n == 0 or k == 0:
        return 0.0
    if k == n:
        return alpha ** (1.0 / n)

    def tail(prob: float) -> float:
        logs = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                + j * math.log(prob) + (n - j) * math.log1p(-prob)
                for j in range(k, n + 1)]
        top = max(logs)
        return math.exp(top) * sum(math.exp(x - top) for x in logs)

    low, high = 0.0, k / n
    for _ in range(65):
        middle = (low + high) / 2
        if tail(middle) < alpha:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def quantile(values: Sequence[float], q: float) -> float:
    if not values or not 0 <= q <= 1:
        raise ValueError("Invalid quantile")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    a, b = math.floor(pos), math.ceil(pos)
    return ordered[a] + (ordered[b] - ordered[a]) * (pos - a)


def make_queries(groups: Mapping[str, Sequence[Episode]], pmin: float,
                 unit: str, quantiles: Sequence[float] = (0.35, 0.65, 0.9)) -> dict[str, Any]:
    successful = [ep for eps in groups.values() for ep in eps if ep.success]
    if not successful:
        raise ValueError("No calibration successes; cannot define outcome-derived budgets")
    ds = [quantile([ep.duration for ep in successful], q) for q in quantiles]
    cs = [quantile([ep.contact for ep in successful], q) for q in quantiles]
    return {"duration_unit": unit, "provenance": "calibration successes only",
            "quantiles": list(quantiles), "queries": [
                {"query_id": f"D{i}_C{j}", "duration_budget": d,
                 "contact_budget": c, "pmin": pmin}
                for i, d in enumerate(ds) for j, c in enumerate(cs)]}


def query_stats(episodes: Sequence[Episode], query: Mapping[str, Any],
                bound: str = "empirical", alpha: float = 0.05) -> dict[str, Any]:
    n = len(episodes)
    good = [ep for ep in episodes if ep.success
            and ep.duration <= query["duration_budget"]
            and ep.contact <= query["contact_budget"]]
    k = len(good)
    rate = k / n if n else None
    lower = binomial_lower(k, n, alpha) if n else None
    score = lower if bound == "lower" else rate
    return {"n": n, "constrained_successes": k, "constrained_success_rate": rate,
            "success_rate": sum(ep.success for ep in episodes) / n if n else None,
            "one_sided_lower": lower, "alpha": alpha,
            "selection_score": score,
            "feasible": bool(n and score >= query["pmin"]),
            "qualifying_mean_duration": statistics.fmean(ep.duration for ep in good) if good else None,
            "qualifying_mean_contact": statistics.fmean(ep.contact for ep in good) if good else None,
            "all_mean_duration": statistics.fmean(ep.duration for ep in episodes) if n else None,
            "all_mean_contact": statistics.fmean(ep.contact for ep in episodes) if n else None}


def _resource(value: float | None) -> float:
    return math.inf if value is None else value


def _choice_key(row: Mapping[str, Any]) -> tuple[float, float, float, str]:
    return (-row["selection_score"], _resource(row["qualifying_mean_duration"]),
            _resource(row["qualifying_mean_contact"]), row["combination_id"])


def nondominated(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Query-specific Pareto front; exact objective ties retain lexicographic ID."""
    front = []
    for b in rows:
        bv = (b["selection_score"], _resource(b["qualifying_mean_duration"]),
              _resource(b["qualifying_mean_contact"]))
        dominated = False
        for a in rows:
            if a is b:
                continue
            av = (a["selection_score"], _resource(a["qualifying_mean_duration"]),
                  _resource(a["qualifying_mean_contact"]))
            weak = av[0] >= bv[0] and av[1] <= bv[1] and av[2] <= bv[2]
            strict = av != bv or a["combination_id"] < b["combination_id"]
            if weak and strict:
                dominated = True
                break
        if not dominated:
            front.append(b)
    return sorted(front, key=_choice_key)


def select_queries(catalog: Mapping[str, Any], groups: Mapping[str, Sequence[Episode]],
                   queries: Sequence[Mapping[str, Any]], edges=None,
                   require_edges: bool = False, min_episodes: int = 1,
                   bound: str = "empirical", alpha: float = 0.05) -> dict[str, Any]:
    edges = {} if edges is None else edges
    unknown = set(groups) - set(catalog["combinations"])
    if unknown:
        raise ValueError(f"Observed combinations absent from fixed catalog: {sorted(unknown)}")
    exclusion = {}
    eligible = []
    for cid, combo in catalog["combinations"].items():
        compatible, reasons = compatibility(catalog, combo, edges, require_edges)
        if len(groups.get(cid, [])) < min_episodes:
            reasons.append(f"missing or fewer than {min_episodes} calibration episodes")
        if not compatible or reasons:
            exclusion[cid] = reasons
        else:
            eligible.append(cid)
    results = []
    for query in queries:
        for key in ("duration_budget", "contact_budget"):
            _finite(query[key])
        if not 0 <= query["pmin"] <= 1:
            raise ValueError("pmin must be in [0,1]")
        rows = [{"combination_id": cid,
                 **query_stats(groups[cid], query, bound, alpha)} for cid in eligible]
        feasible = [row for row in rows if row["feasible"]]
        exact = min(feasible, key=_choice_key) if feasible else None
        front = nondominated(feasible)
        pruned = min(front, key=_choice_key) if front else None
        if exact != pruned:
            raise AssertionError("Pareto and complete-search choices differ")
        results.append({"query": dict(query), "selected": exact,
                        "pareto_combination_ids": [row["combination_id"] for row in front],
                        "complete_search_match": True, "all_calibration_metrics": rows})
    return {"protocol": "full-chain observed empirical outcomes; calibration only",
            "selection_bound": bound, "alpha": alpha, "min_calibration_episodes": min_episodes,
            "eligible_combinations": eligible, "excluded_combinations": exclusion,
            "queries": results}


def _combo_for_choices(catalog, choices):
    for cid, combo in catalog["combinations"].items():
        if combo["choices"] == choices:
            return cid
    return None


def fixed_baselines(catalog, groups, local_groups=None, min_success=0.25) -> dict[str, Any]:
    """Freeze all baseline choices before final test; unavailable is explicit."""
    out = {}
    variants = {"original": ("original", "parent", "pretrained"),
                "all_continue": ("continue", "continuation", "cont"),
                "all_fast": ("fast",), "all_gentle": ("gentle", "low_contact")}
    for name, aliases in variants.items():
        choices = {}
        for mid in catalog["module_ids"]:
            found = sorted(pid for pid, meta in catalog["candidates"][mid].items()
                           if str(meta.get("variant", "")) in aliases)
            if found:
                choices[mid] = found[0]
        cid = _combo_for_choices(catalog, choices)
        out[name] = {"combination_id": cid,
                     "status": "selected" if cid else "unavailable: candidate variant missing"}
    # Local baselines use actual standalone observations only, never substitute
    # chain results and misleadingly label them independently greedy.
    for name, attr in (("fastest_local", "duration"), ("lowest_contact_local", "contact")):
        choices = {}
        for mid in catalog["module_ids"]:
            options = []
            for pid in catalog["candidates"][mid]:
                eps = (local_groups or {}).get(mid + "\x1f" + pid, [])
                good = [e for e in eps if e.success]
                if eps and good and len(good) / len(eps) >= min_success:
                    options.append((statistics.fmean(getattr(e, attr) for e in good), pid))
            if options:
                choices[mid] = min(options)[1]
        cid = _combo_for_choices(catalog, choices)
        out[name] = {"combination_id": cid,
                     "status": "selected" if cid else "unavailable: local calibration insufficient",
                     "local_min_success": min_success}
    candidates = []
    for cid, eps in groups.items():
        good = [e for e in eps if e.success]
        if eps and good and len(good) / len(eps) >= min_success:
            candidates.append((cid, len(good) / len(eps),
                               statistics.fmean(e.duration for e in good),
                               statistics.fmean(e.contact for e in good)))
    if candidates:
        tscale = statistics.median(c[2] for c in candidates) or 1.0
        cscale = statistics.median(c[3] for c in candidates) or 1.0
        cid, score = min(((cid, .5 * t / tscale + .5 * c / cscale + (1 - p))
                          for cid, p, t, c in candidates), key=lambda x: (x[1], x[0]))
        out["scalarized_fixed"] = {"combination_id": cid, "status": "selected",
            "score": score, "formula": "0.5*mean_success_T/median_T + 0.5*mean_success_C/median_C + (1-success_rate)",
            "min_success": min_success}
    else:
        out["scalarized_fixed"] = {"combination_id": None, "status": "unavailable: no calibration successes"}
    return out


def evaluate_frozen(selection: Mapping[str, Any], groups: Mapping[str, Sequence[Episode]],
                    alpha: float = 0.05) -> dict[str, Any]:
    """No optimization on test outcomes; selected IDs come only from frozen file."""
    rows = []
    baseline_choices = selection.get("baselines", {})
    for result in selection["queries"]:
        query = result["query"]
        chosen = result["selected"]
        methods = {"codesign": chosen["combination_id"] if chosen else None}
        methods.update({name: data["combination_id"] for name, data in baseline_choices.items()})
        for method, cid in methods.items():
            eps = groups.get(cid, []) if cid else []
            rows.append({"query_id": query["query_id"], "method": method,
                         "combination_id": cid,
                         "status": "observed" if eps else "missing_test_or_no_calibration_choice",
                         "metrics": query_stats(eps, query, "empirical", alpha) if eps else None})
    return {"protocol": "frozen calibration choices, no test reselection", "rows": rows}


def audit_additive_local_proxy(catalog, groups, local_groups, fixed_resources=None):
    """Diagnose marginal-cost composition; never use it as a system guarantee."""
    fixed_resources = fixed_resources or {}
    rows = []
    for cid, combo in catalog["combinations"].items():
        actual = [ep for ep in groups.get(cid, []) if ep.success]
        local_successes = []
        missing = []
        for mid, pid in combo["choices"].items():
            eps = [e for e in local_groups.get(mid + "\x1f" + pid, []) if e.success]
            if eps:
                local_successes.append(eps)
            else:
                missing.append(mid + "/" + pid)
        if missing or not actual:
            rows.append({"combination_id": cid, "status": "unavailable",
                         "missing_local_successes": missing,
                         "actual_chain_successes": len(actual)})
            continue
        t_proxy = sum(statistics.fmean(e.duration for e in eps) for eps in local_successes)
        c_proxy = sum(statistics.fmean(e.contact for e in eps) for eps in local_successes)
        t_proxy += float(fixed_resources.get("duration", 0))
        c_proxy += float(fixed_resources.get("contact", 0))
        actual_t = statistics.fmean(e.duration for e in actual)
        actual_c = statistics.fmean(e.contact for e in actual)
        rows.append({"combination_id": cid, "status": "observed_diagnostic_only",
                     "sum_local_success_mean_duration_proxy": t_proxy,
                     "sum_local_success_mean_contact_proxy": c_proxy,
                     "actual_chain_success_mean_duration": actual_t,
                     "actual_chain_success_mean_contact": actual_c,
                     "actual_minus_proxy_duration": actual_t - t_proxy,
                     "actual_minus_proxy_contact": actual_c - c_proxy})
    return {"note": "Marginal successful costs condition on different state distributions; no reliability guarantee. Fixed navigation resources must be supplied or omitted components make proxy incomplete.",
            "fixed_resources_included": dict(fixed_resources), "rows": rows}


def audit_actual_stage_sums(path, split, groups, tolerance=1e-6):
    """Check accounting identity for stages from the SAME physical chain rollout.

    Stage CSV: split,combination_id,episode_id,stage_id,duration_steps,contact_cost.
    Include navigation, switching, recovery and settling as stages if charged.
    This audit is an accounting check, not a prediction from standalone skills.
    """
    stages = {}
    seen = set()
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("split") != split:
                continue
            key = (row["combination_id"], row["episode_id"])
            stage_key = (*key, row["stage_id"])
            if stage_key in seen:
                raise ValueError(f"Duplicate actual stage: {stage_key}")
            seen.add(stage_key)
            duration = row.get("duration_steps")
            if duration in (None, ""):
                duration = row.get("duration_s")
            stages.setdefault(key, []).append((_finite(duration), _finite(row["contact_cost"])))
    rows = []
    for cid, eps in groups.items():
        for ep in eps:
            measured = stages.get((cid, ep.episode_id))
            if not measured:
                rows.append({"combination_id": cid, "episode_id": ep.episode_id,
                             "status": "missing_stage_rows"})
                continue
            t = sum(x[0] for x in measured)
            c = sum(x[1] for x in measured)
            dt, dc = ep.duration - t, ep.contact - c
            rows.append({"combination_id": cid, "episode_id": ep.episode_id,
                         "status": "matched" if abs(dt) <= tolerance and abs(dc) <= tolerance else "mismatch",
                         "stage_count": len(measured), "duration_difference": dt,
                         "contact_difference": dc})
    return {"protocol": "same actual chain stage sums; not sum of marginal stand-alone statistics",
            "stage_source_sha256": _sha(path), "tolerance": tolerance,
            "matched": sum(r["status"] == "matched" for r in rows),
            "mismatches": sum(r["status"] == "mismatch" for r in rows),
            "missing": sum(r["status"] == "missing_stage_rows" for r in rows), "rows": rows}


def _write(path: str | Path, data: Any):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def self_test() -> dict[str, Any]:
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        cat_path = Path(folder) / "catalog.json"
        _write(cat_path, {"modules": [
            {"module_id": "a", "candidates": [{"candidate_id": "a0", "variant": "original"},
                                                {"candidate_id": "a1", "variant": "fast"}]},
            {"module_id": "b", "candidates": [{"candidate_id": "b0", "variant": "original"},
                                                {"candidate_id": "b1", "variant": "gentle"}]}]})
        cat = load_catalog(cat_path)
        eps = {"a0|b0": [Episode(str(i), True, 4, 5) for i in range(16)],
               "a1|b0": [Episode(str(i), True, 2, 8) for i in range(16)],
               "a0|b1": [Episode(str(i), i < 14, 6, 2) for i in range(16)]}
        queries = [{"query_id": "fast", "duration_budget": 3, "contact_budget": 9, "pmin": .5},
                   {"query_id": "gentle", "duration_budget": 8, "contact_budget": 3, "pmin": .5},
                   {"query_id": "impossible", "duration_budget": 1, "contact_budget": 1, "pmin": .5}]
        selected = select_queries(cat, eps, queries, min_episodes=16)
        assert selected["queries"][0]["selected"]["combination_id"] == "a1|b0"
        assert selected["queries"][1]["selected"]["combination_id"] == "a0|b1"
        assert selected["queries"][2]["selected"] is None
        assert "a1|b1" in selected["excluded_combinations"]
        # Negative handoff overrides attractive standalone/whole-chain score.
        edge = {("a", "a1", "b", "b0"): False}
        blocked = select_queries(cat, eps, queries[:1], edges=edge)
        assert blocked["queries"][0]["selected"] is None
        # No assumptions about independence: partial failures counted exactly.
        assert query_stats(eps["a0|b1"], queries[1])["constrained_success_rate"] == 14/16
        assert abs(binomial_lower(16, 16) - .05**(1/16)) < 1e-12
        assert binomial_lower(0, 16) == 0
        assert binomial_lower(8, 16) < .5
        # Test's better unselected composition cannot change frozen choice.
        test = {"a1|b0": [Episode("t", False, 2, 8)],
                "a0|b0": [Episode("t", True, 1, 1)]}
        report = evaluate_frozen(selected, test)
        assert report["rows"][0]["combination_id"] == "a1|b0"
        assert report["rows"][0]["metrics"]["constrained_success_rate"] == 0
        # Invalid cost in a failed row excludes group, preventing optimistic drop.
        csv_path = Path(folder) / "episodes.csv"
        csv_path.write_text("split,combination_id,episode_id,success,duration_steps,contact_cost\n"
                            "calibration,a0|b0,0,1,2,3\n"
                            "calibration,a0|b0,1,0,,\n"
                            "test,a1|b0,t,not_an_outcome,not_a_number,not_a_number\n")
        parsed, audit = load_episodes(csv_path, "calibration")
        assert "a0|b0" not in parsed and len(audit["invalid_groups_excluded"]) == 1
        assert audit["ignored_other_split_rows"] == 1
        stage_path = Path(folder) / "stages.csv"
        stage_path.write_text("split,combination_id,episode_id,stage_id,duration_steps,contact_cost\n"
                              "test,a1|b0,t,open,1,4\n"
                              "test,a1|b0,t,pick,1,4\n"
                              "test,a0|b0,t,open,2,2\n")
        sums = audit_actual_stage_sums(stage_path, "test", test)
        assert sums["matched"] == 1 and sums["mismatches"] == 1
        # Identical metrics retain deterministic lexicographic ID after pruning.
        tied = [dict(selected["queries"][0]["selected"], combination_id="z"),
                dict(selected["queries"][0]["selected"], combination_id="a")]
        assert [x["combination_id"] for x in nondominated(tied)] == ["a"]
    return {"status": "passed", "checks": ["query tradeoff choices", "complete/Pareto equality",
        "missing excluded", "incompatible edges excluded", "direct chain failures",
        "exact small-n lower bound", "frozen test choice", "invalid failures not dropped",
        "other split outcomes ignored", "actual stage cost accounting", "deterministic ties"], "real_environment_claim": False}


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    select = sub.add_parser("select")
    select.add_argument("--catalog", required=True)
    select.add_argument("--episodes", required=True)
    select.add_argument("--queries")
    select.add_argument("--edges")
    select.add_argument("--local-episodes")
    select.add_argument("--stage-episodes")
    select.add_argument("--output-dir", required=True)
    select.add_argument("--split", default="calibration")
    select.add_argument("--min-cal-episodes", type=int, default=1)
    select.add_argument("--require-edges", action="store_true")
    select.add_argument("--bound", choices=("empirical", "lower"), default="empirical")
    select.add_argument("--alpha", type=float, default=.05)
    select.add_argument("--pmin", type=float, default=.5)
    select.add_argument("--baseline-min-success", type=float, default=.25)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--selection", required=True)
    evaluate.add_argument("--episodes", required=True)
    evaluate.add_argument("--split", default="test")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--stage-episodes")
    args = parser.parse_args(argv)
    if args.command == "self-test":
        print(json.dumps(self_test(), indent=2))
    elif args.command == "select":
        cat = load_catalog(args.catalog)
        groups, audit = load_episodes(args.episodes, args.split)
        query_file = (json.loads(Path(args.queries).read_text()) if args.queries else
                      make_queries(groups, args.pmin, audit["duration_unit"]))
        if query_file.get("duration_unit") != audit["duration_unit"]:
            raise ValueError("Query and episode duration units differ")
        edges = load_edges(args.edges)
        result = select_queries(cat, groups, query_file["queries"], edges,
                                args.require_edges, args.min_cal_episodes, args.bound, args.alpha)
        local, local_audit = (load_episodes(args.local_episodes, args.split, local=True)
                              if args.local_episodes else ({}, None))
        result["baselines"] = fixed_baselines(cat, groups, local, args.baseline_min_success)
        result["query_catalog"] = query_file
        result["calibration_audit"] = audit
        result["local_calibration_audit"] = local_audit
        result["additive_local_proxy_audit"] = audit_additive_local_proxy(
            cat, groups, local, cat["raw"].get("fixed_resources", {}))
        if args.stage_episodes:
            result["actual_stage_accounting_audit"] = audit_actual_stage_sums(
                args.stage_episodes, args.split, groups)
        result["catalog_sha256"] = cat["sha256"]
        result["edges_sha256"] = _sha(args.edges) if args.edges else None
        result["statistical_note"] = "Empirical pilot; lower bounds are per-query/composition only, not simultaneous certificates."
        out = Path(args.output_dir)
        _write(out / "FROZEN_QUERIES.json", query_file)
        _write(out / "FROZEN_SELECTION.json", result)
        print(json.dumps({"selected_queries": sum(x["selected"] is not None for x in result["queries"]),
                          "queries": len(result["queries"]), "eligible_combinations": len(result["eligible_combinations"]),
                          "output": str(out / "FROZEN_SELECTION.json")}))
    elif args.command == "evaluate":
        frozen = json.loads(Path(args.selection).read_text())
        groups, audit = load_episodes(args.episodes, args.split)
        if frozen["query_catalog"].get("duration_unit") != audit["duration_unit"] and groups:
            raise ValueError("Frozen query and test duration units differ")
        result = evaluate_frozen(frozen, groups)
        result["test_audit"] = audit
        if args.stage_episodes:
            result["actual_stage_accounting_audit"] = audit_actual_stage_sums(
                args.stage_episodes, args.split, groups)
        result["selection_sha256"] = _sha(args.selection)
        _write(args.output, result)
        print(json.dumps({"output": args.output, "observed": sum(r["metrics"] is not None for r in result["rows"])}))


if __name__ == "__main__":
    main()
