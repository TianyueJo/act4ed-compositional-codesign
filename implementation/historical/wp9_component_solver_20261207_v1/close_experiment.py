"""WP9 E4: pure CPU empirical composition for an anonymously labelled Close library.

No simulator, policy, GPU, network, or data-loader imports. The caller must freeze
the study PLAN before loading TRAIN and the global choices before loading VAL.
All four observed TRAIN prefix groups are pooled into ONE fixed-prefix model.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


CANDIDATES = ("C1", "C2", "C3", "C4")
MODELS = ("nativeK1", "chainK1", "chainK3")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def finite_nonnegative(value, field):
    value = float(value)
    need(math.isfinite(value) and value >= 0, "Invalid nonnegative resource: " + field)
    return value


def flag(value, field):
    need(value in (False, True, 0, 1), "Invalid binary flag: " + field)
    return bool(value)


def quantile(values, probability):
    need(values and 0 <= probability <= 1, "Empty/invalid quantile")
    values = sorted(float(v) for v in values)
    need(all(math.isfinite(v) for v in values), "Nonfinite quantile input")
    x = (len(values) - 1) * probability
    i = int(x)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (x - i)


def opening(row):
    value = row.get("entry_opening_fraction")
    if value is None:
        return None
    value = float(value)
    need(math.isfinite(value), "Nonfinite recorded Close opening")
    return value


def class_of(row, cutpoints):
    value = opening(row)
    return None if value is None else bisect.bisect_right(cutpoints, value)


def validate_queries(queries):
    need(queries and len({q["query_id"] for q in queries}) == len(queries), "Duplicate/empty query ids")
    for q in queries:
        finite_nonnegative(q["duration_budget"], "query D")
        finite_nonnegative(q["contact_budget"], "query C")


def validate_chain_rows(groups, expected_n=64, configurations=16, batches=4):
    """Validate observed rows without treating Close labels as prefix designs."""
    need(set(groups) == set(CANDIDATES), "Expected exactly anonymous C1--C4")
    reference_support = None
    for candidate in CANDIDATES:
        rows = groups[candidate]
        need(len(rows) == expected_n, "Incomplete Close chain candidate")
        support = {(r["scene"], r["init"], int(r["batch"])) for r in rows}
        need(len(support) == expected_n, "Duplicate configuration/process row")
        need(len({(r["scene"], r["init"]) for r in rows}) == configurations, "Wrong configuration count")
        need(len({int(r["batch"]) for r in rows}) == batches, "Wrong process count")
        need(all(n == batches for n in Counter((r["scene"], r["init"]) for r in rows).values()), "Unbalanced config repeats")
        need(all(n == configurations for n in Counter(int(r["batch"]) for r in rows).values()), "Unbalanced process repeats")
        if reference_support is None:
            reference_support = support
        need(support == reference_support, "Candidates do not share metadata support")
        for r in rows:
            success, reach = flag(r["success"], "success"), flag(r["reach"], "reach")
            need(not success or reach, "Whole success without actual Close entry")
            for k in ("prefix_t", "prefix_c", "close_t", "close_c"):
                finite_nonnegative(r[k], k)
            need(reach or (r["close_t"] == 0 and r["close_c"] == 0), "Close resource before actual entry")
            if "total_t" in r:
                need(math.isclose(float(r["total_t"]), float(r["prefix_t"]) + float(r["close_t"]), abs_tol=1e-5), "Time closure failed")
            if "total_c" in r:
                need(math.isclose(float(r["total_c"]), float(r["prefix_c"]) + float(r["close_c"]), rel_tol=1e-6, abs_tol=1e-5), "Contact closure failed")
            if reach:
                opening(r)  # missing remains missing; it is never encoded as zero


def pool_prefix_rows(train_bundle, config):
    groups = train_bundle["chain_rows"]
    validate_chain_rows(groups, config.get("expected_per_candidate", 64),
                        config.get("expected_train_configurations", 16),
                        config.get("expected_train_batches", 4))
    pooled = [dict(r, observed_group=c) for c in CANDIDATES for r in groups[c]]
    explicit = train_bundle.get("prefix_rows")
    if explicit is not None:
        fields = ("scene", "init", "batch", "lane", "reach", "prefix_t", "prefix_c", "entry_opening_fraction")
        fingerprint = lambda r: tuple(r.get(k) for k in fields)
        need(Counter(fingerprint(r) for r in explicit) == Counter(fingerprint(r) for r in pooled),
             "Explicit prefix pool differs from all four TRAIN groups")
    return pooled


def make_banks(chain_groups, native_groups, cutpoints, n_min):
    need(n_min == 8, "Frozen E4 n_min must remain eight")
    need(set(native_groups) == set(CANDIDATES), "Incomplete native Close library")
    banks, metadata = {}, {}
    for c in CANDIDATES:
        native = native_groups[c]
        need(len(native) == 64, "Native Close must have 64 episodes")
        for r in native:
            flag(r["success"], "native success")
            finite_nonnegative(r["close_t"], "native close_t")
            finite_nonnegative(r["close_c"], "native close_c")
        entered = [r for r in chain_groups[c] if flag(r["reach"], "reach")]
        classified = {k: [r for r in entered if class_of(r, cutpoints) == k] for k in range(3)}
        fallback_reasons = []
        if any(len(classified[k]) < n_min for k in range(3)):
            fallback_reasons.append("any_nominal_bin_below_eight")
        if any(opening(r) is None for r in entered):
            fallback_reasons.append("candidate_has_missing_opening")
        fallback_all = bool(fallback_reasons)
        banks[c] = {"nativeK1": native, "chainK1": entered,
                    "chainK3": {k: entered if fallback_all else classified[k] for k in range(3)}}
        metadata[c] = {"native_n": len(native), "actual_entry_n": len(entered),
                       "zero_action_entry_n": sum(float(r["close_t"]) == 0 for r in entered),
                       "missing_opening_n": sum(opening(r) is None for r in entered),
                       "bin_counts": {str(k): len(v) for k, v in classified.items()},
                       "candidate_K1_fallback": fallback_all,
                       "fallback_reasons": fallback_reasons,
                       "fallback_bins": list(range(3)) if fallback_all else []}
    return banks, metadata


def exact_convolution(prefix_rows, bank_for_prefix, queries):
    """Finite empirical convolution; failure mass and its paid resource remain.

    Prefix failures absorb before Close. Every reached prefix is independently
    paired with the selected Close increment bank, including failed/zero-action
    Close entries. This product-model assumption is explicit, not causal.
    """
    validate_queries(queries)
    need(prefix_rows, "Empty prefix is missing data")
    joint = [Fraction(0)] * len(queries)
    success = Fraction(0)
    mean_t = mean_c = 0.0
    bank_uses = Counter()
    for p in prefix_rows:
        pt, pc = finite_nonnegative(p["prefix_t"], "prefix_t"), finite_nonnegative(p["prefix_c"], "prefix_c")
        mean_t += pt
        mean_c += pc
        if not flag(p["reach"], "reach"):
            continue
        bank, label = bank_for_prefix(p)
        if not bank:
            return {"status": "MISSING_DOWNSTREAM_ENTRY_BANK", "q": None,
                    "qualification": "No-entry bank is missing, not zero success."}
        bank_uses[label] += 1
        n = len(bank)
        mean_t += statistics.fmean(finite_nonnegative(b["close_t"], "close_t") for b in bank)
        mean_c += statistics.fmean(finite_nonnegative(b["close_c"], "close_c") for b in bank)
        successful = 0
        hits = [0] * len(queries)
        for b in bank:
            if not flag(b["success"], "Close success"):
                continue
            successful += 1
            tt, cc = pt + float(b["close_t"]), pc + float(b["close_c"])
            for i, q in enumerate(queries):
                if tt <= q["duration_budget"] and cc <= q["contact_budget"]:
                    hits[i] += 1
        success += Fraction(successful, n)
        for i, count in enumerate(hits):
            joint[i] += Fraction(count, n)
    n = len(prefix_rows)
    return {"status": "COMPLETE_EMPIRICAL_PRODUCT_MODEL", "q": [float(v / n) for v in joint],
            "success_probability": float(success / n), "all_path_mean_t": mean_t / n,
            "all_path_mean_c": mean_c / n, "prefix_n": n,
            "bank_uses": dict(bank_uses), "failure_costs_retained": True}


def observed_q(rows, queries):
    need(rows, "Empty actual observation group")
    return [sum(bool(r["success"]) and float(r["total_t"]) <= q["duration_budget"]
                and float(r["total_c"]) <= q["contact_budget"] for r in rows) / len(rows)
            for q in queries]


def nominal_iid_cp95_upper(successes, n):
    """One-sided binomial CP upper endpoint; iid assumptions are NOT established."""
    need(0 <= successes <= n and n > 0, "Invalid nominal binomial counts")
    if successes == n:
        return 1.0
    low, high = successes / n, 1.0
    for _ in range(90):
        p = (low + high) / 2
        cdf = sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(successes + 1))
        if cdf > .05:
            low = p
        else:
            high = p
    return (low + high) / 2


def prefix_bound(prefix_rows, queries, config):
    """Exact structural event; approximate configuration-cluster upper endpoint."""
    labels = ["reachClose"] + [q["query_id"] for q in queries]
    keys = sorted({(r["scene"], r["init"]) for r in prefix_rows})
    blocks = {k: [r for r in prefix_rows if (r["scene"], r["init"]) == k] for k in keys}
    need(keys and len({len(v) for v in blocks.values()}) == 1, "Unbalanced pooled prefix clusters")
    def indicators(r):
        return [int(bool(r["reach"]))] + [int(bool(r["reach"]) and float(r["prefix_t"]) <= q["duration_budget"]
                                               and float(r["prefix_c"]) <= q["contact_budget"]) for q in queries]
    vectors = {k: [statistics.fmean(indicators(r)[j] for r in block) for j in range(len(labels))]
               for k, block in blocks.items()}
    desired = int(config.get("bootstrap_replicates", 1000))
    need(desired in (1000, 500, 200), "Unfrozen bootstrap replicate count")
    rng = random.Random(int(config.get("bootstrap_seed", 91014400)))
    limit = float(config.get("bootstrap_seconds", 600))
    need(math.isfinite(limit) and limit > 0, "Invalid bounded bootstrap time")
    started = time.monotonic()
    samples = []
    for _ in range(desired):
        if time.monotonic() - started >= limit:
            break
        draw = rng.choices(keys, k=len(keys))
        samples.append([statistics.fmean(vectors[k][j] for k in draw) for j in range(len(labels))])
    completed = len(samples)
    usable = desired if completed == desired else next((b for b in (500, 200) if b <= completed and b <= desired), 0)
    samples = samples[:usable]
    out = {}
    for j, label in enumerate(labels):
        count = sum(indicators(r)[j] for r in prefix_rows)
        upper = quantile([v[j] for v in samples], .95) if usable else None
        out[label] = {"event_count": count, "n": len(prefix_rows), "empirical_event_probability": count / len(prefix_rows),
                      "approximate_cluster95_upper": upper,
                      "nominal_iid_CP95_upper": nominal_iid_cp95_upper(count, len(prefix_rows)),
                      "data_screening_upper_below_half": upper < .5 if upper is not None else None,
                      "formal_uniform_infeasibility_certificate": False}
    return {"events": out, "configuration_clusters": len(keys), "pooled_close_groups": 4,
            "requested_bootstrap_replicates": desired, "completed_before_trim": completed,
            "bootstrap_replicates": usable, "bootstrap_elapsed_seconds": time.monotonic() - started,
            "time_limited": completed < desired, "failure_costs_retained": True,
            "structural_bound": "q_Close(D,C) <= P(reachClose, prefix_T<=D, prefix_C<=C) for a fixed prefix law and nonnegative downstream costs",
            "qualification": "The event inclusion is exact; bootstrap coverage is approximate, pointwise, and not a certificate for any untested Close or continuous interface. Nominal CP requires iid episodes, which is not established by repeated configurations/processes and shared candidates. No already-paid measurement saving is claimed."}


def train_e4(train_bundle, queries, config):
    """Fit all E4 models/choices using TRAIN only after the caller's PLAN gate."""
    validate_queries(queries)
    need(config.get("n_min", 8) == 8, "Do not tune frozen sparse-bin threshold")
    prefix = pool_prefix_rows(train_bundle, config)
    seen_openings = [opening(r) for r in prefix if r["reach"] and opening(r) is not None]
    cutpoints = [quantile(seen_openings, p) for p in (1 / 3, 2 / 3)] if seen_openings else None
    # With no observed opening data K3 is explicitly a K1 fallback, never zero-filled.
    effective_cuts = cutpoints if cutpoints is not None else [0.0, 0.0]
    banks, bank_metadata = make_banks(train_bundle["chain_rows"], train_bundle["native_rows"],
                                     effective_cuts, config.get("n_min", 8))
    predictions, choices = {}, []
    for model in MODELS:
        predictions[model] = {}
        for c in CANDIDATES:
            def resolve(p, model=model, candidate=c):
                if model != "chainK3":
                    return banks[candidate][model], model
                k = class_of(p, effective_cuts) if cutpoints is not None else None
                if k is None:
                    return banks[candidate]["chainK1"], "missing_opening_fallback_K1"
                fallback = k in bank_metadata[candidate]["fallback_bins"]
                return banks[candidate]["chainK3"][k], "bin_%d%s" % (k, "_fallback_K1" if fallback else "")
            prediction = exact_convolution(prefix, resolve, queries)
            prediction["TRAIN_actual_q"] = observed_q(train_bundle["chain_rows"][c], queries)
            predictions[model][c] = prediction
        for j, q in enumerate(queries):
            available = [(c, predictions[model][c]["q"][j]) for c in CANDIDATES if predictions[model][c]["q"] is not None]
            best = max((v for _, v in available), default=None)
            ties = [c for c, v in available if v == best]
            choices.append({"model": model, "query_id": q["query_id"], "candidate": min(ties) if ties else None,
                            "predicted_q": best, "tied_candidates": ties,
                            "tie_rule": "ascending_anonymous_id", "functional_objective": "maximize_joint_success_at_fixed_resource_budget"})
    return {"protocol": "wp9-e4-close-component-composition-v1", "study_seed": 7000,
            "split": "TRAIN", "queries": queries, "predictions": predictions, "choices": choices,
            "prefix_bound": prefix_bound(prefix, queries, config),
            "prefix_pool": {"observations": len(prefix), "source_groups": list(CANDIDATES),
                            "same_prefix_for_every_candidate": True,
                            "qualification": "The four empirical groups are samples of one fixed prefix policy law, not four selectable prefix policies or 256 independent scenes."},
            "opening_classification": {"K3_cutpoints": cutpoints, "quantile_method": "linear_(n-1)*p",
                                       "boundary_rule": "bisect_right", "observed_entry_openings": len(seen_openings),
                                       "missing_opening": "candidate_K1_fallback; missing input to another candidate also resolves to its K1",
                                       "sparse_bin_rule": "any candidate bin below eight falls back the entire candidate to K1",
                                       "n_min": 8},
            "banks": bank_metadata,
            "qualifications": ["Retrospective component-model experiment; the existing VAL data were already viewed before WP9.",
                               "Native Close removes the bowl; native-versus-chain differences may involve the environment kernel as well as input distributions.",
                               "A K3 bin is a coarse empirical condition, not a uniform contract for every physical state in that bin.",
                               "Pooled independent empirical convolution intentionally discards remaining prefix-state/resource-to-Close dependence.",
                               "All failures and zero-action entries remain in their actual denominators and resource accounting."],
            "new_environment_interactions": 0, "new_policy_inference": 0, "new_updates": 0}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_freeze_receipt(receipt):
    """Check actual global freeze bytes; schema integration is supplied by adapter."""
    need(isinstance(receipt, dict), "Missing global freeze receipt")
    for kind in ("choices", "manifest"):
        path = receipt.get(kind + "_path")
        expected = receipt.get(kind + "_sha256")
        need(path and expected and Path(path).is_file(), "Missing pre-VAL " + kind + " evidence")
        need(sha256_file(path) == expected, "Changed pre-VAL " + kind + " evidence")
    manifest = json.loads(Path(receipt["manifest_path"]).read_text())
    need(manifest.get("files", {}).get("FROZEN_CHOICES.json") == receipt["choices_sha256"],
         "Manifest does not seal the global frozen choices")
    return json.loads(Path(receipt["choices_path"]).read_text())


def score_e4(train_result, val_bundle, freeze_receipt):
    """Score frozen choices after the adapter has passed its pre-VAL read gate.

    The receipt must include the exact E4 choices sealed in the global artifact;
    the parent supplies this field only after validating the artifact schema.
    """
    frozen = validate_freeze_receipt(freeze_receipt)
    need(frozen.get("E4") == train_result["choices"], "E4 choices not sealed in global freeze")
    groups = val_bundle["chain_rows"]
    # NEWVAL has 64 distinct initial states across four batches, not 16x4 TRAIN.
    need(set(groups) == set(CANDIDATES), "Incomplete VAL Close library")
    for c, rows in groups.items():
        need(len(rows) == 64, "Incomplete VAL candidate")
        need(len({(r["scene"], r["init"], int(r["batch"])) for r in rows}) == 64, "Duplicate VAL scenario")
        for r in rows:
            need(not flag(r["success"], "VAL success") or flag(r["reach"], "VAL reach"), "VAL success without entry")
            for k in ("total_t", "total_c", "prefix_t", "prefix_c", "close_t", "close_c"):
                finite_nonnegative(r[k], k)
    actual = {c: observed_q(rows, train_result["queries"]) for c, rows in groups.items()}
    scores = []
    for choice in train_result["choices"]:
        qidx = next(i for i, q in enumerate(train_result["queries"]) if q["query_id"] == choice["query_id"])
        c = choice["candidate"]
        scores.append(dict(choice, status="SCORED" if c is not None else "MISSING_COMPONENT_MODEL",
                           VAL_count=int(round(actual[c][qidx] * 64)) if c else None,
                           VAL_n=64 if c else None,
                           VAL_q=actual[c][qidx] if c else None))
    return {"protocol": train_result["protocol"], "split": "VAL_RETROSPECTIVE_FIXED_CHOICES",
            "global_choices_sha256": freeze_receipt["choices_sha256"], "scores": scores,
            "actual_VAL_q_by_candidate": actual, "selection_changed_from_VAL": False,
            "new_environment_interactions": 0, "new_policy_inference": 0, "new_updates": 0}
