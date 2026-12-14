"""Synthetic file/CPU checks only: no study data, environments, or inference."""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import close_experiment as e


QUERIES = [{"query_id": "q", "duration_budget": 100, "contact_budget": 100}]


def row(i, reach=True, opening=0.5, success=True, close_t=1, close_c=1):
    return {"scene": "s%02d" % (i % 16), "init": "i%02d" % (i % 16),
            "batch": i // 16, "lane": i % 16, "reach": int(reach),
            "success": int(success and reach), "prefix_t": 1, "prefix_c": 2,
            "close_t": close_t if reach else 0, "close_c": close_c if reach else 0,
            "total_t": 1 + (close_t if reach else 0),
            "total_c": 2 + (close_c if reach else 0),
            "entry_opening_fraction": opening if reach else None}


def bundle():
    groups = {}
    for j, c in enumerate(e.CANDIDATES):
        groups[c] = [row(i, reach=(i < (64, 32, 16, 48)[j]), opening=(i % 3) / 2) for i in range(64)]
    native = {c: [row(i) for i in range(64)] for c in e.CANDIDATES}
    prefix = [r for c in e.CANDIDATES for r in groups[c]]
    return {"chain_rows": groups, "native_rows": native, "prefix_rows": prefix}


class Tests(unittest.TestCase):
    def test01_exact_pair_convolution_and_failure_cost(self):
        prefixes = [dict(reach=1, prefix_t=1, prefix_c=2),
                    dict(reach=1, prefix_t=2, prefix_c=3),
                    dict(reach=0, prefix_t=5, prefix_c=6)]
        bank = [dict(success=1, close_t=3, close_c=4), dict(success=0, close_t=10, close_c=100)]
        q = [{"query_id": "q", "duration_budget": 5, "contact_budget": 7}]
        result = e.exact_convolution(prefixes, lambda p: (bank, "bank"), q)
        brute = sum(p["reach"] and b["success"] and p["prefix_t"] + b["close_t"] <= 5
                    and p["prefix_c"] + b["close_c"] <= 7 for p in prefixes for b in bank) / 6
        self.assertAlmostEqual(result["q"][0], brute)
        self.assertAlmostEqual(result["success_probability"], 1 / 3)
        self.assertAlmostEqual(result["all_path_mean_t"], 7)
        self.assertAlmostEqual(result["all_path_mean_c"], 115 / 3)

    def test02_empty_entry_bank_is_missing_not_zero(self):
        result = e.exact_convolution([row(0)], lambda p: ([], "empty"), QUERIES)
        self.assertIsNone(result["q"])
        self.assertEqual(result["status"], "MISSING_DOWNSTREAM_ENTRY_BANK")

    def test03_any_sparse_bin_falls_back_entire_candidate(self):
        data = bundle()
        for c in e.CANDIDATES:
            data["chain_rows"][c] = [row(i, opening=(.1 if i < 10 else .5 if i < 20 else .9)) for i in range(25)]
        banks, meta = e.make_banks(data["chain_rows"], data["native_rows"], [.3, .7], 8)
        self.assertEqual(meta["C1"]["bin_counts"], {"0": 10, "1": 10, "2": 5})
        self.assertEqual(meta["C1"]["fallback_bins"], [0, 1, 2])
        self.assertTrue(all(len(banks["C1"]["chainK3"][k]) == 25 for k in range(3)))

    def test04_missing_opening_is_explicit_whole_candidate_fallback(self):
        data = bundle()
        for c in e.CANDIDATES:
            data["chain_rows"][c] = [row(i, opening=(i % 3) / 2) for i in range(30)]
        data["chain_rows"]["C1"][0]["entry_opening_fraction"] = None
        banks, meta = e.make_banks(data["chain_rows"], data["native_rows"], [.25, .75], 8)
        self.assertEqual(meta["C1"]["missing_opening_n"], 1)
        self.assertTrue(meta["C1"]["candidate_K1_fallback"])
        self.assertTrue(all(len(banks["C1"]["chainK3"][k]) == 30 for k in range(3)))
        self.assertIsNone(e.class_of(data["chain_rows"]["C1"][0], [.25, .75]))

    def test05_quantile_and_boundary_side(self):
        self.assertAlmostEqual(e.quantile([0, 1, 2, 3], 1 / 3), 1)
        self.assertEqual(e.class_of({"entry_opening_fraction": 1}, [1, 1]), 2)
        with self.assertRaises(ValueError):
            e.opening({"entry_opening_fraction": float("nan")})

    def test06_native_all_candidates_share_one_pooled_prefix(self):
        data = bundle()
        fitted = e.train_e4(data, QUERIES, {"bootstrap_replicates": 200, "bootstrap_seed": 1, "bootstrap_seconds": 5})
        self.assertEqual(fitted["prefix_pool"]["observations"], 256)
        for c in e.CANDIDATES:
            self.assertAlmostEqual(fitted["predictions"]["nativeK1"][c]["q"][0], 160 / 256)
        self.assertEqual(fitted["choices"][0]["candidate"], "C1")
        self.assertEqual(fitted["choices"][0]["tied_candidates"], list(e.CANDIDATES))
        self.assertEqual(fitted["prefix_bound"]["configuration_clusters"], 16)
        self.assertFalse(fitted["prefix_bound"]["events"]["reachClose"]["formal_uniform_infeasibility_certificate"])

    def test07_explicit_prefix_pool_cannot_silently_change(self):
        data = bundle()
        data["prefix_rows"] = copy.deepcopy(data["prefix_rows"])
        data["prefix_rows"][0]["prefix_t"] = 999
        with self.assertRaises(ValueError):
            e.pool_prefix_rows(data, {})

    def test08_nominal_cp_limits(self):
        self.assertAlmostEqual(e.nominal_iid_cp95_upper(0, 64), 1 - .05 ** (1 / 64))
        self.assertEqual(e.nominal_iid_cp95_upper(64, 64), 1)
        self.assertLess(e.nominal_iid_cp95_upper(10, 64), e.nominal_iid_cp95_upper(20, 64))

    def test09_freeze_requires_actual_manifest_link_and_choices(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            choices = [{"model": "nativeK1", "query_id": "q", "candidate": "C1"}]
            cp, mp = p / "FROZEN_CHOICES.json", p / "FROZEN_CHOICES_MANIFEST.json"
            cp.write_text(json.dumps({"E4": choices}))
            mp.write_text(json.dumps({"files": {"FROZEN_CHOICES.json": e.sha256_file(cp)}}))
            receipt = {"choices_path": str(cp), "choices_sha256": e.sha256_file(cp),
                       "manifest_path": str(mp), "manifest_sha256": e.sha256_file(mp)}
            train = {"protocol": "test", "queries": QUERIES, "choices": choices}
            vals = {"chain_rows": {c: [row(i) for i in range(64)] for c in e.CANDIDATES}}
            score = e.score_e4(train, vals, receipt)
            self.assertEqual(score["scores"][0]["VAL_count"], 64)
            bad = dict(train, choices=[dict(choices[0], candidate="C2")])
            with self.assertRaises(ValueError):
                e.score_e4(bad, vals, receipt)
            mp.write_text(json.dumps({"files": {"FROZEN_CHOICES.json": "wrong"}}))
            receipt["manifest_sha256"] = e.sha256_file(mp)
            with self.assertRaises(ValueError):
                e.validate_freeze_receipt(receipt)

    def test10_nonanonymous_or_unbalanced_candidates_rejected(self):
        data = bundle()
        data["chain_rows"]["NamedCandidate"] = data["chain_rows"].pop("C1")
        with self.assertRaises(ValueError):
            e.pool_prefix_rows(data, {})
        data = bundle()
        data["chain_rows"]["C1"][0] = dict(data["chain_rows"]["C1"][1])
        with self.assertRaises(ValueError):
            e.pool_prefix_rows(data, {})


if __name__ == "__main__":
    unittest.main()
