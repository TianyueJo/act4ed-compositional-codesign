"""Synthetic WP10 P1/P2 tests, no outcomes or simulator imports."""
import copy
import importlib.util
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("wp10_phase_analysis", HERE / "phase_analysis.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def rows(cid, n=32, successes=24, t=100, c=20, telemetry=True):
    result = []
    for i in range(n):
        row = {"candidate_id": cid, "episode_id": f"{88000+i//16}:{i%16}:{i%16}:0",
               "scene": f"scene{i%16}", "init": f"init{i%16}",
               "success": int(i < successes), "duration_steps": t, "contact_cost": c}
        if telemetry:
            row.update(timeout_failure=int(i >= successes), contact_failure=False, native_fail=int(i >= successes))
        result.append(row)
    return result


def banks(n=32):
    return {module: {cid: rows(cid, n=n, successes=n) for cid in a.candidate_ids(module)}
            for module in ("open", "pick")}


class PhaseAnalysisTests(unittest.TestCase):
    def test_01_failures_joint_cost_and_reason_missingness(self):
        data = rows("x", successes=16)
        data[-1]["duration_steps"], data[-1]["contact_cost"] = 7, 100
        data[-1]["contact_failure"] = True
        summary = a.native_summary(data, 32, "x")
        self.assertEqual((summary["n"], summary["successes"], summary["failures"]), (32, 16, 16))
        self.assertEqual(summary["mean_t"], (31*100+7)/32)
        self.assertEqual(summary["mean_c"], (31*20+100)/32)
        self.assertEqual(summary["all_episode_joint_samples"][-1], [0, 7, 100])
        self.assertEqual(summary["timeout_and_contact_failure"], 1)
        self.assertEqual(summary["failure_counts"]["timeout_failure"], 16)
        del data[-1]["timeout_failure"]
        partial = a.native_summary(data, 32, "x")
        self.assertIsNone(partial["failure_counts"]["timeout_failure"])
        self.assertEqual(partial["failure_reason_coverage"]["timeout_failure"], 31)

    def test_02_pilot_success_or_contact_tradeoff_gate(self):
        data = banks()
        fast, stable = a.candidate_ids("open")[:2]
        data["open"][fast] = rows(fast, successes=16, t=80, c=20)
        data["open"][stable] = rows(stable, successes=24, t=100, c=20)
        result = a.pilot_gate(data)
        self.assertTrue(result["passed"])
        witness = next(x for x in result["all_witness_pairs"] if x["faster"] == fast and x["more_reliable_or_lower_contact"] == stable)
        self.assertTrue(witness["success_condition_met"])
        data["open"][stable] = rows(stable, successes=16, t=100, c=10)
        contact_result = a.pilot_gate(data)
        witness = next(x for x in contact_result["all_witness_pairs"] if x["faster"] == fast and x["more_reliable_or_lower_contact"] == stable)
        self.assertFalse(witness["success_condition_met"])
        self.assertTrue(witness["contact_condition_met"])

    def test_03_pilot_negative_and_raw_not_in_library(self):
        data = banks()
        self.assertEqual(a.pilot_gate(data)["status"], "PILOT_NEGATIVE")
        fast, stable = a.candidate_ids("open")[:2]
        data["open"][fast] = rows(fast, successes=16, t=86)
        data["open"][stable] = rows(stable, successes=24, t=100)
        self.assertFalse(a.pilot_gate(data)["passed"])
        data["open"]["open_raw"] = rows("open_raw")
        with self.assertRaisesRegex(ValueError, "fixed five"):
            a.pilot_gate(data)

    def test_04_alias_new_pair_gate_and_smoke_entry(self):
        data = {module: {"identity": rows("identity", n=16, successes=10),
                         "raw": rows("raw", n=16, successes=10)} for module in ("open", "pick")}
        result = a.smoke_gate(data, effective_action_identity_passed=True, B=200)
        self.assertTrue(result["passed"])
        self.assertFalse(result["quality_or_equivalence_claim"])
        self.assertFalse(a.smoke_gate(data, effective_action_identity_passed=False, B=200)["passed"])
        native = rows("x", successes=24)
        self.assertTrue(a.alias_diagnostic(native, copy.deepcopy(native), effective_action_identity_passed=True, B=200)["passed"])
        self.assertFalse(a.alias_diagnostic(rows("x", successes=32), rows("y", successes=0),
                                          effective_action_identity_passed=True, B=200)["passed"])
        self.assertFalse(a.alias_diagnostic(rows("x", t=300), rows("y", t=100),
                                          effective_action_identity_passed=True, B=200)["passed"])
        with self.assertRaises(ValueError):
            a.alias_diagnostic(rows("x", n=64), rows("y", n=64), effective_action_identity_passed=True)

    def test_05_alias_context_mismatch_and_zero_mean_not_hidden(self):
        left, right = rows("x", c=0), rows("y", c=0)
        result = a.alias_diagnostic(left, right, effective_action_identity_passed=True, B=200)
        self.assertEqual(result["mean_identity_over_raw_ratio"]["c"], 1)
        left[0]["contact_cost"] = 1
        result = a.alias_diagnostic(left, right, effective_action_identity_passed=True, B=200)
        self.assertIsNone(result["mean_identity_over_raw_ratio"]["c"])
        self.assertFalse(result["passed"])
        right[0]["init"] = "changed"
        with self.assertRaisesRegex(ValueError, "scenario metadata"):
            a.alias_diagnostic(left, right, B=200)

    def test_06_p2_retention_ranking_cap_baseline_and_zero_denominator(self):
        ids = a.candidate_ids("open")
        data = {cid: rows(cid, n=64, successes=60, t=100, c=20) for cid in ids}
        data[ids[0]] = rows(ids[0], n=64, successes=60, t=60, c=25)
        data[ids[1]] = rows(ids[1], n=64, successes=64, t=80, c=15)
        data[ids[3]] = rows(ids[3], n=64, successes=20, t=50, c=10)  # Retention fails.
        data[ids[4]] = rows(ids[4], n=64, successes=64, t=120, c=10)
        result = a.select_library("open", data)
        self.assertEqual(result["selected_candidate_ids"][0], "open_original__scale1.0")
        self.assertEqual(len(result["selected_candidate_ids"]), 4)
        self.assertNotIn(ids[3], result["selected_candidate_ids"])
        self.assertEqual(result["selected_candidate_ids"][1], ids[0])
        self.assertTrue(result["does_not_establish_chain_compatibility"])
        zero = {cid: rows(cid, n=64, successes=64, t=100, c=0) for cid in ids}
        zero[ids[0]] = rows(ids[0], n=64, successes=64, t=100, c=10)
        z = a.select_library("open", zero)
        self.assertEqual(z["selected_candidate_ids"], ["open_original__scale1.0"])
        self.assertIsNone(z["eligibility"][ids[0]]["relative_mean_c_change"])

    def test_07_equivalent_front_retains_all_ties_but_not_new_candidates(self):
        ids = a.candidate_ids("pick")
        result = a.select_library("pick", {cid: rows(cid, n=64, successes=64) for cid in ids})
        self.assertEqual(result["native_3D_front_all_ties"], ids)
        self.assertEqual(result["selected_candidate_ids"], ["pick_original__scale1.0"])

    def test_08_all_sparse_rectangles_original_and_degree_two(self):
        opens = ["open_original__scale1.0"] + [x for x in a.candidate_ids("open") if "scale1.0" not in x]
        picks = ["pick_original__scale1.0"] + [x for x in a.candidate_ids("pick") if "scale1.0" not in x]
        for no in range(2, 5):
            for npick in range(2, 5):
                result = a.sparse_graph(opens[:no], picks[:npick])
                self.assertEqual(result["combinations"], 2 * max(no, npick))
                self.assertLessEqual(result["combinations"], 8)
                self.assertGreaterEqual(min(result["open_degrees"].values()), 2)
                self.assertGreaterEqual(min(result["pick_degrees"].values()), 2)
                self.assertIn([0, 0], [r["pair"] for r in result["edges"]])
        four = a.sparse_graph(opens[:4], picks[:4])
        self.assertEqual({tuple(x["pair"]) for x in four["edges"]}, {(i,j)for i in range(4)for j in (i,(i+1)%4)})
        singleton = a.sparse_graph(opens[:1], picks[:4])
        self.assertEqual(singleton["status"], "UNSUPPORTED_DEGREE_TWO_SINGLETON_CATALOGUE")
        self.assertEqual(singleton["edges"], [])

    def test_09_invalid_counts_ids_resources_no_imputation(self):
        for data in (rows("x")[:-1], rows("x") + [rows("x")[0]]):
            with self.assertRaises(ValueError):
                a.native_summary(data, 32, "x")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            a.native_summary(rows("x"), 32, "y")
        for field, value in (("duration_steps", .5), ("contact_cost", float("nan")), ("success", 2)):
            data = rows("x")
            data[0][field] = value
            with self.assertRaises(ValueError):
                a.native_summary(data, 32, "x")
        missing = a.native_summary(rows("x", telemetry=False), 32, "x")
        self.assertIsNone(missing["failure_counts"]["timeout_failure"])
        self.assertEqual(missing["failure_reason_coverage"]["timeout_failure"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
