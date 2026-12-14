"""WP10A panel CPU tests: metadata only, no real prepare or outcome reads."""
import ast
import copy
import datetime as dt
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("wp10a_val_panels", HERE / "val_panels.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def freeze_fixture(root):
    plan = root / p.PLAN_REL
    plan.parent.mkdir(parents=True)
    plan.write_text(json.dumps({"created_utc": "2026-12-07T00:00:00+00:00"}))
    plan_sha = p.sha(plan)
    choices = root / f"outputs/{p.PROTOCOL}/FROZEN_CHOICES.json"
    choices.write_text(json.dumps({"plan_sha256": plan_sha, "frozen_utc": "2026-12-07T01:00:00+00:00",
                                  "test_only_synthetic_choices": True}))
    return choices, p.sha(choices), plan_sha


class ValPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actual = p.inventory(ROOT)

    def test_01_actual_744_and_complete_explicit_exclusions(self):
        base, inv, source, lookup, available, builds = self.actual
        self.assertEqual((inv["source_pool_size"], inv["excluded_VAL_configurations"],
                          inv["excluded_WP9_new_VAL_configurations"], inv["excluded_TRAIN_configurations"],
                          inv["remaining_VAL_configurations"]), (1000, 192, 64, 16, 744))
        self.assertEqual(len(inv["exclusions"]), 272)
        excluded = {(r["scene"], r["init"]) for r in inv["exclusions"]}
        selected = base.choose(available, 64, p.SALT)
        self.assertFalse({base.key(x) for _, x in selected} & excluded)
        self.assertEqual(len({base.key(x)[0] for _, x in selected}), 21)
        self.assertEqual([len({base.key(x)[0] for _, x in selected[b*16:(b+1)*16]}) for b in range(4)], [16]*4)
        self.assertFalse(set(p.SEEDS) & set(inv["existing_effective_evaluation_seeds"]))
        self.assertFalse(inv["outcomes_read"])

    def test_02_missing_freeze_stops_before_inventory_or_writes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            choices, digest, plan_sha = freeze_fixture(root)
            choices.unlink()
            with patch.object(p, "PLAN_SHA", plan_sha), patch.object(p, "inventory") as inventory:
                with self.assertRaises(FileNotFoundError):
                    p.prepare(root, choices, digest)
                inventory.assert_not_called()
            self.assertFalse((root / f"outputs/{p.PROTOCOL}/panels").exists())

    def test_03_choices_sha_plan_time_and_path_guards(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            choices, digest, plan_sha = freeze_fixture(root)
            now = dt.datetime(2026, 12, 7, 2, tzinfo=dt.timezone.utc)
            with patch.object(p, "PLAN_SHA", plan_sha):
                self.assertEqual(p.choices_gate(root, choices, digest, now)["sha256"], digest)
                with self.assertRaisesRegex(ValueError, "SHA differs"):
                    p.choices_gate(root, choices, "0"*64, now)
                data = p.read(choices)
                for field, value, message in (("plan_sha256", "0"*64, "PLAN binding"),
                                              ("frozen_utc", "2026-12-07T03:00:00+00:00", "freeze time"),
                                              ("frozen_utc", "2026-12-06T23:00:00+00:00", "freeze time")):
                    changed = {**data, field: value}
                    choices.write_text(json.dumps(changed))
                    with self.assertRaisesRegex(ValueError, message):
                        p.choices_gate(root, choices, p.sha(choices), now)
                with self.assertRaisesRegex(ValueError, "choices path"):
                    p.choices_gate(root, root / "OTHER.json", digest, now)

    def test_04_actual_metadata_full_prepare_only_in_temp_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            choices, digest, plan_sha = freeze_fixture(root)
            actual = copy.deepcopy(self.actual[1:])
            # Deepcopy metadata; the reviewed base module is intentionally reused.
            bundle = (self.actual[0], *actual)
            with patch.object(p, "PLAN_SHA", plan_sha), patch.object(p, "inventory", return_value=bundle):
                result = p.prepare(root, choices, digest)
            out = root / f"outputs/{p.PROTOCOL}/panels"
            self.assertEqual(len(list(out.iterdir())), 13)
            self.assertEqual(result["frozen_choices"]["sha256"], digest)
            self.assertEqual([b["seed"] for b in result["batches"]], p.SEEDS)
            self.assertTrue(result["shared_across_all_pooled_candidates"])
            self.assertFalse(result["tasks_created"])
            self.assertEqual(result["environment_transitions"], 0)
            self.assertLessEqual(p.timestamp(result["frozen_choices"]["frozen_utc"]), p.timestamp(result["prepared_utc"]))
            keys = set()
            for batch in result["batches"]:
                self.assertEqual(p.sha(batch["source_panel_path"]), batch["source_panel_sha256"])
                self.assertEqual(p.sha(batch["local_panel_path"]), batch["local_panel_sha256"])
                self.assertEqual(p.sha(batch["local_manifest_path"]), batch["local_manifest_sha256"])
                local, source = p.read(batch["local_panel_path"]), p.read(batch["source_panel_path"])
                for lane, row in enumerate(batch["layout"]):
                    keys.add((row["scene"], row["init"]))
                    self.assertEqual((row["batch"], row["lane"], row["evaluation_seed"]),
                                     (batch["batch"], lane, p.SEEDS[batch["batch"]]))
                    self.assertEqual(row["build_index"], self.actual[-1][row["scene"]])
                    self.assertEqual(row["task_plan_index"], 0)
                    self.assertEqual(row["native_open_uid"], local["plans"][lane]["subtasks"][0]["uid"])
                    self.assertEqual(len(source["plans"][lane]["subtasks"]), 8)
                    self.assertEqual([x["type"] for x in local["plans"][lane]["subtasks"]], ["open", "pick"])
            self.assertEqual(len(keys), 64)

    def test_05_wp9_manifest_and_referenced_panel_tamper_fail(self):
        original = p.sha
        for relative in (p.WP9_REL, "outputs/wp9_prospective_val_20261207_v1/panels/local_batch_0.json"):
            target = ROOT / relative
            def wrong(path):
                return "0" * 64 if Path(path) == target else original(path)
            with patch.object(p, "sha", side_effect=wrong):
                with self.assertRaisesRegex(ValueError, "WP9"):
                    p.inventory(ROOT)

    def test_06_historical_rng_collision_refused_without_outcomes(self):
        base = self.actual[0]
        original = base.inventory
        def collide(root):
            inv, source, lookup, available, builds = original(root)
            inv["existing_effective_evaluation_seeds"].append(p.SEEDS[0])
            return inv, source, lookup, available, builds
        with patch.object(p, "base_module", return_value=base), patch.object(base, "inventory", side_effect=collide):
            with self.assertRaisesRegex(ValueError, "RNG seed already used"):
                p.inventory(ROOT)

    def test_07_existing_output_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            choices, digest, plan_sha = freeze_fixture(root)
            output = root / f"outputs/{p.PROTOCOL}/panels"
            output.mkdir()
            marker = output / "old.json"
            marker.write_text("preserve")
            before = marker.read_bytes()
            with patch.object(p, "PLAN_SHA", plan_sha), patch.object(p, "inventory", return_value=self.actual):
                with self.assertRaisesRegex(ValueError, "existing panel"):
                    p.prepare(root, choices, digest)
            self.assertEqual(marker.read_bytes(), before)

    def test_08_source_stdlib_and_no_outcome_namespace(self):
        tree = ast.parse((HERE / "val_panels.py").read_text())
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(x.name.split(".")[0] for x in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module.split(".")[0])
        self.assertTrue(set(imported) <= {"__future__", "argparse", "datetime", "hashlib", "importlib", "json", "collections", "pathlib"})
        self.assertFalse({"torch", "gymnasium", "sapien", "mani_skill", "mshab"} & set(sys.modules))


if __name__ == "__main__":
    unittest.main(verbosity=2)
