"""Small CPU/metadata-only tests; no outcome reads or simulator imports."""
import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("prospective_panels", HERE / "panels.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
ROOT = HERE.parents[1]


def fixture(count=100, scenes=21):
    plans, native = [], []
    for i in range(count):
        scene, init = f"scene{i % scenes}", f"val/set_table/episode_{i}.json"
        art = dict(zip(p.ART, ["kitchen_counter", "counter0", 7, 5]))
        op = {**art, "type": "open", "uid": f"seq-{i}-open",
              "composite_subtask_uids": [f"seq-{i}-open"], "obj_id": "024_bowl-1",
              "articulation_relative_handle_pos": [0.26, 0.0, 0.0]}
        pk = {"type": "pick", "uid": f"seq-{i}-pick", "obj_id": "024_bowl-1",
              "articulation_config": art}
        tasks = [{"type": t, "uid": f"seq-{i}-{j}"} for j, t in enumerate(p.STAGES)]
        tasks[1], tasks[3] = op, pk
        tasks[7]["remove_obj_id"] = None
        plans.append({"build_config_name": scene, "init_config_name": init, "subtasks": tasks})
        nt = copy.deepcopy(op)
        nt["uid"], nt["composite_subtask_uids"] = f"native-{i}", [f"native-{i}"]
        native.append({"build_config_name": scene, "init_config_name": init, "subtasks": [nt]})
    source = {"dataset": "ReplicaCADSetTableVal", "plans": plans}
    return source, p.native_lookup({"plans": native})


class PanelsTests(unittest.TestCase):
    def test_01_actual_inventory_pins_counts_no_outcome_reads(self):
        original = p.read_json
        read_paths = []
        def guarded(path):
            path = Path(path)
            self.assertEqual(path.suffix, ".json")
            self.assertNotIn(path.name, ("RESULTS.json", "RESULT.json", "OUTCOME.json"))
            read_paths.append(path)
            return original(path)
        with patch.object(p, "read_json", side_effect=guarded):
            inv, source, lookup, available, build = p.inventory(ROOT)
        self.assertEqual((inv["source_pool_size"], inv["excluded_VAL_configurations"],
                          inv["excluded_TRAIN_configurations"], inv["remaining_VAL_configurations"]),
                         (1000, 192, 16, 808))
        self.assertEqual(inv["remaining_scene_count"], 21)
        self.assertEqual(len(inv["exclusions"]), 208)
        self.assertEqual(len(lookup), 1000)
        self.assertFalse(inv["outcomes_read"])
        self.assertTrue(read_paths)
        # Native global scene indices are not the ordinal position of our lane.
        chosen = p.choose(available)
        self.assertTrue(any(build[x["build_config_name"]] != i for i, (_, x) in enumerate(chosen[:16])))

    def test_02_selection_unused_balanced_deterministic(self):
        src, _ = fixture(200)
        excluded = {p.key(x) for x in src["plans"][:64]}
        available = [(i, x) for i, x in enumerate(src["plans"]) if p.key(x) not in excluded]
        a = p.choose(available)
        b = p.choose(list(reversed(available)))
        self.assertEqual(a, b)
        self.assertEqual(len({p.key(x) for _, x in a}), 64)
        self.assertFalse({p.key(x) for _, x in a} & excluded)
        self.assertEqual(len({p.key(x)[0] for _, x in a}), 21)
        counts = p.Counter(p.key(x)[0] for _, x in a)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertEqual([len({p.key(x)[0] for _, x in a[b*16:(b+1)*16]}) for b in range(4)], [16]*4)

    def test_03_native_identity_exact_pick_preserved_missing_ambiguous_refused(self):
        src, lookup = fixture()
        local = p.localize(src["plans"][0], lookup)
        self.assertEqual(local["subtasks"][0]["uid"], "native-0")
        self.assertEqual(local["subtasks"][0]["composite_subtask_uids"], ["native-0"])
        self.assertEqual(local["subtasks"][1], src["plans"][0]["subtasks"][3])
        altered = copy.deepcopy(lookup)
        altered[p.key(src["plans"][0])]["subtasks"][0]["articulation_relative_handle_pos"][0] += .01
        with self.assertRaisesRegex(ValueError, "physical descriptor"):
            p.localize(src["plans"][0], altered)
        with self.assertRaisesRegex(ValueError, "Missing native"):
            p.localize(src["plans"][0], {})
        nt = list(lookup.values())
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            p.native_lookup({"plans": nt + [nt[0]]})

    def test_04_insufficient_pool_and_unsafe_chain_refused(self):
        src, _ = fixture(63)
        with self.assertRaisesRegex(ValueError, "need 64"):
            p.choose(list(enumerate(src["plans"])))
        bad = copy.deepcopy(src["plans"][0])
        bad["subtasks"][7]["remove_obj_id"] = "024_bowl-1"
        with self.assertRaisesRegex(ValueError, "retain bowl"):
            p.bowl_prefix(bad)
        bad = copy.deepcopy(src["plans"][0])
        bad["subtasks"][3]["articulation_config"]["articulation_handle_link_idx"] = 1
        with self.assertRaisesRegex(ValueError, "articulation mismatch"):
            p.bowl_prefix(bad)

    def test_05_full_prepare_real_files_layout_shared_seeds_exclusive(self):
        src, lookup = fixture()
        inv = {"existing_effective_evaluation_seeds": [], "input_sha256": {},
               "outcomes_read": False, "environment_imports": False, "remaining_VAL_configurations": 100}
        native_build_map = {f"scene{i}": 70 + i for i in range(21)}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def fake(_):
                return inv, src, lookup, list(enumerate(src["plans"])), native_build_map
            with patch.object(p, "inventory", side_effect=fake):
                manifest = p.prepare(root)
                with self.assertRaisesRegex(ValueError, "existing panel"):
                    p.prepare(root)
            out = root / f"outputs/{p.PROTOCOL}/panels"
            self.assertEqual(len(list(out.iterdir())), 13)
            self.assertEqual(manifest["shared_across_study_seeds"], [7000, 7001])
            self.assertEqual([b["seed"] for b in manifest["batches"]], [p.BASE_SEED + 1000*i for i in range(4)])
            for batch in manifest["batches"]:
                self.assertEqual(p.sha(batch["local_panel_path"]), batch["local_panel_sha256"])
                self.assertEqual(p.sha(batch["source_panel_path"]), batch["source_panel_sha256"])
                local = p.read_json(batch["local_panel_path"])
                for lane, row in enumerate(batch["layout"]):
                    self.assertEqual(row["lane"], lane)
                    self.assertEqual(row["batch"], batch["batch"])
                    self.assertEqual(row["evaluation_seed"], batch["seed"])
                    self.assertEqual(row["build_index"], native_build_map[row["scene"]])
                    self.assertEqual(row["task_plan_index"], 0)
                    self.assertEqual(local["plans"][lane]["subtasks"][0]["uid"], row["native_open_uid"])

    def test_06_effective_rng_collision_and_sha_tamper_refused(self):
        src, lookup = fixture()
        inv = {"existing_effective_evaluation_seeds": [p.BASE_SEED + 1000]}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(p, "inventory", return_value=(inv, src, lookup, list(enumerate(src["plans"])), {})):
                with self.assertRaisesRegex(ValueError, "RNG collides"):
                    p.prepare(root)
            self.assertFalse((root / "outputs").exists())
            path = root / "a.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                p.checked(root, "a.json", "0" * 64, {})
            specs = root / "outputs/pipeline/a/specs"
            specs.mkdir(parents=True)
            (specs / "a.json").write_text(json.dumps({"seed": p.BASE_SEED - 1, "repeats": 2}))
            (specs / "a.raw_plan.json").write_text("this is intentionally not parsed")
            records, seeds = p.used_rng_metadata(root, {})
            self.assertEqual(seeds, {p.BASE_SEED - 1, p.BASE_SEED})
            self.assertEqual(len(records), 1)

    def test_07_scene_init_is_joint_identity_path_escape_refused(self):
        self.assertNotEqual(p.key({"build_config_name": "s1", "init_config_name": "same"}),
                            p.key({"build_config_name": "s2", "init_config_name": "same"}))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(ValueError, "escapes"):
                p.root_path(root, "../outside.json")
            output = root / "frozen.json"
            p._write_new(output, {"a": 1})
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                p._write_new(output, {"a": 2})
            self.assertEqual(output.read_bytes(), before)

    def test_08_standard_library_only_import(self):
        import ast
        tree = ast.parse((HERE / "panels.py").read_text())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(x.name.split(".")[0] for x in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module.split(".")[0])
        self.assertTrue(set(imports) <= {"__future__", "argparse", "copy", "datetime", "hashlib", "json", "collections", "pathlib"})
        self.assertFalse({"torch", "sapien", "mani_skill", "mshab", "gymnasium"} & set(sys.modules))


if __name__ == "__main__":
    unittest.main(verbosity=2)
