"""Synthetic metadata tests only: no actual panel prepare or outcome reads."""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import copy
import datetime as dt
import importlib.util
import json
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
m = load("wp11_panel_cpu", HERE / "panel_builder.py")
base = load("wp11_old_metadata_functions", HERE.parents[1] / m.BASE_REL)

def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))

def fixture(root):
    plans, lookup = [], {}
    for i in range(210):
        op = dict(type="open", obj_id="024_bowl-0", articulation_type="kitchen_counter",
                  articulation_id="counter-0", articulation_handle_link_idx=0,
                  articulation_handle_active_joint_idx=0, relative_handle_pos=[0, 0, 0], uid=f"open-{i}")
        art = {k: op[k] for k in base.ART}
        p = dict(build_config_name=f"scene{i % 21}", init_config_name=f"val/set_table/episode_{i}.json",
                 subtasks=[dict(type="navigate"), op, dict(type="navigate"),
                           dict(type="pick", obj_id="024_bowl-0", articulation_config=art),
                           dict(type="navigate"), dict(type="place"), dict(type="navigate"),
                           dict(type="close", remove_obj_id=None)])
        plans.append(p); lookup[base.key(p)] = {**p, "subtasks": [copy.deepcopy(op)]}
    source = dict(dataset="ReplicaCADSetTableVal", plans=plans)
    put(root / "source.json", source)
    put(root / "outputs/old/panels/prior.json", {"plans": plans[:10]})
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    remote = dict(host="wulab2", generated_utc=now, VAL_outcomes_read=False, metadata=[dict(
        path="outputs/remote_only/panels/prior.json", sha256="1" * 64, bytes=1,
        selected_config_keys=[list(base.key(p)) for p in plans[10:20]], seeds=[999])])
    rp = root / "metadata/W2.json"; put(rp, remote)
    plan = root / f"outputs/{m.PROTOCOL}/PLAN.json"
    put(plan, dict(created_utc=now, panel_spec=m.PANEL_SPEC))
    fake = SimpleNamespace(SOURCE="source.json", BANK="bank.pt", NATIVE="native.json",
        EXPECTED={"bank.pt": "b" * 64, "native.json": "n" * 64}, key=base.key, root_path=base.root_path,
        choose=base.choose, bowl_prefix=base.bowl_prefix, localize=base.localize,
        inventory=lambda _: (dict(exclusions=[], existing_effective_evaluation_seeds=[], input_sha256={}),
            source, lookup, list(enumerate(plans)), {f"scene{i}": i for i in range(21)}))
    return fake, plan, rp, plans


class Tests(unittest.TestCase):
    def test01_default_source_only_import_no_simulator(self):
        import ast
        tree = ast.parse((HERE / "panel_builder.py").read_text())
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        imports += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        self.assertFalse(any((x or "").split(".")[0] in {"torch", "gymnasium", "mani_skill", "sapien", "subprocess"} for x in imports))

    def test02_all144_new_smoke_excluded_main128_and_fixed_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); b, plan, rp, old = fixture(root)
            with mock.patch.object(m, "_base", return_value=b):
                result = m.prepare(root, plan, m.sha(plan), remote_history_path=rp, remote_history_sha256=m.sha(rp))
            self.assertEqual(len(result["main_batches"]), 8)
            self.assertEqual([x["seed"] for x in result["main_batches"]], m.MAIN_SEEDS)
            self.assertEqual(result["smoke_batch"]["seed"], 219000)
            main = [r for batch in result["main_batches"] for r in batch["layout"]]
            smoke = result["smoke_batch"]["layout"]
            keys = lambda rows: {(r["scene"], r["episode_file"]) for r in rows}
            self.assertEqual((len(main), len(smoke), len(keys(main)), len(keys(smoke))), (128, 16, 128, 16))
            self.assertFalse(keys(main) & keys(smoke))
            self.assertFalse((keys(main) | keys(smoke)) & {base.key(p) for p in old[:20]})
            self.assertEqual(len({r["scene"] for r in main}), 21)
            self.assertEqual(len(list((root / f"outputs/{m.PROTOCOL}/panels").glob("*.json"))), 29)
            self.assertEqual(m.sha(result["freshness_path"]), result["freshness_sha256"])
            for batch in result["main_batches"] + [result["smoke_batch"]]:
                local = m.read(batch["local_panel_path"])
                self.assertEqual(len(local["plans"]), 16)
                for row, p in zip(batch["layout"], local["plans"]):
                    self.assertEqual(row["native_open_uid"], p["subtasks"][0]["uid"])
                    self.assertEqual(row["build_index"], int(row["scene"].removeprefix("scene")))

    def test03_missing_or_changed_PLAN_refuses_before_any_panel_write(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); b, plan, rp, _ = fixture(root)
            with mock.patch.object(m, "_base", return_value=b):
                with self.assertRaisesRegex(ValueError, "PLAN SHA"):
                    m.prepare(root, plan, "0" * 64, remote_history_path=rp, remote_history_sha256=m.sha(rp))
            self.assertFalse((plan.parent / "panels").exists())

    def test04_remote_only_episode_exclusion_independent_of_lane_seed_and_path_alias(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); b, _, rp, plans = fixture(root)
            alias = copy.deepcopy(plans[20]); alias["init_config_name"] = "/old/root/rearrange/val/set_table/episode_20.json"
            put(root / "outputs/old/panels/alias.json", {"plans": [alias], "lane": 77, "seed": 888})
            with mock.patch.object(m, "_base", return_value=b):
                inv, _, _, _, available, _ = m.audit_history(root, rp, m.sha(rp))
            self.assertEqual(inv["excluded_VAL_configurations"], 21)
            self.assertNotIn(base.key(plans[20]), {base.key(p) for _, p in available})
            self.assertEqual(inv["remaining_VAL_configurations"], 189)

    def test05_main_and_smoke_seed_collision_refuse_without_shift(self):
        for collision in (211000, 219000):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td); b, plan, rp, _ = fixture(root)
                put(root / "outputs/pipeline/old/specs/old.json", dict(seed=collision, repeats=1))
                with mock.patch.object(m, "_base", return_value=b):
                    with self.assertRaisesRegex(ValueError, "seed collision"):
                        m.prepare(root, plan, m.sha(plan), remote_history_path=rp, remote_history_sha256=m.sha(rp))
                self.assertFalse((plan.parent / "panels").exists())

    def test06_remote_snapshot_tamper_and_old_snapshot_refuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); b, plan, rp, _ = fixture(root); digest = m.sha(rp)
            value = m.read(rp); value["generated_utc"] = "2000-01-01T00:00:00+00:00"; put(rp, value)
            with mock.patch.object(m, "_base", return_value=b):
                with self.assertRaisesRegex(ValueError, "W2 history SHA"):
                    m.audit_history(root, rp, digest)
                with self.assertRaisesRegex(ValueError, "stale"):
                    m.audit_history(root, rp, m.sha(rp))

    def test07_results_and_CSV_never_read_even_if_malformed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); b, _, rp, _ = fixture(root)
            q = root / "outputs/pipeline/old/results/a/RESULTS.json"; q.parent.mkdir(parents=True); q.write_text("not JSON, must never be read")
            (q.parent / "episodes.csv").write_text("do not read")
            with mock.patch.object(m, "_base", return_value=b):
                snap = m.collect_host_metadata(root, "wulab1")
            self.assertTrue(all("/results/" not in x["path"] and not x["path"].endswith(".csv") for x in snap["metadata"]))

    def test08_existing_output_unchanged_and_invalid_frozen_panel_spec_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); b, plan, rp, _ = fixture(root); out = plan.parent / "panels"; out.mkdir(); keep = out / "keep"; keep.write_text("unchanged")
            with mock.patch.object(m, "_base", return_value=b):
                with self.assertRaisesRegex(ValueError, "nonempty"):
                    m.prepare(root, plan, m.sha(plan), remote_history_path=rp, remote_history_sha256=m.sha(rp))
                value = m.read(plan); value["panel_spec"] = {**m.PANEL_SPEC, "smoke_initializations": 1}; put(plan, value)
                with self.assertRaisesRegex(ValueError, "panel_spec"):
                    m.prepare(root, plan, m.sha(plan), remote_history_path=rp, remote_history_sha256=m.sha(rp))
            self.assertEqual(keep.read_text(), "unchanged")

    def test09_current_source_metadata_is_not_prior_execution(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); b, _, rp, _ = fixture(root)
            put(root / f"work/{m.PROTOCOL}/PANEL_BUILDER_SOURCE_MANIFEST.json",
                dict(proposed_main_seeds=m.MAIN_SEEDS, proposed_smoke_seed=m.SMOKE_SEED))
            with mock.patch.object(m, "_base", return_value=b):
                audit, *_ = m.audit_history(root, rp, m.sha(rp))
            self.assertEqual(audit["proposed_seed_collisions"], [])
            self.assertFalse(any(x["path"].startswith(f"work/{m.PROTOCOL}/") for x in audit["W1_history"]["metadata"]))


if __name__ == "__main__":
    unittest.main()
