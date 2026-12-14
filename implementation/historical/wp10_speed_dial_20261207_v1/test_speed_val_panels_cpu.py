"""Future speed VAL metadata tests, all prepared panels are temporary fixtures."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("wp10_speed_val_panels", HERE / "val_panels.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def synthetic_previous_manifest(root, relative, base, selected, lookup, builds, source_sha):
    out = (root / relative).parent
    batches = []
    for b in range(4):
        group = selected[b*16:(b+1)*16]
        src = {"dataset": "ReplicaCADSetTableVal", "plans": [base.bowl_prefix(x) for _, x in group]}
        loc = {"dataset": "ReplicaCADSetTableVal", "plans": [base.localize(x, lookup) for _, x in group]}
        layout = [dict(scene=x["build_config_name"], init=x["init_config_name"], batch=b, lane=i,
                       native_open_uid=loc["plans"][i]["subtasks"][0]["uid"])
                  for i, (_, x) in enumerate(group)]
        sp, lp, mp = out/f"source_batch_{b}.json", out/f"local_batch_{b}.json", out/f"local_batch_{b}.manifest.json"
        p.write_new(sp, src);p.write_new(lp, loc);p.write_new(mp, {"panel_sha256": p.sha(lp)})
        batches.append(dict(batch=b,source_panel_path=str(sp),source_panel_sha256=p.sha(sp),
                            local_panel_path=str(lp),local_panel_sha256=p.sha(lp),
                            local_manifest_path=str(mp),local_manifest_sha256=p.sha(mp),layout=layout))
    path = root/relative
    p.write_new(path, {"selected_configurations":64,"source_sha256":source_sha,"batches":batches})
    return path,p.sha(path)


def freeze_fixture(root):
    p4 = root/f"outputs/{p.PROTOCOL}/PLAN_P4.json"
    p.write_new(p4,{"created_utc":"2026-12-07T00:00:00+00:00"})
    choice=root/f"outputs/{p.PROTOCOL}/FROZEN_CHOICES.json"
    p.write_new(choice,{"plan_p4_sha256":p.sha(p4),"frozen_utc":"2026-12-07T01:00:00+00:00"})
    return choice,p.sha(choice),p.sha(p4)


class FutureSpeedPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=p._base(ROOT)
        cls.actual=cls.base.inventory(ROOT)
        wp9=p.read(ROOT/p.WP9_REL)
        cls.wp9keys={(x["scene"],x["init"])for b in wp9["batches"]for x in b["layout"]}
        available=cls.actual[3]
        cls.wp9=[r for r in available if cls.base.key(r[1])in cls.wp9keys]
        cls.afterwp9=[r for r in available if cls.base.key(r[1])not in cls.wp9keys]
        cls.pooled=cls.base.choose(cls.afterwp9,64,"synthetic-previous-pooled64")

    def make_previous(self,root,overlap=False):
        wp9,ws=synthetic_previous_manifest(root,p.WP9_REL,self.base,self.wp9,self.actual[2],self.actual[4],p.BASE_SHA)
        pooled,ps=synthetic_previous_manifest(root,p.POOLED_REL,self.base,self.wp9 if overlap else self.pooled,
                                            self.actual[2],self.actual[4],p.POOLED_SOURCE_SHA)
        return pooled,ps,ws

    def patched_inventory(self,root,pooled,ps,ws):
        actual=copy.deepcopy(self.actual)
        with patch.object(p,"_base",return_value=self.base),patch.object(p,"WP9_SHA",ws),\
             patch.object(self.base,"inventory",return_value=actual):
            return p.inventory(root,pooled,ps)

    def test01_reuses_real_metadata_without_environment(self):
        self.assertEqual(len(self.actual[3]),808)
        self.assertEqual(len(self.wp9),64)
        self.assertEqual(len(self.afterwp9),744)
        self.assertFalse(p.inspect(ROOT)["actual_prepare_executed"])

    def test02_680_full_exclusion_and_scene_balanced_new64(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);pooled,ps,ws=self.make_previous(root)
            base,inv,source,lookup,available,builds=self.patched_inventory(root,pooled,ps,ws)
            self.assertEqual(inv["remaining_VAL_configurations"],680)
            self.assertEqual(len(inv["exclusions"]),336)  # 320 VAL plus16 TRAIN configurations.
            self.assertEqual(inv["total_excluded_VAL_configurations"],320)
            selected=base.choose(available,64,p.SALT)
            excluded={(r["scene"],r["init"])for r in inv["exclusions"]}
            self.assertFalse({base.key(x)for _,x in selected}&excluded)
            self.assertEqual(len({base.key(x)[0]for _,x in selected}),21)
            self.assertEqual([len({base.key(x)[0]for _,x in selected[b*16:(b+1)*16]})for b in range(4)],[16]*4)

    def test03_p4_choices_gate_precedes_any_panel_write(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);choice=root/f"outputs/{p.PROTOCOL}/FROZEN_CHOICES.json"
            with patch.object(p,"inventory")as inventory:
                with self.assertRaises(FileNotFoundError):
                    p.prepare(root,choice,"a"*64,plan_p4_sha256="b"*64,
                              wp10a_manifest_path=root/p.POOLED_REL,wp10a_manifest_sha256="c"*64)
                inventory.assert_not_called()
            self.assertFalse((root/"outputs").exists())

    def test04_full_future_prepare_temp_only_shared103_to106k(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);pooled,ps,ws=self.make_previous(root)
            bundle=self.patched_inventory(root,pooled,ps,ws)
            choice,cs,p4s=freeze_fixture(root)
            with patch.object(p,"inventory",return_value=bundle):
                result=p.prepare(root,choice,cs,plan_p4_sha256=p4s,wp10a_manifest_path=pooled,wp10a_manifest_sha256=ps)
                with self.assertRaisesRegex(ValueError,"existing"):
                    p.prepare(root,choice,cs,plan_p4_sha256=p4s,wp10a_manifest_path=pooled,wp10a_manifest_sha256=ps)
            out=root/f"outputs/{p.PROTOCOL}/panels"
            self.assertEqual(len(list(out.iterdir())),13)
            self.assertEqual([b["seed"]for b in result["batches"]],[103000,104000,105000,106000])
            self.assertEqual(result["frozen_choices"]["sha256"],cs)
            self.assertEqual(result["selected_configurations"],64)
            for b in result["batches"]:
                self.assertEqual(p.sha(b["local_panel_path"]),b["local_panel_sha256"])
                self.assertEqual(p.sha(b["source_panel_path"]),b["source_panel_sha256"])
                for row in b["layout"]:
                    self.assertEqual(row["build_index"],self.actual[4][row["scene"]])
                    self.assertEqual(row["task_plan_index"],0)
                    self.assertEqual(row["evaluation_seed"],b["seed"])

    def test05_previous_manifest_tamper_and_overlap_refused(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);pooled,ps,ws=self.make_previous(root,overlap=True)
            with self.assertRaisesRegex(ValueError,"overlap"):
                self.patched_inventory(root,pooled,ps,ws)
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);pooled,ps,ws=self.make_previous(root)
            with self.assertRaisesRegex(ValueError,"SHA differs"):
                self.patched_inventory(root,pooled,"0"*64,ws)

    def test06_rng_and_p4_binding_failure_not_filled(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);pooled,ps,ws=self.make_previous(root)
            actual=copy.deepcopy(self.actual);actual[0]["existing_effective_evaluation_seeds"].append(103000)
            with patch.object(p,"_base",return_value=self.base),patch.object(p,"WP9_SHA",ws),\
                 patch.object(self.base,"inventory",return_value=actual):
                with self.assertRaisesRegex(ValueError,"RNG already used"):
                    p.inventory(root,pooled,ps)
            choice,cs,p4s=freeze_fixture(root)
            with self.assertRaisesRegex(ValueError,"SHA differs"):
                p.choices_gate(root,choice,"0"*64,p4s)
            data=p.read(choice);data["plan_p4_sha256"]="0"*64;choice.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"P4 binding"):
                p.choices_gate(root,choice,p.sha(choice),p4s)


if __name__=="__main__":unittest.main(verbosity=2)
