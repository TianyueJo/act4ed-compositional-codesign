"""Bounded action-only CPU checks; no environments, policies, GPU, or outcomes."""
import ast
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
module_spec = importlib.util.spec_from_file_location("wp10_action_dial", HERE / "action_dial.py")
d = importlib.util.module_from_spec(module_spec)
sys.modules[module_spec.name] = d
module_spec.loader.exec_module(d)


def cfg(module="open", kind="scale", value=1.0):
    cid = d.candidate_id(module, kind, value)
    return cid, {"kind": kind, "value": float(value)}


def instance(kind="scale", value=1.0, stages=1, **kwargs):
    cid, config = cfg(kind=kind, value=value)
    return d.StageActionDial([cid] * stages, {cid: config}, -np.ones(13), np.ones(13), **kwargs)


def native_mask_action(action, torso=False, base=False):
    """Execute actual frozen FetchActionWrapper.action AST without importing gym."""
    fp = ROOT / "work/source_v1/mshab/envs/wrappers/action.py"
    tree = ast.parse(fp.read_text())
    node = next(n for cls in tree.body if isinstance(cls, ast.ClassDef)
                for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "action")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(fp), "exec"), namespace)
    obj = types.SimpleNamespace(_stationary_head=True, _stationary_torso=torso, _stationary_base=base)
    return namespace["action"](obj, action.copy())


class ActionDialTests(unittest.TestCase):
    def test_01_identity_exact_for_bounded_masked_actions_both_dtypes(self):
        for dtype in (np.float32, np.float64):
            raw = np.random.default_rng(501).uniform(-1, 1, size=(16, 13)).astype(dtype)
            raw[:, d.HEAD] = 0
            raw[0, 0] = -0.0
            before = raw.tobytes()
            out = instance().transform(raw, np.zeros(16, dtype=np.int64))
            self.assertEqual(out.tobytes(), before)
            self.assertEqual(raw.tobytes(), before)
            self.assertIsNot(out, raw)

    def test_02_scale_motion_and_protected_dimensions(self):
        raw = np.full((2, 13), 0.4, dtype=np.float32)
        raw[:, 7] = [-1.7, .9]  # Gripper command itself is unchanged even outside bounds.
        out = instance(value=.6).transform(raw, [0, 0])
        np.testing.assert_array_equal(out[:, d.HEAD], 0)
        np.testing.assert_array_equal(out[:, 7], raw[:, 7])
        np.testing.assert_array_equal(out[:, d.ARM + d.TORSO + d.BASE], raw[:, d.ARM + d.TORSO + d.BASE] * .6)
        fixed = instance(value=.6, stationary_torso=True, stationary_base=True).transform(raw, [0, 0])
        np.testing.assert_array_equal(fixed[:, d.HEAD + d.TORSO + d.BASE], 0)
        np.testing.assert_array_equal(fixed[:, 7], raw[:, 7])

    def test_03_clip_actual_bounds_motion_only(self):
        cid, config = cfg(value=1.25)
        low, high = -np.linspace(.1, 1.3, 13), np.linspace(.2, 1.4, 13)
        model = d.StageActionDial([cid], {cid: config}, low, high)
        raw = np.array([[10 if i % 2 else -10 for i in range(13)]], dtype=np.float64)
        out = model.transform(raw, [0])
        np.testing.assert_array_equal(out[:, model.motion],
                                      np.clip(raw[:, model.motion] * 1.25, low[list(model.motion)], high[list(model.motion)]))
        np.testing.assert_array_equal(out[:, d.HEAD], 0)
        self.assertEqual(out[0, 7], raw[0, 7])

    def test_04_stage_local_smoothing_and_inactive_clear(self):
        model = instance(kind="smooth", value=.5, stages=2)
        raw = np.ones((2, 13), dtype=np.float64)
        a = model.transform(raw, [0, 0])
        b = model.transform(raw, [0, 0])
        c = model.transform(raw, [1, 0])
        self.assertEqual((a[0, 0], b[0, 0], c[0, 0], c[1, 0]), (.5, .75, .5, .875))
        self.assertTrue(np.array_equal(c[:, 7], raw[:, 7]))
        inactive = model.transform(raw, [99, 0], [False, True])
        np.testing.assert_array_equal(inactive[0], 0)
        restarted = model.transform(raw, [1, 0])
        self.assertEqual(restarted[0, 0], .5)
        model.reset(np.array([False, True]))
        again = model.transform(raw, [1, 0])
        self.assertEqual((again[0, 0], again[1, 0]), (.75, .5))
        model.reset()
        self.assertEqual(model.transform(raw, [1, 0])[0, 0], .5)

    def test_05_raw_control_bypass_and_effective_native_identity(self):
        raw = np.random.default_rng(601).normal(0, 2, size=(16, 13)).astype(np.float32)
        model = d.StageActionDial(["open_original_raw_control"], {"open_original_raw_control": None},
                                 -np.ones(13), np.ones(13))
        np.testing.assert_array_equal(model.transform(raw, [0] * 16), raw)
        # All original subcontrollers normalize and clip, and native wrapper masks head.
        expected = np.clip(native_mask_action(raw), -1, 1)
        effective = np.clip(native_mask_action(instance().transform(raw, [0] * 16)), -1, 1)
        np.testing.assert_array_equal(effective, expected)
        self.assertTrue(np.any(raw[:, d.HEAD] != 0))  # Raw/head-zero equality is impossible in this case.

    def test_06_ids_roundtrip_and_actual_compose_catalogue(self):
        values = [(kind, value) for kind, value in (("scale", .6), ("scale", .8), ("scale", 1.0),
                                                   ("scale", 1.25), ("smooth", .5))]
        ids = {module: [d.candidate_id(module, k, v) for k, v in values] for module in ("open", "pick")}
        for module in ids:
            for cid in ids[module]:
                self.assertEqual(d.parse_candidate_id(cid).candidate_id, cid)
        choices = {module: ids[module][0] for module in ids}
        self.assertEqual(d.parse_combination_id(d.combination_id(choices)), choices)
        self.assertEqual(d.candidate_id("open", "scale", 1), "open_original__scale1.0")
        fp = ROOT / "work/source_v1/codesign_hab/compose.py"
        spec = importlib.util.spec_from_file_location("wp10_actual_compose", fp)
        compose = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = compose
        spec.loader.exec_module(compose)
        with tempfile.TemporaryDirectory() as folder:
            catalogue = Path(folder) / "catalogue.json"
            catalogue.write_text(json.dumps({"modules": [{"module_id": module,
                "candidates": [{"candidate_id": cid, "variant": "original_dial"} for cid in ids[module]]}
                for module in ids]}))
            loaded = compose.load_catalog(catalogue)
            self.assertEqual(len(loaded["combinations"]), 25)
            self.assertIn(d.combination_id(choices), loaded["combinations"])

    def test_07_config_validation_shape_dtype_and_bad_ids(self):
        for value in ("open_original__scale1", "open_original__scale01.0", "open_original__scale1e0",
                      "open_original__smooth1.0", "open_original__scale0.0", "open_original__scalenan"):
            with self.assertRaises(ValueError):
                d.parse_candidate_id(value)
        for kind, value in (("scale", -1), ("smooth", 1), ("scale", float("nan")), ("scale", True)):
            with self.assertRaises(ValueError):
                d.candidate_id("open", kind, value)
        cid, config = cfg(value=.6)
        with self.assertRaisesRegex(ValueError, "disagree"):
            d.StageActionDial([cid], {cid: {**config, "value": .8}}, -np.ones(13), np.ones(13))
        model = instance()
        raw = np.zeros((2, 13), dtype=np.float32)
        for stage, mask in (([0.0, 0.0], None), ([0, 0], [1, 1]), ([0, 1], None)):
            with self.assertRaises(ValueError):
                model.transform(raw, stage, mask)
        with self.assertRaises(ValueError):
            model.transform(np.full((2, 13), np.nan, dtype=np.float32), [0, 0])
        model.transform(raw, [0, 0])
        with self.assertRaisesRegex(ValueError, "changed without"):
            model.transform(raw.astype(np.float64), [0, 0])

    def test_08_runtime_layout_metadata_guard(self):
        action_space = types.SimpleNamespace(shape=(13,), low=-np.ones(13), high=np.ones(13))
        result = d.validate_runtime_layout(types.SimpleNamespace(action_mapping=d.MAPPING), action_space)
        self.assertEqual(result["action_mapping"]["gripper"], [7, 8])
        for mapping in ({**d.MAPPING, "base": (11, 14)}, dict(reversed(list(d.MAPPING.items())))):
            with self.assertRaisesRegex(ValueError, "mapping/order"):
                d.validate_runtime_layout(types.SimpleNamespace(action_mapping=mapping), action_space)
        action_space.high[12] = 3.14
        with self.assertRaisesRegex(ValueError, "normalized"):
            d.validate_runtime_layout(types.SimpleNamespace(action_mapping=d.MAPPING), action_space)

    def test_09_torch_cpu_dtype_device_and_numpy_agree(self):
        import torch
        for kind, value in (("scale", 1.0), ("scale", 1.25), ("smooth", .5)):
            for dtype in (np.float32, np.float64):
                raw = np.random.default_rng(902).uniform(-1, 1, size=(16, 13)).astype(dtype)
                raw[:, d.HEAD] = 0
                original = raw.tobytes()
                np_model, torch_model = instance(kind, value, stages=2), instance(kind, value, stages=2)
                tensor = torch.tensor(raw, device="cpu")
                for stage in ([0]*16, [0]*16, [1]*8 + [0]*8):
                    actual = torch_model.transform(tensor, torch.tensor(stage, device="cpu"))
                    expected = np_model.transform(raw, stage)
                    self.assertEqual(actual.dtype, tensor.dtype)
                    self.assertEqual(actual.device.type, "cpu")
                    np.testing.assert_array_equal(actual.numpy(), expected)
                self.assertEqual(raw.tobytes(), original)
                np.testing.assert_array_equal(tensor.numpy(), raw)

    def test_10_real_source_layout_and_minimal_spec_entry(self):
        fp = ROOT / "work/ManiSkill/mani_skill/agents/robots/fetch/fetch.py"
        tree = ast.parse(fp.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Fetch")
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        fields = {}
        for node in ast.walk(init):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute):
                if node.targets[0].attr in ("arm_joint_names", "body_joint_names", "base_joint_names", "gripper_joint_names"):
                    fields[node.targets[0].attr] = ast.literal_eval(node.value)
        self.assertEqual(len(fields["arm_joint_names"]), 7)
        self.assertEqual(fields["body_joint_names"], ["head_pan_joint", "head_tilt_joint", "torso_lift_joint"])
        controller = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_controller_configs")
        named = next(n.value for n in ast.walk(controller) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "controller_configs" for t in n.targets))
        delta = next(x.value for x in named.keywords if x.arg == "pd_joint_delta_pos")
        self.assertEqual([x.arg for x in delta.keywords], ["arm", "gripper", "body", "base"])
        a, ac = cfg("open", "smooth", .5)
        b, bc = cfg("pick", "scale", 1.25)
        spec = {"mode": "chain", "policies": {a: {"action_dial": ac}, b: {"action_dial": bc}}}
        model = d.from_spec(spec, {"choices": {"open": a, "pick": b}}, ["open", "pick"],
                            -np.ones(13), np.ones(13))
        raw = np.full((2, 13), .4, dtype=np.float32)
        out = model.transform(raw, [0, 1])
        self.assertAlmostEqual(out[0, 0], .2)
        self.assertAlmostEqual(out[1, 0], .5)
        self.assertFalse({"gymnasium", "sapien", "mani_skill", "mshab"} & set(sys.modules))


if __name__ == "__main__":
    unittest.main(verbosity=2)
