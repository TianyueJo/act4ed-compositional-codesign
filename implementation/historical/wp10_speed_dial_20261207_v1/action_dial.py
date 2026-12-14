"""WP10 action-only candidates for the pinned 13-D Fetch controller.

No environment/simulator imports and no policy-weight changes. NumPy arrays and
Torch tensors are supported; Torch is imported lazily and preserves the input
device/dtype. Construct one StageActionDial per combination/repeat, after reset.
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import numpy as np

ACTION_DIM = 13
ARM = tuple(range(7))
GRIPPER = (7,)
HEAD = (8, 9)
TORSO = (10,)
BASE = (11, 12)  # ego-centric forward velocity and yaw velocity, not x/y deltas
MAPPING = {"arm": (0, 7), "gripper": (7, 8), "body": (8, 11), "base": (11, 13)}
MODULES = ("open", "pick", "place", "close", "navigate")
_ID = re.compile(r"^(open|pick|place|close|navigate)_original__(scale|smooth)([0-9]+(?:\.[0-9]+)?)$")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    require(not isinstance(value, bool), "Boolean dial parameter is invalid")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("Invalid dial parameter") from None
    require(number.is_finite(), "Nonfinite dial parameter")
    if number == 0:
        number = Decimal(0)
    text = format(number.normalize(), "f")
    if "." not in text:
        text += ".0"
    return text


@dataclass(frozen=True)
class DialSpec:
    module: str
    kind: str
    value: float

    def __post_init__(self):
        require(self.module in MODULES, "Unknown module")
        require(self.kind in ("scale", "smooth"), "Unknown dial kind")
        require(not isinstance(self.value, bool) and math.isfinite(float(self.value)), "Invalid dial parameter")
        require(float(self.value) > 0 if self.kind == "scale" else 0 <= float(self.value) < 1,
                "Scale must be positive; smoothing alpha must be in [0,1)")

    @property
    def candidate_id(self):
        return f"{self.module}_original__{self.kind}{_number(self.value)}"

    def config(self):
        return {"kind": self.kind, "value": float(self.value)}


def candidate_id(module, kind, value):
    require(not isinstance(value, bool), "Boolean dial parameter is invalid")
    return DialSpec(module, kind, float(value)).candidate_id


def parse_candidate_id(value):
    require(isinstance(value, str), "Candidate ID must be a string")
    match = _ID.fullmatch(value)
    require(match is not None, "Not a canonical WP10 dial candidate ID")
    module, kind, number = match.groups()
    result = DialSpec(module, kind, float(number))
    require(result.candidate_id == value, "Candidate ID must use canonical decimal spelling")
    return result


def combination_id(choices, module_order=("open", "pick")):
    require(set(choices) == set(module_order), "Combination module keys differ")
    for module in module_order:
        require(parse_candidate_id(choices[module]).module == module, "Candidate/module mismatch")
    return "|".join(choices[module] for module in module_order)


def parse_combination_id(value, module_order=("open", "pick")):
    pieces = value.split("|")
    require(len(pieces) == len(module_order), "Combination length differs")
    result = dict(zip(module_order, pieces))
    require(combination_id(result, module_order) == value, "Invalid combination ID")
    return result


def validate_runtime_layout(controller, action_space):
    """Duck-typed metadata check, called after environment creation by its owner.

    This performs no simulator operation. Static source evidence cannot replace
    this actual controller/action-space assertion on each executed child.
    """
    actual = {str(k): tuple(v) for k, v in controller.action_mapping.items()}
    require(actual == MAPPING and list(actual) == list(MAPPING), "Unexpected Fetch action mapping/order")
    require(tuple(action_space.shape) == (ACTION_DIM,), "Expected one 13-D action")
    low, high = np.asarray(action_space.low), np.asarray(action_space.high)
    require(np.array_equal(low, -np.ones(ACTION_DIM)) and np.array_equal(high, np.ones(ACTION_DIM)),
            "Pinned normalized controller must expose [-1,1]^13")
    return {"action_mapping": {k: list(v) for k, v in actual.items()},
            "shape": [ACTION_DIM], "low": low.tolist(), "high": high.tolist()}


class StageActionDial:
    """Scale/smooth motion only, with lane-local reset on native stage changes.

    candidate_configs[id] is {'kind': 'scale'|'smooth', 'value': number}; None
    means an explicitly raw Original alias, bypassing *all* action edits. Dial
    IDs/configs must agree. stage_ids are native pointer indices (not task types).
    inactive lanes output zero and clear filter memory. No inputs are mutated.

    scale1.0 is bit-exact for already bounded, native-masked inputs. For arbitrary
    raw outputs it equals the original *effective* normalized action after the
    same native head mask/controller clipping; arbitrary raw equality conflicts
    with mandatory masking/clipping. Gripper remains raw, including out-of-range
    values, so its existing native controller alone retains its clipping rule.
    """
    def __init__(self, stage_candidates, candidate_configs, low, high, *,
                 stationary_head=True, stationary_torso=False, stationary_base=False):
        require(stationary_head is True, "WP10 requires the existing stationary head")
        require(type(stationary_torso) is bool and type(stationary_base) is bool, "Stationarity flags must be bool")
        require(isinstance(stage_candidates, (list, tuple)) and bool(stage_candidates), "Missing stage candidate order")
        self.stage_candidates = tuple(stage_candidates)
        self.configs = copy.deepcopy(candidate_configs)
        require(all(isinstance(cid, str) and cid in self.configs for cid in self.stage_candidates),
                "Stage candidate missing from full policy catalogue")
        for cid, config in self.configs.items():
            if config is None:  # Raw control alias, no identifier inference.
                continue
            require(isinstance(config, dict) and set(config) == {"kind", "value"}, "Dial config must contain kind/value only")
            expected = parse_candidate_id(cid).config()
            require(config == expected, "Candidate ID and action_dial config disagree")
        self.low = np.asarray(low).copy()
        self.high = np.asarray(high).copy()
        require(self.low.shape == self.high.shape == (ACTION_DIM,), "Action bounds must be 13-D")
        require(np.isfinite(self.low).all() and np.isfinite(self.high).all()
                and (self.low < self.high).all(), "Action bounds invalid")
        require((self.low <= 0).all() and (self.high >= 0).all(), "Reset zero must lie inside bounds")
        self.zero = HEAD + (TORSO if stationary_torso else ()) + (BASE if stationary_base else ())
        self.motion = tuple(i for i in ARM + TORSO + BASE if i not in self.zero)
        self._previous = self._stages = self._backend = self._signature = None

    def reset(self, lanes=None):
        """Explicit episode reset; optional lanes is a boolean batch mask."""
        if lanes is None:
            self._previous = self._stages = self._backend = self._signature = None
        elif self._previous is not None:
            mask = self._vector(lanes, self._previous, boolean=True)
            self._previous[mask] = 0
            self._stages[mask] = -1

    @staticmethod
    def _is_torch(value):
        return type(value).__module__.split(".")[0] == "torch"

    def _vector(self, value, action, *, boolean=False):
        if self._is_torch(action):
            import torch
            vec = torch.as_tensor(value, device=action.device)
            require(vec.shape == action.shape[:1], "Stage/active vector shape differs")
            require(vec.dtype == torch.bool if boolean else vec.dtype in
                    (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8),
                    "Expected boolean active mask or integer stage pointer")
            return vec if boolean else vec.to(torch.int64)
        vec = np.asarray(value)
        require(vec.shape == action.shape[:1], "Stage/active vector shape differs")
        require(vec.dtype == np.bool_ if boolean else np.issubdtype(vec.dtype, np.integer)
                and not np.issubdtype(vec.dtype, np.bool_), "Expected boolean active mask or integer stage pointer")
        return vec if boolean else vec.astype(np.int64, copy=False)

    def transform(self, action, stage_ids, active_mask=None):
        tensor = self._is_torch(action)
        if tensor:
            import torch
            require(isinstance(action, torch.Tensor) and action.is_floating_point(), "Expected floating Torch Tensor")
            require(bool(torch.isfinite(action).all()), "Nonfinite policy action")
            signature = (tuple(action.shape), action.dtype, action.device)
            clone, zeros = lambda x: x.clone(), lambda x: torch.zeros_like(x)
        else:
            require(isinstance(action, np.ndarray) and np.issubdtype(action.dtype, np.floating), "Expected floating NumPy array")
            require(np.isfinite(action).all(), "Nonfinite policy action")
            signature = (action.shape, action.dtype)
            clone, zeros = lambda x: x.copy(), np.zeros_like
        require(action.ndim == 2 and action.shape[0] > 0 and action.shape[1] == ACTION_DIM, "Expected batch x 13 action")
        stages = self._vector(stage_ids, action)
        if active_mask is None:
            active_mask = (torch.ones(action.shape[0], dtype=torch.bool, device=action.device)
                           if tensor else np.ones(action.shape[0], dtype=bool))
        active = self._vector(active_mask, action, boolean=True)
        require(bool(((stages[active] >= 0) & (stages[active] < len(self.stage_candidates))).all()),
                "Active native stage outside configured stage sequence")
        if self._previous is None:
            self._previous = zeros(action)
            self._stages = torch.full_like(stages, -1) if tensor else np.full_like(stages, -1)
            self._backend, self._signature = tensor, signature
        require(self._backend == tensor and self._signature == signature, "Batch/device/dtype changed without explicit reset")
        changed = active & (self._stages != stages)
        self._previous[changed | ~active] = 0
        self._stages[~active] = -1
        output = clone(action)
        output[~active] = 0
        low = (torch.as_tensor(self.low, dtype=action.dtype, device=action.device)
               if tensor else self.low.astype(action.dtype, copy=False))
        high = (torch.as_tensor(self.high, dtype=action.dtype, device=action.device)
                if tensor else self.high.astype(action.dtype, copy=False))
        for stage, cid in enumerate(self.stage_candidates):
            mask = active & (stages == stage)
            if not bool(mask.any()):
                continue
            config = self.configs[cid]
            if config is None:
                self._previous[mask] = 0
                continue
            selected = clone(action[mask])
            selected[:, self.zero] = 0
            motion = selected[:, self.motion]
            if config["kind"] == "scale":
                motion = motion * config["value"]
            else:
                alpha = config["value"]
                motion = alpha * self._previous[mask][:, self.motion] + (1 - alpha) * motion
            if tensor:
                motion = torch.maximum(torch.minimum(motion, high[list(self.motion)]), low[list(self.motion)])
            else:
                motion = np.maximum(np.minimum(motion, high[list(self.motion)]), low[list(self.motion)])
            selected[:, self.motion] = motion
            output[mask] = selected
            self._previous[mask] = selected.detach() if tensor else selected
        self._stages[active] = stages[active]
        return output


def from_spec(spec, combination, task_types, low, high, *, stationary_head=True,
              stationary_torso=False, stationary_base=False):
    """Minimal pure-data evaluator entry point; call once after each case reset."""
    configs = {cid: data.get("action_dial") for cid, data in spec["policies"].items()}
    if spec.get("mode", "chain") == "standalone":
        stages = [combination["candidate_id"]]
    else:
        stages = [combination["choices"][task_type] for task_type in task_types]
    return StageActionDial(stages, configs, low, high, stationary_head=stationary_head,
                           stationary_torso=stationary_torso, stationary_base=stationary_base)
