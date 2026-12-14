"""Reward-only adapters; physical success, failure and horizons are unchanged."""
from dataclasses import dataclass

import gymnasium as gym
import torch


@dataclass(frozen=True)
class RewardSpec:
    variant: str = "original"
    time_weight: float = 0.05
    force_weight: float = 0.20
    force_scale: float = 100.0
    force_clip: float = 5.0

    def __post_init__(self):
        if self.variant not in {"original", "control", "fast", "gentle"}:
            raise ValueError(f"Unknown reward variant: {self.variant}")
        if min(self.time_weight, self.force_weight) < 0 or self.force_scale <= 0:
            raise ValueError("Weights must be nonnegative and force_scale positive")


class ResourceReward(gym.Wrapper):
    """Retain native continuous episodes, tracking first physical success.

    A constant time penalty over a fixed horizon cannot prefer earlier success.
    The fast variant penalizes *unfinished* steps instead. Extra contact penalties
    are measured only up to first success, matching the sequential handoff. The
    original normalized dense reward remains present for every variant. force_scale
    must be frozen using training/development parent trajectories, never final data.
    """

    def __init__(self, env, spec: RewardSpec):
        super().__init__(env)
        self.reward_spec = spec
        self.seen_success = torch.zeros(
            env.unwrapped.num_envs, device=env.unwrapped.device, dtype=torch.bool
        )

    def reset(self, *args, **kwargs):
        result = super().reset(*args, **kwargs)
        indices = (kwargs.get("options") or {}).get("env_idx")
        if indices is None:
            self.seen_success.zero_()
        else:
            self.seen_success[indices] = False
        return result

    def step(self, action):
        obs, original, terminated, truncated, info = super().step(action)
        success = info["success"].bool()
        active = ~self.seen_success
        first_success = active & success
        unfinished = active & ~success
        force = info["robot_force"].float()
        force_cost = torch.clamp(force / self.reward_spec.force_scale, 0, self.reward_spec.force_clip)
        extra = torch.zeros_like(original)
        if self.reward_spec.variant == "fast":
            extra = -self.reward_spec.time_weight * unfinished.float()
        elif self.reward_spec.variant == "gentle":
            extra = -self.reward_spec.force_weight * force_cost * active.float()
        self.seen_success |= success
        info.update(
            codesign_original_reward=original,
            codesign_extra_reward=extra,
            codesign_first_success=first_success,
            codesign_active_before_success=active,
            codesign_force_to_first_success=force * active.float(),
        )
        return obs, original + extra, terminated, truncated, info
