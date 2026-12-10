"""Explicit flow-matching Euler schedule helpers.

SD3 uses a shifted sigma grid (sigma=1 is noise, sigma=0 is the clean latent).
We derive the grid from the diffusers scheduler once, then run our own Euler
loop indexed by step number so that resuming at step k never rebuilds or
mutates scheduler state.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch
from diffusers import FlowMatchEulerDiscreteScheduler


@dataclass(frozen=True)
class Schedule:
    sigmas: torch.Tensor      # length num_steps + 1, last value is 0
    timesteps: torch.Tensor   # length num_steps, sigma * num_train_timesteps
    num_steps: int
    shift: float

    def fingerprint(self) -> str:
        payload = json.dumps(
            {"n": self.num_steps, "shift": self.shift,
             "sigmas": [round(float(s), 8) for s in self.sigmas]}
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def step_index(self, fraction: float) -> int:
        """Step index for a fraction of completed evaluations (clamped to [1, n-1])."""
        return min(max(int(round(fraction * self.num_steps)), 1), self.num_steps - 1)

    def sigma_at(self, step_idx: int) -> float:
        return float(self.sigmas[step_idx])


def make_schedule(num_steps: int, scheduler: FlowMatchEulerDiscreteScheduler | None = None,
                  shift: float = 3.0) -> Schedule:
    if scheduler is None:
        scheduler = FlowMatchEulerDiscreteScheduler(shift=shift)
    scheduler.set_timesteps(num_steps, device="cpu")
    sigmas = scheduler.sigmas.detach().to("cpu", torch.float32).clone()
    timesteps = scheduler.timesteps.detach().to("cpu", torch.float32).clone()
    return Schedule(sigmas=sigmas, timesteps=timesteps, num_steps=num_steps,
                    shift=float(getattr(scheduler.config, "shift", shift)))
