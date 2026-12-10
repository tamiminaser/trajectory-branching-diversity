"""Trajectory recording, on-disk cache, and strict resume."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import torch

from src.generation import Embeds, RunStats, Sampler
from src.scheduler import Schedule


@dataclass
class CachedState:
    prompt_id: str
    root_id: str
    root_seed: int
    step_idx: int
    sigma: float
    timestep: float
    num_steps: int
    schedule_fingerprint: str
    guidance_scale: float
    model_revision: str
    latent: torch.Tensor
    velocity: Optional[torch.Tensor] = None   # guided v(z_k, t_k) from the root run

    def meta(self) -> dict:
        d = asdict(self)
        d.pop("latent")
        d.pop("velocity")
        return d


def config_hash(model_revision: str, guidance: float, resolution: int, schedule: Schedule) -> str:
    payload = json.dumps([model_revision, guidance, resolution, schedule.fingerprint()])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def make_states(prompt_id: str, root_id: str, root_seed: int, recorded: dict, schedule: Schedule,
                guidance: float, model_revision: str, velocities: Optional[dict] = None) -> dict:
    velocities = velocities or {}
    return {
        k: CachedState(prompt_id, root_id, root_seed, k, schedule.sigma_at(k),
                       float(schedule.timesteps[k]), schedule.num_steps, schedule.fingerprint(),
                       guidance, model_revision, z, velocities.get(k))
        for k, z in recorded.items()
    }


def save_state(state: CachedState, root_dir: Path) -> Path:
    path = Path(root_dir) / state.prompt_id / state.root_id / f"step{state.step_idx:03d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return path


def load_state(path: Path) -> CachedState:
    state = torch.load(path, weights_only=False)
    if not hasattr(state, "velocity"):        # states cached before velocity recording
        state.velocity = None
    return state


class ResumeMismatch(RuntimeError):
    pass


def check_compatible(state: CachedState, schedule: Schedule, guidance: float, model_revision: str) -> None:
    problems = []
    if state.schedule_fingerprint != schedule.fingerprint():
        problems.append("schedule fingerprint differs (timestep grid would change)")
    if state.num_steps != schedule.num_steps:
        problems.append("num_steps differs")
    if abs(state.guidance_scale - guidance) > 1e-9:
        problems.append("guidance scale differs")
    if state.model_revision != model_revision:
        problems.append("model revision differs")
    if problems:
        raise ResumeMismatch("; ".join(problems))


def resume(sampler: Sampler, state: CachedState, emb: Embeds, schedule: Schedule,
           model_revision: str, latent_override: Optional[torch.Tensor] = None,
           decode: bool = True):
    """Continue from a cached (optionally perturbed) state with the original schedule.

    Raises ResumeMismatch instead of silently rebuilding the scheduler.
    """
    check_compatible(state, schedule, sampler.guidance_scale, model_revision)
    z0 = latent_override if latent_override is not None else state.latent
    stats = RunStats()
    z, _ = sampler.denoise(z0, emb, schedule, state.step_idx, None, stats)
    img = sampler.decode(z, stats) if decode else None
    return z, img, stats
