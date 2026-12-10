"""Custom deterministic Euler sampler for SD3-style flow-matching transformers.

The sampler is model-agnostic: it only needs a callable ``transformer`` with the
SD3 signature and a decoder. This lets tests substitute a tiny fake model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import torch

from src.scheduler import Schedule


@dataclass
class Embeds:
    """Cached conditioning for one prompt (conditional + unconditional)."""
    prompt_embeds: torch.Tensor
    pooled: torch.Tensor
    neg_prompt_embeds: torch.Tensor
    neg_pooled: torch.Tensor

    def to(self, device, dtype=None) -> "Embeds":
        return Embeds(*(t.to(device=device, dtype=dtype) for t in
                        (self.prompt_embeds, self.pooled, self.neg_prompt_embeds, self.neg_pooled)))


@dataclass
class RunStats:
    steps: int = 0                 # denoiser "model evaluations" (one per Euler step)
    forward_passes: int = 0        # raw transformer forward passes (2 per step with CFG)
    denoise_seconds: float = 0.0
    decode_seconds: float = 0.0
    velocities: Dict[int, torch.Tensor] = field(default_factory=dict)  # v(z_k) at recorded steps


def make_noise(seed: int, shape=(1, 16, 64, 64)) -> torch.Tensor:
    """Initial noise from a CPU generator (device independent, deterministic)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape, generator=g, dtype=torch.float32)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class Sampler:
    def __init__(self, transformer: Callable, schedule_device: torch.device,
                 decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                 guidance_scale: float = 4.5, compute_dtype: torch.dtype = torch.bfloat16):
        self.transformer = transformer
        self.device = schedule_device
        self.decode_fn = decode_fn
        self.guidance_scale = guidance_scale
        self.compute_dtype = compute_dtype

    @torch.no_grad()
    def velocity(self, z: torch.Tensor, timestep: float, emb: Embeds) -> torch.Tensor:
        """Classifier-free-guided velocity. ``emb`` must already be on-device."""
        zin = torch.cat([z, z], dim=0).to(self.device, self.compute_dtype)
        t = torch.full((zin.shape[0],), float(timestep), device=self.device, dtype=self.compute_dtype)
        out = self.transformer(
            hidden_states=zin,
            timestep=t,
            encoder_hidden_states=torch.cat([emb.neg_prompt_embeds, emb.prompt_embeds], dim=0),
            pooled_projections=torch.cat([emb.neg_pooled, emb.pooled], dim=0),
            return_dict=False,
        )[0].float()
        uncond, cond = out.chunk(2)
        return uncond + self.guidance_scale * (cond - uncond)

    @torch.no_grad()
    def denoise(self, z: torch.Tensor, emb: Embeds, schedule: Schedule, start_idx: int = 0,
                record_at: Optional[set] = None, stats: Optional[RunStats] = None
                ) -> tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Run Euler steps start_idx..num_steps-1. Latent state is kept in float32 on CPU.

        ``record_at`` holds step indices; the latent *entering* that step is saved.
        """
        stats = stats if stats is not None else RunStats()
        record_at = record_at or set()
        recorded: Dict[int, torch.Tensor] = {}
        z = z.detach().to("cpu", torch.float32).clone()
        _sync(self.device)
        t0 = time.perf_counter()
        for i in range(start_idx, schedule.num_steps):
            v = self.velocity(z.to(self.device), float(schedule.timesteps[i]), emb).cpu()
            if i in record_at:
                recorded[i] = z.clone()
                stats.velocities[i] = v.clone()   # v(z_k) is computed anyway: free x0/eps estimates
            dt = float(schedule.sigmas[i + 1] - schedule.sigmas[i])
            z = z + dt * v
            stats.steps += 1
            stats.forward_passes += 2
        _sync(self.device)
        stats.denoise_seconds += time.perf_counter() - t0
        return z, recorded

    @torch.no_grad()
    def decode(self, z: torch.Tensor, stats: Optional[RunStats] = None) -> torch.Tensor:
        assert self.decode_fn is not None, "no decoder configured"
        _sync(self.device)
        t0 = time.perf_counter()
        img = self.decode_fn(z)
        _sync(self.device)
        if stats is not None:
            stats.decode_seconds += time.perf_counter() - t0
        return img

    def generate(self, seed: int, emb: Embeds, schedule: Schedule, latent_shape=(1, 16, 64, 64),
                 record_at: Optional[set] = None, decode: bool = True):
        """Independent generation from fresh noise (baseline A, or C with a shorter schedule)."""
        stats = RunStats()
        z0 = make_noise(seed, latent_shape)
        z, recorded = self.denoise(z0, emb, schedule, 0, record_at, stats)
        img = self.decode(z, stats) if decode else None
        return z, img, recorded, stats
