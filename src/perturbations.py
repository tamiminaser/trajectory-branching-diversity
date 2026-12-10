"""Perturbation operators applied to a cached latent z(t_b).

Every operator has the signature (z, sigma, alpha, seed, velocity=None). ``velocity`` is the
guided v(z, t_b) recorded during the root run; only ``noise_resample`` needs it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class PerturbResult:
    latent: torch.Tensor
    rms_ratio: float   # RMS(z' - z) / RMS(z)


def _rms(x: torch.Tensor) -> float:
    return float(x.float().pow(2).mean().sqrt())


def _result(z: torch.Tensor, zp: torch.Tensor) -> PerturbResult:
    return PerturbResult(zp, _rms(zp - z) / max(_rms(z), 1e-12))


def branch_noise(seed: int, shape) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape, generator=g, dtype=torch.float32)


def gaussian(z, sigma, alpha, seed, velocity=None) -> PerturbResult:
    """z' = z + alpha * eps (baseline D). Adds noise on top of the schedule's noise level."""
    return _result(z, z + alpha * branch_noise(seed, z.shape))


def noise_aware(z, sigma, alpha, seed, velocity=None) -> PerturbResult:
    """z' = z + alpha * sigma_k * eps, where sigma_k is the scheduler noise level at the branch."""
    return _result(z, z + alpha * sigma * branch_noise(seed, z.shape))


def variance_mix(z, sigma, alpha, seed, velocity=None) -> PerturbResult:
    """z' = sqrt(1-b^2) z + b * RMS(z) * eps with b = min(alpha, 1).

    Keeps empirical RMS approximately constant. Does not claim marginal preservation.
    """
    b = min(max(alpha, 0.0), 1.0)
    eps = branch_noise(seed, z.shape)
    zp = (1 - b * b) ** 0.5 * z + b * _rms(z) * eps / max(_rms(eps), 1e-12)
    return _result(z, zp)


def noise_resample(z, sigma, alpha, seed, velocity: Optional[torch.Tensor] = None) -> PerturbResult:
    """Schedule-consistent resampling of the noise component (alpha plays the role of beta).

    Flow matching: z = (1 - s) x0 + s eps and v = eps - x0, so with the recorded velocity
        x0_hat = z - s v,    eps_hat = z + (1 - s) v.
    The branch keeps x0_hat and partially replaces the noise:
        z' = (1 - s) x0_hat + s (sqrt(1 - b^2) eps_hat + b eps_new),   b = clamp(alpha, 0, 1).
    b = 0 returns z exactly; b = 1 draws all-new noise at the same sigma. The latent stays at the
    noise level the scheduler expects, unlike additive operators. No extra model call: v(z_k) is
    the velocity the root run already computed for step k.
    """
    if velocity is None:
        raise ValueError("noise_resample needs the velocity recorded at the branch step")
    b = min(max(float(alpha), 0.0), 1.0)
    v = velocity.to(z.dtype)
    x0_hat = z - sigma * v
    eps_hat = z + (1.0 - sigma) * v
    eps = (1.0 - b * b) ** 0.5 * eps_hat + b * branch_noise(seed, z.shape)
    return _result(z, (1.0 - sigma) * x0_hat + sigma * eps)


OPERATORS = {"gaussian": gaussian, "noise_aware": noise_aware, "variance_mix": variance_mix,
             "noise_resample": noise_resample}
NEEDS_VELOCITY = {"noise_resample"}


def apply(name: str, z: torch.Tensor, sigma: float, alpha: float, seed: int,
          velocity: Optional[torch.Tensor] = None) -> PerturbResult:
    if name not in OPERATORS:
        raise KeyError(f"unknown operator {name!r}; choose from {sorted(OPERATORS)}")
    return OPERATORS[name](z, sigma, alpha, seed, velocity=velocity)
