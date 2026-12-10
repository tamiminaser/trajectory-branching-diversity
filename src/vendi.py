"""Vendi Score (Friedman & Dieng, 2022) with a cosine kernel, plus DRR helpers."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _normalize(E: np.ndarray) -> np.ndarray:
    E = np.asarray(E, dtype=np.float64)
    n = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.maximum(n, 1e-12)


def vendi_from_kernel(K: np.ndarray) -> float:
    """exp(entropy of eigenvalues of K/N). K must be PSD with unit diagonal."""
    K = np.asarray(K, dtype=np.float64)
    n = K.shape[0]
    if n == 1:
        return 1.0
    lam = np.linalg.eigvalsh((K + K.T) / 2 / n)
    lam = np.clip(lam, 0.0, None)          # tiny negatives from floating point
    s = lam.sum()
    if s <= 0:
        return 1.0
    lam = lam / s                           # renormalize
    nz = lam[lam > 0]                       # 0 log 0 = 0
    return float(np.exp(-(nz * np.log(nz)).sum()))


def vendi_score(embeddings: np.ndarray) -> float:
    """Vendi score from raw embeddings using the cosine Gram matrix K = E E^T."""
    E = _normalize(embeddings)
    return vendi_from_kernel(E @ E.T)


def drr(vs_reuse: float, vs_independent: float) -> float:
    return vs_reuse / vs_independent


def excess_drr(vs_reuse: float, vs_independent: float, min_denominator: float = 1e-3) -> Optional[float]:
    """(VS_reuse - 1) / (VS_independent - 1); None when the denominator is near zero."""
    denom = vs_independent - 1.0
    return None if denom < min_denominator else (vs_reuse - 1.0) / denom


def reference_vendi(embeddings: np.ndarray, group_size: int, n_repeats: int = 200,
                    seed: int = 0) -> tuple[float, float]:
    """Mean and std of Vendi over random equal-sized subsamples of an independent pool."""
    rng = np.random.default_rng(seed)
    n = embeddings.shape[0]
    if group_size > n:
        raise ValueError(f"group_size {group_size} exceeds pool size {n}")
    vals = [vendi_score(embeddings[rng.choice(n, group_size, replace=False)]) for _ in range(n_repeats)]
    return float(np.mean(vals)), float(np.std(vals))


def group_vendi(embeddings: np.ndarray, groups: Sequence) -> dict:
    """Vendi per group label (e.g. per root). Groups must be same-prompt only."""
    groups = np.asarray(groups)
    return {g: vendi_score(embeddings[groups == g]) for g in dict.fromkeys(groups.tolist())}
