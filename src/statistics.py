"""Hierarchical bootstrap over prompts and roots (branches are dependent within a root)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def hierarchical_bootstrap(data: Dict[str, Dict[str, float]], n_boot: int = 2000, seed: int = 0,
                           alpha: float = 0.05) -> Tuple[float, Tuple[float, float]]:
    """data[prompt][root] = per-root statistic (e.g. DRR). Resample prompts, then roots within each.

    Returns the mean over prompts of per-prompt means, and a percentile CI.
    """
    rng = np.random.default_rng(seed)
    prompts: List[str] = list(data)
    vals = {p: np.array(list(data[p].values()), dtype=float) for p in prompts}
    point = float(np.mean([v.mean() for v in vals.values()]))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.choice(len(prompts), len(prompts), replace=True)
        means = []
        for ci in chosen:
            v = vals[prompts[ci]]
            means.append(v[rng.integers(0, len(v), len(v))].mean())
        boots[b] = np.mean(means)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, (float(lo), float(hi))


def paired_hierarchical_bootstrap(a: Dict[str, Dict[str, float]], b: Dict[str, Dict[str, float]],
                                  n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
                                  ) -> Tuple[float, Tuple[float, float]]:
    """CI on mean(a - b) with matched (prompt, root) pairs. Keys must match."""
    diff = {p: {r: a[p][r] - b[p][r] for r in a[p]} for p in a}
    return hierarchical_bootstrap(diff, n_boot, seed, alpha)


def non_inferior(ci: Tuple[float, float], margin: float) -> bool:
    """True if the lower CI bound of (treatment - control) exceeds -margin."""
    return ci[0] > -margin
