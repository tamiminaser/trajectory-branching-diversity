"""Metrics, summaries and figures for the pilot experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image

from src.evaluation import (ARTIFACT_THRESHOLD, Embedder, block_hf_energy, distance_to_original,
                            mean_pairwise_distance, near_duplicate_frequency, sharpness_quality)
from src.models import ROOT
from src.runner import results_dir
from src.statistics import hierarchical_bootstrap, paired_hierarchical_bootstrap
from src.vendi import reference_vendi, vendi_score


# ------------------------------------------------------------ per-image metrics

def load_generation(exp: str, fake: bool) -> pd.DataFrame:
    p = results_dir(fake) / "metrics" / f"{exp}_generation.jsonl"
    return pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()])


def compute_image_metrics(exp: str, fake: bool, embedder: Optional[Embedder] = None) -> dict:
    """Embed every generated image (cached on disk) and score adherence/quality."""
    df = load_generation(exp, fake)
    cache = results_dir(fake) / "metrics" / f"{exp}_image_metrics.npz"
    have: Dict[str, dict] = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        for i, p in enumerate(z["images"]):
            have[str(p)] = {"dino": z["dino"][i], "clip": z["clip"][i],
                            "clip_score": float(z["clip_score"][i]), "quality": float(z["quality"][i])}
    todo = df[~df["image"].isin(have)]
    if len(todo):
        embedder = embedder or Embedder()
        for prompt, grp in todo.groupby("prompt"):
            paths = grp["image"].tolist()
            for s in range(0, len(paths), 8):
                chunk = paths[s:s + 8]
                ims = [Image.open(ROOT / p).convert("RGB") for p in chunk]
                d, c = embedder.dino_embed(ims), embedder.clip_embed(ims)
                cs, q = embedder.clip_score(ims, prompt), sharpness_quality(ims)
                for j, p in enumerate(chunk):
                    have[p] = {"dino": d[j], "clip": c[j], "clip_score": float(cs[j]), "quality": float(q[j])}
        imgs = list(have)
        np.savez(cache, images=np.array(imgs), dino=np.stack([have[i]["dino"] for i in imgs]),
                 clip=np.stack([have[i]["clip"] for i in imgs]),
                 clip_score=np.array([have[i]["clip_score"] for i in imgs]),
                 quality=np.array([have[i]["quality"] for i in imgs]))
    return have


def metrics_table(exp: str, fake: bool, have: dict) -> pd.DataFrame:
    df = load_generation(exp, fake)
    df["clip_score"] = [have[i]["clip_score"] for i in df["image"]]
    df["quality"] = [have[i]["quality"] for i in df["image"]]
    df["total_s"] = df[["denoise_s", "decode_s"]].sum(axis=1) + df.get("perturb_s", 0).fillna(0) \
        + df.get("cache_read_s", 0).fillna(0)
    df["block_hf"] = block_hf_energy([Image.open(ROOT / p) for p in df["image"]])
    ind_median = df[df.kind.isin(["root", "ref"])].groupby("prompt_id")["block_hf"].median()
    df["artifact_score"] = df["block_hf"] / df["prompt_id"].map(ind_median)
    df["artifact"] = df["artifact_score"] > ARTIFACT_THRESHOLD
    out = results_dir(fake) / "metrics" / f"{exp}_metrics.csv"
    df.to_csv(out, index=False)
    return df


# ------------------------------------------------------------ diversity summaries

def _emb(have: dict, paths, key="dino") -> np.ndarray:
    return np.stack([have[p][key] for p in paths])


def reference_stats(df: pd.DataFrame, have: dict, group_size: int, key="dino") -> Dict[str, float]:
    """Mean Vendi of equal-sized random subsets of each prompt's independent full-schedule pool."""
    out = {}
    for pid, g in df[df.kind.isin(["root", "ref"])].groupby("prompt_id"):
        E = _emb(have, g["image"], key)
        out[pid] = reference_vendi(E, group_size, n_repeats=200)[0] if len(E) >= group_size else float("nan")
    return out


def summarize_branching(df: pd.DataFrame, have: dict, n_boot: int = 2000) -> pd.DataFrame:
    br = df[df.kind == "branch"]
    if br.empty:
        return pd.DataFrame()
    n_b = int(br.groupby(["prompt_id", "root_id", "branch_step", "operator"]).size().max())
    ref = {k: reference_stats(df, have, n_b, k) for k in ("dino", "clip")}
    full = int(df["full_steps"].iloc[0])
    rows = []
    for (op, k), g in br.groupby(["operator", "branch_step"]):
        drr_d: Dict[str, Dict[str, float]] = {}
        drr_c: Dict[str, Dict[str, float]] = {}
        raw, glob, dist, nd = [], [], [], []
        for pid, gp in g.groupby("prompt_id"):
            drr_d[pid], drr_c[pid] = {}, {}
            for rid, gr in gp.groupby("root_id"):
                Ed, Ec = _emb(have, gr["image"], "dino"), _emb(have, gr["image"], "clip")
                vd, vc = vendi_score(Ed), vendi_score(Ec)
                drr_d[pid][rid] = vd / ref["dino"][pid]
                drr_c[pid][rid] = vc / ref["clip"][pid]
                raw.append(vd)
                nd.append(near_duplicate_frequency(Ed))
                root_img = df[(df.kind == "root") & (df.prompt_id == pid) & (df.root_id == rid)]["image"].iloc[0]
                dist.append(float(distance_to_original(Ed, have[root_img]["dino"]).mean()))
            glob.append(vendi_score(_emb(have, gp["image"], "dino")))
        drr_d = {p: v for p, v in drr_d.items() if v and not np.isnan(list(v.values())).any()}
        pt, ci = hierarchical_bootstrap(drr_d, n_boot) if drr_d else (np.nan, (np.nan, np.nan))
        pc, cic = hierarchical_bootstrap(drr_c, n_boot) if drr_c else (np.nan, (np.nan, np.nan))
        n = len(g) // max(len(g.groupby(["prompt_id", "root_id"])), 1)
        evals = full - k
        rows.append({
            "operator": op, "branch_step": k, "branch_frac": k / full, "evals_per_branch": evals,
            "savings_per_regen": k / full, "session_savings": n * k / ((n + 1) * full),
            "drr_dino": pt, "drr_dino_lo": ci[0], "drr_dino_hi": ci[1],
            "drr_clip": pc, "drr_clip_lo": cic[0], "drr_clip_hi": cic[1],
            "vendi_dino_root_mean": float(np.mean(raw)), "vendi_dino_global_mean": float(np.mean(glob)),
            "dist_to_original": float(np.mean(dist)), "near_dup_freq": float(np.mean(nd)),
            "clip_score": float(g["clip_score"].mean()), "quality": float(g["quality"].mean()),
            "artifact_rate": float(g["artifact"].mean()), "artifact_score": float(g["artifact_score"].mean()),
            "rms_ratio": float(g["rms_ratio"].mean()), "sec_per_image": float(g["total_s"].mean()),
            "n_images": len(g)})
    out = pd.DataFrame(rows).sort_values(["operator", "branch_step"])
    out.attrs["ref_vendi_dino_mean"] = float(np.nanmean(list(ref["dino"].values())))
    return out


def reference_summary(df: pd.DataFrame, have: dict) -> dict:
    ind = df[df.kind.isin(["root", "ref"])]
    cs = ind["clip_score"].values
    return {"clip_score": float(cs.mean()), "clip_score_std": float(cs.std()),
            "quality": float(ind["quality"].mean()), "artifact_rate": float(ind["artifact"].mean()),
            "sec_per_image": float(ind["total_s"].mean()),
            "n_images": int(len(ind))}


def summarize_equal_compute(df: pd.DataFrame, have: dict, n_boot: int = 2000) -> pd.DataFrame:
    """Reuse vs independent reduced-step generation, matched on denoiser evaluations."""
    full = int(df["full_steps"].iloc[0])
    br = df[df.kind == "branch"]
    n_b = int(br.groupby(["prompt_id", "root_id", "branch_step", "operator"]).size().max())
    ref = reference_stats(df, have, n_b)
    rows = []
    for (op, k), g in br.groupby(["operator", "branch_step"]):
        d: Dict[str, Dict[str, float]] = {}
        for (pid, rid), gr in g.groupby(["prompt_id", "root_id"]):
            d.setdefault(pid, {})[rid] = vendi_score(_emb(have, gr["image"])) / ref[pid]
        pt, ci = hierarchical_bootstrap(d, n_boot)
        rows.append({"arm": f"reuse:{op}", "evals_per_image": full - k, "drr_dino": pt, "lo": ci[0], "hi": ci[1],
                     "clip_score": g["clip_score"].mean(), "quality": g["quality"].mean(),
                     "artifact_rate": g["artifact"].mean(), "sec_per_image": g["total_s"].mean()})
    red = df[df.kind == "reduced"]
    for steps, g in red.groupby("num_steps"):
        d = {}
        for pid, gp in g.groupby("prompt_id"):
            gp = gp.sort_values("root_id")
            for ci_, s in enumerate(range(0, len(gp) - n_b + 1, n_b)):
                d.setdefault(pid, {})[f"c{ci_}"] = vendi_score(_emb(have, gp["image"].iloc[s:s + n_b])) / ref[pid]
        pt, ci = hierarchical_bootstrap(d, n_boot)
        rows.append({"arm": "independent_reduced", "evals_per_image": int(steps), "drr_dino": pt, "lo": ci[0],
                     "hi": ci[1], "clip_score": g["clip_score"].mean(), "quality": g["quality"].mean(),
                     "artifact_rate": g["artifact"].mean(), "sec_per_image": g["total_s"].mean()})
    return pd.DataFrame(rows).sort_values(["evals_per_image", "arm"]).reset_index(drop=True)


def paired_reuse_vs_reduced(df: pd.DataFrame, have: dict, op: str, k: int, steps: int,
                            n_boot: int = 2000) -> Optional[tuple]:
    """CI on DRR(reuse) - DRR(reduced) at equal evaluations (FULL - k == steps). Pairs by prompt, group index."""
    full = int(df["full_steps"].iloc[0])
    if full - k != steps:
        return None
    br = df[(df.kind == "branch") & (df.operator == op) & (df.branch_step == k)]
    n_b = int(br.groupby(["prompt_id", "root_id"]).size().max())
    ref = reference_stats(df, have, n_b)
    red = df[(df.kind == "reduced") & (df.num_steps == steps)]
    a, b = {}, {}
    for pid, gp in br.groupby("prompt_id"):
        a[pid] = {r: vendi_score(_emb(have, g["image"])) / ref[pid] for r, g in gp.groupby("root_id")}
        gr = red[red.prompt_id == pid].sort_values("root_id")
        groups = [gr["image"].iloc[s:s + n_b] for s in range(0, len(gr) - n_b + 1, n_b)]
        b[pid] = {f"r{i}": vendi_score(_emb(have, g)) / ref[pid] for i, g in enumerate(groups)}
        keys = sorted(set(a[pid]) & set(b[pid]))
        a[pid] = {kk: a[pid][kk] for kk in keys}
        b[pid] = {kk: b[pid][kk] for kk in keys}
    a = {p: v for p, v in a.items() if v}
    b = {p: b[p] for p in a}
    return paired_hierarchical_bootstrap(a, b, n_boot)


# ------------------------------------------------------------ figures

def make_figures(summary: pd.DataFrame, exp: str, fake: bool, ref: dict) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = results_dir(fake) / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    out = []
    ops = sorted(summary.operator.unique())

    fig, ax = plt.subplots(figsize=(5, 3.6))
    for op in ops:
        s = summary[summary.operator == op].sort_values("savings_per_regen")
        ax.errorbar(s.savings_per_regen, s.drr_dino, yerr=[s.drr_dino - s.drr_dino_lo, s.drr_dino_hi - s.drr_dino],
                    marker="o", capsize=3, label=op)
    ax.axhline(1.0, ls="--", c="gray")
    ax.set(xlabel="Savings per regeneration (fraction of evals)", ylabel="Root-conditional DINOv2 DRR")
    ax.legend()
    fig.tight_layout()
    p = fd / f"{exp}_drr_vs_savings.png"
    fig.savefig(p, dpi=150)
    out.append(p)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    for op in ops:
        s = summary[summary.operator == op]
        ax.plot(s.branch_frac, s.vendi_dino_root_mean, marker="o", label=f"{op} root-conditional")
        ax.plot(s.branch_frac, s.vendi_dino_global_mean, marker="s", ls="--", label=f"{op} global")
    ax.set(xlabel="Branch fraction", ylabel="Vendi (DINOv2), raw")
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = fd / f"{exp}_root_vs_global.png"
    fig.savefig(p, dpi=150)
    out.append(p)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
    for op in ops:
        s = summary[summary.operator == op].sort_values("savings_per_regen")
        axs[0].plot(s.savings_per_regen, s.clip_score, marker="o", label=op)
        axs[1].plot(s.savings_per_regen, s.artifact_rate, marker="o", label=op)
    axs[0].axhline(ref["clip_score"], ls="--", c="gray")
    axs[1].axhline(ref["artifact_rate"], ls="--", c="gray")
    axs[0].set(xlabel="Savings per regeneration", ylabel="CLIPScore")
    axs[1].set(xlabel="Savings per regeneration", ylabel=f"Artifact rate (block-HF > {ARTIFACT_THRESHOLD}x indep.)", ylim=(-0.05, 1.05))
    axs[0].legend()
    fig.tight_layout()
    p = fd / f"{exp}_quality_adherence.png"
    fig.savefig(p, dpi=150)
    out.append(p)
    plt.close(fig)
    return out


def make_equal_compute_figure(eq: pd.DataFrame, exp: str, fake: bool) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = results_dir(fake) / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for arm, s in eq.groupby("arm"):
        s = s.sort_values("evals_per_image")
        ax.errorbar(s.evals_per_image, s.drr_dino, yerr=[s.drr_dino - s.lo, s.hi - s.drr_dino], marker="o",
                    capsize=3, label=arm)
    ax.axhline(1.0, ls="--", c="gray")
    ax.set(xlabel="Denoiser evaluations per regenerated image", ylabel="Root-conditional DINOv2 DRR")
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = fd / f"{exp}_equal_compute.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ------------------------------------------------------------ CLI

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--equal-compute", action="store_true")
    a = ap.parse_args()
    have = compute_image_metrics(a.exp, a.fake)
    df = metrics_table(a.exp, a.fake, have)
    md = results_dir(a.fake) / "metrics"
    ref = reference_summary(df, have)
    (md / f"{a.exp}_reference.json").write_text(json.dumps(ref, indent=2))
    summ = summarize_branching(df, have)
    summ.to_csv(md / f"{a.exp}_summary.csv", index=False)
    print(summ.round(3).to_string())
    make_figures(summ, a.exp, a.fake, ref)
    if a.equal_compute:
        eq = summarize_equal_compute(df, have)
        eq.to_csv(md / f"{a.exp}_equal_compute.csv", index=False)
        print(eq.round(3).to_string())
        make_equal_compute_figure(eq, a.exp, a.fake)


if __name__ == "__main__":
    main()
