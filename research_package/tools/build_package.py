"""Assemble research_package/ from existing pilot outputs. Run from the repository root:

    .venv/bin/python research_package/tools/build_package.py

Rules this script follows:
  * Read-only with respect to the repository: it copies, concatenates, filters, joins and reshapes
    existing files. It does not run models, recompute metrics or run statistics.
  * CSV values are read as text (dtype=str) and written back unchanged, so stored precision is kept.
  * Added columns come from existing artifacts: lookups of the noise level and timestep stored in
    cached trajectory states, row counts (sample sizes), configuration values, and file provenance.
Hand-written documents (README.md, methodology.md, data_dictionary.md, ...) are not generated here.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "research_package"
MET = ROOT / "results" / "metrics"
FIG = ROOT / "results" / "figures"
REP = ROOT / "results" / "report"
HF = Path.home() / ".cache/huggingface/hub/models--stabilityai--stable-diffusion-3.5-medium/snapshots" \
     / "b940f670f0eda2d07fbb75229e779da1ad11eb80"
sys.path.insert(0, str(ROOT))

EXPS = ["calibration", "smoke", "branching", "equal_compute"]
N_BOOT = {"calibration": "300", "smoke": "500", "branching": "2000", "equal_compute": "2000"}


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def step_int(x: str) -> int | None:
    return int(float(x)) if x not in ("", None) else None


# ---------------------------------------------------------------- schedule points from cached states

def schedule_points() -> dict:
    """step -> {sigma, timestep, fingerprint} read from trajectory state files (must be unique)."""
    from src.trajectory import load_state
    pts: dict = {}
    for f in sorted(glob.glob(str(ROOT / "results/trajectories/*/*/step*.pt"))):
        s = load_state(Path(f))
        v = (repr(s.sigma), repr(s.timestep), s.schedule_fingerprint)
        assert pts.setdefault(s.step_idx, v) == v, f"inconsistent state at step {s.step_idx}"
    return {k: {"sigma": v[0], "timestep": v[1], "fingerprint": v[2]} for k, v in pts.items()}


def trajectory_index() -> pd.DataFrame:
    from src.trajectory import load_state
    rows = []
    for f in sorted(glob.glob(str(ROOT / "results/trajectories/*/*/step*.pt"))):
        s = load_state(Path(f))
        rows.append({"path": str(Path(f).relative_to(ROOT)), **{k: repr(v) if isinstance(v, float) else v
                                                                for k, v in s.meta().items()},
                     "latent_shape": "x".join(map(str, s.latent.shape)),
                     "has_velocity": s.velocity is not None,
                     "file_last_written": datetime.fromtimestamp(os.path.getmtime(f)).isoformat(timespec="seconds")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- per-image table

def per_image(points: dict) -> pd.DataFrame:
    import numpy as np
    frames = []
    for exp in EXPS:
        d = read(MET / f"{exp}_metrics.csv")
        z = np.load(MET / f"{exp}_image_metrics.npz", allow_pickle=True)
        idx = {str(p): i for i, p in enumerate(z["images"])}
        d.insert(0, "row_uid", d["exp"] + "::" + d["key"])
        d["embedding_npz"] = f"raw_data/original_metric_outputs/{exp}_image_metrics.npz"
        d["embedding_index"] = [str(idx[p]) for p in d["image"]]
        d["branch_timestep"] = [points[step_int(s)]["timestep"] if s else "" for s in d["branch_step"]]
        if "shared_from" not in d:
            d["shared_from"] = ""
        frames.append(d)
    cols = list(dict.fromkeys(c for f in frames for c in f.columns))
    out = pd.concat([f.reindex(columns=cols, fill_value="") for f in frames], ignore_index=True)
    order = ["row_uid", "exp", "key", "kind", "prompt_id", "prompt", "root_id", "root_seed", "branch_seed",
             "operator", "alpha", "branch_step", "branch_frac", "branch_sigma", "branch_timestep", "num_steps",
             "full_steps", "model_evals", "forward_passes", "rms_ratio", "clip_score", "quality", "block_hf",
             "artifact_score", "artifact", "denoise_s", "decode_s", "perturb_s", "cache_read_s", "cache_write_s",
             "total_s", "image", "shared_from", "embedding_npz", "embedding_index", "model_revision",
             "resolution", "guidance", "dtype", "device"]
    assert set(order) == set(out.columns), set(out.columns) ^ set(order)
    return out[order]


def calibration_root_note(exp: str) -> str:
    if exp == "calibration":
        return ("PNG on disk was overwritten at 2026-12-08 21:15-21:16 when the noise-resample sweep reran this "
                "root (same seed) to record velocities; stored embeddings/clip_score/quality were computed at "
                "20:58 from the first-run PNG; block_hf/artifact_score were computed at 21:30 from the current PNG")
    if exp == "branching":
        return ("root rerun on 2026-12-09 ~08:13-08:54 (same seed) only to cache step 4; logged PNG kept, so "
                "10% branches (noise-resample, and the later Gaussian follow-up from the same state file) descend "
                "from the rerun's step-4 state")
    return ""


def per_root(img: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in img[img.kind == "root"].iterrows():
        br = img[(img.exp == r.exp) & (img.kind == "branch") & (img.prompt_id == r.prompt_id)
                 & (img.root_id == r.root_id)]
        on_disk = sorted(int(Path(p).stem[4:]) for p in
                         glob.glob(str(ROOT / "results/trajectories" / r.prompt_id / r.root_id / "step*.pt")))
        rows.append({
            "exp": r.exp, "prompt_id": r.prompt_id, "root_id": r.root_id, "root_seed": r.root_seed,
            "root_row_uid": r.row_uid, "root_image": r.image, "root_clip_score": r.clip_score,
            "root_quality": r.quality, "root_block_hf": r.block_hf, "root_artifact_score": r.artifact_score,
            "root_artifact": r.artifact, "root_model_evals": r.model_evals, "root_denoise_s": r.denoise_s,
            "root_decode_s": r.decode_s, "root_cache_write_s": r.cache_write_s,
            "n_branch_images_logged": str(len(br)),
            "n_branch_images_generated_here": str(int((br.shared_from == "").sum())),
            "n_branch_images_shared_from_branching": str(int((br.shared_from == "branching").sum())),
            "branch_steps_logged": ";".join(str(s) for s in sorted({step_int(s) for s in br.branch_step})),
            "operators_logged": ";".join(sorted(set(br.operator))),
            "trajectory_steps_on_disk": ";".join(map(str, on_disk)),
            "provenance_note": calibration_root_note(r.exp),
            "root_conditional_vendi": "NOT PERSISTED (computed in memory inside the bootstrap; see README)",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- chart data

def counts(img: pd.DataFrame, exp: str, op: str, step: int, alpha: str | None = None) -> dict:
    b = img[(img.exp == exp) & (img.kind == "branch") & (img.operator == op)
            & (img.branch_step.map(step_int) == step)]
    if alpha is not None:
        b = b[b.alpha.astype(float) == float(alpha)]
    per_root_n = b.groupby(["prompt_id", "root_id"]).size()
    per_prompt_n = b.groupby("prompt_id").size()
    pool = img[(img.exp == exp) & img.kind.isin(["root", "ref"])].groupby("prompt_id").size()
    return {"n_prompts": str(b.prompt_id.nunique()), "n_roots_total": str(len(per_root_n)),
            "branches_per_root": ";".join(map(str, sorted(set(per_root_n)))),
            "images_per_prompt_global_group": ";".join(map(str, sorted(set(per_prompt_n)))),
            "reference_pool_size_per_prompt": ";".join(map(str, sorted(set(pool[b.prompt_id.unique()])))),
            "n_images_counted": str(len(b)),
            "alpha_values": ";".join(sorted(set(b.alpha)))}


def summary_chart(exp: str, img: pd.DataFrame, points: dict, extra_key: str | None = None) -> pd.DataFrame:
    s = read(MET / f"{exp}_summary.csv")
    rows = []
    for _, r in s.iterrows():
        k = step_int(r.branch_step)
        c = counts(img, exp, r.operator, k, None if extra_key is None else r[extra_key])
        rows.append({"experiment": exp, **r.to_dict(), "branch_step_index": str(k),
                     "remaining_evals": r.evals_per_branch, "branch_sigma": points[k]["sigma"],
                     "branch_timestep": points[k]["timestep"], **c, "ci_level": "0.95",
                     "n_bootstrap": N_BOOT[exp], "source_file": f"results/metrics/{exp}_summary.csv"})
    return pd.DataFrame(rows)


def equal_compute_chart(img: pd.DataFrame, points: dict) -> pd.DataFrame:
    e = read(MET / "equal_compute_equal_compute.csv")
    paired = json.loads((MET / "equal_compute_paired_vs_reduced.json").read_text())
    ec = img[img.exp == "equal_compute"]
    rows = []
    for _, r in e.iterrows():
        ev = str(step_int(r.evals_per_image))
        if r.arm == "independent_reduced":
            g = ec[(ec.kind == "reduced") & (ec.model_evals == ev)]
            op, a, k, sig, ts, pd_ = "", "", "", "", "", {}
            shared = ""
        else:
            op = r.arm.split(":")[1]
            g = ec[(ec.kind == "branch") & (ec.operator == op) & (ec.model_evals == ev)]
            ks = sorted({step_int(x) for x in g.branch_step})
            assert len(ks) == 1
            k = ks[0]
            a = ";".join(sorted(set(g.alpha)))
            sig, ts = points[k]["sigma"], points[k]["timestep"]
            pd_ = paired.get(f"{op}@{ev}", {})
            shared = ";".join(sorted(set(g.shared_from) - {""}))
        rows.append({
            "experiment": "equal_compute", "arm": r.arm, "arm_type": "independent" if not op else "reuse",
            "operator": op, "alpha": a, "evals_per_image": r.evals_per_image,
            "forward_passes_per_image": ";".join(sorted(set(g.forward_passes))),
            "branch_step_index": str(k), "branch_sigma": sig, "branch_timestep": ts,
            "independent_num_steps": ev if not op else "",
            "drr_dino": r.drr_dino, "drr_dino_lo": r.lo, "drr_dino_hi": r.hi,
            "clip_score": r.clip_score, "quality": r.quality, "artifact_rate": r.artifact_rate,
            "sec_per_image": r.sec_per_image, "n_images_counted": str(len(g)), "n_prompts": str(g.prompt_id.nunique()),
            "group_size": "5", "images_shared_from": shared,
            "paired_diff_vs_independent": str(pd_["mean_diff_drr"]) if pd_ else "",
            "paired_diff_lo": str(pd_["ci"][0]) if pd_ else "", "paired_diff_hi": str(pd_["ci"][1]) if pd_ else "",
            "ci_level": "0.95", "n_bootstrap": "2000",
            "source_file": "results/metrics/equal_compute_equal_compute.csv; equal_compute_paired_vs_reduced.json"})
    return pd.DataFrame(rows)


def reference_rows() -> pd.DataFrame:
    rows = []
    for exp in EXPS:
        p = MET / f"{exp}_reference.json"
        if p.exists():
            d = json.loads(p.read_text())
            rows.append({"experiment": exp, "pool": "independent full-schedule images (kind root + ref)",
                         **{k: repr(v) if isinstance(v, float) else str(v) for k, v in d.items()},
                         "source_file": f"results/metrics/{exp}_reference.json"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics (long format, no recomputation)

def statistics_long(points: dict) -> pd.DataFrame:
    rows = []
    scheme_b = "hierarchical percentile bootstrap: resample prompts, then roots within prompt (with replacement)"
    for exp in ["calibration", "smoke", "branching"]:
        s = read(MET / f"{exp}_summary.csv")
        for _, r in s.iterrows():
            for stat, est, lo, hi in [("root_conditional_DRR_DINOv2", r.drr_dino, r.drr_dino_lo, r.drr_dino_hi),
                                      ("root_conditional_DRR_CLIP", r.drr_clip, r.drr_clip_lo, r.drr_clip_hi)]:
                rows.append({"experiment": exp, "statistic": stat, "comparison": "reuse vs independent reference pool",
                             "operator": r.operator, "alpha": r.get("alpha", ""),
                             "branch_step_index": str(step_int(r.branch_step)), "evals_per_image": r.evals_per_branch,
                             "estimate": est, "ci_lower": lo, "ci_upper": hi, "ci_level": "0.95",
                             "n_bootstrap": N_BOOT[exp], "bootstrap_seed": "0", "resampling_scheme": scheme_b,
                             "source_file": f"results/metrics/{exp}_summary.csv"})
    e = read(MET / "equal_compute_equal_compute.csv")
    for _, r in e.iterrows():
        rows.append({"experiment": "equal_compute", "statistic": "root_conditional_DRR_DINOv2",
                     "comparison": f"{r.arm} vs independent reference pool", "operator": r.arm.split(":")[-1]
                     if ":" in r.arm else "", "alpha": "", "branch_step_index": "", "evals_per_image": r.evals_per_image,
                     "estimate": r.drr_dino, "ci_lower": r.lo, "ci_upper": r.hi, "ci_level": "0.95",
                     "n_bootstrap": "2000", "bootstrap_seed": "0", "resampling_scheme": scheme_b,
                     "source_file": "results/metrics/equal_compute_equal_compute.csv"})
    for key, v in json.loads((MET / "equal_compute_paired_vs_reduced.json").read_text()).items():
        op, b = key.split("@")
        rows.append({"experiment": "equal_compute", "statistic": "paired_difference_DRR_DINOv2",
                     "comparison": f"reuse:{op} minus independent_reduced at equal evaluations",
                     "operator": op, "alpha": "", "branch_step_index": "", "evals_per_image": b,
                     "estimate": str(v["mean_diff_drr"]), "ci_lower": str(v["ci"][0]), "ci_upper": str(v["ci"][1]),
                     "ci_level": "0.95", "n_bootstrap": "2000", "bootstrap_seed": "0",
                     "resampling_scheme": scheme_b + "; pairs matched by prompt and group index (reuse root r_i "
                                                     "with the i-th 5-image independent group)",
                     "source_file": "results/metrics/equal_compute_paired_vs_reduced.json"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- qualitative grid contents (replayed selection)

def grid_contents() -> pd.DataFrame:
    """Re-derive which logged images appear in each qualitative grid by replaying the selection logic
    that built the grid (filters and sorts on existing tables only)."""
    cal = read(MET / "calibration_metrics.csv")
    smk = read(MET / "smoke_metrics.csv")
    brn = read(MET / "branching_metrics.csv")
    eqc = read(MET / "equal_compute_metrics.csv")
    out = []

    def add(grid, items, cols, source, note=""):
        for i, (label, path, src) in enumerate(items):
            out.append({"grid_file": grid, "position": str(i), "row": str(i // cols), "col": str(i % cols),
                        "row_label": label, "image": path, "source_table": src, "selection_note": note})

    def root_of(df, pid, rid):
        return df[(df.kind == "root") & (df.prompt_id == pid) & (df.root_id == rid)].image.iloc[0]

    # calibration_grid.png (built 2026-12-08 20:58 from the first calibration sweep)
    first = cal[cal.operator.isin(["gaussian", "noise_aware"]) | (cal.kind != "branch")]
    br = first[first.kind == "branch"].copy()
    br["_a"] = br.alpha.astype(float); br["_k"] = br.branch_step.astype(float)
    br = br.sort_values(["root_id", "_a", "operator", "_k", "key"])
    items = []
    for (r, a, o, k), g in br.groupby(["root_id", "_a", "operator", "_k"], sort=False):
        lab = f"{r} {o} alpha={a:g} step={int(k)}"
        items += [(lab + " | root", root_of(cal, "open_soccer", r), "calibration")] + \
                 [(lab, p, "calibration") for p in g.image]
    add("calibration_grid.png", items, 4, "calibration",
        "root image shown is the first-run PNG; that file was later overwritten (same seed)")
    ind = cal[cal.kind.isin(["root", "ref"])]
    add("calibration_independent.png", [("independent full-schedule", p, "calibration") for p in ind.image.iloc[:6]],
        6, "calibration", "first 6 independent rows in log order; roots shown are first-run PNGs")
    # calibration_grid_noise_resample.png (calibrate_alpha.py, 21:30)
    b = cal[(cal.kind == "branch") & (cal.root_id == "r0") & (cal.operator == "noise_resample")].copy()
    b["_a"] = b.alpha.astype(float); b["_k"] = b.branch_step.astype(float)
    items = []
    for (a, o, k), g in b.sort_values(["_a", "operator", "_k", "key"]).groupby(["_a", "operator", "_k"], sort=False):
        lab = f"r0 noise_resample beta={a:g} step={int(k)}"
        items += [(lab + " | root", root_of(cal, "open_soccer", "r0"), "calibration")] + \
                 [(lab, p, "calibration") for p in g.image]
    add("calibration_grid_noise_resample.png", items, 4, "calibration",
        "root shown is the second-run PNG (current file)")
    # smoke_grid.png
    items = []
    s = smk[smk.kind == "branch"].copy(); s["_k"] = s.branch_step.astype(float)
    for (pid, rid, k, op), g in s.groupby(["prompt_id", "root_id", "_k", "operator"]):
        lab = f"{rid} {op} step={int(k)}"
        items += [(lab + " | root", root_of(smk, pid, rid), "smoke")] + \
                 [(lab, p, "smoke") for p in g.sort_values("key").image]
    add("smoke_grid.png", items, 4, "smoke")
    # artifact_check.png (2026-12-09 06:23, branching table before the 10% rows; Gaussian only)
    items = []
    for pid in ["art_watercolor", "open_village", "open_soccer"]:
        g = brn[brn.prompt_id == pid].copy(); g["_s"] = g.artifact_score.astype(float)
        ind = g[g.kind.isin(["root", "ref"])].sort_values("_s")
        ga = g[(g.kind == "branch") & (g.operator == "gaussian")]
        flag = ga[ga.artifact == "True"].sort_values("_s", ascending=False)
        clean = ga[ga.artifact == "False"].sort_values("_s", ascending=False)
        items += [(f"{pid} independent median artifact_score", ind.image.iloc[len(ind) // 2], "branching"),
                  (f"{pid} independent max artifact_score", ind.image.iloc[-1], "branching")]
        items += [(f"{pid} flagged gaussian (top 4)", p, "branching") for p in flag.image.head(4)]
        items += [(f"{pid} highest-scoring unflagged gaussian", p, "branching") for p in clean.image.head(2)]
    add("artifact_check.png", items, 8, "branching")
    # artifact_check_fullres.png
    w = brn[(brn.prompt_id == "art_watercolor") & (brn.kind == "branch") & (brn.operator == "gaussian")].copy()
    w["_s"] = w.artifact_score.astype(float)
    top = w.sort_values("_s", ascending=False).iloc[0]
    nr = brn[(brn.prompt_id == "art_watercolor") & (brn.kind == "branch") & (brn.operator == "noise_resample")
             & (brn.root_id == top.root_id) & (brn.branch_step == top.branch_step)].iloc[0]
    add("artifact_check_fullres.png", [("root", root_of(brn, "art_watercolor", top.root_id), "branching"),
                                       ("most-flagged gaussian branch", top.image, "branching"),
                                       ("noise_resample, same root and step", nr.image, "branching")], 3, "branching")
    # equal_compute_visual.png (06:46)
    items = []
    for pid in ["human_chef", "comp_car_house"]:
        g = eqc[eqc.prompt_id == pid]
        items += [(f"{pid} independent 40 steps (ref)", p, "equal_compute")
                  for p in g[g.kind == "ref"].sort_values("root_id").image.head(4)]
        for bdg in [30, 20, 10]:
            items += [(f"{pid} independent {bdg} steps", p, "equal_compute") for p in
                      g[(g.kind == "reduced") & (g.num_steps == str(bdg))].sort_values("root_id").image.head(4)]
            items += [(f"{pid} reuse noise_resample r0, {bdg} remaining evals", p, "equal_compute") for p in
                      g[(g.kind == "branch") & (g.operator == "noise_resample") & (g.branch_step.map(step_int) == 40 - bdg)
                        & (g.root_id == "r0")].sort_values("key").image.head(4)]
    add("equal_compute_visual.png", items, 4, "equal_compute")
    # branch_10pct_check.png (09:59)
    items = []
    for pid in ["open_village", "human_chef", "comp_car_house"]:
        g = eqc[eqc.prompt_id == pid]
        items += [(f"{pid} root r0", root_of(brn, pid, "r0"), "branching")]
        items += [(f"{pid} reuse 10% r0", p, "equal_compute") for p in
                  g[(g.kind == "branch") & (g.branch_step.map(step_int) == 4) & (g.root_id == "r0")
                    & (g.operator == "noise_resample")].sort_values("key").image]
        items += [(f"{pid} independent 36 steps", p, "equal_compute") for p in
                  g[(g.kind == "reduced") & (g.num_steps == "36")].sort_values("root_id").image.head(6)]
    add("branch_10pct_check.png", items, 6, "branching + equal_compute")
    # report figures (scripts/make_report_pdf.py)
    items = []
    for op, a, k, lab in [("gaussian", 0.25, 10, "Gaussian α=0.25"), ("gaussian", 0.5, 10, "Gaussian α=0.5"),
                          ("gaussian", 1.0, 10, "Gaussian α=1.0"), ("noise_aware", 1.0, 10, "Noise-aware α=1.0"),
                          ("noise_resample", 0.3, 10, "Noise-resample β=0.3"),
                          ("noise_resample", 1.0, 10, "Noise-resample β=1.0")]:
        cb = cal[(cal.kind == "branch") & (cal.root_id == "r0") & (cal.operator == op)]
        g = cb[(cb.alpha.astype(float) == a) & (cb.branch_step.map(step_int) == k)].sort_values("key")
        items += [(lab + " | root", root_of(cal, "open_soccer", "r0"), "calibration")] + \
                 [(lab, p, "calibration") for p in g.image.head(3)]
    add("report_fig1_calibration.png", items, 4, "calibration", "root shown is the second-run PNG (current file)")
    items = []
    for pid in ["human_chef", "art_watercolor"]:
        g = brn[brn.prompt_id == pid]
        for k, frac in [(4, "10%"), (10, "25%"), (22, "55%"), (28, "70%")]:
            items += [(f"{pid} branch at {frac} | root", root_of(brn, pid, "r0"), "branching")]
            items += [(f"{pid} branch at {frac}", p, "branching") for p in
                      g[(g.kind == "branch") & (g.root_id == "r0") & (g.operator == "noise_resample")
                        & (g.branch_step.map(step_int) == k)].sort_values("key").image.head(4)]
    add("report_fig4_branch_points.png", items, 5, "branching")
    items = []
    g = eqc[eqc.prompt_id == "human_chef"]
    for bdg in [30, 20, 10]:
        items += [(f"Independent {bdg} steps", p, "equal_compute") for p in
                  g[(g.kind == "reduced") & (g.num_steps == str(bdg))].sort_values("root_id").image.head(5)]
        items += [(f"Reuse (NR) {bdg} evals", p, "equal_compute") for p in
                  g[(g.kind == "branch") & (g.operator == "noise_resample") & (g.branch_step.map(step_int) == 40 - bdg)
                    & (g.root_id == "r0")].sort_values("key").image.head(5)]
    add("report_fig7_equal_compute_visual.png", items, 5, "equal_compute")
    items = []
    for pid in ["open_village", "human_chef", "comp_car_house"]:
        g = eqc[eqc.prompt_id == pid]
        items += [(f"{pid} root + reuse at 10%", root_of(brn, pid, "r0"), "branching")]
        items += [(f"{pid} root + reuse at 10%", p, "equal_compute") for p in
                  g[(g.kind == "branch") & (g.branch_step.map(step_int) == 4) & (g.root_id == "r0")
                    & (g.operator == "noise_resample")].sort_values("key").image]
        items += [(f"{pid} independent 36 steps", p, "equal_compute") for p in
                  g[(g.kind == "reduced") & (g.num_steps == "36")].sort_values("root_id").image.head(6)]
    add("report_fig8_10pct.png", items, 6, "branching + equal_compute")
    items = []
    for pid in ["art_watercolor", "open_soccer", "human_chef"]:
        g = brn[brn.prompt_id == pid]
        for op, lab in [("noise_resample", "noise-resample β=1"), ("gaussian", "Gaussian α=0.25")]:
            items += [(f"{pid} {lab} | root", root_of(brn, pid, "r0"), "branching")]
            items += [(f"{pid} {lab}", p, "branching") for p in
                      g[(g.kind == "branch") & (g.branch_step.map(step_int) == 4) & (g.root_id == "r0")
                        & (g.operator == op)].sort_values("key").image]
    add("report_fig9_10pct_paired.png", items, 6, "branching",
        "follow-up condition; columns with the same branch index share state and noise")
    add("benchmark.png", [("benchmark image, open_soccer, seed 1234, 40 steps", "results/images/benchmark.png",
                           "benchmark")], 1, "benchmark", "not part of any experiment table")

    df = pd.DataFrame(out)
    # attach identifiers from the per-image tables (first match by image path, experiment preferred)
    allimg = pd.concat([read(MET / f"{e}_metrics.csv").assign(_exp=e) for e in EXPS], ignore_index=True)
    keep = ["_exp", "key", "kind", "prompt_id", "root_id", "root_seed", "branch_seed", "operator", "alpha",
            "branch_step", "branch_sigma", "num_steps", "artifact_score", "artifact"]
    rows = []
    for _, r in df.iterrows():
        src = r.source_table.split(" + ")
        m = allimg[(allimg.image == r.image) & (allimg._exp.isin(src))]
        rows.append({**r.to_dict(), **({k: m.iloc[0][k] for k in keep} if len(m) else {k: "" for k in keep})})
    return pd.DataFrame(rows).rename(columns={"_exp": "experiment"})


# ---------------------------------------------------------------- main

def main() -> None:
    for sub in ["chart_data/additional_chart_data", "raw_data/original_metric_outputs", "figures/charts",
                "figures/qualitative_image_grids", "reproducibility/hf_model_configs", "reports"]:
        (PKG / sub).mkdir(parents=True, exist_ok=True)
    points = schedule_points()
    img = per_image(points)

    # chart data
    write(summary_chart("branching", img, points), PKG / "chart_data/diversity_vs_branching.csv")
    write(equal_compute_chart(img, points), PKG / "chart_data/equal_compute_comparison.csv")
    cal = summary_chart("calibration", img, points, extra_key="alpha")
    cref = json.loads((MET / "calibration_reference.json").read_text())
    for k, v in cref.items():
        cal[f"reference_{k}"] = repr(v) if isinstance(v, float) else str(v)
    write(cal, PKG / "chart_data/perturbation_calibration.csv")
    bs = summary_chart("branching", img, points)
    qa = bs[["experiment", "operator", "branch_step_index", "branch_frac", "branch_sigma", "remaining_evals",
             "savings_per_regen", "session_savings", "clip_score", "quality", "artifact_rate", "artifact_score",
             "rms_ratio", "sec_per_image", "n_images", "source_file"]].copy()
    qa.insert(1, "arm", "reuse")
    ref = json.loads((MET / "branching_reference.json").read_text())
    qa = pd.concat([qa, pd.DataFrame([{
        "experiment": "branching", "arm": "independent_full_schedule_reference", "operator": "", "branch_step_index": "",
        "branch_frac": "0", "branch_sigma": "", "remaining_evals": "40", "savings_per_regen": "0", "session_savings": "0",
        "clip_score": repr(ref["clip_score"]), "clip_score_std": repr(ref["clip_score_std"]),
        "quality": repr(ref["quality"]), "artifact_rate": repr(ref["artifact_rate"]), "artifact_score": "",
        "rms_ratio": "", "sec_per_image": repr(ref["sec_per_image"]), "n_images": str(ref["n_images"]),
        "source_file": "results/metrics/branching_reference.json"}])], ignore_index=True).fillna("")
    write(qa, PKG / "chart_data/quality_and_adherence.csv")
    rv = bs[["experiment", "operator", "branch_step_index", "branch_frac", "branch_sigma", "remaining_evals",
             "vendi_dino_root_mean", "vendi_dino_global_mean", "branches_per_root", "images_per_prompt_global_group",
             "n_prompts", "n_roots_total", "source_file"]]
    write(rv, PKG / "chart_data/root_vs_global_vendi.csv")
    write(summary_chart("smoke", img, points), PKG / "chart_data/additional_chart_data/smoke_summary_chart_data.csv")
    write(reference_rows(), PKG / "chart_data/additional_chart_data/reference_pools.csv")
    bench = json.loads((MET / "benchmark.json").read_text())
    flat = {**{f"config.{k}": v for k, v in bench["config"].items()},
            **{k: v for k, v in bench.items() if k not in ("config", "projection")},
            **{f"projection.{k}": v for k, v in bench["projection"].items()}}
    write(pd.DataFrame([{k: repr(v) if isinstance(v, float) else str(v) for k, v in flat.items()}]),
          PKG / "chart_data/additional_chart_data/benchmark.csv")
    sg = json.loads((MET / "smoke_go_no_go.json").read_text())
    write(pd.DataFrame([{k: repr(v) if isinstance(v, float) else str(v) for k, v in sg.items()}]),
          PKG / "chart_data/additional_chart_data/smoke_timing_projection.csv")

    # raw data
    write(img, PKG / "raw_data/per_image_metrics.csv")
    write(per_root(img), PKG / "raw_data/per_root_metrics.csv")
    write(statistics_long(points), PKG / "raw_data/statistical_comparisons.csv")
    write(trajectory_index(), PKG / "raw_data/trajectory_state_index.csv")
    with open(PKG / "raw_data/experiment_metadata.jsonl", "w") as out:
        for exp in EXPS:
            out.write((MET / f"{exp}_generation.jsonl").read_text())
    for f in sorted(MET.iterdir()):
        shutil.copy2(f, PKG / "raw_data/original_metric_outputs" / f.name)
    arch = ROOT / "results/archive/pre_gaussian_10pct/metrics"
    dst = PKG / "raw_data/original_metric_outputs_pre_gaussian_10pct"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(arch, dst)
    write(pd.DataFrame([
        {"value_id": f"per_prompt_drr_noise_resample_{frac}_{p}", "experiment": "branching",
         "operator": "noise_resample", "branch_fraction": frac, "prompt_id": p, "drr_dino_rounded_2dp": v,
         "precision": "2 decimal places only", "source": "results/pilot_report.md section 3.1 (values printed by an "
         "ad hoc session computation on 2026-12-09; full-precision values were never written to a file)"}
        for frac, vals in [("0.25", {"open_soccer": "0.92", "human_chef": "0.83", "comp_car_house": "0.82",
                                     "art_watercolor": "0.81", "open_village": "0.72"}),
                           ("0.10", {"open_soccer": "0.97", "human_chef": "0.92", "comp_car_house": "1.12",
                                     "art_watercolor": "0.88", "open_village": "0.93"})]
        for p, v in vals.items()]), PKG / "raw_data/report_only_values.csv")

    # figures
    charts = ["branching_drr_vs_savings.png", "branching_root_vs_global.png", "branching_quality_adherence.png",
              "equal_compute_equal_compute.png", "smoke_drr_vs_savings.png", "smoke_root_vs_global.png",
              "smoke_quality_adherence.png"]
    for c in charts:
        shutil.copy2(FIG / c, PKG / "figures/charts" / c)
    for g in ["calibration_grid.png", "calibration_grid_noise_resample.png", "calibration_independent.png",
              "smoke_grid.png", "artifact_check.png", "artifact_check_fullres.png", "equal_compute_visual.png",
              "branch_10pct_check.png"]:
        shutil.copy2(FIG / g, PKG / "figures/qualitative_image_grids" / g)
    for src, dst in [("fig_calibration.png", "report_fig1_calibration.png"),
                     ("fig_branch_points.png", "report_fig4_branch_points.png"),
                     ("fig_equal_compute_visual.png", "report_fig7_equal_compute_visual.png"),
                     ("fig_10pct.png", "report_fig8_10pct.png"),
                     ("fig_10pct_paired.png", "report_fig9_10pct_paired.png")]:
        shutil.copy2(REP / src, PKG / "figures/qualitative_image_grids" / dst)
    shutil.copy2(ROOT / "results/images/benchmark.png", PKG / "figures/qualitative_image_grids/benchmark.png")
    write(grid_contents(), PKG / "figures/qualitative_grid_contents.csv")

    # reproducibility
    rp = PKG / "reproducibility"
    shutil.copy2(ROOT / "prompts/development.json", rp / "prompts.json")
    shutil.copy2(ROOT / "configs/model.yaml", rp / "model_config.yaml")
    for f in ["model_index.json", "scheduler/scheduler_config.json", "transformer/config.json", "vae/config.json"]:
        shutil.copy2(HF / f, rp / "hf_model_configs" / f.replace("/", "__"))
    hf_sched = json.loads((HF / "scheduler/scheduler_config.json").read_text())
    (rp / "scheduler_config.yaml").write_text(
        "# Scheduler configuration used by the pilot (generated from existing artifacts).\n"
        "# hf_scheduler_config: verbatim from the pinned model revision (hf_model_configs/scheduler__scheduler_config.json).\n"
        "# recorded_schedule_points: sigma/timestep stored in cached trajectory states (results/trajectories).\n"
        "# The full 41-point sigma grid was not written to disk; it is produced by\n"
        "# FlowMatchEulerDiscreteScheduler.set_timesteps(40) (src/scheduler.py: make_schedule).\n"
        + yaml.safe_dump({
            "hf_scheduler_config": hf_sched,
            "model_revision": "b940f670f0eda2d07fbb75229e779da1ad11eb80",
            "sampler": {"type": "custom explicit Euler (src/generation.py: Sampler.denoise)",
                        "update": "z <- z + (sigma[i+1] - sigma[i]) * v_guided(z, timestep[i])",
                        "guidance": "classifier-free, v = v_uncond + 4.5 * (v_cond - v_uncond); negative prompt ''",
                        "latent_state_dtype": "float32 on CPU", "transformer_dtype": "bfloat16 on MPS",
                        "reference_num_steps": 40, "reduced_step_schedules": [36, 30, 20, 10],
                        "reduced_step_note": "independent reduced-step images use their own set_timesteps(n) grid"},
            "schedule_fingerprint_40_steps": points[4]["fingerprint"],
            "recorded_schedule_points": [{"step_index": k, "fraction_of_40_steps_completed": k / 40,
                                          "sigma": float(v["sigma"]), "timestep": float(v["timestep"])}
                                         for k, v in sorted(points.items())],
        }, sort_keys=False, allow_unicode=True))
    seeds = {"scheme": {
        "global_seed": 1234,
        "root_seed": "1234 + 1000 * prompt_index + r   (r = 0,1,2; prompt_index = position in prompts.json)",
        "reference_seed": "1234 + 1000 * prompt_index + 500 + j   (kind 'ref', j = 0..9; calibration j = 0..3; smoke j = 0..2)",
        "reduced_step_seed": "1234 + 1000 * prompt_index + 700 + j   (kind 'reduced', j = 0..14, same seeds at every budget)",
        "branch_seed": "zlib.crc32('prompt_id|root_id|branch_step|b|1234') & 0x7FFFFFFF  (b = branch index; identical "
                       "across operators, so operator comparisons are paired)",
        "noise_generator": "torch.Generator('cpu').manual_seed(seed); torch.randn(1,16,64,64, float32)",
        "bootstrap_seed": "numpy default_rng(0) for every hierarchical bootstrap and reference subsampling call",
        "note": "identical seeds are reused across experiments, so e.g. branching and equal_compute contain "
                "identical root/ref images and identical branches at shared branch steps"},
        "per_image": [{"row_uid": r.row_uid, "kind": r.kind, "prompt_id": r.prompt_id, "root_id": r.root_id,
                       "root_seed": int(float(r.root_seed)),
                       "branch_seed": int(float(r.branch_seed)) if r.branch_seed else None}
                      for r in img.itertuples()]}
    (rp / "seeds.json").write_text(json.dumps(seeds, indent=1))

    def cmd(c):
        try:
            return subprocess.run(c, capture_output=True, text=True, timeout=60, shell=True).stdout.strip()
        except Exception as e:  # pragma: no cover
            return f"unavailable: {e}"
    env = {
        "run_time_manifests": {e: json.loads((MET / f"{e}_env.json").read_text()) for e in EXPS},
        "benchmark_config": bench["config"],
        "pinned_requirements_file": (ROOT / "requirements.txt").read_text().splitlines(),
        "captured_at_packaging_time": {
            "note": "captured on " + datetime.now().isoformat(timespec="seconds") + "; reflects the environment at "
                    "packaging, not necessarily at run time (pypdfium2 was installed and removed between runs "
                    "only for PDF previews)",
            "python": cmd(f"{ROOT}/.venv/bin/python --version"),
            "pip_freeze": cmd(f"uv pip freeze --python {ROOT}/.venv/bin/python").splitlines(),
            "os": cmd("sw_vers"), "chip": cmd("sysctl -n machdep.cpu.brand_string"),
            "memory_bytes": cmd("sysctl -n hw.memsize")},
        "embedding_models": {"dinov2": "facebook/dinov2-small (CLS token)", "clip": "openai/clip-vit-base-patch32"},
    }
    (rp / "environment_manifest.json").write_text(json.dumps(env, indent=1))
    snap = rp / "code_snapshot"
    if snap.exists():
        shutil.rmtree(snap)
    for d in ["src", "experiments", "scripts", "tests", "configs", "prompts"]:
        shutil.copytree(ROOT / d, snap / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in ["requirements.txt", "pytest.ini", "README.md", ".gitignore"]:
        shutil.copy2(ROOT / f, snap / f)

    # reports
    shutil.copy2(ROOT / "results/pilot_report.pdf", PKG / "reports/latest_pilot_report.pdf")
    shutil.copy2(ROOT / "results/pilot_report.md", PKG / "reports/latest_pilot_report.md")
    shutil.copy2(ROOT / "diversity_constrained_trajectory_reuse_revised.md", PKG / "reports/revised_research_proposal.md")
    revised = (ROOT / "diversity_constrained_trajectory_reuse_revised.md").read_text()
    body = revised[revised.index("## 1. Abstract"):]
    header = (
        "<!--\nPROVENANCE: the original file diversity_constrained_trajectory_reuse.md was deleted on 2026-12-09 at the\n"
        "user's request (no git history, not in Trash). This copy was assembled as follows:\n"
        "  * Sections 1-33: copied verbatim from the 'Historical implementation plan (preserved verbatim)' part of\n"
        "    diversity_constrained_trajectory_reuse_revised.md.\n"
        "  * Title block (first six lines below): transcribed from the assistant's read of the original file at the\n"
        "    start of the 2026-12-08 session. Not byte-verified against the deleted file.\n-->\n\n"
        "# Diversity-Constrained Trajectory Reuse in Flow-Matching Models\n\n"
        "## A training-free approach to efficient and diverse image regeneration\n\n"
        "**Document:** Research proposal and experimental implementation plan  \n"
        "**Status:** Proposed research; no experimental results yet  \n"
        "**Scope:** Two-to-three-day feasibility pilot, followed by an extended study if justified  \n"
        "**Primary metric:** Root-conditional DINOv2 Vendi Score\n\n")
    (PKG / "reports/original_research_proposal.md").write_text(header + body)

    # experiment design as executed
    pilot = yaml.safe_load((ROOT / "configs/pilot.yaml").read_text())
    design = {
        "note": "Executed design reconstructed from configs/pilot.yaml, experiment scripts and the logged metadata. "
                "configs/pilot.yaml is copied verbatim to reproducibility/code_snapshot/configs/pilot.yaml.",
        "shared": {"model": "stabilityai/stable-diffusion-3.5-medium",
                   "revision": "b940f670f0eda2d07fbb75229e779da1ad11eb80", "resolution": 512,
                   "reference_num_steps": 40, "guidance_scale": 4.5, "scheduler_shift": 3.0,
                   "prompts": "reproducibility/prompts.json (5 development prompts; no held-out prompts)",
                   "global_seed": pilot["seed"], "magnitudes_used_in_smoke_branching_equal_compute": pilot["magnitudes"]},
        "experiments": {
            "calibration": {"script": "experiments/calibrate_alpha.py", "prompt": "open_soccer", "roots": 2,
                            "independent_refs": 4, "branch_steps": [10, 22], "branches_per_root": 3,
                            "sweep_1": {"run": "2026-12-08 ~20:20-20:58", "operators": ["gaussian", "noise_aware"],
                                        "alphas": [0.25, 0.5, 1.0]},
                            "sweep_2": {"run": "2026-12-08 ~21:13-21:30", "operators": ["noise_resample"],
                                        "betas": [0.3, 0.6, 1.0]},
                            "n_bootstrap": 300, "images_logged": int((img.exp == "calibration").sum())},
            "smoke": {"script": "experiments/smoke_test.py", **pilot["smoke"], "branch_steps": [10, 22],
                      "n_bootstrap": 500, "images_logged": int((img.exp == "smoke").sum())},
            "branching": {"script": "experiments/branching.py (+ experiments/branch_10pct.py)",
                          **{k: v for k, v in pilot["pilot"].items()}, "branch_steps": [10, 16, 22, 28],
                          "extension_10pct": {**pilot["extension_10pct"], "branch_step": 4},
                          "extension_10pct_gaussian": {
                              **pilot["extension_10pct_gaussian"], "branch_step": 4, "alpha": pilot["magnitudes"]["gaussian"],
                              "script": "experiments/branch_10pct_gaussian.py", "run": "2026-12-09 13:12-14:35",
                              "status": "follow-up condition added after the exploratory pilot; not preregistered",
                              "provenance": "branches from the same cached step-4 states as extension_10pct (no root "
                                            "regeneration; state files verified byte-identical before/after); branch "
                                            "seeds identical to the noise-resample 10% branches (paired)",
                              "images": 75},
                          "n_bootstrap": 2000, "images_logged": int((img.exp == "branching").sum())},
            "equal_compute": {"script": "experiments/equal_compute.py (+ experiments/branch_10pct.py)",
                              "operators": pilot["pilot"]["operators"], "roots": 3, "branches_per_root": 5,
                              "independent_refs": 10, "reduced_steps": pilot["equal_compute"]["reduced_steps"] + [36],
                              "reuse_branch_steps": [10, 20, 30, 4], "reduced_images_per_budget_per_prompt": 15,
                              "budget_36_note": "noise_resample (10% extension) and gaussian (follow-up); all 150 "
                                                "step-4 branch rows are shared from branching (shared_from = branching)",
                              "n_bootstrap": 2000, "images_logged": int((img.exp == "equal_compute").sum())},
        }}
    (PKG / "experiment_config.yaml").write_text(yaml.safe_dump(design, sort_keys=False, allow_unicode=True))

    # figure-data mapping
    m = [
        ["R2 / C1", "figures/charts/branching_drr_vs_savings.png", "Root-conditional DRR vs compute saved per regeneration",
         "chart_data/diversity_vs_branching.csv", "savings_per_regen", "drr_dino", "operator",
         "drr_dino_lo; drr_dino_hi", "PDF Figure 2. Dashed line y = 1. One point per operator x branch_step_index."],
        ["R3 / C2", "figures/charts/branching_root_vs_global.png", "Raw Vendi within a root vs across a prompt",
         "chart_data/root_vs_global_vendi.csv", "branch_frac", "vendi_dino_root_mean (solid); vendi_dino_global_mean (dashed)",
         "operator", "", "PDF Figure 3. No CIs plotted. Group sizes differ (5 vs 15 images)."],
        ["C3", "figures/charts/branching_quality_adherence.png", "CLIPScore and artifact rate vs savings",
         "chart_data/quality_and_adherence.csv", "savings_per_regen", "clip_score (left); artifact_rate (right)",
         "operator", "", "Not in the PDF. Dashed lines = arm independent_full_schedule_reference row."],
        ["R6 / C4", "figures/charts/equal_compute_equal_compute.png", "Root-conditional DRR at matched denoiser budgets",
         "chart_data/equal_compute_comparison.csv", "evals_per_image", "drr_dino", "arm", "drr_dino_lo; drr_dino_hi",
         "PDF Figure 6. Dashed line y = 1. Paired differences: paired_diff_* columns and raw_data/statistical_comparisons.csv."],
        ["C5", "figures/charts/smoke_drr_vs_savings.png", "Smoke test: DRR vs savings",
         "chart_data/additional_chart_data/smoke_summary_chart_data.csv", "savings_per_regen", "drr_dino", "operator",
         "drr_dino_lo; drr_dino_hi", "Smoke test, 1 prompt, 2 roots, 3 branches per root; n_bootstrap 500."],
        ["C6", "figures/charts/smoke_root_vs_global.png", "Smoke test: root vs global Vendi",
         "chart_data/additional_chart_data/smoke_summary_chart_data.csv", "branch_frac",
         "vendi_dino_root_mean; vendi_dino_global_mean", "operator", "", ""],
        ["C7", "figures/charts/smoke_quality_adherence.png", "Smoke test: CLIPScore and artifact rate",
         "chart_data/additional_chart_data/smoke_summary_chart_data.csv", "savings_per_regen",
         "clip_score; artifact_rate", "operator", "", "The dashed reference lines were computed in memory and never "
         "saved (smoke has no reference JSON). They are the means over the 5 smoke independent images (kind root + "
         "ref) in raw_data/per_image_metrics.csv, which this package does not compute."],
        ["R1", "figures/qualitative_image_grids/report_fig1_calibration.png", "Calibration on one open_soccer root",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "",
         "Qualitative. Numbers for these settings: chart_data/perturbation_calibration.csv."],
        ["R4", "figures/qualitative_image_grids/report_fig4_branch_points.png", "Noise-resample branches at 10/25/55/70%",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", "Qualitative."],
        ["R5", "figures/qualitative_image_grids/artifact_check_fullres.png", "Full-resolution artifact check",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", "Qualitative; artifact_score per image listed."],
        ["R7", "figures/qualitative_image_grids/report_fig7_equal_compute_visual.png", "human_chef at each budget",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", "Qualitative."],
        ["R8", "figures/qualitative_image_grids/report_fig8_10pct.png", "Reuse at 10% vs independent 36 steps",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", "Qualitative."],
        ["R9", "figures/qualitative_image_grids/report_fig9_10pct_paired.png",
         "Follow-up: paired 10% branches, noise-resample vs additive Gaussian", "figures/qualitative_grid_contents.csv",
         "", "", "row_label", "", "Qualitative. Numbers: chart_data/diversity_vs_branching.csv (branch_step_index 4)."],
        ["Q1", "figures/qualitative_image_grids/calibration_grid.png", "Calibration sweep 1 (Gaussian, noise-aware)",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", "Shows first-run root PNG."],
        ["Q2", "figures/qualitative_image_grids/calibration_grid_noise_resample.png", "Calibration sweep 2 (noise-resample)",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", ""],
        ["Q3", "figures/qualitative_image_grids/calibration_independent.png", "Calibration independent images",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", ""],
        ["Q4", "figures/qualitative_image_grids/smoke_grid.png", "Smoke test grid", "figures/qualitative_grid_contents.csv",
         "", "", "row_label", "", ""],
        ["Q5", "figures/qualitative_image_grids/artifact_check.png", "Flagged vs unflagged Gaussian branches",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", ""],
        ["Q6", "figures/qualitative_image_grids/equal_compute_visual.png", "Equal-compute visual check (2 prompts)",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", ""],
        ["Q7", "figures/qualitative_image_grids/branch_10pct_check.png", "10% branches vs 36-step independent (session check)",
         "figures/qualitative_grid_contents.csv", "", "", "row_label", "", "Same selection as R8 without labels."],
        ["Q8", "figures/qualitative_image_grids/benchmark.png", "Benchmark image", "chart_data/additional_chart_data/benchmark.csv",
         "", "", "", "", "Single image from scripts/benchmark.py."],
    ]
    write(pd.DataFrame(m, columns=["figure_id", "figure_filename", "figure_title", "source_csv", "x_axis", "y_axis",
                                   "grouping_columns", "confidence_interval_columns", "notes"]),
          PKG / "figures/figure_data_mapping.csv")

    # column inventory for the data dictionary
    inv = []
    for f in sorted(PKG.rglob("*.csv")):
        if "original_metric_outputs" in f.parts or "code_snapshot" in f.parts:
            continue
        d = read(f)
        inv += [{"file": str(f.relative_to(PKG)), "column": c, "rows": len(d)} for c in d.columns]
    write(pd.DataFrame(inv), PKG / "tools/column_inventory.csv")
    print("built", PKG)


if __name__ == "__main__":
    main()
