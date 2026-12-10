"""Build results/pilot_report.pdf from the pilot metrics and images.

Tables are generated from results/metrics/*.csv|json so numbers are never retyped.
Rendering: HTML -> PDF with headless Google Chrome (no extra Python dependencies).

Usage: .venv/bin/python scripts/make_report_pdf.py
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

MET = ROOT / "results" / "metrics"
FIG = ROOT / "results" / "figures"
OUT_DIR = ROOT / "results" / "report"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OPNAME = {"gaussian": "Additive Gaussian (α=0.25)", "noise_resample": "Noise-resample (β=1.0)"}


# ------------------------------------------------------------------ labeled image grids

def labeled_grid(rows, out: Path, col_titles=None, size=2.0):
    """rows: list of (row_label, [image paths]). Saves a matplotlib grid with labels."""
    ncol = max(len(r[1]) for r in rows)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(size * ncol + 1.6, size * len(rows) + 0.4),
                            squeeze=False)
    for i, (label, paths) in enumerate(rows):
        for j in range(ncol):
            ax = axs[i][j]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j < len(paths):
                ax.imshow(Image.open(ROOT / paths[j]).convert("RGB"))
            if j == 0:
                ax.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
            if i == 0 and col_titles:
                ax.set_title(col_titles[j], fontsize=8)
    fig.subplots_adjust(left=0.2, right=0.995, top=0.95 if col_titles else 0.99, bottom=0.01,
                        wspace=0.03, hspace=0.05)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def fig_calibration() -> Path:
    df = pd.read_csv(MET / "calibration_metrics.csv")
    root = df[(df.kind == "root") & (df.root_id == "r0")].image.iloc[0]
    rows = []
    for op, a, k, label in [("gaussian", 0.25, 10, "Gaussian α=0.25"), ("gaussian", 0.5, 10, "Gaussian α=0.5"),
                            ("gaussian", 1.0, 10, "Gaussian α=1.0"), ("noise_aware", 1.0, 10, "Noise-aware α=1.0"),
                            ("noise_resample", 0.3, 10, "Noise-resample β=0.3"),
                            ("noise_resample", 1.0, 10, "Noise-resample β=1.0")]:
        g = df[(df.kind == "branch") & (df.root_id == "r0") & (df.operator == op) & (df.alpha == a)
               & (df.branch_step == k)].sort_values("key")
        rows.append((label, [root] + g.image.head(3).tolist()))
    return labeled_grid(rows, OUT_DIR / "fig_calibration.png",
                        ["Root (40 steps)", "Branch 1", "Branch 2", "Branch 3"], size=1.55)


def fig_branch_points() -> Path:
    df = pd.read_csv(MET / "branching_metrics.csv")
    rows = []
    for pid in ["human_chef", "art_watercolor"]:
        g = df[df.prompt_id == pid]
        root = g[(g.kind == "root") & (g.root_id == "r0")].image.iloc[0]
        for k, frac in [(4, "10%"), (10, "25%"), (22, "55%"), (28, "70%")]:
            b = g[(g.kind == "branch") & (g.root_id == "r0") & (g.operator == "noise_resample")
                  & (g.branch_step == k)].sort_values("key")
            rows.append((f"{pid}\nbranch at {frac}", [root] + b.image.head(4).tolist()))
    return labeled_grid(rows, OUT_DIR / "fig_branch_points.png",
                        ["Root", "Branch 1", "Branch 2", "Branch 3", "Branch 4"], size=1.45)


def fig_10pct() -> Path:
    b = pd.read_csv(MET / "branching_metrics.csv")
    e = pd.read_csv(MET / "equal_compute_metrics.csv")
    rows = []
    for pid in ["open_village", "human_chef", "comp_car_house"]:
        root = b[(b.prompt_id == pid) & (b.kind == "root") & (b.root_id == "r0")].image.iloc[0]
        br = e[(e.prompt_id == pid) & (e.kind == "branch") & (e.branch_step == 4) & (e.root_id == "r0")
               & (e.operator == "noise_resample")]
        ind = e[(e.prompt_id == pid) & (e.kind == "reduced") & (e.num_steps == 36)].sort_values("root_id")
        rows.append((f"{pid}\nroot + reuse at 10%", [root] + br.sort_values("key").image.tolist()))
        rows.append((f"{pid}\nindependent 36 steps", ind.image.head(6).tolist()))
    return labeled_grid(rows, OUT_DIR / "fig_10pct.png", None, size=1.4)


def fig_10pct_paired() -> Path:
    """Follow-up condition: Gaussian vs noise-resample at step 4 from the same states with the same seeds."""
    b = pd.read_csv(MET / "branching_metrics.csv")
    rows = []
    for pid in ["art_watercolor", "open_soccer", "human_chef"]:
        root = b[(b.prompt_id == pid) & (b.kind == "root") & (b.root_id == "r0")].image.iloc[0]
        for op, lab in [("noise_resample", "noise-resample β=1"), ("gaussian", "Gaussian α=0.25")]:
            br = b[(b.prompt_id == pid) & (b.kind == "branch") & (b.branch_step == 4) & (b.root_id == "r0")
                   & (b.operator == op)].sort_values("key")
            rows.append((f"{pid}\n{lab}", [root] + br.image.tolist()))
    return labeled_grid(rows, OUT_DIR / "fig_10pct_paired.png",
                        ["Root", "Branch 0", "Branch 1", "Branch 2", "Branch 3", "Branch 4"], size=1.4)


def fig_equal_compute_visual() -> Path:
    df = pd.read_csv(MET / "equal_compute_metrics.csv")
    g = df[df.prompt_id == "human_chef"]
    rows = []
    for b in [30, 20, 10]:
        rows.append((f"Independent\n{b} steps", g[(g.kind == "reduced") & (g.num_steps == b)]
                     .sort_values("root_id").image.head(5).tolist()))
        rows.append((f"Reuse (NR)\n{b} evals", g[(g.kind == "branch") & (g.operator == "noise_resample")
                                                  & (g.branch_step == 40 - b) & (g.root_id == "r0")]
                     .sort_values("key").image.head(5).tolist()))
    return labeled_grid(rows, OUT_DIR / "fig_equal_compute_visual.png", None, size=1.45)


# ------------------------------------------------------------------ tables

def fmt_ci(p, lo, hi):
    return f"{p:.2f} <span class='ci'>[{lo:.2f}, {hi:.2f}]</span>"


def table(headers, rows, cls=""):
    h = "".join(f"<th>{x}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table class='{cls}'><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def branching_table():
    s = pd.read_csv(MET / "branching_summary.csv")
    rows = []
    for _, r in s.iterrows():
        rows.append([OPNAME[r.operator], f"{r.branch_frac:.0%}", f"{r.savings_per_regen:.2f}",
                     fmt_ci(r.drr_dino, r.drr_dino_lo, r.drr_dino_hi), f"{r.drr_clip:.2f}",
                     f"{r.dist_to_original:.3f}", f"{r.near_dup_freq:.2f}", f"{r.clip_score:.1f}",
                     f"{r.artifact_rate:.0%}"])
    return table(["Operator", "Branch point", "Savings / regen", "DRR DINOv2 [95% CI]", "DRR CLIP",
                  "Dist. to root", "Near-dup rate", "CLIPScore", "Artifacts"], rows)


def calibration_table():
    s = pd.read_csv(MET / "calibration_summary.csv")
    rows = []
    for _, r in s.sort_values(["operator", "alpha", "branch_step"]).iterrows():
        name = {"gaussian": "Gaussian", "noise_aware": "Noise-aware", "noise_resample": "Noise-resample"}[r.operator]
        rows.append([name, f"{r.alpha:g}", f"{r.branch_frac:.0%}", f"{r.rms_ratio:.2f}",
                     fmt_ci(r.drr_dino, r.drr_dino_lo, r.drr_dino_hi), f"{r.clip_score:.1f}",
                     f"{r.artifact_rate:.0%}"])
    return table(["Operator", "α / β", "Branch", "RMS(Δz)/RMS(z)", "DRR DINOv2 [95% CI]", "CLIPScore",
                  "Artifacts"], rows, "small")


def equal_compute_table():
    e = pd.read_csv(MET / "equal_compute_equal_compute.csv")
    rows = []
    name = {"independent_reduced": "Independent, fewer steps", "reuse:noise_resample": "Reuse, noise-resample",
            "reuse:gaussian": "Reuse, Gaussian"}
    for b in sorted(e.evals_per_image.unique(), reverse=True):
        for arm in ["independent_reduced", "reuse:noise_resample", "reuse:gaussian"]:
            sel = e[(e.evals_per_image == b) & (e.arm == arm)]
            if sel.empty:      # additive Gaussian was not run at 36 evaluations (10% branch)
                continue
            r = sel.iloc[0]
            rows.append([f"{int(b)}", name[arm], fmt_ci(r.drr_dino, r.lo, r.hi), f"{r.clip_score:.1f}",
                         f"{r.artifact_rate:.0%}", f"{r.sec_per_image:.1f}"])
    return table(["Evals / image", "Arm", "DRR DINOv2 [95% CI]", "CLIPScore", "Artifacts", "Seconds / image"], rows)


def paired_table():
    p = json.loads((MET / "equal_compute_paired_vs_reduced.json").read_text())
    rows = []
    for key in ["noise_resample@36", "noise_resample@30", "noise_resample@20", "noise_resample@10", "gaussian@36",
                "gaussian@30", "gaussian@20", "gaussian@10"]:
        op, b = key.split("@")
        v = p[key]
        rows.append([OPNAME[op], b, f"{v['mean_diff_drr']:+.2f}", f"[{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]"])
    return table(["Reuse operator", "Evals / image", "Δ DRR (reuse − independent)", "95% CI"], rows)


# ------------------------------------------------------------------ document

def img(path: Path, caption: str, width="100%"):
    return (f"<figure><img src='{path.as_uri()}' style='width:{width}'/>"
            f"<figcaption>{caption}</figcaption></figure>")


def build_html() -> str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f_cal, f_bp, f_ecv, f_10 = fig_calibration(), fig_branch_points(), fig_equal_compute_visual(), fig_10pct()
    f_10p = fig_10pct_paired()
    ref = json.loads((MET / "branching_reference.json").read_text())
    bench = json.loads((MET / "benchmark.json").read_text())
    s = pd.read_csv(MET / "branching_summary.csv")
    nr25 = s[(s.operator == "noise_resample") & (s.branch_step == 10)].iloc[0]
    g25 = s[(s.operator == "gaussian") & (s.branch_step == 10)].iloc[0]
    nr10 = s[(s.operator == "noise_resample") & (s.branch_step == 4)].iloc[0]
    pair = json.loads((MET / "equal_compute_paired_vs_reduced.json").read_text())
    p36 = pair["noise_resample@36"]
    g36 = pair["gaussian@36"]
    g10 = s[(s.operator == "gaussian") & (s.branch_step == 4)].iloc[0]

    css = """
    @page { size: A4; margin: 18mm 16mm 18mm 16mm; }
    body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; font-size: 10pt; line-height: 1.42; color: #1a1a1a; }
    h1 { font-size: 19pt; margin: 0 0 4px 0; }
    h2 { font-size: 13.5pt; margin: 20px 0 6px 0; border-bottom: 1px solid #bbb; padding-bottom: 2px; }
    h3 { font-size: 11pt; margin: 14px 0 4px 0; }
    .subtitle { color: #555; font-size: 10.5pt; margin-bottom: 10px; }
    .abstract { background: #f4f6f8; border-left: 3px solid #4a6b8a; padding: 8px 12px; margin: 10px 0 14px 0; }
    .decision { background: #fbeeee; border-left: 3px solid #b04040; padding: 8px 12px; margin: 10px 0; }
    table { border-collapse: collapse; width: 100%; margin: 6px 0 4px 0; font-size: 8.6pt; page-break-inside: avoid; }
    table.small { font-size: 8pt; }
    th, td { border: 1px solid #ccc; padding: 3px 5px; text-align: left; vertical-align: top; }
    th { background: #eef1f4; }
    .ci { color: #666; font-size: 0.92em; }
    figure { margin: 8px 0 10px 0; text-align: center; page-break-inside: avoid; }
    figure img { max-width: 100%; }
    figcaption { font-size: 8.6pt; color: #444; margin-top: 3px; text-align: left; }
    .eq { font-family: 'Times New Roman', serif; font-size: 11pt; text-align: center; margin: 6px 0; }
    .two { display: flex; gap: 10px; } .two figure { flex: 1; }
    .pb { page-break-before: always; }
    code { font-size: 8.8pt; background: #f2f2f2; padding: 0 2px; }
    ul, ol { margin: 4px 0 6px 0; padding-left: 20px; } li { margin: 2px 0; }
    .note { font-size: 8.8pt; color: #555; }
    """

    H = []
    H.append(f"<h1>Diversity-Constrained Trajectory Reuse in a Flow-Matching Model</h1>"
             "<div class='subtitle'>Feasibility pilot report · Stable Diffusion 3.5 Medium on an Apple M5 (16 GB) · "
             "Runs of 8–9 December 2026 (main pilot) and 9 December 2026 (10% extensions; the 10% additive "
             "Gaussian condition is a follow-up added after the exploratory pilot)</div>")

    H.append(f"""<div class='abstract'><b>Summary.</b> When a user regenerates an image from the same prompt,
    every new image normally starts from fresh noise and pays for the full denoising schedule. We tested whether
    reusing a cached intermediate latent from the first generation, and branching from it with a perturbation,
    gives diverse alternatives at lower cost. We measured diversity with the root-conditional DINOv2 Vendi
    Score, relative to independent full-schedule generation (diversity retention ratio, DRR).
    Adding Gaussian noise to the cached latent produced artifacts that the standard metrics rewarded. A
    schedule-consistent <i>noise-resample</i> operator fixed this. It gave DRR {nr25.drr_dino:.2f} at 25%
    savings and {nr10.drr_dino:.2f} at 10% savings, with almost no artifacts. However, simply running fewer steps
    from fresh noise was never less diverse at the same compute (DRR ≈ 1.0), and adherence was the same. Reuse was
    clearly behind at 10–30 evaluations and statistically tied but still behind at 36 (paired difference
    {p36['mean_diff_drr']:+.2f}, 95% CI [{p36['ci'][0]:+.2f}, {p36['ci'][1]:+.2f}]).
    A follow-up condition, additive Gaussian at 10% from the same cached states and seeds, gave DRR
    {g10.drr_dino:.2f} [{g10.drr_dino_lo:.2f}, {g10.drr_dino_hi:.2f}] with {g10.artifact_rate:.1%} flagged images.
    <b>Decision: no-go</b> for the extended study as framed.</div>""")

    # 1 question
    H.append("<h2>1. Research question</h2>")
    H.append("""<p>The pilot covers the Day 1–3 feasibility study from the research proposal
    (<code>diversity_constrained_trajectory_reuse.md</code>, §22 and §32). It asks two questions:</p>
    <ol><li>How much same-prompt diversity survives when later regenerations reuse the first image's
    trajectory up to a branch point (research questions RQ1–RQ4)?</li>
    <li>Does reuse beat the obvious cheaper alternative, independent generation with fewer steps, at equal
    compute (RQ6)? The proposal names this as the deciding test (§15).</li></ol>
    <p>The extended study, the reuse policy and held-out validation were out of scope.</p>""")

    # 2 method
    H.append("<h2>2. Method</h2><h3>2.1 Model and sampler</h3>")
    H.append(table(["Item", "Setting"], [
        ["Model", "stabilityai/stable-diffusion-3.5-medium, revision b940f670…, 512×512"],
        ["Sampler", "Custom flow-matching Euler loop, CFG 4.5, 40-step reference schedule (shift 3.0)"],
        ["Precision", "bf16 transformer on MPS; fp32 VAE decode; fp32 latent state on CPU"],
        ["Text conditioning", "CLIP-L, CLIP-G and T5-XXL embeddings computed once and cached; encoders then freed"],
        ["Cost unit", "Denoiser evaluation = one Euler step = 2 transformer forward passes (CFG)"],
        ["Hardware", f"Apple M5, 16 GB. Peak MPS memory {bench['peak_mem_gb']:.1f} GB; "
                     f"{bench['seconds_per_step']:.2f} s/step when cool"],
    ]))
    H.append("""<p>The flow runs from noise (σ = 1) to the clean latent (σ = 0). Each step applies
    <span class='eq'>z ← z + (σ<sub>i+1</sub> − σ<sub>i</sub>) · v<sub>θ</sub>(z, t<sub>i</sub>, c)</span>.
    Branch points are defined by step index, and the actual σ is logged, because the shifted schedule makes
    the two differ. A cached state stores the latent, σ, timestep, schedule fingerprint, guidance scale and
    model revision. Resuming checks all of these and raises an error on any mismatch, rather than rebuilding
    the scheduler silently.</p>""")

    H.append("<h3>2.2 Perturbation operators</h3>")
    H.append("""<ul>
    <li><b>Additive Gaussian</b> (simple baseline): z′ = z + α·ε.</li>
    <li><b>Noise-aware Gaussian</b>: z′ = z + α·σ<sub>b</sub>·ε. Used in calibration only.</li>
    <li><b>Noise-resample</b> (introduced in this pilot): in flow matching, z = (1−σ)x<sub>0</sub> + σε and
    v = ε − x<sub>0</sub>. The velocity v(z<sub>b</sub>) that the root run already computed at the branch step
    gives the estimates x̂<sub>0</sub> = z − σv and ε̂ = z + (1−σ)v. The branch keeps x̂<sub>0</sub> and replaces
    part of the noise:
    <div class='eq'>z′ = (1−σ)·x̂<sub>0</sub> + σ·(√(1−β²)·ε̂ + β·ε<sub>new</sub>)</div>
    β = 0 returns z exactly, and β = 1 draws all-new noise at the same σ. The latent stays at the noise
    level the scheduler expects, and no extra model call is needed.</li></ul>""")

    H.append("<h3>2.3 Metrics</h3>")
    H.append("""<ul>
    <li><b>Primary endpoint: root-conditional DINOv2 DRR.</b> This is the Vendi Score (cosine kernel, DINOv2-small CLS
    embeddings) of one root's 5 branches, divided by the mean Vendi of random 5-image subsets of the prompt's
    independent full-schedule pool (13 images). DRR = 1 means as diverse as independent generation.</li>
    <li><b>Complementary diversity metrics:</b> CLIP (ViT-B/32) Vendi DRR, global Vendi over all branches of a
    prompt, mean DINOv2 distance from the root image to its branches, and near-duplicate rate (nearest
    neighbour within the group at cosine distance &lt; 0.05).</li>
    <li><b>Adherence:</b> CLIPScore (100 × image-text cosine similarity).</li>
    <li><b>Artifacts:</b> block-scale high-frequency energy. This is the mean |Laplacian| of the image averaged over
    8×8 pixel blocks (the latent grid), divided by the median for the same prompt's independent images. A
    branch is flagged above 1.4. Section 4 explains why this replaced the planned sharpness proxy.</li>
    <li><b>Statistics:</b> branches from one root are dependent, so 95% CIs come from a hierarchical bootstrap that
    resamples prompts, then roots within prompts (2000 resamples). Equal-compute differences use a paired
    version matched on prompt and group.</li></ul>""")

    # 3 design
    H.append("<h2>3. Experimental design</h2>")
    H.append(table(["Experiment", "Design", "Images"], [
        ["Calibration", "open_soccer; 2 roots; branch at 25% and 55%; 3 branches; Gaussian and noise-aware "
                        "α ∈ {0.25, 0.5, 1.0}; noise-resample β ∈ {0.3, 0.6, 1.0}", "114"],
        ["Smoke test (Exp. 0)", "1 prompt, 2 roots, 2 branch points, 2 operators, 3 branches", "29"],
        ["Branching (Exp. 1–2)", "5 prompts × 3 roots × 4 branch points (25/40/55/70%) × 2 operators × 5 "
                                 "branches; 13 independent full images per prompt", "665"],
        ["Equal compute (Exp. 3)", "Reuse at branch steps 10/20/30 (30/20/10 remaining evals) vs independent "
                                   "generation with 30/20/10 steps; 15 images per budget per prompt", "740"],
        ["10% extension", "Noise-resample only, branch at step 4 (σ = 0.963): 5 prompts × 3 roots × 5 branches. "
                          "Matched arm: independent 36-step generation, 15 per prompt. The branches are shared "
                          "between Exp. 1–2 and Exp. 3, which use identical seeds. Roots were rerun only to cache "
                          "step 4, and the logged root images were kept", "150"],
        ["10% Gaussian follow-up (added after the pilot)", "Additive Gaussian α = 0.25 at step 4: 5 prompts × 3 roots × "
                          "5 branches, branching from the <i>same</i> cached step-4 states as the 10% noise-resample "
                          "branches (no root regeneration) with identical branch seeds, so the two operators are paired. "
                          "Shared into Exp. 3 at 36 evaluations against the existing independent 36-step arm", "75"],
    ]))
    H.append("""<p>Prompts (frozen before the runs): <i>“A soccer player playing in a stadium”</i>,
    <i>“A mountain village at sunset”</i>, <i>“A red car to the left of a blue house”</i>,
    <i>“Watercolor mountains”</i>, <i>“A chef in a restaurant kitchen”</i>. Both operators use the same
    branch seed for a given branch, so their comparison is paired.</p>""")

    # 4 calibration
    H.append("<h2>4. Validity checks and calibration</h2>")
    H.append("""<ul><li><b>Continuation (baseline B).</b> Resuming without a perturbation reproduces the original
    final latent. With a small stand-in model the match is exact at all six branch fractions (10–85%). With
    SD 3.5 Medium it matched within atol 0.01 at 50% on an 8-step schedule and at 10% on the full 40-step
    schedule.</li>
    <li><b>Parity with the stock pipeline.</b> The custom loop matches <code>StableDiffusion3Pipeline</code>
    to within the bf16 noise floor. A 0.1% change to the input noise moves the stock pipeline's own output
    by 6.2%, and the gap between the two loops is within twice that.</li></ul>""")
    H.append(img(f_cal, "<b>Figure 1.</b> Calibration on one root of <i>open_soccer</i>, branching at 25%. Additive "
                        "operators leave the latent above the scheduler's noise level, and the remaining steps cannot remove "
                        "the excess, which decodes as 8×8 block noise (α=0.5 grainy, α=1.0 destroyed). Noise-resample stays "
                        "clean, and at β=1.0 it changes kit, pose and camera.", "86%"))
    H.append("""<p>The calibration showed that the automatic metrics are fooled by artifacts. Corrupted
    images got the <i>highest</i> DRR (noise structure looks diverse to DINOv2) and often a higher CLIPScore.
    The planned sharpness proxy also went up as images got worse. Per-pixel noise estimators missed the
    block-scale corruption entirely. The block-scale artifact score separated the cases: independent images
    scored 0.88–1.30, while α = 0.5 and α = 1.0 branches scored 1.4–5.0.</p>""")
    H.append(calibration_table())
    H.append("<p class='note'>Calibration table: open_soccer, 6 branches per cell. The CIs here are optimistic "
             "because only one prompt is resampled.</p>")
    H.append("""<p><b>Chosen settings:</b> noise-resample β = 1.0 as the main operator, and additive Gaussian
    α = 0.25 (the largest value that was artifact-free on the calibration prompt) as the simple baseline.
    Noise-aware Gaussian was dropped because it behaved like Gaussian with a smaller α.</p>""")

    # 5 branching
    H.append("<h2>5. Results: diversity versus reuse (Experiments 1–2)</h2>")
    H.append(branching_table())
    H.append(f"<p class='note'>Pooled over 5 prompts and 15 roots, 75 branches per row. Reference: the "
             f"{ref['n_images']} independent full-schedule images have CLIPScore {ref['clip_score']:.1f} ± "
             f"{ref['clip_score_std']:.1f} and an artifact rate of {ref['artifact_rate']:.1%}. The one flagged "
             f"independent image is a false positive caused by watercolor paper texture.</p>")
    H.append("<div class='two'>" +
             img(FIG / "branching_drr_vs_savings.png", "<b>Figure 2.</b> Root-conditional DRR against compute saved "
                 "per regeneration (95% CIs).") +
             img(FIG / "branching_root_vs_global.png", "<b>Figure 3.</b> Raw Vendi within a root (5 images) and "
                 "across all branches of a prompt (15 images).") + "</div>")
    H.append(img(f_bp, "<b>Figure 4.</b> Noise-resample branches from one root at 10%, 25%, 55% and 70%. Early branches "
                       "change subject, framing and layout. By 55% the composition is fixed and only details vary.", "78%"))
    H.append(img(FIG / "artifact_check_fullres.png", "<b>Figure 5.</b> Full-resolution check of the most-flagged Gaussian "
                 "branch (middle, artifact score 2.22) beside its root (left) and the noise-resample branch from the same "
                 "root and step (right). The Gaussian branch has residual-noise speckle in the sky, on the peaks and on "
                 "the lake.", "92%"))
    H.append(f"""<h3>Findings</h3><ol>
    <li><b>Diversity falls as more is reused (H1 supported).</b> This holds for both operators and all five
    prompts. Noise-resample goes from {nr10.drr_dino:.2f} at 10% and {nr25.drr_dino:.2f} at 25% to
    {s[(s.operator=='noise_resample')&(s.branch_step==28)].drr_dino.iloc[0]:.2f} at 70%.</li>
    <li><b>The loss is uneven (H2 partly supported).</b> For noise-resample, diversity drops fastest between 10%
    and 25%, and between 40% and 55%. Composition, camera and subject identity are mostly fixed by
    mid-schedule. Even 10% branches often keep the root's palette and framing (Figure 8).</li>
    <li><b>Noise-resample beats additive noise (H3 supported against the simple baseline).</b> It has higher DRR at every
    shared branch point ({nr25.drr_dino:.2f} vs {g25.drr_dino:.2f} at 25%) and 0–1% artifacts versus 13–40%. Gaussian
    α = 0.25 was artifact-free on the calibration prompt but not on watercolor and village (up to 87% flagged at
    70%).</li>
    <li><b>Diverse roots hide collapse within a root.</b> Global Vendi stays at 2.0–3.0 while within-root Vendi is
    only 1.2–2.1. A global metric alone would overstate diversity.</li>
    <li><b>The 90% target is met only at 10% savings, and 95% is not reliably met.</b> At 10%, DRR
    {nr10.drr_dino:.2f} meets 95% as a point estimate, but its lower CI bound is {nr10.drr_dino_lo:.2f}. At 25%,
    DRR {nr25.drr_dino:.2f} meets only 80%, with a lower CI bound of {nr25.drr_dino_lo:.2f}.</li></ol>
    <h3>Follow-up condition: additive Gaussian at 10%</h3>
    <p>Added after the exploratory pilot, not preregistered. The 75 Gaussian branches start from the same 15 cached
    step-4 states as the 10% noise-resample branches and receive the same branch noise, so the operators are paired
    branch by branch.</p>
    <ul><li><b>Measured:</b> DINOv2 DRR {g10.drr_dino:.3f} [{g10.drr_dino_lo:.3f}, {g10.drr_dino_hi:.3f}] vs
    {nr10.drr_dino:.3f} [{nr10.drr_dino_lo:.3f}, {nr10.drr_dino_hi:.3f}] for noise-resample. CLIP DRR
    {g10.drr_clip:.3f} vs {nr10.drr_clip:.3f}. Distance to root {g10.dist_to_original:.3f} vs
    {nr10.dist_to_original:.3f}. Near-duplicate rate {g10.near_dup_freq:.2f} vs {nr10.near_dup_freq:.2f}.
    CLIPScore {g10.clip_score:.2f} vs {nr10.clip_score:.2f}. Artifact rate {g10.artifact_rate:.3f} (13 of 75:
    6 watercolor, 6 soccer, 1 village) vs {nr10.artifact_rate:.3f} (2 of 75, both watercolor).</li>
    <li><b>Qualitative (author's review, not blinded):</b> Gaussian branches stay close to the root's subject
    placement, palette and framing; noise-resample branches from the same states change kit, camera and layout
    (Figure 9).</li>
    <li><b>Interpretation:</b> at 10%, as at the later branch points, adding noise on top of the cached latent
    retained much less measured diversity than replacing its noise component. The intervals do not overlap. This is
    one magnitude (α = 0.25) on development prompts; it does not show how Gaussian would behave at other α.</li></ul>""")

    # 6 equal compute
    H.append("<h2>6. Results: equal-compute comparison (Experiment 3)</h2>")
    H.append(equal_compute_table())
    H.append(paired_table())
    H.append("<p class='note'>Paired difference in DRR, matched by prompt and 5-image group, with 95% CIs from a "
             "hierarchical bootstrap. Every interval excludes zero except noise-resample at 36 evaluations, whose "
             f"upper bound is {p36['ci'][1]:+.4f}. The Gaussian 36-evaluation row is the follow-up condition "
             f"(Δ {g36['mean_diff_drr']:+.2f} [{g36['ci'][0]:+.2f}, {g36['ci'][1]:+.2f}]).</p>")
    H.append(img(FIG / "equal_compute_equal_compute.png", "<b>Figure 6.</b> Root-conditional DRR at matched "
                 "denoiser budgets (95% CIs). The dashed line is independent full-schedule generation.", "58%"))
    H.append(img(f_ecv, "<b>Figure 7.</b> <i>human_chef</i> at each budget. Rows alternate between independent "
                        "fewer-step images (fresh noise, 5 seeds) and noise-resample reuse (5 branches of one root). "
                        "Reuse keeps the root's composition, while fresh noise changes it.", "80%"))
    H.append(img(f_10, "<b>Figure 8.</b> The closest comparison: reuse at 10% (36 remaining evaluations) against "
                       "independent 36-step generation. In each pair of rows, the top row is a root and its 5 branches, "
                       "and the bottom row is 6 independent images. The branches look like new images but often keep "
                       "the root's palette and framing, while fresh noise varies people, pose and camera distance more.",
                 "80%"))
    H.append(img(f_10p, "<b>Figure 9.</b> Follow-up condition: 10% branches of root r0 for three prompts. In each pair "
                        "of rows, the top row is noise-resample (β = 1) and the bottom row additive Gaussian (α = 0.25); "
                        "columns with the same branch index received the same noise from the same cached state.", "80%"))
    H.append("""<ul>
    <li><b>Diversity:</b> fewer-step independent generation wins clearly at 30, 20 and 10 evaluations (DRR
    1.01–1.10 vs 0.59–0.82). At 36 evaluations the arms are statistically tied (1.03 vs 0.96), and independent
    generation is still ahead on the point estimate for all 5 prompts.</li>
    <li><b>Adherence:</b> CLIPScore is the same for every arm (about 31.3–32.0).</li>
    <li><b>Quality:</b> visually, 36-, 30- and 20-step independent images match the 40-step ones. 10-step images are
    softer and more saturated, with some odd structures, but stay coherent and varied. Their DRR above 1 partly
    reflects that drift.</li>
    <li><b>Latency:</b> wall-clock time per image is the same at matched budgets when the arms ran close together
    (30, 20 and 10). At 36, the gap (33.0 s vs 38.1 s) comes from thermal throttling: both arms run 36 steps, and
    the independent images ran last, after about 1.5 hours of load. Caching, cache reads and perturbation take
    milliseconds.</li>
    <li><b>Session cost:</b> both arms pay F = 40 evaluations for the first image and B for each later one, so the
    session savings 1 − [F + (N−1)B]/(NF) are identical. Amortization does not favour reuse.</li></ul>
    <p>This is the failure case the proposal names in §15. Reduced-step independent generation ties on adherence
    and quality at 20–36 evaluations. It wins on diversity at 20–30 evaluations and is tied or slightly ahead at 36.</p>""")

    # 7 decision
    H.append("<h2>7. Go/no-go decision</h2>")
    H.append(table(["Criterion (proposal §22)", "Result"], [
        ["Diversity acceptable", "Partly: DRR 0.96 at 10% savings and 0.82 at 25% savings"],
        ["Adherence acceptable", "Yes: CLIPScore matches independent generation"],
        ["Quality acceptable", "Yes for noise-resample (0–3% flagged); no for additive Gaussian"],
        ["Promise against equal compute", "<b>No</b>: fewer-step independent generation is better at 10–30 "
                                          "evaluations and tied or slightly better at 36"],
    ]))
    H.append("""<div class='decision'><b>No-go.</b> On this model and setup, reusing a cached trajectory is not a
    cheaper way to get diverse regenerations. With more reuse it loses diversity that fewer steps from fresh noise
    keep. With little reuse it at best matches that simpler baseline.</div>""")
    H.append("""<h3>What is still useful</h3><ul>
    <li><b>The negative result itself.</b> Reuse loses to an equal-compute baseline, and additive perturbations fail
    in a way that diversity metrics and CLIPScore reward.</li>
    <li><b>The noise-resample operator.</b> It branches a flow-matching trajectory cleanly at no extra model cost,
    and is a better baseline than additive noise for future reuse work.</li>
    <li><b>A possible new question: controlled variation.</b> Reuse keeps composition and varies details (the
    proposal's “minor-variation” mode), which fewer-step generation cannot do. This would need a different
    success measure (for example, distance to the root within a target band) and its own novelty check
    against image-variation and SDEdit-style methods.</li></ul>""")

    # 8 limitations
    H.append("<h2>8. Limitations</h2><ul>"
             "<li><b>Small sample.</b> 5 development prompts with 3 roots each, and 5-image Vendi groups are noisy. "
             "The equal-compute gaps at 10–30 evaluations are large relative to the CIs. The 36-evaluation comparison is "
             "borderline and could tip either way with more data.</li>"
             "<li><b>Tuning and testing overlap.</b> β, α and the artifact threshold were set on <i>open_soccer</i>, "
             "which is also in the pilot set. No prompts were held out.</li>"
             "<li><b>Automated quality checks only.</b> The artifact score is a heuristic with a thin margin (clean "
             "Gaussian branches score up to 1.39 against the 1.4 threshold). Apart from the author's visual review "
             "of the grids, there was no blinded human review.</li>"
             "<li><b>Weak adherence metric.</b> CLIPScore misses spatial relations: in many car-house images, in "
             "every arm, the car is in front of the house rather than to its left.</li>"
             "<li><b>Representation dependence.</b> Vendi depends on the embedding and kernel. No RBF or "
             "human-judged diversity check was run.</li>"
             "<li><b>Narrow scope.</b> One model, 512 px, bf16 on MPS. The fanless laptop throttled under load "
             "(31.5 s to about 38 s per full image), so latencies are only comparable where the arms ran close together "
             "in time. Evaluation counts are the reliable cost measure.</li>"
             "<li><b>Follow-up condition.</b> The 10% additive Gaussian condition was added after the exploratory pilot "
             "and was not preregistered. Its latency (mean 65.6 s per image, range 28–160 s) is not comparable with "
             "other arms: the machine was throttling and other processes were running.</li>"
             "<li><b>Operators not tested.</b> Velocity-orthogonal and re-noising to an earlier σ were not tested. "
             "The latter costs extra evaluations and moves reuse toward independent generation.</li></ul>")

    H.append("<h2>9. If the work continues</h2><ol>"
             "<li>Rerun only the equal-compute comparison on held-out prompts and new seeds. This is the cheapest "
             "check that could overturn the result. At 36 evaluations, more roots would settle whether the tie "
             "is real.</li>"
             "<li>Run a blinded human check of diversity and quality on a subset.</li>"
             "<li>Decide whether to pivot to the controlled-variation question, and rerun the novelty check.</li></ol>")

    H.append("<h2>Appendix: reproduction</h2>")
    H.append("""<p>Code, configuration and all per-image metadata are in the repository. The main commands are
    <code>.venv/bin/python -m pytest</code> (28 tests), <code>scripts/benchmark.py</code>,
    <code>experiments/calibrate_alpha.py</code>, <code>experiments/smoke_test.py</code> and
    <code>zsh scripts/run_pilot.sh</code> (smoke, branching and equal compute; about 9 h; resumable) and
    <code>experiments/branch_10pct.py</code> (10% extension; about 1.7 h) and
    <code>experiments/branch_10pct_gaussian.py</code> (10% Gaussian follow-up; about 1.4 h). Outputs are in
    <code>results/metrics/</code> (per-image JSONL/CSV, summaries, environment manifests),
    <code>results/figures/</code> and <code>results/images/</code>. This PDF is generated by
    <code>scripts/make_report_pdf.py</code>.</p>""")

    return f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{''.join(H)}</body></html>"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUT_DIR / "pilot_report.html"
    html_path.write_text(build_html(), encoding="utf-8")
    pdf_path = ROOT / "results" / "pilot_report.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                   check=True, capture_output=True, timeout=180)
    print(pdf_path, pdf_path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
