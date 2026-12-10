# Diversity-constrained trajectory reuse (pilot)

Feasibility pilot for the proposal in `diversity_constrained_trajectory_reuse.md`: can cached
intermediate latents of SD 3.5 Medium be branched and perturbed to give diverse same-prompt images
at lower cost than independent (reduced-step) generation? **No experimental results exist yet.**

## Setup (Apple Silicon, 16 GB)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

SD 3.5 Medium is gated. One-time steps:
1. Accept the license at https://huggingface.co/stabilityai/stable-diffusion-3.5-medium
2. Create a read token at https://huggingface.co/settings/tokens and run `.venv/bin/hf auth login`
   (or `.venv/bin/huggingface-cli login`).

Config: `configs/model.yaml` (pinned model revision, 512px, 40 steps, bf16 transformer, fp32 VAE),
`configs/pilot.yaml` (experiment sizes). Prompt text encoders are run once on CPU, embeddings are
cached in `results/embeddings`, and the encoders are freed. If memory is tight, set `use_t5: false`
(or run the benchmark with `--no-t5`) and keep it that way for every experiment.

## Status

The pilot is complete. The result is **no-go**. At matched denoiser budgets, independent
reduced-step generation was more diverse than trajectory reuse at 10–30 evaluations, and
statistically tied but ahead at 36 (10% branch). Adherence was equal. See
`results/pilot_report.md`.

## Run order

```bash
.venv/bin/python -m pytest                       # 28 tests (4 need SD 3.5 access)
.venv/bin/python scripts/benchmark.py            # speed / memory / NaN check
.venv/bin/python experiments/calibrate_alpha.py --operators noise_resample --alphas 0.3 0.6 1.0
.venv/bin/python experiments/smoke_test.py      # Experiment 0 (24 branches, about 13 min)
zsh scripts/run_pilot.sh                         # smoke -> branching -> equal compute (about 9 h, resumable)
.venv/bin/python experiments/branch_10pct.py     # 10% branch extension, noise-resample only (about 1.7 h)
.venv/bin/python experiments/branch_10pct_gaussian.py  # follow-up: additive Gaussian at 10%, same cached states (about 1.4 h)
.venv/bin/python scripts/make_report_pdf.py      # rebuild results/pilot_report.pdf
```

To review results interactively (images, configurations, equal-compute groups, artifact flags):

```bash
.venv/bin/streamlit run app/review_app.py        # opens http://localhost:8501; reads results/ only
```

`scripts/run_pilot.sh` uses `caffeinate` to block idle sleep. Keep the Mac plugged in with the
lid open. Rerunning any experiment skips images that are already done.

Add `--fake` to any experiment to run the whole pipeline with a tiny stand-in transformer
(outputs go to `results_fake/`; the numbers are meaningless, it only tests the plumbing).

## Layout

- `src/scheduler.py` explicit shifted-sigma Euler grid; `src/generation.py` custom CFG Euler loop and
  model-evaluation counter; `src/trajectory.py` state cache and strict resume (raises on mismatch);
  `src/perturbations.py` gaussian, noise_aware, variance_mix; `src/vendi.py`, `src/evaluation.py`,
  `src/statistics.py`; `src/runner.py` experiment orchestration; `src/analysis.py` summaries and figures.
- `results/` images, trajectories, metrics (JSONL/CSV) and figures.

## Metrics and caveats

- Primary endpoint: root-conditional DINOv2 (small) Vendi DRR = Vendi(branches of one root) divided by
  the mean Vendi of equal-sized random subsets of that prompt's independent full-schedule images.
  CLIP Vendi is complementary. Small groups (3-5) give noisy Vendi values.
- Cost unit: denoiser evaluations (one Euler step) plus raw forward passes (2 per step with CFG);
  wall-clock is synchronized on MPS. Session savings use `1 - [F + (N-1)B] / (N F)`.
- Operators (`src/perturbations.py`):
  - `gaussian` adds noise on top of z(t_b). Its α is capped at 0.25 because larger values produce
    block artifacts.
  - `noise_resample` replaces part of the noise component using the recorded velocity, so the
    latent stays on schedule. It costs no extra model call.
  - Magnitudes are set per operator in `configs/pilot.yaml` under `magnitudes`.
- Artifacts: `artifact_score` is the block-scale (8×8) Laplacian energy divided by the median for
  the prompt's independent images. Scores above 1.4 are flagged. The threshold was calibrated on one
  prompt and has a thin margin. The `quality` column (sharpness) is kept for reference only. It goes
  up for corrupted images, so don't use it as a quality gate.
- Diversity and CLIPScore both rewarded corrupted images during calibration. Always check the
  grids in `results/figures/` by eye.
- CLIPScore is a weak check for counts and spatial relations (e.g. "red car left of blue house").
