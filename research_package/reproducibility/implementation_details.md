# Implementation details

`code_snapshot/` holds a copy of the repository code, configs, prompts and tests as of packaging time
(2026-12-09). Read `methodology.md` first. This file adds code-level detail needed to reproduce or audit
the runs.

## Code map (`code_snapshot/`)

| File | Role |
|---|---|
| `src/scheduler.py` | Builds the σ and timestep grid from `FlowMatchEulerDiscreteScheduler.set_timesteps(n)` and fingerprints it (SHA-256 of n, shift and σ rounded to 8 decimals). `step_index(f) = clamp(round(f·n), 1, n−1)` |
| `src/generation.py` | `Sampler`: CFG velocity, Euler loop over steps `start_idx…n−1`, records the latent and velocity at requested steps, counts evaluations, times with MPS synchronization. `make_noise(seed)`: CPU randn |
| `src/trajectory.py` | `CachedState`, save and load, `check_compatible` (raises `ResumeMismatch`), `resume` |
| `src/perturbations.py` | `gaussian`, `noise_aware`, `variance_mix` (never run), `noise_resample`. `branch_noise(seed)` |
| `src/cache.py` | Prompt-embedding cache: all three text encoders on CPU in bf16, negative prompt "" |
| `src/models.py` | Loads the transformer (bf16) and VAE (fp32) on MPS; decode and `to_pil` |
| `src/vendi.py` | Vendi Score, DRR, `excess_drr` (unused in results), reference subsampling, group Vendi |
| `src/evaluation.py` | DINOv2 and CLIP embedder, CLIPScore, sharpness proxy, `block_hf_energy`, `ARTIFACT_THRESHOLD = 1.4`, pairwise distances, near-duplicate rate, distance to root |
| `src/statistics.py` | Hierarchical bootstrap, paired version, `non_inferior` (unused in results) |
| `src/runner.py` | Orchestration: roots with state recording, refs, reduced-step images, branches. Append-only JSONL log keyed by `key`, so reruns skip finished images. Seed scheme |
| `src/analysis.py` | Per-image metrics (embeddings cached by image path), configuration summaries, equal-compute summary, paired test, charts |
| `experiments/calibrate_alpha.py`, `smoke_test.py`, `branching.py`, `equal_compute.py`, `branch_10pct.py` | Experiment entry points |
| `scripts/benchmark.py`, `scripts/run_pilot.sh`, `scripts/make_report_pdf.py` | Benchmark; pilot runner (smoke → branching → equal compute, with `caffeinate`); PDF report |
| `configs/model.yaml`, `configs/pilot.yaml`, `prompts/development.json` | Configuration |
| `tests/` | 28 tests: 21 model-free (stand-in transformer), 3 that download public DINOv2/CLIP, and 4 that need SD 3.5 Medium |

## Run chronology (local time, CST)

| When | Step |
|---|---|
| 2026-12-08 ~20:00–20:10 | Benchmark (`benchmark.json`) |
| 20:20–20:58 | Calibration sweep 1 (Gaussian, noise-aware) |
| ~21:00–21:13 | Added the artifact score, velocity recording and the noise-resample operator |
| 21:13–21:30 | Calibration sweep 2 (noise-resample). Roots rerun; root PNGs overwritten |
| 21:35–21:48 | Smoke test |
| 21:48 – 2026-12-09 02:13 | Branching pilot |
| 02:13–06:44 | Equal-compute run |
| 07:xx–08:13 | Added the fix that preserves root PNGs, the real-model 10% resume test and the 10% extension script |
| 08:13–09:52 | 10% extension; summaries, charts and paired tests regenerated from all rows |
| 09:52–10:10 | Report PDF regenerated |
| 13:12–14:35 | 10% additive Gaussian follow-up (`experiments/branch_10pct_gaussian.py`); summaries, charts, paired tests regenerated; pre-existing values verified unchanged |
| ~14:40–15:00 | Report regenerated (Figure 9 added); package version 2 built |

The timestamps are reconstructed from file modification times and the session log. The early calibration
times are approximate.

## Known implementation limitations

1. **Determinism.**
   * bf16 on MPS is not guaranteed to be bit-reproducible. Resume and same-seed tests pass at atol 0.01
     on latents.
   * Identical summary statistics across experiments that share seeds suggest the runs reproduced, but
     image bit-identity was not checked.
2. **Parity with the stock pipeline.**
   * The custom loop matches `StableDiffusion3Pipeline` only within a measured bf16 noise floor (about a
     6% relative difference at 8 steps).
   * The loop keeps fp32 latents, while the stock pipeline uses bf16 latents.
3. **Overwritten files.**
   * Calibration root PNGs were overwritten (see `methodology.md` §8).
   * Trajectory state files are shared across experiments, so the files on disk come from the last writer.
4. **Root rerun for the 10% extension.** The 10% branches descend from a rerun of each branching root.
   The logged root image, which is used for `dist_to_original`, is from the original run.
5. **`cache_read_s` is a re-read timing.** The state is loaded once before the branch loop. The logged
   time comes from a second load after generation.
6. **Reduced-step grouping.** Groups are consecutive chunks of 5 after a lexicographic sort of
   `root_id` (c0, c1, c10, c11, c12, …), not a random assignment.
7. **Reference denominators.**
   * The denominator uses random 5-subsets of a 13-image pool. The subsets overlap heavily.
   * The values were not persisted.
8. **Artifact threshold.** It was chosen on one prompt, the margin is thin, and it was later applied to the
   same prompts.
9. **Quality proxy.** The `quality` column is retained but must not be used as a quality measure.
10. **Text encoding.** `embed_seconds` (571 s) includes the first-time model download.
11. **Follow-up run conditions.** The 10% Gaussian follow-up ran while the results review app was running and
    the machine was throttling, so its timing is not comparable.
12. **Variance-aware mixing.** It is unit-tested but was never used in an experiment.

## Reproducing the runs

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf auth login            # SD 3.5 Medium is gated; accept the license first
.venv/bin/python -m pytest
.venv/bin/python scripts/benchmark.py
.venv/bin/python experiments/calibrate_alpha.py                          # sweep 1 (Gaussian, noise-aware)
.venv/bin/python experiments/calibrate_alpha.py --operators noise_resample --alphas 0.3 0.6 1.0
zsh scripts/run_pilot.sh                                                  # smoke, branching, equal compute (~9 h)
.venv/bin/python experiments/branch_10pct.py                              # 10% extension (~1.7 h)
.venv/bin/python experiments/branch_10pct_gaussian.py                     # follow-up: Gaussian at 10% (~1.4 h)
.venv/bin/python scripts/make_report_pdf.py
```

**Differences on a clean rerun.**
* **Calibration roots.** The current code preserves root PNGs, so a clean rerun of calibration sweep 2
  would not overwrite them. That would differ from the logged history.
* **Calibration sweep 1 velocities.** Sweep 1 was run before velocity recording existed. Current code
  records velocities for every root.
* **Run order.** Results should match within bf16 numerical tolerance if run in the same order.
* **Timing.** Results will differ with hardware and thermal state.
