# Methodology (as implemented)

This document describes what was actually run, not what the original proposal planned. Section 9
lists the differences. Numbers quoted here are rounded for reading. The full-precision values are in
the CSV files named in each section.

## 1. Model, hardware and precision

| Item | Implemented value | Source |
|---|---|---|
| Model | `stabilityai/stable-diffusion-3.5-medium`, revision `b940f670f0eda2d07fbb75229e779da1ad11eb80` | `reproducibility/model_config.yaml`, `hf_model_configs/` |
| Resolution | 512 × 512 pixels; latent 16 × 64 × 64 | `model_config.yaml`, `raw_data/trajectory_state_index.csv` (`latent_shape`) |
| Transformer | `SD3Transformer2DModel` in bfloat16 on Apple MPS | `src/models.py` |
| VAE | `AutoencoderKL` in float32 on MPS; latent → `z / scaling_factor + shift_factor` → decode; output clamped to [−1, 1] and quantized to uint8 PNG | `src/models.py` |
| Latent state | float32 on CPU between steps; moved to MPS for each transformer call | `src/generation.py` |
| Text conditioning | CLIP-L, CLIP-G and T5-XXL embeddings computed once per prompt on CPU in bfloat16, saved to `results/embeddings/*.t5.pt`, then the encoders were freed. Negative prompt is the empty string | `src/cache.py` |
| Hardware | Apple M5, 16 GB unified memory, fanless MacBook Air; macOS 26.7.3 (arm64) | `reproducibility/environment_manifest.json` |
| Software | Python 3.12, torch 2.15.0, diffusers 0.43.0, transformers 5.27.0 (pinned list in the manifest) | `environment_manifest.json` |
| Benchmark | 0.7716 s per Euler step (cool machine), peak MPS memory 7.75 GB, no NaNs | `chart_data/additional_chart_data/benchmark.csv` |

## 2. Sampler and scheduler

* **Scheduler.** `FlowMatchEulerDiscreteScheduler` from the pinned revision, with `shift = 3.0` and
  `num_train_timesteps = 1000`. `set_timesteps(n)` gives n + 1 noise levels σ from 1 (noise) to 0 (clean)
  and timesteps t = 1000·σ.
* **Custom loop.** The sampler (`src/generation.py`) does not call the diffusers pipeline loop. For step
  i it computes the classifier-free-guided velocity, then takes an explicit Euler step:
  * v = v_uncond + 4.5 · (v_cond − v_uncond), with the unconditional and conditional inputs in one
    transformer call of batch size 2;
  * z ← z + (σ_{i+1} − σ_i) · v.
* **Reference schedule.** 40 steps (F = 40) for roots, independent reference images and all branches.
* **Reduced-step schedules.** Independent reduced-step images use their own `set_timesteps(n)` grid for
  n = 36, 30, 20 and 10. They start from fresh noise at σ = 1. Their grid is coarser than the tail of the
  40-step grid that reuse branches follow.
* **Step fraction is not noise fraction.** Because of the shift, completing a fraction of the 40 steps does
  not remove the same fraction of noise. The recorded points are:

| Step index | Fraction of 40 steps | σ (noise level) | Timestep |
|---|---|---|---|
| 4 | 0.10 | 0.9634206891059875 | 963.4207153320312 |
| 10 | 0.25 | 0.8972792625427246 | 897.2792358398438 |
| 16 | 0.40 | 0.8125395774841309 | 812.53955078125 |
| 20 | 0.50 | 0.7414395809173584 | 741.4395751953125 |
| 22 | 0.55 | 0.7000737190246582 | 700.07373046875 |
| 28 | 0.70 | 0.5436123609542847 | 543.6123657226562 |
| 30 | 0.75 | 0.4769085645675659 | 476.9085693359375 |

Source: cached trajectory states (`raw_data/trajectory_state_index.csv`, `reproducibility/scheduler_config.yaml`).
The full 41-point grid was not written to disk.

* **Initial noise.** `torch.randn(1, 16, 64, 64)` in float32 from a CPU generator seeded per image
  (`reproducibility/seeds.json`).

## 3. Trajectory caching and resume

* **Recording.** During a root run, the latent entering each recorded step k is saved together with σ_k,
  t_k, the schedule fingerprint, guidance scale, model revision and the guided velocity v(z_k, t_k) that
  step k computed. Velocities were added before the noise-resample sweep. The files are
  `results/trajectories/<prompt>/<root>/stepNNN.pt`, indexed in `raw_data/trajectory_state_index.csv`.
* **Resume.** A branch runs steps k … 39 on the original 40-step grid. Resume raises an error if the
  schedule fingerprint, step count, guidance scale or model revision differ, so the scheduler is never
  silently rebuilt.
* **Correctness checks (tests, not experiments).** All checks are in `tests/`; 28 tests passed.
  * *Unperturbed resume (baseline B), stand-in model:* exact at 10/25/40/55/70/85%.
  * *Unperturbed resume, SD 3.5 Medium:* within atol 0.01 at 50% of an 8-step schedule and at 10% of the
    40-step schedule.
  * *Noise-resample with β = 0:* returns the cached latent within 1e-4.
* **Parity with `StableDiffusion3Pipeline`** (8 steps, same latents and embeddings).
  * The custom loop's output differed from the stock pipeline by 6.98% mean relative absolute difference.
  * The stock pipeline itself moved 6.24% when its input noise was scaled by 1.001.
  * The test requires the gap to be under twice that noise floor.
  * These two percentages come from a diagnostic run during the session and were not saved to a file.

## 4. Perturbation operators

All operators act on the cached float32 latent z = z(t_b) at noise level σ = σ_b. Branch noise
ε_new ~ N(0, I) comes from a CPU generator with the branch seed (`src/perturbations.py`).

| Operator | Definition | Used in |
|---|---|---|
| Additive Gaussian | z′ = z + α·ε_new | calibration (α = 0.25, 0.5, 1.0); smoke, branching, equal compute (α = 0.25) |
| Noise-aware Gaussian | z′ = z + α·σ·ε_new | calibration only (α = 0.25, 0.5, 1.0) |
| Noise-resample | x̂₀ = z − σ·v, ε̂ = z + (1 − σ)·v, z′ = (1 − σ)·x̂₀ + σ·(√(1 − β²)·ε̂ + β·ε_new), with β clamped to [0, 1] | calibration (β = 0.3, 0.6, 1.0); smoke, branching, equal compute (β = 1.0) |
| Variance-aware mixing | implemented in code, never run | none |

* **Noise-resample uses the stored velocity.** v is the guided velocity recorded during the root run at
  step k, so the operator needs no extra model call.
* **"Schedule-consistent"** means that, under the flow-matching identities z = (1 − σ)x₀ + σε and
  v = ε − x₀, z′ has the form (1 − σ)·(clean estimate) + σ·(noise term), with the noise term about unit
  RMS. This is not a proof that z′ follows the model's marginal at σ.
* **β = 1** replaces the estimated noise component completely and keeps the estimated clean component.
* **Paired seeds.** Branch seeds depend only on (prompt, root, branch step, branch index, global seed), so
  all operators receive the same ε_new for a given branch.
* **`rms_ratio`** = RMS(z′ − z) / RMS(z) is logged for every branch.

## 5. Experiments and sample sizes

| Experiment | Prompts | Roots / prompt | Branch steps | Operators (magnitude) | Branches / root | Independent full-schedule pool / prompt | Other arms | Images logged |
|---|---|---|---|---|---|---|---|---|
| Calibration sweep 1 | open_soccer | 2 | 10, 22 | Gaussian, noise-aware (α 0.25/0.5/1.0) | 3 | 6 (2 roots + 4 refs) | none | 114 in total over both sweeps |
| Calibration sweep 2 | open_soccer | 2 | 10, 22 | noise-resample (β 0.3/0.6/1.0) | 3 | same pool | none | (included above) |
| Smoke (Exp. 0) | open_soccer | 2 | 10, 22 | Gaussian 0.25, noise-resample 1.0 | 3 | 5 (2 roots + 3 refs) | none | 29 |
| Branching (Exp. 1–2) | 5 | 3 | 10, 16, 22, 28 (+4) | Gaussian 0.25, noise-resample 1.0 (step 4: both, Gaussian as follow-up) | 5 | 13 (3 roots + 10 refs) | none | 815 |
| Equal compute (Exp. 3) | 5 | 3 | 10, 20, 30 (+4) | Gaussian 0.25, noise-resample 1.0 (step 4: both, shared from branching) | 5 | 13 | independent 36/30/20/10 steps, 15 images per budget per prompt | 965 |

* **10% extension** (`experiments/branch_10pct.py`, 2026-12-09 08:13–09:52):
  * Each branching root was rerun with its original seed only to cache step 4. The logged root PNG was kept.
  * Five noise-resample branches per root were generated at step 4, 75 in total.
  * Those 75 rows were copied into the equal-compute log with `shared_from = branching`. The two experiments
    use identical root, reference and branch seeds.
  * 75 independent 36-step images were generated for the matched arm.
* **10% additive Gaussian follow-up** (`experiments/branch_10pct_gaussian.py`, 2026-12-09 13:12–14:35). This
  condition was added after the exploratory pilot and was not preregistered.
  * Additive Gaussian α = 0.25 at step 4, 5 branches per root, 75 images.
  * It branches from the same 15 step-4 state files as the 10% noise-resample branches. Roots were not
    regenerated, and the state files were verified byte-identical before and after.
  * Branch seeds are identical, so the operators are paired.
  * The rows were shared into equal compute (`shared_from = branching`) against the existing independent
    36-step arm.
  * The same metrics, reference pools, bootstrap (2000 replicates, seed 0) and artifact threshold were used.
  * All summaries were regenerated by the standard pipeline, and pre-existing values were verified unchanged.
* **Prompts:** `reproducibility/prompts.json`. All five are development prompts; there was no held-out set.

## 6. Metrics

All embeddings are stored per image in `raw_data/original_metric_outputs/*_image_metrics.npz`
(`dino`: 384-d, `clip`: 512-d). Rows are linked through `embedding_index` in `raw_data/per_image_metrics.csv`.

### 6.1 Embeddings

* **DINOv2:** `facebook/dinov2-small`, CLS token of the last hidden state, with the default
  `AutoImageProcessor` preprocessing (resize and center-crop to 224). Run on MPS in float32.
* **CLIP:** `openai/clip-vit-base-patch32` image features, with the default `CLIPProcessor` preprocessing.
* Embeddings are stored unnormalized and L2-normalized inside each metric.
* Images were embedded in batches of 8 within a prompt. Batch composition differs between experiments,
  which causes floating-point differences around 1e-7 for identical images (e.g. shared 10% branches).

### 6.2 Vendi Score

* For a group of N images with L2-normalized embeddings E, the kernel is the cosine Gram matrix K = EEᵀ.
* The eigenvalues of (K + Kᵀ)/(2N) are clipped at 0, renormalized to sum to 1, and VS = exp(−Σ λ log λ),
  with 0·log 0 = 0. VS = 1 when N = 1.
* VS ranges from 1 (identical embeddings) to N (mutually orthogonal embeddings).
* Implementation: `src/vendi.py`. Unit tests cover the identical, orthogonal and ten-cluster cases.

### 6.3 Diversity retention ratio (DRR), root-conditional

1. **Reference denominator.** For each prompt within an experiment, the reference pool is that
   experiment's independent full-schedule images (kinds `root` and `ref`). The denominator is the mean
   Vendi over 200 random subsets of size n_b drawn without replacement (numpy `default_rng(0)`), where
   n_b = 5 for branching and equal compute and 3 for calibration and smoke. It is computed separately for
   DINOv2 and CLIP. These denominators were **not persisted**.
2. **Per-root DRR.** DRR_root = VS(the n_b branches of one root under one configuration) / denominator.
   The per-root values were **not persisted**.
3. **Point estimate.** The mean over prompts of the per-prompt mean over roots (`drr_dino`, `drr_clip`).
4. **Independent reduced-step arm.** Per prompt, the 15 images were sorted by `root_id` as strings, so
   the order is c0, c1, c10, c11, …, c9. They were then cut into three consecutive groups of 5, and each
   group was treated like a root.

DRR is a ratio of embedding-based Vendi Scores. It is not a percentage of human-perceived creativity.
DRR above 1 means the group was more spread out in embedding space than equal-sized independent groups.
Image degradation can also produce that.

### 6.4 Other per-configuration diversity metrics

| Column | Definition | Aggregation |
|---|---|---|
| `vendi_dino_root_mean` | raw DINOv2 VS of each root's branch group (n_b images) | unweighted mean over all (prompt, root) groups |
| `vendi_dino_global_mean` | raw DINOv2 VS of all branches of a prompt in the configuration (15 images in branching) | mean over prompts |
| `dist_to_original` | 1 − cosine(DINOv2 branch, DINOv2 root image) | mean over branches within a root, then mean over roots |
| `near_dup_freq` | fraction of branches whose nearest other branch of the same root has DINOv2 cosine distance < 0.05 | per root, then mean over roots |

### 6.5 Adherence and quality

* **`clip_score`** = 100 × cosine(CLIP image features, CLIP text features of the prompt), not clipped at
  0, text truncated to 77 tokens. Configuration values are the mean over all images.
* **`block_hf`** (latent-scale high-frequency energy) is computed as follows:
  1. Average the RGB image in [0, 1] over 8 × 8-pixel blocks, giving 64 × 64 blocks.
  2. Apply the 4-neighbour Laplacian 4b − (up + down + left + right).
  3. Take the mean absolute value over interior blocks.
* **`artifact_score`** = `block_hf` / median(`block_hf` of the same prompt's independent full-schedule
  images in the same experiment).
* **`artifact`** = `artifact_score` > 1.4. The threshold was chosen by visual review of open_soccer
  calibration images only:
  * Calibration independent images scored 0.883–1.301.
  * Clean Gaussian α = 0.25 branches scored up to 1.39, and the highest unflagged Gaussian branch in the
    branching pilot scored 1.3974. So the margin is thin.
  * In the branching pilot, one independent watercolor root scored 1.593 and was flagged. Visual review
    judged it a false positive caused by paper texture.
* **`quality`** = log(1 + variance of the 4-neighbour Laplacian of the 0–255 grayscale image). This is a
  sharpness proxy that was planned as a quality gate and then **rejected**, because it rises for
  corrupted images. It is kept for completeness only.
* No aesthetic model, LPIPS, MMD, coverage metric or blinded human rating was run.

### 6.6 Cost and latency

| Column | Meaning |
|---|---|
| `model_evals` | Euler steps executed for the image: 40 for roots/refs, n for reduced-step images, 40 − k for branches |
| `forward_passes` | 2 × `model_evals`. It counts the conditional and unconditional evaluations of one batch-2 call per step |
| `denoise_s` | wall-clock seconds for the denoising loop, with `torch.mps.synchronize()` at start and end. Includes per-step CPU↔MPS latent transfer |
| `decode_s` | synchronized wall-clock seconds for the VAE decode, including transfer to CPU |
| `perturb_s` | seconds to apply the perturbation on CPU |
| `cache_read_s` | seconds for one `torch.load` of the state file. It was measured by re-reading the file after the branch was generated, so it is a timing measurement, not the critical-path load |
| `cache_write_s` | seconds to save all recorded states of a root |
| `total_s` | `denoise_s + decode_s + perturb_s + cache_read_s`. Excludes `cache_write_s` and embedding time |
| `sec_per_image` | mean `total_s` over the images of a configuration |
| `savings_per_regen` | k / F, the fraction of evaluations saved per branch |
| `session_savings` | n·k / ((n + 1)·F) with n = images per root group (5), i.e. 1 − [F + n(F − k)] / ((n + 1)F) for a session of one root and n branches |

**Latency caveat.** The 10% Gaussian follow-up ran at a mean of 65.6 s per image (range 28–160 s), with
throttling and other processes running, so its latency is not comparable with any other arm.

**Further latency notes.** The MacBook Air has no fan and throttled under sustained load:
* Full 40-step images took about 31.5 s in the smoke test and 39.7 s on average across the branching
  reference pool.
* No temperatures or clock speeds were logged.
* Latency is comparable only between arms that ran close together in time. That holds for the 30/20/10
  equal-compute budgets, but not for 36: the reduced 36-step images ran last, after about 1.5 hours of load.
* Denoiser evaluations are the reliable cost measure.

## 7. Statistical methodology

* **Hierarchical percentile bootstrap** (`src/statistics.py`). Each replicate resamples prompts with
  replacement, then resamples roots (or reduced-step groups) with replacement within each chosen prompt,
  and averages the per-prompt means. The 95% CI is the 2.5th–97.5th percentile.
* **Settings.** RNG `default_rng(0)` for every call. Replicates: 2000 for branching and equal compute,
  500 for smoke, 300 for calibration. The calibration CIs are optimistic, because only one prompt is
  resampled.
* **Paired differences** (`equal_compute_paired_vs_reduced.json`). The quantity is DRR(reuse) − DRR(reduced)
  at equal evaluations. Reuse root r_i is paired with the i-th 5-image reduced group of the same prompt,
  and the same bootstrap is applied to the differences.
* **Not done.**
  * No non-inferiority margins were defined in advance, and no correction for multiple comparisons
    was applied.
  * Configuration choices (α, β, threshold) were made on data from the same prompts.
  * Bootstrap replicates were not saved.
* **Interpretation rule.** A CI that includes 0 (budget 36: [−0.1467, +0.0007]) means no difference was
  detected. It does not establish equivalence.

## 8. Reproducibility notes

* **Determinism.** Seeds are deterministic (`reproducibility/seeds.json`).
* **Evidence of reproduction between experiments.** Identical seeds reproduced identical summary
  statistics, but bit-identity of images across runs was not verified.
  * The branching and equal-compute reference pools have identical CLIPScore means (31.51847680898813).
  * Calibration and smoke Gaussian α = 0.25 branches have identical CLIPScore means (26.408…).
  * Branching step-10 and equal-compute 30-evaluation reuse DRRs are identical (0.8189965747344358).
* **Trajectory files.** All experiments write to the same `results/trajectories/<prompt>/<root>/` paths
  with the same seeds. Each experiment regenerated its roots before branching, so the files on disk come
  from the last writer (`file_last_written`).
* **Calibration root images.** The two calibration root PNGs were overwritten at 21:15–21:16 by sweep 2's
  root rerun (same seed). Their embeddings, CLIPScore and `quality` came from the first-run PNGs, while
  `block_hf` and `artifact_score` came from the second-run PNGs. A fix that preserves logged root images
  was added before the 10% extension.

## 9. Differences from the original proposal

| Proposal (`reports/original_research_proposal.md`) | Implemented |
|---|---|
| FLUX.1-dev primary, SD 3.5 Medium alternative (§10) | SD 3.5 Medium only, because of the 16 GB local Mac |
| 28–40 steps; resolution unspecified | 40 steps; 512 × 512 |
| Pilot: 5 roots/prompt, 3 branches/configuration (§22) | 3 roots/prompt, 5 branches/root (more branches per root for Vendi stability) |
| Branch points 10/25/40/55/70/85% (§13) | 25/40/55/70% for both operators; 10% added afterwards for noise-resample, then for Gaussian as a follow-up condition; 85% not run |
| Operators: Gaussian, noise-aware, variance-aware mixing, velocity-orthogonal, partial re-noising (§14) | Gaussian and noise-aware (noise-aware dropped after calibration); variance-aware mixing coded but not run; velocity-orthogonal and partial re-noising not implemented; **noise-resample** added (re-noising at the same σ using the stored velocity) |
| Baselines A–E (§12) | A (independent full schedule), B (as a test, not an image experiment), C (matched evaluations; matched latency was not designed separately), D (additive Gaussian). E not attempted |
| Quality: no-reference aesthetic estimator plus blinded human review (§19) | Sharpness proxy rejected; block-scale artifact heuristic plus the author's visual review; no human study |
| Complementary metrics: LPIPS, MMD, coverage, RBF kernel, sample-size sensitivity (§17) | Not run. CLIP Vendi, distance to root and near-duplicate rate were run. The excess-diversity ratio is implemented in code but not reported |
| Held-out prompts, predefined non-inferiority margins, multiple-comparison control (§21) | None |
| Reuse policy and held-out validation (§16, Exp. 4) | Not built (out of pilot scope) |
| Literature and novelty gate (§7) | Not performed in this work |
| Warm/cold cache, storage (§20) | Not separated. Each cached state is a 16 × 64 × 64 float32 latent plus velocity (about 0.5 MB per file) |
