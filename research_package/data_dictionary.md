# Data dictionary

## Conventions

* **Values copied as text.** Every CSV in this package was produced by copying the original pilot output
  as text. Floats therefore keep the precision Python wrote at analysis time (up to 17 significant digits).
* **Integers may carry a trailing `.0`.** Some integer-valued columns (`branch_step`, `branch_seed`,
  `evals_per_branch`, `num_steps` and others) carry a `.0` where pandas stored them as floats because the
  column had empty cells. The values are exact. Integer originals are in `raw_data/experiment_metadata.jsonl`.
* **Empty cells mean not applicable.** For example, branch columns are empty for root images. They never
  mean zero.
* **Booleans** are written `True` / `False`.
* **Image paths** are relative to the repository root (e.g. `results/images/...`). The images themselves
  are not in the package (see README).
* **Aggregation levels used below:**
  * *image*: one generated image;
  * *root group*: the branches of one root under one configuration;
  * *configuration*: operator × magnitude × branch step (or arm × budget) pooled over prompts and roots;
  * *pool*: the independent full-schedule images of one experiment.

Symbols: F = 40 (reference steps); k = branch step index; n_b = branches per root group (5 in branching and
equal compute, 3 in calibration and smoke); σ = scheduler noise level (1 = pure noise, 0 = clean).

---

## 1. `raw_data/per_image_metrics.csv`

One row per logged image across all four experiments, 1,923 rows in total: calibration 114, smoke 29,
branching 815, equal_compute 965. Since version 2 this includes the 75 follow-up Gaussian 10% rows in branching
and their 75 shared copies in equal_compute. Source: `results/metrics/<exp>_metrics.csv`, copied verbatim. The added
columns are marked †.

| Column | Type / unit | Meaning |
|---|---|---|
| `row_uid` † | text | `exp::key`, unique across the package |
| `exp` | text | experiment: `calibration`, `smoke`, `branching`, `equal_compute` |
| `key` | text | unique key within an experiment. Format `kind|prompt_id|root_id|steps` for independent images; `branch|prompt_id|root_id|k|operator|alpha|b` for branches (b = branch index 0…n_b−1) |
| `kind` | text | `root` = full-schedule image whose trajectory was cached; `ref` = extra independent full-schedule image; `reduced` = independent image with a shorter schedule; `branch` = continuation from a cached state |
| `prompt_id`, `prompt` | text | prompt identifier and exact text (`reproducibility/prompts.json`) |
| `root_id` | text | `r0`–`r2` for roots and branches; `e0`–`e9` for refs; `c0`–`c14` for reduced images |
| `root_seed` | integer | seed of the initial noise. For branches it is the parent root's seed |
| `branch_seed` | integer | seed of ε_new for the perturbation (branches only) |
| `operator` | text | `gaussian`, `noise_aware`, `noise_resample` (branches only) |
| `alpha` | dimensionless | perturbation magnitude: α for the Gaussian operators, β for noise-resample |
| `branch_step` | step index | k, the number of Euler steps already completed when branching (4, 10, 16, 20, 22, 28, 30) |
| `branch_frac` | fraction | k / F |
| `branch_sigma` | σ, dimensionless | scheduler noise level at step k |
| `branch_timestep` † | model timestep (0–1000) | timestep at step k, from the cached state file |
| `num_steps` | steps | length of the schedule the image belongs to (40, or 36/30/20/10 for `reduced`) |
| `full_steps` | steps | reference schedule length F (40) |
| `model_evals` | denoiser evaluations | Euler steps executed for this image (40, n, or F − k) |
| `forward_passes` | transformer evaluations | 2 × `model_evals` (conditional and unconditional in one batch-2 call) |
| `rms_ratio` | ratio | RMS(z′ − z) / RMS(z) of the perturbation (branches) |
| `clip_score` | CLIP cosine × 100 | image–prompt CLIPScore (ViT-B/32), not clipped at 0 |
| `quality` | log units | log(1 + variance of the grayscale Laplacian). Rejected sharpness proxy that rises for corrupted images |
| `block_hf` | mean abs. Laplacian, RGB in [0, 1] | latent-scale high-frequency energy on 8 × 8-block averages |
| `artifact_score` | ratio | `block_hf` / median `block_hf` of the same prompt's independent full-schedule images (kinds root + ref) in the same experiment |
| `artifact` | boolean | `artifact_score` > 1.4 |
| `denoise_s` | seconds | synchronized wall-clock time of the denoising loop |
| `decode_s` | seconds | synchronized wall-clock time of the VAE decode |
| `perturb_s` | seconds | time to apply the perturbation (branches) |
| `cache_read_s` | seconds | time for one re-read of the cached state file (branches; measured after generation) |
| `cache_write_s` | seconds | time to save all recorded states of a root (roots only) |
| `total_s` | seconds | `denoise_s + decode_s + perturb_s + cache_read_s` (missing terms count as 0; excludes `cache_write_s`) |
| `image` | path | PNG path relative to the repository root. Shared equal-compute rows point to `results/images/branching/...` |
| `shared_from` | text | `branching` for the 150 equal-compute step-4 rows (75 noise-resample, 75 Gaussian follow-up) reused from the branching experiment; otherwise empty |
| `embedding_npz` † | path | NPZ file with this image's embeddings |
| `embedding_index` † | integer | row index into that NPZ's `dino` / `clip` arrays |
| `model_revision`, `resolution`, `guidance`, `dtype`, `device` | text / px / CFG scale | run configuration logged with each image |

## 2. Configuration-level summary columns

These columns are used in `chart_data/diversity_vs_branching.csv`, `perturbation_calibration.csv` and
`additional_chart_data/smoke_summary_chart_data.csv`. They are copied verbatim from
`results/metrics/<exp>_summary.csv`. Aggregation level: configuration (operator × magnitude × branch
step), pooled over prompts and roots.

| Column | Unit | Meaning |
|---|---|---|
| `experiment` † | text | source experiment |
| `alpha` (calibration only) | dimensionless | α or β of the configuration |
| `operator` | text | perturbation operator |
| `branch_step` | step index | k (written with `.0`) |
| `branch_frac` | fraction | k / F |
| `evals_per_branch` | evaluations | F − k, the remaining denoiser evaluations per branch |
| `savings_per_regen` | fraction | k / F |
| `session_savings` | fraction | n·k / ((n + 1)·F), with n = images per root group. Savings for a session of one root plus n branches |
| `drr_dino` | ratio | root-conditional DINOv2 DRR point estimate: mean over prompts of the per-prompt mean over roots of VS(root group) / reference VS |
| `drr_dino_lo`, `drr_dino_hi` | ratio | 2.5th and 97.5th percentiles of the hierarchical bootstrap |
| `drr_clip`, `drr_clip_lo`, `drr_clip_hi` | ratio | the same using CLIP image embeddings and a CLIP reference |
| `vendi_dino_root_mean` | Vendi (1…n_b) | unweighted mean over (prompt, root) groups of the raw DINOv2 Vendi of the branch group |
| `vendi_dino_global_mean` | Vendi (1…group size) | mean over prompts of the raw DINOv2 Vendi of all branches of the prompt in the configuration |
| `dist_to_original` | cosine distance (0–2) | mean over roots of the mean DINOv2 cosine distance from each branch to its root image |
| `near_dup_freq` | fraction | mean over roots of the fraction of branches whose nearest other branch (DINOv2 cosine distance) is < 0.05 |
| `clip_score` | CLIP cosine × 100 | mean over all images of the configuration |
| `quality` | log units | mean rejected sharpness proxy |
| `artifact_rate` | fraction | fraction of images with `artifact = True` |
| `artifact_score` | ratio | mean `artifact_score` |
| `rms_ratio` | ratio | mean perturbation `rms_ratio` |
| `sec_per_image` | seconds | mean `total_s` |
| `n_images` | count | images in the configuration |

Columns added from existing artifacts (†):

| Column | Unit | Meaning / source |
|---|---|---|
| `branch_step_index` | step index | k as an integer |
| `remaining_evals` | evaluations | copy of `evals_per_branch` |
| `branch_sigma`, `branch_timestep` | σ / timestep | values stored in the cached state files at step k |
| `n_prompts` | count | distinct prompts among the configuration's branch rows |
| `n_roots_total` | count | distinct (prompt, root) groups |
| `branches_per_root` | count | branch images per root group (semicolon-separated if not constant) |
| `images_per_prompt_global_group` | count | branch images per prompt (group size of `vendi_dino_global_mean`) |
| `reference_pool_size_per_prompt` | count | independent full-schedule images per prompt from which the reference subsets were drawn |
| `n_images_counted` | count | branch rows counted in `per_image_metrics.csv`; equals `n_images` |
| `alpha_values` | dimensionless | magnitude(s) in those rows |
| `ci_level` | fraction | 0.95 |
| `n_bootstrap` | count | bootstrap replicates (calibration 300, smoke 500, branching 2000) |
| `source_file` | path | original file |

`perturbation_calibration.csv` also has `reference_clip_score`, `reference_clip_score_std`,
`reference_quality`, `reference_artifact_rate`, `reference_sec_per_image` and `reference_n_images`. These
are pool statistics of the 6 calibration independent images, from `calibration_reference.json`. In the
calibration pool, the root embeddings and CLIPScores come from the first-run PNGs (see README, provenance).

## 3. `chart_data/equal_compute_comparison.csv`

Aggregation level: arm × budget, pooled over 5 prompts. Sources: `equal_compute_equal_compute.csv` and
`equal_compute_paired_vs_reduced.json` (verbatim values), plus columns looked up from
`per_image_metrics.csv` and the state files.

| Column | Unit | Meaning |
|---|---|---|
| `arm` | text | `independent_reduced`, `reuse:gaussian`, `reuse:noise_resample` |
| `arm_type` | text | `independent` or `reuse` |
| `operator`, `alpha` | text / dimensionless | reuse operator and magnitude (empty for independent) |
| `evals_per_image` | evaluations | matched budget: reduced-step length or F − k |
| `forward_passes_per_image` | transformer evaluations | 2 × budget |
| `branch_step_index`, `branch_sigma`, `branch_timestep` | step / σ / timestep | branch point of reuse arms (k = 40 − budget) |
| `independent_num_steps` | steps | schedule length of the independent reduced-step arm |
| `drr_dino`, `drr_dino_lo`, `drr_dino_hi` | ratio | root-conditional DINOv2 DRR and 95% CI (original columns `drr_dino`, `lo`, `hi`). Independent groups are three consecutive 5-image groups per prompt, ordered lexicographically by `root_id` |
| `clip_score`, `quality`, `artifact_rate`, `sec_per_image` | as in §2 | means over the arm's images |
| `n_images_counted`, `n_prompts` | count | images and prompts in the arm |
| `group_size` | count | 5 images per root group or independent group |
| `images_shared_from` | text | `branching` for both 36-evaluation reuse arms |
| `paired_diff_vs_independent` | DRR difference | mean paired DRR(reuse) − DRR(independent reduced) at the same budget |
| `paired_diff_lo`, `paired_diff_hi` | DRR difference | 95% bootstrap CI of the paired difference |
| `ci_level`, `n_bootstrap`, `source_file` | | as in §2 |

## 4. `chart_data/quality_and_adherence.csv` and `chart_data/root_vs_global_vendi.csv`

These are subsets of the branching configuration rows (§2) used by the quality, adherence and Vendi charts.

`quality_and_adherence.csv` has an extra row, `arm = independent_full_schedule_reference`, holding the
branching pool statistics (65 images, from `branching_reference.json`). Its columns are:

* `clip_score`: mean;
* `clip_score_std`: population standard deviation (numpy `std`, ddof = 0);
* `quality`, `artifact_rate`, `sec_per_image`: means;
* `n_images`: pool size.

The chart's dashed reference lines are this row's `clip_score` and `artifact_rate`.

## 5. `chart_data/additional_chart_data/`

| File | Columns |
|---|---|
| `smoke_summary_chart_data.csv` | §2 columns for the smoke test (n_bootstrap 500, pool of 5) |
| `reference_pools.csv` | one row per experiment with a saved reference JSON (calibration, branching, equal_compute). `pool`: description; `clip_score`, `clip_score_std` (ddof 0), `quality`, `artifact_rate`, `sec_per_image`: statistics over the pool images; `n_images`: pool size. Smoke has none |
| `benchmark.csv` | `config.*`: benchmark configuration. `embed_seconds`: text encoding including first-time download (s). `mem_after_load_gb`, `peak_mem_gb`: MPS driver-allocated memory (GB, 10⁹ bytes). `latent_has_nan`, `image_has_nan`, `image_non_constant`: checks (boolean). `image_std`: pixel standard deviation (0–255). `denoise_seconds`, `decode_seconds` (s). `seconds_per_step` (s/step). `model_evals`, `forward_passes` (counts). `projection.*`: pre-pilot runtime projection (s, count, hours) |
| `smoke_timing_projection.csv` | `sec_per_full_image`: mean `total_s` of the smoke roots (s). `sec_per_branch_mean`: mean `total_s` of the smoke branches (s). `projected_pilot_hours`: projection made before the pilot (h). `pilot_branch_images`: planned branch count |

## 6. `raw_data/per_root_metrics.csv`

One row per (experiment, prompt, root), 34 rows in total. The values are copied from the root's image row
or counted from `per_image_metrics.csv`.

| Column | Meaning |
|---|---|
| `exp`, `prompt_id`, `root_id`, `root_seed`, `root_row_uid`, `root_image` | identifiers |
| `root_clip_score`, `root_quality`, `root_block_hf`, `root_artifact_score`, `root_artifact` | the root image's own metrics (§1) |
| `root_model_evals`, `root_denoise_s`, `root_decode_s`, `root_cache_write_s` | root generation cost (evaluations, seconds) |
| `n_branch_images_logged` | branch rows of this root in the experiment |
| `n_branch_images_generated_here` / `n_branch_images_shared_from_branching` | split of the above by `shared_from` |
| `branch_steps_logged`, `operators_logged` | semicolon-separated sets |
| `trajectory_steps_on_disk` | state files currently in `results/trajectories/<prompt>/<root>/`. These are shared by all experiments and written by the last experiment to run |
| `provenance_note` | known provenance issues for this root |
| `root_conditional_vendi` | always "NOT PERSISTED". Per-root Vendi and DRR values were computed in memory only |

## 7. `raw_data/statistical_comparisons.csv`

All saved interval estimates in long format, 84 rows. No values were recomputed.

| Column | Meaning |
|---|---|
| `experiment`, `operator`, `alpha`, `branch_step_index`, `evals_per_image` | condition identifiers |
| `statistic` | `root_conditional_DRR_DINOv2`, `root_conditional_DRR_CLIP` or `paired_difference_DRR_DINOv2` |
| `comparison` | what is compared |
| `estimate`, `ci_lower`, `ci_upper` | point estimate and percentile CI (ratio, or difference of ratios) |
| `ci_level` | 0.95 |
| `n_bootstrap` | replicates |
| `bootstrap_seed` | numpy RNG seed (0) |
| `resampling_scheme` | resampling description |
| `source_file` | origin |

## 8. `raw_data/trajectory_state_index.csv`

One row per cached state file, 105 rows. Columns: `path`, `prompt_id`, `root_id`, `root_seed`, `step_idx`
(k), `sigma` and `timestep` (stored values), `num_steps` (40), `schedule_fingerprint` (hash of the 41-point
σ grid), `guidance_scale`, `model_revision`, `latent_shape` (1×16×64×64), `has_velocity` (whether v(z_k) is
stored) and `file_last_written` (local time; identifies the experiment that last wrote the file).

## 9. `raw_data/report_only_values.csv`

Per-prompt noise-resample DRR at 25% and 10%. These appear in `reports/latest_pilot_report.md` with
2 decimal places only. They were computed during the session and never saved at full precision.
Columns: `value_id`, `experiment`, `operator`, `branch_fraction`, `prompt_id`, `drr_dino_rounded_2dp`,
`precision`, `source`.

## 10. `raw_data/experiment_metadata.jsonl` and `original_metric_outputs/`

* **`original_metric_outputs_pre_gaussian_10pct/`** holds byte-identical copies of `results/metrics/` taken
  immediately before the follow-up run (version 1 state).
* **`experiment_metadata.jsonl`** concatenates the four generation logs (`<exp>_generation.jsonl`) in the
  order calibration, smoke, branching, equal_compute. It has 1,923 lines, with the §1 fields before
  metrics were added and integers in exact form.
* **`original_metric_outputs/`** holds byte-identical copies of `results/metrics/`.
  * **`<exp>_image_metrics.npz`:**
    * `images`: image paths;
    * `dino`: float32 N × 384 DINOv2-small CLS embeddings (unnormalized);
    * `clip`: float32 N × 512 CLIP ViT-B/32 image features (unnormalized);
    * `clip_score`, `quality`: as in §1.
  * **`*_env.json`:** run manifests.
  * **`benchmark.json`**, **`smoke_go_no_go.json`**.
  * **`*_reference.json`:** pool statistics.
  * **`equal_compute_paired_vs_reduced.json`:** paired differences, keyed `operator@budget`.

## 11. `figures/figure_data_mapping.csv` and `figures/qualitative_grid_contents.csv`

* **`figure_data_mapping.csv`:** `figure_id` (R = PDF report figure number, C = chart, Q = qualitative
  grid), `figure_filename`, `figure_title`, `source_csv`, `x_axis`, `y_axis`, `grouping_columns`,
  `confidence_interval_columns`, `notes`.
* **`qualitative_grid_contents.csv`:** one row per tile.
  * `grid_file`;
  * `position`, `row`, `col`: 0-based, row-major;
  * `row_label`: condition description;
  * `image`: path;
  * `source_table`: experiment table used;
  * `selection_note`;
  * identifiers joined from §1: `experiment`, `key`, `kind`, `prompt_id`, `root_id`, `root_seed`,
    `branch_seed`, `operator`, `alpha`, `branch_step`, `branch_sigma`, `num_steps`, `artifact_score`,
    `artifact`.

  The tile list was re-derived by replaying each grid's selection logic on the existing tables. Tile counts
  match the image dimensions of each saved grid.

## 12. Reproducibility files

* **`seeds.json`:** `scheme` gives the seed formulas, and `per_image` lists `row_uid`, `kind`,
  `prompt_id`, `root_id`, `root_seed` and `branch_seed` for every image.
* **`scheduler_config.yaml`:** the HF scheduler config, the sampler description and
  `recorded_schedule_points`, with step index, fraction, σ and timestep per recorded step.
* **`environment_manifest.json`:** run-time manifests, pinned requirements and packaging-time environment
  capture.
* **`experiment_config.yaml`** (package root): the executed design per experiment.
