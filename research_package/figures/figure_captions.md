# Figure captions

IDs follow `figure_data_mapping.csv`: R = figure number in `reports/latest_pilot_report.pdf`, C = chart,
Q = other qualitative grid. All charts can be redrawn from the listed CSV without reading values off the
images. Qualitative tiles are listed in `qualitative_grid_contents.csv`.

## Quantitative charts (`charts/`)

**C1 / R2. `branching_drr_vs_savings.png`: root-conditional DRR against compute saved per regeneration.**
* *Axes:* x = `savings_per_regen` (k/40); y = `drr_dino`; error bars = `drr_dino_lo` / `drr_dino_hi`
  (95% hierarchical bootstrap, 2000 replicates); one line per `operator`; dashed line at DRR = 1.
* *Data:* `chart_data/diversity_vs_branching.csv`.
* *Design:* 5 prompts, 3 roots per prompt, 5 branches per root. Both operators have 5 points (10–70%). The
  Gaussian 10% point is the follow-up condition added after the exploratory pilot; its branches share state and
  noise with the noise-resample 10% branches.

**C2 / R3. `branching_root_vs_global.png`: raw DINOv2 Vendi within a root and across a prompt.**
* *Axes:* x = `branch_frac`; solid lines = `vendi_dino_root_mean` (groups of 5); dashed lines =
  `vendi_dino_global_mean` (groups of 15).
* *Data:* `chart_data/root_vs_global_vendi.csv`. No CIs.
* *Caution:* the group sizes differ, so the raw values bound different ranges (1–5 vs 1–15).

**C3. `branching_quality_adherence.png`: CLIPScore (left) and artifact rate (right) against savings.**
* *Data:* `chart_data/quality_and_adherence.csv`.
* *Reference lines:* dashed lines are the `independent_full_schedule_reference` row (65 images).
* *Note:* not included in the PDF.

**C4 / R6. `equal_compute_equal_compute.png`: root-conditional DRR at matched denoiser budgets.**
* *Axes:* x = `evals_per_image` (10, 20, 30, 36); y = `drr_dino` with `drr_dino_lo` / `drr_dino_hi`; one
  line per `arm`; dashed line at DRR = 1.
* *Data:* `chart_data/equal_compute_comparison.csv`. Paired differences and CIs are in `paired_diff_*` and
  `raw_data/statistical_comparisons.csv`.
* *Coverage:* both reuse arms have a 36-evaluation point; the Gaussian one is the follow-up condition. All
  36-evaluation reuse images are shared from branching.

**C5–C7. `smoke_drr_vs_savings.png`, `smoke_root_vs_global.png`, `smoke_quality_adherence.png`: the
same three chart types for the smoke test.**
* *Design:* 1 prompt, 2 roots, 3 branches per root, steps 10 and 22, 500 bootstrap replicates.
* *Data:* `chart_data/additional_chart_data/smoke_summary_chart_data.csv`.
* *Missing data:* the reference lines in C7 were not saved (see README, missing information).

## Report figures used as qualitative evidence (`qualitative_image_grids/`)

**R1. `report_fig1_calibration.png`: calibration on one open_soccer root, branching at step 10 (25%).**
* *Layout:* rows show Gaussian α = 0.25, 0.5 and 1.0, noise-aware α = 1.0, and noise-resample β = 0.3 and
  1.0. Each row is the root followed by 3 branches.
* *Observation:* additive operators leave the latent above the scheduler's noise level, and the remaining
  steps cannot remove the excess. It decodes as 8 × 8 block noise. Noise-resample stays clean.
* *Numbers:* `chart_data/perturbation_calibration.csv`.
* *Provenance:* the root tile is the second-run root PNG.

**R4. `report_fig4_branch_points.png`: noise-resample branches from root r0 of human_chef and
art_watercolor at 10%, 25%, 55% and 70%.**
* *Layout:* each row is the root followed by 4 of its 5 branches.
* *Observation:* early branches vary subject, framing and layout. By 55%, composition is largely fixed and
  only details vary.

**R5. `artifact_check_fullres.png`: full-resolution check of the most-flagged Gaussian branch.**
* *Layout:* the root (left), the art_watercolor Gaussian branch with the highest artifact score (middle,
  2.22), and the noise-resample branch from the same root and step (right).
* *Observation:* the Gaussian branch shows residual-noise speckle.

**R7. `report_fig7_equal_compute_visual.png`: human_chef at 30, 20 and 10 evaluations.**
* *Layout:* rows alternate between 5 independent reduced-step images (fresh noise) and 5 noise-resample
  branches of root r0 at the same budget.

**R8. `report_fig8_10pct.png`: reuse at 10% (36 remaining evaluations) against independent 36-step
generation.**
* *Layout:* for open_village, human_chef and comp_car_house, the top row is root r0 and its 5 branches, and
  the bottom row is 6 independent 36-step images.
* *Observation:* the branches often keep the root's palette and framing.

**R9. `report_fig9_10pct_paired.png`: follow-up condition, paired 10% branches.**
* *Layout:* for art_watercolor, open_soccer and human_chef root r0, a noise-resample row (root + 5 branches)
  above a Gaussian α = 0.25 row (root + 5 branches). Same column = same cached state and same branch noise.
* *Observation (not blinded):* Gaussian branches stay close to the root's composition and palette;
  noise-resample branches vary kit, camera and layout.

## Other qualitative grids (`qualitative_image_grids/`)

**Q1. `calibration_grid.png`: calibration sweep 1.**
* *Layout:* rows are root × α × operator × step, for Gaussian and noise-aware with α = 0.25, 0.5 and 1.0 at
  steps 10 and 22. Each row is the root followed by 3 branches. Unlabeled.
* *Provenance:* shows the first-run root PNG.

**Q2. `calibration_grid_noise_resample.png`: calibration sweep 2.** Root r0, noise-resample β = 0.3, 0.6
and 1.0 at steps 10 and 22. Each row is the root followed by 3 branches.

**Q3. `calibration_independent.png`.** The 6 calibration independent images: 2 roots (first run) and 4 refs.

**Q4. `smoke_grid.png`.** Smoke test. Each row is the root followed by 3 branches, for 2 roots × 2 steps ×
2 operators.

**Q5. `artifact_check.png`: artifact-flag visual check.**
* *Layout:* per prompt (art_watercolor, open_village, open_soccer), the row shows the independent images
  with the median and maximum artifact score, the 4 most-flagged Gaussian branches, and the 2
  highest-scoring unflagged Gaussian branches.

**Q6. `equal_compute_visual.png`.** human_chef and comp_car_house: 4 independent 40-step references, then,
for each of 30, 20 and 10 evaluations, 4 independent reduced-step images and 4 noise-resample branches.

**Q7. `branch_10pct_check.png`.** The same selection as R8, unlabeled. It was made during the session
before R8.

**Q8. `benchmark.png`.** The single benchmark image (open_soccer, seed 1234, 40 steps).
