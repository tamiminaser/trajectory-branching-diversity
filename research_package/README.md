# Research data package

**Working paper:** *Equal Compute, Unequal Diversity: Semantic Commitment and Path Dependence in
Flow-Matching Image Generation*

**Package built:** 2026-12-09, from the existing outputs of the trajectory-reuse feasibility pilot, including
the 10% branching extension.

**Version 2 (2026-12-09, afternoon).** Adds the **10% additive Gaussian condition**, a follow-up condition
added after the exploratory pilot and not preregistered (see "Version 2 changes" below). Version 1 of this
package is archived at `results/archive/pre_gaussian_10pct/research_package_v1.zip` in the repository.

**How it was built:**
* No experiments, inference, metric calculations or statistical analyses were run to build this package.
* Every number was copied from an existing output file, as text, without rounding.
* Added columns are lookups of stored values, counts of logged rows (sample sizes), configuration values or
  provenance notes.
* The build script is `tools/build_package.py`.

## Start here

1. `research_objective.md`: revised framing. It separates measured results, qualitative observations,
   interpretations and what is not established.
2. `methodology.md`: what was actually implemented, including its differences from the proposal.
3. `data_dictionary.md`: every column, with units, normalization, aggregation level and source.
4. `figures/figure_data_mapping.csv` and `figures/figure_captions.md`: which CSV draws which figure.
5. `reports/latest_pilot_report.pdf`: the pilot report (12 pages) with the go/no-go decision.

## Structure

```text
research_package/
├── README.md, research_objective.md, methodology.md, data_dictionary.md
├── experiment_config.yaml           executed design per experiment (sizes, operators, steps, seeds, bootstrap)
├── chart_data/                      exact data behind every chart (configuration level)
│   ├── diversity_vs_branching.csv   DRR, Vendi, distances, CLIPScore, artifacts, cost vs branch point
│   ├── equal_compute_comparison.csv DRR per arm and budget, plus paired differences
│   ├── perturbation_calibration.csv calibration sweep (18 configurations, 1 prompt)
│   ├── quality_and_adherence.csv    CLIPScore and artifact rate vs savings, plus the reference pool row
│   ├── root_vs_global_vendi.csv     within-root vs global Vendi with group sizes
│   └── additional_chart_data/       smoke-test chart data, reference pools, benchmark, timing projection
├── raw_data/
│   ├── per_image_metrics.csv        1,923 rows x 40 columns (1,773 distinct images; 150 shared copies), with identifiers and embedding index
│   ├── per_root_metrics.csv         34 roots: root metrics, branch counts, state files, provenance notes
│   ├── statistical_comparisons.csv  all 84 saved bootstrap CIs and paired differences (long format)
│   ├── experiment_metadata.jsonl    generation logs (exact integers), one line per image
│   ├── trajectory_state_index.csv   105 cached states: step, sigma, timestep, fingerprint, last writer
│   ├── report_only_values.csv       per-prompt values that exist only, rounded, in the report text
│   └── original_metric_outputs/     byte-identical copy of results/metrics/ (CSV, JSONL, JSON, NPZ embeddings)
├── figures/
│   ├── charts/                      7 quantitative charts (PNG)
│   ├── qualitative_image_grids/     14 image grids (report figures 1, 4, 5, 7, 8, 9 and session grids)
│   ├── qualitative_grid_contents.csv  the image and conditions in every grid tile (444 tiles)
│   ├── figure_data_mapping.csv, figure_captions.md
├── reproducibility/
│   ├── prompts.json, seeds.json, model_config.yaml, scheduler_config.yaml, environment_manifest.json
│   ├── implementation_details.md    code map, run chronology, implementation limitations, rerun commands
│   ├── hf_model_configs/            pinned model, scheduler, transformer and VAE configs
│   └── code_snapshot/               src, experiments, scripts, tests, configs, prompts, requirements
├── reports/
│   ├── original_research_proposal.md  pre-pilot proposal (see provenance note inside)
│   ├── revised_research_proposal.md   post-pilot reframing (current direction)
│   ├── latest_pilot_report.pdf        pilot report with the 10% extension
│   └── latest_pilot_report.md         Markdown version of the report
└── tools/
    ├── build_package.py             script that assembled this package
    └── column_inventory.csv         every CSV column in the package
```

## Experimental coverage

| Experiment | Scope | Images |
|---|---|---|
| Benchmark | 1 image, 40 steps, speed, memory and NaN check | 1 |
| Calibration | open_soccer, 2 roots, steps 10/22, 3 branches. Gaussian and noise-aware α ∈ {0.25, 0.5, 1.0}; noise-resample β ∈ {0.3, 0.6, 1.0} | 114 |
| Smoke | open_soccer, 2 roots, steps 10/22, Gaussian 0.25 and noise-resample 1.0, 3 branches | 29 |
| Branching | 5 prompts × 3 roots × 5 branches. Steps 4/10/16/22/28 with both operators (step 4 Gaussian is the follow-up condition). 13 independent full-schedule images per prompt | 815 |
| Equal compute | Reuse at 30/20/10 remaining evaluations and 36 (step 4), both operators, against independent 30/20/10/36-step images (15 per budget per prompt). All 150 step-4 rows are shared from branching | 965 |

* **Model and setup:** SD 3.5 Medium, revision `b940f670…`; 512 px; Euler, 40 steps, CFG 4.5, shift 3.0.
* **Hardware:** Apple M5 with 16 GB (MPS).
* **Prompts:** all five are development prompts. There were no held-out prompts.

## How the files relate

* **Identifiers.**
  * `row_uid` (`exp::key`) identifies an image everywhere.
  * `prompt_id` + `root_id` identifies a root trajectory. Branches carry their parent's `root_id` and
    `root_seed`.
  * `branch_seed` + `branch_step` + `operator` + `alpha` identify a branch.
* **Dependence structure.** Branches of one root are statistically dependent. Analyses resample prompts,
  then roots, and never individual branches.
* **Charts from per-image data.** The chart CSVs are configuration-level aggregates computed during the
  pilot. The per-image rows behind each aggregate are in `per_image_metrics.csv`: filter on `exp`, `kind`,
  `operator`, `alpha` and `branch_step` (or `model_evals` for equal compute).
* **Embeddings.** `per_image_metrics.csv` gives `embedding_npz` and `embedding_index` for each image. With
  these, Vendi values can be recomputed from stored embeddings if a later analysis is authorized.
* **Shared rows.** The 150 equal-compute step-4 rows (`shared_from = branching`; 75 noise-resample, 75 Gaussian)
  are the same images as the branching step-4 rows. Do not count them twice when pooling experiments. Across all
  experiments there are 1,923 logged rows; 150 are shared copies, so they cover 1,773 distinct generated images.
* **Grid tiles.** `qualitative_grid_contents.csv` links every grid tile to its `key` and conditions.

## Known limitations (summary; details in `methodology.md` and `reproducibility/implementation_details.md`)

* **Exploratory design.**
  * One model, resolution and sampler; five development prompts; three roots per prompt; 5-image Vendi
    groups.
  * Calibration choices (α, β, artifact threshold) were made on a prompt that is also in the evaluation set.
* **Metrics.**
  * The metrics are representation-dependent: DINOv2-small and CLIP ViT-B/32 with a cosine kernel. No
    RBF, LPIPS or human diversity judgments were collected.
  * The artifact flag is a heuristic with a thin margin.
  * The `quality` column is a rejected proxy.
  * CLIPScore misses spatial relations.
  * There was no blinded human evaluation.
* **Semantic commitment** is an interpretation of measured diversity and qualitative grids. It was not
  measured directly.
* **Statistics.**
  * No preregistered margins and no multiple-comparison correction.
  * The calibration CIs resample a single prompt.
  * The 36-evaluation comparison is borderline: its CI includes 0, which does not establish equivalence.
* **Latency.**
  * The fanless laptop throttled thermally, and temperatures were not logged.
  * Latency is comparable only within budgets run close together in time (30, 20 and 10, but not 36).
  * Denoiser evaluations are the reliable cost unit.
* **Provenance issues.**
  * The calibration root PNGs were overwritten by a same-seed rerun after their embeddings were computed.
  * Trajectory state files are shared across experiments, so the files on disk come from the last writer.
  * The 10% branches (both operators) descend from the same rerun step-4 states, while the logged root images
    come from the original runs.
* **Operator coverage.**
  * No experiment branched at 85%. Additive Gaussian was run at only one magnitude (α = 0.25) outside calibration.
  * Variance-aware mixing, velocity-orthogonal and partial re-noising to an earlier σ were not run.

## Version 2 changes: 10% additive Gaussian follow-up condition

* **What was added.** 75 new images: additive Gaussian α = 0.25 branches at step 4 of 40 (σ = 0.963), 5 prompts ×
  3 roots × 5 branches. Script `experiments/branch_10pct_gaussian.py`, config block `extension_10pct_gaussian`,
  run 2026-12-09 13:12–14:35. This is a follow-up condition added after the exploratory pilot. It was not
  preregistered.
* **Provenance.**
  * The branches start from the *same* 15 cached step-4 state files as the 10% noise-resample branches. Those
    files were written by the 10% extension's same-seed root reruns (08:13–08:54). No roots were regenerated, and
    the script checked that the state files were byte-identical before and after.
  * Branch seeds are identical to the noise-resample 10% branches, so the two operators are paired branch by
    branch: same starting latent, same ε_new.
  * The rows were logged in `branching` and copied into `equal_compute` with `shared_from = branching`.
* **Preservation.** Before the run, `results/metrics` and `results/figures` were copied to
  `results/archive/pre_gaussian_10pct/`, which also holds the previous report and package. After the run, every
  pre-existing row of the generation logs, per-image metrics, embeddings, summaries, paired tests, reference pools
  and manifests was verified unchanged. The pre-follow-up metric outputs are in
  `raw_data/original_metric_outputs_pre_gaussian_10pct/`.
* **Changed counts.**
  * `per_image_metrics.csv`: 1,773 → 1,923 rows (branching 740 → 815, equal_compute 890 → 965).
  * `experiment_metadata.jsonl`: 1,773 → 1,923 lines.
  * `diversity_vs_branching.csv`: 9 → 10 rows. `equal_compute_comparison.csv`: 11 → 12 rows.
  * `statistical_comparisons.csv`: 80 → 84 rows (branching DINOv2 and CLIP DRR, equal-compute DINOv2 DRR, paired difference).
  * `per_root_metrics.csv`: branching roots now list 50 branch images each (was 45).
  * New qualitative grid: `report_fig9_10pct_paired.png` (36 tiles); `qualitative_grid_contents.csv` 408 → 444 rows.
* **Regenerated charts.** `branching_drr_vs_savings.png`, `branching_root_vs_global.png`,
  `branching_quality_adherence.png` and `equal_compute_equal_compute.png` now include the Gaussian 10% / 36-evaluation
  point. All other charts and grids are unchanged.
* **Latency.** This run's latency is **not comparable** with other arms: mean 65.6 s per image, range 28–160 s,
  because of throttling and other processes running on the machine. Use evaluation counts.

## Missing information (not estimated)

| Requested or expected item | Status |
|---|---|
| Per-root Vendi and DRR values | **Not persisted.** They were computed in memory inside the bootstrap. `per_root_metrics.csv` therefore holds root-image metrics, branch counts and provenance, not per-root DRR. They could be recomputed from the stored embeddings if a later analysis is authorized |
| Per-prompt DRR | **Not persisted.** Only the rounded values printed in the session and written into the report exist, in `raw_data/report_only_values.csv` (2 decimal places, noise-resample at 25% and 10%) |
| Reference-pool Vendi denominators (per prompt, DINOv2 and CLIP) | **Not persisted** |
| Bootstrap replicate distributions | **Not persisted.** Only point estimates and percentile bounds were saved |
| Smoke-test reference pool statistics (C7 reference lines) | **Not persisted.** Smoke has no reference JSON |
| Full 41-point σ and timestep grid | **Not written to disk.** The 7 recorded points are in `scheduler_config.yaml`. The grid is reproducible from the pinned scheduler config |
| First-run calibration root PNGs | **Overwritten** (same seed). They are visible only in `calibration_grid.png` and `calibration_independent.png` |
| First calibration sweep summary before the artifact metric existed | **Superseded.** It was printed in the session and never saved. `calibration_summary.csv` (regenerated after sweep 2) contains all 18 configurations with artifact columns |
| Pipeline parity diagnostics (6.98% gap vs 6.24% noise floor) | **Session output only.** Quoted in `methodology.md`; not in a file |
| Generated images (1,699 PNGs, 681 MB) | **Not included,** because of size. Paths in `per_image_metrics.csv` are relative to the repository root (`results/images/`) |
| Trajectory tensors (105 files, 53 MB) and prompt embeddings (5 files, 26 MB) | **Not included.** Metadata is in `trajectory_state_index.csv`; the tensors are in `results/trajectories/` and `results/embeddings/` |
| Model weights | **Not included.** The model is gated (Stability AI Community License); only configs are included |
| GPU temperature, clock or power logs | **Never recorded** |
| Human ratings, LPIPS, MMD, coverage, RBF-kernel Vendi, sample-size sensitivity | **Never run** |
| Literature review and novelty assessment | **Not performed** in this work |
| Original proposal file `diversity_constrained_trajectory_reuse.md` | **Deleted** on 2026-12-09 at the user's request; no git history. `reports/original_research_proposal.md` was assembled from the verbatim copy of §1–33 inside the revised proposal. Only its six-line title block was transcribed from the session record |
| Run-time `pip freeze` | **Not captured** at run time. `environment_manifest.json` has the pinned requirements and the run manifests, plus a freeze captured at packaging time |

## Notes on report references

* The pilot report cites proposal sections such as §15 and §22. These numbers match
  `reports/original_research_proposal.md` and the "Historical implementation plan" part of the revised
  proposal.
* The revised proposal refers to the report as `pilot_report(1).pdf`. In this package, that file is
  `reports/latest_pilot_report.pdf`.
