# Pilot report: diversity-constrained trajectory reuse (SD 3.5 Medium, local Mac)

**Decision: no-go** for the extended study as currently framed. Reuse never produced more
diverse regenerations than independent generation at the same denoiser budget:

* At 10, 20 and 30 evaluations per image, independent reduced-step generation was clearly more diverse.
* At 36 evaluations (branching at 10%, saving 10%), reuse came closest. It was statistically tied
  but still slightly behind.

Prompt adherence was the same throughout. Reuse did not show a practical advantage.

Run dates:

* Main pilot: 2026-12-08 21:35 to 2026-12-09 06:44, about 9 hours on an Apple M5 with 16 GB.
* 10% extension: 2026-12-09 08:13 to 09:52.
* 10% additive Gaussian follow-up: 2026-12-09 13:12 to 14:35. This condition was added after the exploratory
  pilot and was not preregistered (see §3.3).

## 1. Setup

| Item | Value |
|---|---|
| Model | `stabilityai/stable-diffusion-3.5-medium` at revision `b940f670…`, 512×512 |
| Sampler | Custom flow-matching Euler loop with CFG 4.5 and a 40-step reference schedule (shift 3.0). bf16 transformer on MPS, fp32 VAE decode, fp32 latent state on CPU |
| Prompts | 5 development prompts (`prompts/development.json`): open_soccer, open_village, comp_car_house, art_watercolor, human_chef |
| Roots | 3 per prompt. Independent pool per prompt: 3 roots plus 10 extra full-schedule images, 13 in total |
| Branches | 5 per root, at steps 10, 16, 22 and 28 (25%, 40%, 55% and 70% of evaluations) for both operators. Step 4 (10%) was added afterwards: first for noise-resample, then as a follow-up for additive Gaussian (see below and §3.3) |
| Operators | Additive Gaussian (baseline D) with α=0.25. Noise-resample with β=1.0 (see §2) |
| Equal compute | Reuse at branch steps 4, 10, 20 and 30 versus independent generation with 36, 30, 20 and 10 steps, 15 images per budget per prompt |
| Primary endpoint | Root-conditional DINOv2 (small) Vendi DRR: Vendi of one root's 5 branches divided by the mean Vendi of random 5-image subsets of the prompt's independent pool. 95% CIs from a hierarchical bootstrap over prompts and roots |
| Other metrics | CLIP Vendi, CLIPScore (ViT-B/32), block-scale artifact flag, distance to root, near-duplicate rate, synchronized latency |

The cost unit is the denoiser evaluation: one Euler step, which is 2 transformer forward passes with CFG.
Noise-resample needs no extra model call. It reuses the velocity the root run already computed at the
branch step.

**10% extension** (`experiments/branch_10pct.py`):

* **Root reruns.** Each root was rerun only to cache its step-4 state, which sits at σ = 0.963. The
  logged root images were kept.
* **Shared branches.** The equal-compute experiment uses the same root, reference and branch seeds as
  the branching experiment, so its step-4 branches are the same 75 images rather than regenerated
  copies. This sharing was checked beforehand: at 25%, both experiments gave the same DRR (0.82).
* **Gaussian follow-up.** Additive Gaussian (α = 0.25) at 10% was run later as a follow-up condition
  (`experiments/branch_10pct_gaussian.py`). It branches from the same 15 step-4 states, written by this
  extension's root reruns, with the same branch seeds. No roots were regenerated.

## 2. Calibration and validity checks

* **Correctness.** Resuming without a perturbation (baseline B) reproduces the original final latent.
  * *Stand-in model:* the match is exact at all six branch fractions (10–85%).
  * *SD 3.5 Medium:* it matched within atol 0.01 at 50% on an 8-step schedule and at 10% on the full
    40-step schedule.
* **Parity with the stock pipeline.** The custom loop matches `StableDiffusion3Pipeline` within the
  measured bf16 noise floor. A 0.1% change to the input noise moves the stock pipeline's own output
  by 6.2%, and our loop's gap is smaller than twice that.
* **Additive perturbations fail.** Adding noise on top of z(t_b) leaves the latent noisier than the
  scheduler expects at σ_b. The remaining steps cannot remove the extra noise, and it decodes as
  8×8-pixel block noise.
  * On open_soccer, α ≥ 0.5 produced visible artifacts at every tested branch point, and α = 1.0
    destroyed the images.
  * The noise-aware variant behaved the same way at a smaller effective magnitude, so it was dropped.
* **The automatic metrics were fooled by artifacts.** Corrupted images scored the highest DRR and often
  higher CLIPScore than clean images. The planned sharpness quality proxy also went up as images got
  worse.
  * It was replaced by a block-scale artifact score: mean |Laplacian| of the 8×8-block-averaged
    image, divided by the median for the prompt's independent images, flagged above 1.4.
  * The threshold was set on open_soccer only.
* **Noise-resample.** One recorded velocity v gives the estimates x̂0 = z − σv and ε̂ = z + (1−σ)v.
  * The branch is z' = (1−σ)x̂0 + σ(√(1−β²)ε̂ + βε_new), which stays at the scheduler's expected noise level.
  * At β = 1.0 it produced 0% flagged artifacts on the calibration prompt, so it became the main operator.

## 3. Results

### 3.1 Diversity versus reuse (Experiments 1 and 2)

Results pooled over the 5 prompts, 15 roots and 75 branches per cell. Figures:
`results/figures/branching_drr_vs_savings.png` and `branching_root_vs_global.png`.

| Operator | Branch point | Savings per regen | DRR DINOv2 [95% CI] | DRR CLIP | Distance to root | Near-duplicate rate | CLIPScore | Artifact rate |
|---|---|---|---|---|---|---|---|---|
| Gaussian α=0.25 | 25% | 0.25 | 0.67 [0.60, 0.74] | 0.75 | 0.089 | 0.28 | 31.5 | 0.15 |
| Gaussian α=0.25 | 40% | 0.40 | 0.61 [0.56, 0.66] | 0.71 | 0.068 | 0.57 | 31.4 | 0.13 |
| Gaussian α=0.25 | 55% | 0.55 | 0.58 [0.54, 0.63] | 0.69 | 0.063 | 0.76 | 31.2 | 0.21 |
| Gaussian α=0.25 | 70% | 0.70 | 0.56 [0.52, 0.60] | 0.69 | 0.075 | 0.85 | 31.4 | 0.40 |
| Gaussian α=0.25 (follow-up) | 10% | 0.10 | 0.74 [0.66, 0.82] | 0.81 | 0.114 | 0.08 | 31.6 | 0.17 |
| Noise-resample β=1 | 10% | 0.10 | **0.96 [0.88, 1.07]** | 0.97 | 0.235 | 0.00 | 31.8 | 0.03 |
| Noise-resample β=1 | 25% | 0.25 | 0.82 [0.76, 0.89] | 0.88 | 0.166 | 0.00 | 32.0 | 0.00 |
| Noise-resample β=1 | 40% | 0.40 | 0.78 [0.72, 0.82] | 0.84 | 0.130 | 0.05 | 31.9 | 0.00 |
| Noise-resample β=1 | 55% | 0.55 | 0.68 [0.63, 0.72] | 0.79 | 0.092 | 0.16 | 31.7 | 0.01 |
| Noise-resample β=1 | 70% | 0.70 | 0.62 [0.57, 0.67] | 0.73 | 0.068 | 0.51 | 31.7 | 0.00 |

For comparison, independent full-schedule images (65 in total) have a CLIPScore of 31.5 ± 3.0 and an
artifact rate of 1.5%. The one flagged independent image is a false positive caused by watercolor
paper texture.

Per-prompt DINOv2 DRR for noise-resample:

| Branch point | Soccer | Chef | Car-house | Watercolor | Village |
|---|---|---|---|---|---|
| 25% | 0.92 | 0.83 | 0.82 | 0.81 | 0.72 |
| 10% | 0.97 | 0.92 | 1.12 | 0.88 | 0.93 |

Findings:

1. **H1 holds.** Diversity falls steadily as more of the trajectory is reused, for both operators and
   all 5 prompts.
2. **H2 holds partially.** For noise-resample, diversity drops fastest between 10% and 25% (0.96 to 0.82)
   and between 40% and 55% (0.78 to 0.68).
   * Mid-schedule: the grids show composition, camera and subject identity are mostly fixed by then.
     Later branches vary only details such as pose, ball position and kit trim.
   * At 10%: branches look like new images but often keep the root's palette and framing
     (`results/figures/branch_10pct_check.png`).
3. **H3 holds against the additive baseline.** At every shared branch point, noise-resample beats
   Gaussian on DRR and is clean (0–1% flagged versus 13–40%).
   * Gaussian α=0.25 was artifact-free on the calibration prompt but not on watercolor and village
     (up to 87% flagged at 70%).
   * A full-resolution check (`artifact_check_fullres.png`) confirms the flagged watercolor branches
     really have speckle.
4. **Diverse roots hide collapse within a root.** Global Vendi over 15 images stays at 2.0–3.0 while
   root-conditional Vendi over 5 images is only 1.2–2.1. The group sizes differ, so the raw values
   aren't directly comparable, but the gap shows why a global metric alone would mislead.
5. **The 90% target is met only at 10% savings, and 95% is not reliably met.**
   * At 10%, DRR 0.96 meets the 95% target as a point estimate, but its lower CI bound is 0.88.
   * At 25% (DRR 0.82), only the 80% target is met, and its lower CI bound (0.76) is below 0.80.

### 3.2 Equal-compute comparison (Experiment 3)

Figure: `results/figures/equal_compute_equal_compute.png`. Visual checks: `equal_compute_visual.png`
and `branch_10pct_check.png`.

| Evals per image | Independent reduced-step DRR [CI] | Noise-resample DRR [CI] | Gaussian DRR [CI] | CLIPScore (reduced / NR / G) | Artifact rate (reduced / NR / G) | Seconds per image (reduced / NR / G) |
|---|---|---|---|---|---|---|
| 36 | 1.03 [0.92, 1.15] | 0.96 [0.88, 1.07] | 0.74 [0.66, 0.82] (follow-up) | 31.8 / 31.8 / 31.6 | 0.04 / 0.03 / 0.17 | 38.1 / 33.0 / 65.6 (not comparable) |
| 30 | 1.01 [0.93, 1.10] | 0.82 [0.76, 0.89] | 0.67 [0.60, 0.74] | 31.9 / 32.0 / 31.5 | 0.03 / 0.00 / 0.15 | 29.8 / 29.9 / 30.1 |
| 20 | 1.03 [0.92, 1.14] | 0.72 [0.67, 0.77] | 0.59 [0.54, 0.64] | 32.0 / 31.6 / 31.3 | 0.00 / 0.03 / 0.11 | 20.3 / 20.2 / 20.3 |
| 10 | 1.10 [0.94, 1.28] | 0.59 [0.55, 0.63] | 0.55 [0.51, 0.59] | 32.0 / 31.8 / 31.3 | 0.00 / 0.00 / 0.47 | 10.5 / 10.5 / 10.5 |

The paired difference in DRR (noise-resample minus reduced-step), matched by prompt and group, is:

* −0.06 [−0.15, +0.00] at 36 evaluations. The upper bound is +0.0007, so the interval just
  includes 0.
* −0.19 [−0.28, −0.10] at 30 evaluations.
* −0.30 [−0.45, −0.18] at 20 evaluations.
* −0.52 [−0.71, −0.34] at 10 evaluations.

At 30, 20 and 10 evaluations the interval excludes 0. Gaussian reuse does worse still at every budget,
including the follow-up at 36 evaluations: −0.28 [−0.38, −0.19].

* **Diversity:** reduced-step independent generation wins clearly at 30, 20 and 10 evaluations.
  * At 36 evaluations the two arms are statistically tied.
  * Independent generation is still ahead on the point estimate for all 5 prompts.
  * In the grids, 36-step independent images vary people, poses and camera distance more than the
    10% branches do.
* **Adherence:** CLIPScore is the same for every arm.
* **Quality:**
  * The 36-, 30- and 20-step independent images look as good as the 40-step ones.
  * The 10-step images are somewhat softer and more saturated, with some odd structures (most visible
    on car-house), but they are still coherent and varied. The DRR above 1 at 10 steps partly reflects
    that drift, and its CI is wide.
  * The 3–4% flagged at 36 evaluations are about 2–3 images per arm, at the false-positive rate seen
    for independent images.
* **Latency:** wall-clock time per image is the same at matched budgets when the arms ran close
  together (30, 20 and 10).
  * At 36, the gap (33.0 s vs 38.1 s) comes from thermal throttling, not the method: both arms run
    36 steps, and the 36-step independent images ran last, after about 1.5 hours of load.
  * The cache write and read costs are milliseconds.
* **Session cost:** amortization doesn't help reuse. Both arms pay F = 40 for the first image and B per
  later image, so their session savings 1 − [F + (N−1)B]/(NF) are identical at a given B.

This is the outcome §15 of the proposal names as the failure case: *"If reduced-step independent
generation wins on diversity, quality and adherence, reuse has not demonstrated practical advantage."*
Reduced-step generation ties on adherence and quality at 20–36 evaluations. It wins on diversity at
20–30 evaluations and is tied or slightly ahead at 36.

### 3.3 Follow-up condition: additive Gaussian at 10%

Added after the exploratory pilot, not preregistered. Same design as the 10% noise-resample condition:
5 prompts × 3 roots × 5 branches at step 4 (σ = 0.963), α = 0.25.

* **Provenance.** The branches start from the same 15 cached step-4 states as the 10% noise-resample
  branches. Those states came from the 10% extension's same-seed root reruns; the logged root images are
  from the original runs. Branch seeds are identical, so each Gaussian branch is paired with a
  noise-resample branch. The 75 rows are logged in `branching` and shared into `equal_compute`
  (`shared_from = branching`). The pre-existing metrics, figures and report were archived in
  `results/archive/pre_gaussian_10pct/`, and every pre-existing row and value was verified unchanged.
* **Measured.**

| Metric | Gaussian α=0.25 | Noise-resample β=1 |
|---|---|---|
| DINOv2 DRR [95% CI] | 0.745 [0.663, 0.820] | 0.963 [0.882, 1.074] |
| CLIP DRR [95% CI] | 0.814 [0.767, 0.868] | 0.965 [0.926, 1.009] |
| Within-root / global Vendi | 1.60 / 2.57 | 2.09 / 3.03 |
| Distance to root | 0.114 | 0.235 |
| Near-duplicate rate | 0.08 | 0.00 |
| CLIPScore | 31.61 | 31.84 |
| Artifact rate | 0.173 (13/75: 6 watercolor, 6 soccer, 1 village) | 0.027 (2/75, watercolor) |
| Paired Δ DRR vs independent 36 steps | −0.28 [−0.38, −0.19] | −0.06 [−0.15, +0.0007] |

* **Qualitative (not blinded).** Gaussian branches stay close to the root's subject placement, palette and
  framing. Noise-resample branches from the same states change kit, camera and layout (PDF Figure 9).
* **Interpretation.** At 10%, as at the later branch points, adding noise on top of the cached latent kept
  much less measured diversity than replacing its noise component. The Gaussian CI excludes the
  noise-resample point estimate. Only one magnitude (α = 0.25) was tested, on development prompts.
* **Latency.** The mean of 65.6 s per image (range 28–160 s) reflects throttling and other processes
  running on the machine. It is not comparable with any other arm.

## 4. Decision against the §22 go/no-go criteria

| Criterion | Result |
|---|---|
| Diversity acceptable | Partially. DRR 0.96 at 10% savings and 0.82 at 25% savings |
| Adherence acceptable | Yes. CLIPScore matches independent generation |
| Quality acceptable | Yes for noise-resample (0–3% flagged). No for additive Gaussian |
| Promise against equal compute | **No.** Reduced-step independent generation is better at 10–30 evaluations and tied or slightly better at 36 |

**No-go.** On this model and setup, cached-trajectory reuse is not a cheaper way to get diverse
regenerations.

* With more reuse, it loses diversity that fewer steps from fresh noise keep.
* With little reuse, it at best matches that simpler baseline.

## 5. What is still useful

* **A negative result.** Reuse loses to an equal-compute baseline the literature rarely uses, and
  additive perturbations fail in a way the usual metrics miss. Both are worth writing up.
* **The noise-resample operator.** It is a clean, zero-overhead way to branch a flow-matching
  trajectory. It is a better baseline than additive noise for any future reuse work.
* **A possible pivot to controlled variation.**
  * Reuse keeps the composition and varies the details. This is the proposal's "minor-variation
    regeneration" mode (§2), which reduced-step generation can't do.
  * The goal would change from maximizing diversity to staying close to the root while varying
    details.
  * That needs a different endpoint (e.g. distance to root within a band) and a new novelty check
    against image-variation and SDEdit-style methods.
  * This is a new research question, not a continuation of this one.

## 6. Caveats

* **Small sample.** 5 prompts and 3 roots per prompt, so the bootstrap over prompts has few units.
  Five-image Vendi groups are noisy.
  * The equal-compute gaps at 10–30 evaluations are large enough that this is unlikely to change
    the conclusion.
  * The 36-evaluation comparison is borderline and could tip either way with more data.
* **No held-out data.** All prompts are development prompts. α, β and the artifact threshold were tuned
  on open_soccer, which is also in the pilot set.
* **Representation dependence.** Vendi depends on the embedding (DINOv2-small, CLIP ViT-B/32, cosine
  kernel). No RBF kernel or human-judged diversity check was run.
* **Quality and adherence checks are automated only.**
  * The artifact flag is a block-scale heuristic with a thin margin: clean Gaussian branches score up
    to 1.39 against the 1.4 threshold.
  * Apart from my visual review of the grids, there was no blinded human review.
  * CLIPScore is weak on spatial relations: in many car-house images, in every arm, the car is in
    front of the house rather than to its left.
* **Limited scope.** One model, 512 px, bf16 on MPS.
  * Latency figures come from a fanless laptop with thermal throttling (full images took 31.5 s early
    on and about 38 s under sustained load).
  * Latency comparisons are only fair where the arms ran close together in time (30, 20 and 10
    evaluations). Evaluation counts are the reliable cost measure.
* **Operator scope.**
  * Velocity-orthogonal and partial re-noising to an earlier σ were not tested.
  * Noise-resample with β=1 is already the maximum-variance re-noising at σ_b. Re-noising to an earlier σ
    would cost extra evaluations and push reuse toward independent generation anyway.

## 7. If the work continues anyway

Do these before any extended study:

1. Run held-out prompts and new seeds for the equal-compute comparison only, to confirm the negative
   result. This is the cheapest check that could overturn it. At 36 evaluations, more roots would
   settle whether the tie is real.
2. Run a blinded human check of diversity and quality on a subset, so the artifact flag and Vendi are
   not the only evidence.
3. Decide whether to pivot to the controlled-variation framing in §5, and if so, rerun the novelty check.

## 8. Reproduction

```bash
.venv/bin/python -m pytest                       # 28 tests (4 need SD 3.5 access)
.venv/bin/python scripts/benchmark.py            # speed, memory and NaN check
.venv/bin/python experiments/smoke_test.py       # one-command smoke test (about 13 min)
zsh scripts/run_pilot.sh                         # smoke, branching and equal compute (about 9 h, resumable)
.venv/bin/python experiments/branch_10pct.py     # 10% extension (about 1.7 h, resumable)
.venv/bin/python experiments/branch_10pct_gaussian.py  # 10% Gaussian follow-up (about 1.4 h, resumable)
.venv/bin/python experiments/calibrate_alpha.py --operators noise_resample --alphas 0.3 0.6 1.0
.venv/bin/python scripts/make_report_pdf.py      # rebuild results/pilot_report.pdf
```

The outputs are in `results/metrics/` (per-image JSONL/CSV, summaries, environment manifests) and
`results/figures/`. Images are in `results/images/`, and cached trajectory states are in `results/trajectories/`.
