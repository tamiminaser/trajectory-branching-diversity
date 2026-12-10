# Research objective

**Working title:** *Equal Compute, Unequal Diversity: Semantic Commitment and Path Dependence in
Flow-Matching Image Generation*

**Framing status:** this framing was adopted after the pilot, on 2026-12-09. It was not preregistered. The
pilot was designed to test trajectory reuse as a computational optimization (see
`reports/original_research_proposal.md`). The revised direction is set out in
`reports/revised_research_proposal.md`. A manuscript should say that the reframing came after the pilot,
and should report the original hypotheses and their outcome.

## 1. Revised research questions

1. How does an intermediate generative state constrain the range of outputs reachable from it under a
   fixed intervention (schedule-consistent noise resampling) and a fixed remaining compute budget?
2. How does measured same-prompt diversity change across inference stages when branching from cached states?
3. Why can two sampling regimes with the same number of denoiser evaluations produce different measured
   diversity?
   * *Fresh noise with a shorter schedule:* the independent reduced-step arm.
   * *A cached intermediate state continued on the original schedule:* the reuse arm.
4. Can schedule-consistent noise resampling serve as an experimental intervention for studying generative
   dynamics, as opposed to additive perturbations?
5. When do embedding-based diversity metrics reward image corruption?

The original efficiency question was: does reuse beat independent reduced-step generation at equal
compute? It is kept. Its negative result is treated as evidence, not as the central goal.

**Terminology.**
* *Path dependence* means dependence of the measured outcome on the inherited intermediate state and the
  continuation schedule. It does not mean that a deterministic ODE solver depends on its history beyond its
  current state.
* *Creative freedom* is shorthand for measured output variation. It is not a measure of creativity.

## 2. What was measured

All values below are rounded. Full precision is in the files named.

**Diversity across inference stages** (`chart_data/diversity_vs_branching.csv`). Noise-resample (β = 1)
branches, root-conditional DINOv2 DRR with 95% CI, 5 prompts × 3 roots × 5 branches:

| Branch step (fraction of 40) | σ at branch | Remaining evaluations | DRR [95% CI] | Near-duplicate rate | Distance to root |
|---|---|---|---|---|---|
| 4 (0.10) | 0.963 | 36 | 0.963 [0.882, 1.074] | 0.000 | 0.235 |
| 10 (0.25) | 0.897 | 30 | 0.819 [0.758, 0.886] | 0.000 | 0.166 |
| 16 (0.40) | 0.813 | 24 | 0.775 [0.723, 0.823] | 0.053 | 0.130 |
| 22 (0.55) | 0.700 | 18 | 0.676 [0.634, 0.719] | 0.160 | 0.092 |
| 28 (0.70) | 0.544 | 12 | 0.618 [0.569, 0.668] | 0.507 | 0.068 |

* **Additive Gaussian (α = 0.25)** at steps 10–28 had DRR 0.667 → 0.558 and artifact rates of 13–40%.
  Noise-resample had 0–2.7%.
* **Follow-up condition (added after the pilot, not preregistered): Gaussian at 10%.** From the same cached states
  with the same noise as the noise-resample 10% branches, DRR was 0.745 [0.663, 0.820] versus 0.963 [0.882, 1.074].
  Near-duplicate rate 0.08 vs 0.00, distance to root 0.114 vs 0.235, artifact rate 0.173 vs 0.027. At 36
  evaluations the paired difference against independent generation was −0.282 [−0.378, −0.187].
* **Global vs within-root Vendi.** Global Vendi over each prompt's 15 branches stayed between 2.04 and
  3.03, while within-root Vendi over 5 branches was 1.20–2.09 (`chart_data/root_vs_global_vendi.csv`).

**Equal compute** (`chart_data/equal_compute_comparison.csv`). DINOv2 DRR, with the paired difference
(reuse − independent) and its 95% CI:

| Evaluations per image | Independent reduced-step | Reuse, noise-resample | Paired difference [95% CI] |
|---|---|---|---|
| 36 | 1.027 | 0.963 (Gaussian follow-up: 0.745) | −0.064 [−0.147, +0.0007] (Gaussian: −0.282 [−0.378, −0.187]) |
| 30 | 1.011 | 0.819 | −0.192 [−0.279, −0.102] |
| 20 | 1.028 | 0.725 | −0.303 [−0.454, −0.176] |
| 10 | 1.102 | 0.587 | −0.515 [−0.710, −0.336] |

* **Adherence.** CLIPScore was 31.3–32.0 in every arm.
* **Budget 36.** The CI includes 0, so no difference was detected. This does not establish equivalence.

**Metric validity** (`chart_data/perturbation_calibration.csv`, open_soccer only). Noise-aware Gaussian
with α = 1.0 at step 10 had DRR 0.948 while 100% of its images were flagged as corrupted. Its CLIPScore
(25.7) was close to the independent pool's (26.4).
* At step 22, the same operator had CLIPScore 30.4 with 100% flagged.
* Additive Gaussian with α = 0.5 at step 22 had CLIPScore 29.4 with 100% flagged.

## 3. Qualitative observations (author's visual review, not blinded)

Sources: `figures/qualitative_image_grids/`, contents listed in `figures/qualitative_grid_contents.csv`.

* **Mid- and late-schedule branches** (55% and 70%) mostly kept the root's composition, camera, subject
  identity and palette, and varied details such as pose, ball position and kit trim.
* **10% branches** often looked like new images but tended to keep the root's palette and framing. Examples
  are a forward-facing chef at a stove, and the house-left, car-front layout. The 36-step independent images
  varied people, pose and camera distance more.
* **Additive perturbations** at α ≥ 0.5 decoded as 8 × 8-pixel block noise, and α = 1.0 destroyed the images.
  α = 0.25 produced visible speckle on the watercolor and village prompts.
* **10-step independent images** were softer and more saturated, with some structural drift. This may
  inflate their measured diversity.
* **Adherence check.** In many car-house images, in every arm, the car was in front of the house rather than
  to its left. CLIPScore did not penalize this.

## 4. Interpretations (hypotheses supported by sections 2–3; not established)

* **Semantic commitment.** The decline in measured diversity with later branching, together with the
  retained composition and palette in the grids, is *consistent with* progressive semantic commitment
  during inference. Semantic commitment was **not measured directly**: no attribute-level scores (pose,
  layout, identity) and no human ratings were collected. DRR is used here as a proxy.
* **Stage dependence.** The largest observed drops fell between 10% and 25% and between 40% and 55%. These
  are sampled intervals on a five-point grid. They are not identified transition points, and the 85% point
  was not run.
* **Equal compute, unequal diversity.** At the same number of denoiser evaluations, the fresh-noise arm was
  more diverse. The two arms differ in both their starting state and their schedule:
  * *Independent:* σ = 1 with a coarser grid.
  * *Reuse:* an inherited state at σ_k on the tail of the 40-step grid.
  
  Evaluation count alone therefore does not describe the regimes. The experiment cannot separate the
  effect of the retained clean component x̂₀ from the effect of the remaining schedule.
* **Noise-resample as an intervention.** On the shared branch grid, now including 10%, it outperformed
  additive Gaussian on DRR and artifact rate. At 10% the comparison is paired on identical states and noise,
  so the gap there reflects the operator rather than the starting state, for this α and these prompts. "Schedule-consistent" is meant in the sense of the identities in
  `methodology.md` §4. Exact preservation of the marginal distribution was not shown.
* **Metric validity.** The calibration shows that Vendi-based diversity and CLIPScore can score corrupted
  images as diverse and on-prompt. Diversity measurements need an artifact check alongside them.

## 5. Not established

* Novelty of the reframing, the intervention or the findings. No literature review was done in this work.
* Generality beyond one model (SD 3.5 Medium), one resolution (512 px), one sampler (Euler, 40 steps,
  CFG 4.5), five development prompts, three roots per prompt and one hardware platform.
* Robustness to the embedding or kernel choice (no RBF, LPIPS or human diversity judgments).
* Equivalence at 36 evaluations.
* Intrinsic semantic irreversibility. The intervention keeps an estimated clean component and changes the
  remaining schedule, so it cannot isolate irreversibility.
* Any validated reuse policy or acceleration method. The original optimization objective was a no-go on
  this setup.
