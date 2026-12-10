# Equal Compute, Unequal Diversity: Semantic Commitment and Path Dependence in Flow-Matching Image Generation

**Document:** Revised research direction and preserved experimental implementation plan  
**Status:** Post-pilot reframing, 9 December 2026  
**Primary metric:** Root-conditional DINOv2 Vendi Score (diversity retention ratio, DRR)  
**Execution status:** Documentation only. No new experiments, analytics, processing, code changes or report revisions are authorized by this update.

## Revised abstract

We investigate how intermediate states constrain subsequent same-prompt image diversity in a flow-matching generator. Cached trajectory branching is used as a diagnostic intervention rather than primarily as a computational optimization. In a feasibility pilot with Stable Diffusion 3.5 Medium, a 40-step reference schedule and five prompts at 512 × 512 resolution, schedule-consistent noise replacement retained progressively less measured diversity as branching moved later in inference. At 10% reuse, DRR was 0.96; at 70% it was 0.62. Independent reduced-step generation produced higher point estimates of diversity at every matched evaluation budget, with a borderline difference at 36 evaluations. Excessive additive noise also demonstrated that embedding-based diversity metrics can reward visible corruption. These findings motivate an exploratory account of semantic commitment and state-dependent diversity, not a claim of universal commitment stages or a validated acceleration method.

## Revised objectives and questions

1. Characterize the stage-dependent diversity constraints observed after schedule-consistent noise replacement.
2. Examine whether equal remaining denoiser budgets yield different diversity when initialization and trajectory schedules differ.
3. Use qualitative evidence of retained composition, framing and palette to interpret measured diversity as a possible proxy for semantic commitment, without claiming direct attribute-level measurement.
4. Document the failure of arbitrary additive perturbations and the sensitivity of embedding-based diversity metrics to corruption.
5. Retain the original efficiency hypothesis and its negative result as an explicit engineering finding.

The central question is now: how does the intermediate generative state constrain the range of alternative outputs accessible under a specified intervention and compute budget? Here path dependence means dependence on the inherited state and continuation schedule, not proof that a deterministic solver depends on its history independently of its current state. Creative freedom is shorthand for measured output variation, not a direct measure of creativity.

## Existing evidence (no new analysis)

Source: `pilot_report(1).pdf`, updated feasibility report, sections 2–8. The original pilot and 10% extension used SD 3.5 Medium, flow-matching Euler, CFG 4.5, shift 3.0, a 40-step reference, five development prompts and an Apple M5. The extension added 75 branches and 75 independent 36-step images. The 10% branch is step 4, at sigma 0.963; step fraction is not noise fraction.

| Reuse fraction | Remaining evaluations | DINOv2 DRR (95% CI) | Near-duplicate rate |
|---|---:|---|---:|
| 10% | 36 | 0.96 [0.88, 1.07] | 0% |
| 25% | 30 | 0.82 [0.76, 0.89] | 0% |
| 40% | 24 | 0.78 [0.72, 0.82] | 5% |
| 55% | 18 | 0.68 [0.63, 0.72] | 16% |
| 70% | 12 | 0.62 [0.57, 0.67] | 51% |

| Matched evaluations | Independent DRR | Noise-resample DRR | Paired difference (95% CI) |
|---:|---:|---:|---|
| 36 | 1.03 | 0.96 | -0.06 [-0.15, +0.0007] (upper bound as reported) |
| 30 | 1.01 | 0.82 | -0.19 [-0.28, -0.10] |
| 20 | 1.03 | 0.72 | -0.30 [-0.45, -0.18] |
| 10 | 1.10 | 0.59 | -0.52 [-0.71, -0.34] |

The two tables use different branch grids. DRR is a ratio of Vendi scores, not a percentage of human creativity. At 36 evaluations, lack of significance does not establish equivalence. The apparent latency advantage is confounded by thermal throttling. Independent 20–36-step images appeared comparable to 40-step images on visual inspection; 10-step images showed softness, saturation and structural drift that may inflate diversity.

### Diagnostic intervention

For flow matching, the pilot estimates the clean component and noise from the cached latent and predicted velocity: $\hat{x}_0=z-\sigma v$, $\hat{\epsilon}=z+(1-\sigma)v$. It then uses

$$z'=(1-\sigma)\hat{x}_0+\sigma(\sqrt{1-\beta^2}\hat{\epsilon}+\beta\epsilon_{new}).$$

At beta = 1 the estimated noise component is replaced completely while the estimated clean component is retained. This is schedule-consistent in the sense used in the pilot, not a proof of exact marginal preservation. The decreasing diversity may reflect the retained clean component, the remaining schedule, or their interaction; the current experiment does not isolate these effects.

### Interpretation and candidate contributions

- Stage-dependent diversity retention, with notable observed declines between 10–25% and 40–55%; these are sampled intervals, not identified universal transition points.
- Equal-compute diversity differences between fresh-noise generation and cached continuation, showing that evaluation count alone is insufficient to describe the tested sampling regimes.
- A schedule-consistent noise-resampling diagnostic that outperformed additive Gaussian perturbation on the shared branch grid.
- A metric-validity caution: the calibration produced DRR 0.95 with 100% flagged artifacts for one noise-aware Gaussian configuration. Global Vendi also concealed within-root collapse.

Figures 4 and 8 of the updated report illustrate retained composition and palette, even in some early branches. These qualitative observations motivate the semantic-commitment interpretation; no direct semantic-attribute scores or blinded human ratings were obtained.

## Novelty, limitations and manuscript direction

Novelty is not verified. Before claiming it, compare the reframing against work on temporal semantic commitment, intermediate latent interventions, trajectory dynamics, image variation, caching, and metric robustness. Vendi itself is an existing metric. The pilot is exploratory: one model, one resolution, five development prompts, three roots per prompt, overlapping calibration and evaluation, representation-dependent metrics, weak spatial adherence checks, and no blinded human evaluation. The intervention preserves an estimated clean component and changes the available continuation schedule, so it cannot establish intrinsic semantic irreversibility. The original optimization objective remains a no-go on this setup; no policy has been validated.

Suggested manuscript order: motivation and revised questions; related work; diagnostic intervention and metrics; pilot setup; stage-dependent diversity; equal-compute comparison; metric failure and qualitative examples; interpretation and limitations; negative engineering result; conclusion. Present the reframing transparently as post-pilot and retain the original hypotheses rather than implying that the revised objective was preregistered.

## Historical implementation plan (preserved verbatim)

The following numbered sections are the original pre-pilot proposal, retained for traceability and compatibility with the pilot report's section references. Future-tense instructions, proposed configurations, policy goals and schedules below are historical, not current execution instructions. The revised direction above supersedes their research priorities. No further work is requested at this stage.

## 1. Abstract

Diffusion and flow-matching image generators require repeated neural network evaluations to transform noise into coherent images. When users regenerate images from an identical prompt, independent sampling repeats this computation. This study investigates whether cached intermediate latent states can be reused to generate meaningfully different images at lower computational cost. We will compare branching points and perturbation operators, quantify diversity using the Vendi Score, and constrain image quality and prompt adherence. The central practical test is whether reuse outperforms independent reduced-step generation at equal computational cost. The intended outcome is a training-free policy selecting the most efficient validated configuration for a requested diversity level. Novelty and performance remain to be established.

## 2. Motivation and practical significance

A user generating a soccer player in a stadium may reject the first composition and request alternatives using the same prompt. Ordinarily, every alternative starts from independent Gaussian noise. Instead, we propose retaining intermediate states from the first generation and branching into alternative trajectories. Early branching may preserve creative freedom but save little computation; late branching may save substantial computation but restrict composition and subject variation.

Potential applications include interactive creative tools, advertising, image collection generation and synthetic data. Benefits could include lower latency, GPU cost and higher throughput, provided diversity, quality and adherence remain acceptable. A service could offer maximum-diversity, balanced and minor-variation regeneration modes.

## 3. Conceptual foundation

A flow-matching model learns a time-dependent, text-conditioned velocity field. Inference integrates that field from noise to a coherent latent, which a VAE decodes. In the mountain analogy, each plausible image is a summit; the model learns navigation rules during training and follows them during inference. Reuse returns to a previously visited intermediate location and deliberately branches toward another summit. The question is how much creative freedom remains accessible and whether perturbations can recover it cheaply.

## 4. Objectives

1. Characterize the diversity–computation trade-off across branching points.
2. Compare simple and structured diversity-restoration operators.
3. Determine whether diversity comes at the expense of quality, adherence or distributional fidelity.
4. Develop a training-free diversity-constrained reuse policy.
5. Measure actual latency, model evaluations, storage and amortized session cost.

## 5. Research questions

- RQ1: How does reuse affect within-prompt and within-root diversity?
- RQ2: Is diversity lost gradually or at critical inference stages?
- RQ3: Can perturbations restore meaningful diversity?
- RQ4: Do noise-aware or structured operators outperform arbitrary perturbations?
- RQ5: Does reuse potential depend on prompt complexity and category?
- RQ6: Does reuse outperform independent reduced-step inference at equal compute?
- RQ7: Can a policy satisfy diversity and quality constraints on held-out prompts?

## 6. Hypotheses

H1: Increasing reuse generally reduces root-conditional diversity. H2: Diversity loss is nonuniform across inference. H3: Structured perturbations may improve the diversity–quality trade-off. H4: Reuse may outperform reduced-step generation at equal cost. H5: Prompt constraints affect reuse potential. H6: A useful operating region may exist with substantial savings and acceptable diversity, quality and adherence. These are hypotheses, not established facts.

## 7. Related work and novelty gate

Candidate literature identified in our discussion includes NIRVANA (Approximate Caching for Efficiently Serving Text-to-Image Diffusion Models), Reusing Computation in Text-to-Image Diffusion for Efficient Generation of Image Sets, SemDiff, OSCAR and EDDY. Verify titles, publication details, full methods, diversity metrics, baselines and code availability before claiming novelty. In particular, examine whether existing methods optimize same-prompt root-conditional diversity under explicit compute and quality constraints. The Vendi Score itself is an existing metric, not a novel contribution; see [The Vendi Score: A Diversity Evaluation Metric for Machine Learning](https://arxiv.org/abs/2210.02410).

The proposed distinction is a diversity-constrained reuse policy with independent-generation references, root-conditional evaluation, structured perturbations and equal-compute comparisons. If prior work already covers this combination, revise the research question before scaling experiments.

## 8. Mathematical formulation

Use a conceptual time convention t=0 for noise and t=1 for the final latent; map this explicitly to the actual scheduler.

$$\frac{dz}{dt}=v_\theta(z,t,c),\quad z(0)\sim\mathcal N(0,I),\quad I=D(z(1)).$$

Here c is text conditioning, v is the frozen velocity model, and D is the VAE decoder. Cache states z(t_b). At branching time t_b, construct z'(t_b)=P(z(t_b),t_b,epsilon), then resume the original solver. For deterministic inference, identical states and conditioning produce identical continuations within numerical tolerances; changing only the random seed is not sufficient.

Optimize savings S over branching time and perturbation configuration p:

$$\max_{t_b,p} S(t_b,p)\quad\text{subject to}\quad DRR\geq\delta,\ Q\geq Q_{min},\ A\geq A_{min}.$$

DRR is Vendi-based diversity retention; Q and A are quality and adherence. The policy targets expected collection-level diversity, not a guarantee for each image.

## 9. Experimental architecture

Implement modular baseline generator, trajectory recorder, cache, perturbation engine, resumed inference engine and evaluation engine. Cache model revision, prompt embeddings and conditioning, dimensions, scheduler configuration and state, guidance, root seed, timestep and latent tensor. Record RNG state for stochastic solvers. Prefer a deterministic single-step solver initially to simplify continuation. Never silently restart the scheduler or change its timestep grid when resuming.

## 10. Model selection

Primary candidate: FLUX.1-dev with approximately 28–50 steps; alternative: Stable Diffusion 3.5 Medium. Optional secondary validation: SDXL or Stable Diffusion 2.1. FLUX.1-schnell is less suitable for temporal analysis because of its short schedule. Check model licenses and pin model revisions. Start with one model and one resolution. Benchmark hardware before fixing the configuration.

## 11. Prompt design

Use fixed development and held-out evaluation prompts. Example categories:

| Category | Example prompts |
|---|---|
| Open-ended | A soccer player playing in a stadium; a mountain village at sunset; a futuristic city; a musician on stage; a person walking through a forest |
| Compositional | A red car left of a blue house; two people across a table; a cyclist crossing a bridge; three boats near a dock; a dog beneath a tree |
| Artistic | Impressionist European city; watercolor mountains; cinematic musician portrait; minimalist forest; abstract geometry |
| Human-centered | Chef in a restaurant; pianist in a concert hall; architect in a studio; soccer player celebrating; photographer near a waterfall |

Freeze exact wording before the main evaluation. Prompts should permit meaningful variation while retaining testable semantic requirements.

## 12. Baselines

- A: Full independent generation with fresh noise and full schedule.
- B: Unperturbed deterministic continuation, a correctness control.
- C: Independent reduced-step generation at matched model evaluation count and, separately, matched latency.
- D: Cached continuation with simple additive Gaussian perturbation.
- E: Published reuse method if accessible and compatible.

## 13. Experiment 1 — Branching points

Record states at approximately 10%, 25%, 40%, 55%, 70% and 85% of completed evaluations. Use multiple independent roots per prompt and multiple branches per root. Hold perturbation strategy fixed initially. Record actual scheduler noise level as well as fraction of evaluations completed; these are not interchangeable. Plot diversity, quality and adherence against reuse and measured cost. Include independent reference collections of equal size.

## 14. Experiment 2 — Perturbation operators

- Additive Gaussian: z'=z+alpha*epsilon; simple baseline.
- Noise-aware Gaussian: scale perturbation using the scheduler noise level; test whether this reduces artifacts.
- Variance-aware mixing: mix cached latent with independent noise while controlling empirical variance; do not claim exact marginal preservation.
- Velocity-orthogonal: project noise away from the local velocity direction; test whether this improves diversity per unit perturbation. Count extra velocity calls. Orthogonality does not guarantee semantic preservation.
- Partial re-noising: use a scheduler-compatible or explicitly approximate transition to an earlier noise level and resume there. Count all extra steps; do not assume a generic exact forward transition exists for every flow scheduler.

Calibrate perturbation magnitudes on development prompts only. Compare at equivalent branching points, comparable perturbation norms and actual compute. Record perturbation RMS relative to latent RMS. A structured method should beat a simple noise baseline, not merely produce different outputs.

## 15. Experiment 3 — Equal-compute comparison

For a 40-evaluation reference, compare independent generation at 30, 20 and 10 evaluations against reuse configurations with corresponding remaining evaluation budgets. Include perturbation overhead and VAE decoding. Compare both per-regeneration and amortized session cost. If reduced-step independent generation wins on diversity, quality and adherence, reuse has not demonstrated practical advantage.

## 16. Experiment 4 — Diversity-constrained policy

Build a lookup table from development experiments mapping branch point, perturbation operator and magnitude to measured cost, diversity, quality and adherence. Select the lowest-cost configuration satisfying predefined margins; fall back to independent generation when none qualifies. Validate on held-out prompts and seeds. Initial targets: 80%, 90%, 95% and 100% of baseline Vendi diversity. These are proposed targets, not guaranteed outcomes.

## 17. Diversity evaluation — Vendi Score

### 17.1 Primary metric

Use DINOv2 Vendi Score as the primary diversity measure, with CLIP Vendi Score as complementary semantic evaluation. For N images, extract normalized embeddings e_i and construct a positive semidefinite unit-diagonal kernel K (initially the cosine Gram matrix K=EE^T). Compute eigenvalues lambda_i of K/N and calculate:

$$VS(K)=\exp\left(-\sum_i\lambda_i\log\lambda_i\right).$$

Use 0 log 0 = 0; clip tiny negative eigenvalues caused by floating-point error and renormalize. Scores range from 1 to N: identical representations yield 1, mutually orthogonal representations yield N, and ten equally populated mutually orthogonal clusters yield 10. Fix embedding versions, preprocessing and kernel before held-out evaluation. Kernel sensitivity (e.g., an RBF kernel with development-calibrated bandwidth) can be a robustness check.

### 17.2 Diversity retention ratio

$$DRR=VS_{reuse}/VS_{independent}.$$

A ratio of 0.95 means 95% of measured baseline Vendi diversity, not necessarily 95% of human-perceived creativity. Compare equal-sized collections within each prompt. Because Vendi has a floor of 1, also report raw scores and optionally excess-diversity retention (VS_reuse-1)/(VS_independent-1) when the denominator is safely above zero.

### 17.3 Root-conditional diversity

This is the primary user-facing endpoint. Calculate Vendi separately for branches from each cached root and compare with equal-sized independent reference groups for the same prompt. Use repeated reference subsampling to assess variability. Also measure distance from the original image to each alternative, because branches can differ from the original yet be similar to one another. Report global within-prompt Vendi separately: diverse roots can conceal nearly identical branches.

### 17.4 Complementary metrics

LPIPS, average pairwise DINOv2/CLIP distance, near-duplicate frequency, nearest-neighbor distance, embedding coverage and maximum mean discrepancy where sample sizes permit. Use blinded human or validated vision-language assessment of pose, camera angle, composition, subjects and scene attributes. Do not mix unrelated prompts in conditional diversity calculations. Diversity above baseline may reflect artifacts; always evaluate quality and adherence jointly.

### 17.5 Sample-size sensitivity

Evaluate Vendi at matched group sizes (e.g., 3, 5, 10, 20 where available). Three branches per root are suitable only for a smoke test, not a definitive estimate. Select the final sample count using pilot variability and compute budget.

## 18. Prompt adherence

Use CLIPScore and structured checks for counts, colors and spatial relationships. Validate automated judgments against a manually reviewed subset. Report adherence for all images and diversity among acceptable images as a secondary analysis, together with acceptance rates, so filtering cannot hide failures.

## 19. Image quality

Use a fixed no-reference quality or aesthetic estimator and blinded human review of coherence, anatomy, artifacts and acceptability. Aesthetic score is not equivalent to artifact detection. Aggressive perturbations may inflate diversity by damaging images.

## 20. Computational efficiency

Record denoiser evaluations, actual synchronized wall-clock latency, cache write/read time, perturbation overhead, VAE decoding, peak memory, storage and throughput. Separate warm and cold cache. For N images, one root costing F evaluations and N-1 branches costing B each gives session savings 1-[F+(N-1)B]/(NF). Example: five images, F=40 and B=20 gives 40% session savings versus 50% per regeneration. Include additional calls and report actual latency rather than assuming evaluation savings translate directly into speedup.

## 21. Statistical methodology

Treat branches from a common root as dependent. Aggregate per root and prompt; use hierarchical bootstrap over prompts and roots, preserving matched baseline comparisons. Report confidence intervals and individual prompt results. Predefine non-inferiority margins for diversity, adherence and quality before held-out evaluation. Lack of statistical significance is not evidence of equivalence. Choose a primary endpoint (root-conditional DINOv2 Vendi DRR) and treat other metrics as complementary; account for configuration selection and multiple comparisons. Estimate sample requirements from the pilot.

## 22. Minimum viable experiment

Original pilot: one model, 28–40 steps, five development prompts, five roots per prompt, four branching points, two strategies, three branches per configuration = 600 branched images plus approximately 100 independent reference images. This is a screening design only. Start with a smaller smoke test (one prompt, two roots, two branching points, two strategies, three branches = 24 branches) to verify continuation and timing. Then prioritize fewer configurations with more branches per root for reliable Vendi estimation. Use matched reference sample sizes. Continue only if diversity, adherence and quality are acceptable and reuse shows promise against equal-compute alternatives.

## 23. Extended experiment

Use 20–30 prompts, independent roots, four to six branching points, three to five strategies, held-out seeds and optionally a second model. Determine sample counts from pilot variability. Freeze policy and metrics before test evaluation.

## 24. Implementation environment

Python, PyTorch, Hugging Face Diffusers, Transformers, NumPy, SciPy, Pandas, Pillow, Matplotlib, LPIPS and scikit-learn. Pin versions and model revisions. Use DINOv2 and CLIP for embeddings. A cloud GPU such as L4/A10 with appropriate memory optimization, L40S or A100 is a candidate; benchmark before renting for a full run. Local development on a smaller model is possible. No training or fine-tuning is required.

## 25. Repository structure

```text
trajectory-reuse-research/
  README.md
  requirements.txt
  configs/{model,pilot,experiment}.yaml
  prompts/{development,evaluation}.json
  src/{generation,trajectory,cache,perturbations,scheduler}.py
  src/{evaluation,vendi,statistics,reuse_policy}.py
  experiments/{baseline,branching,perturbation_comparison,equal_compute,policy_validation}.py
  results/{images,trajectories,metrics,figures}/
  tests/
  paper/
```

## 26. Implementation sequence

1. Implement reproducible independent generation and benchmark it.
2. Record intermediate latents and scheduler state.
3. Resume without perturbation; verify latent and image agreement within tolerance.
4. Implement Gaussian and noise-aware branching with independent branch seeds.
5. Implement Vendi and complementary metrics; unit-test identical and orthogonal embeddings.
6. Run smoke test and pilot, inspect images and root-conditional scores.
7. Implement structured operators only if justified.
8. Run equal-compute comparisons.
9. Fit a rule-based reuse policy on development data.
10. Validate on held-out prompts and publish reproducible results.

## 27. Experimental metadata

Record experiment ID, model revision, prompt ID and text, root ID, root and branch seeds, scheduler and actual timestep, branching fraction, perturbation operator and magnitude, guidance, resolution, dtype, device, model calls, generation and cache latency, image path, embedding version, quality and adherence scores. Store collection-level Vendi scores separately with group membership and sample count. Save configuration and environment manifests.

## 28. Planned figures

1. Independent versus cached branching architecture.
2. Vendi diversity retention versus reuse.
3. Perturbation comparison at matched cost.
4. Diversity–compute Pareto frontier under quality/adherence constraints.
5. Quality and adherence versus savings.
6. Root-conditional versus global Vendi.
7. Equal-compute comparison with reduced-step generation.
8. Qualitative grids showing roots and alternatives.
9. Prompt-category effects and Vendi sample-size sensitivity.

## 29. Risks and failure modes

Early semantic commitment may prevent useful reuse; test earlier branching or re-noising. Artifacts may inflate diversity; use quality gates. Aggregate diversity may hide within-root collapse; use root-conditional metrics. Reduced-step generation may dominate; report negative findings. Prompt-specific tuning may not generalize; hold out prompts. Incorrect scheduler restoration invalidates comparisons; require deterministic continuation tests. Cache overhead may eliminate savings; measure end-to-end cost. Existing work may overlap; complete the novelty gate. Vendi is representation-dependent and small groups are noisy; report complementary metrics and sample-size sensitivity.

## 30. Meaningful contribution criteria

A credible result would establish a reproducible diversity–reuse relationship, a structured operator outperforming random noise, an advantage over independent reduced-step generation, or a validated policy satisfying predefined constraints. A carefully demonstrated limitation or negative result can also be valuable. Do not claim distribution preservation, creativity preservation or publication novelty without evidence.

## 31. Manuscript outline

Introduction; related work; flow-matching background; problem formulation; methodology; experimental setup; results; discussion; limitations; conclusion. Release code, configuration, prompts, seeds and metrics subject to model licenses.

## 32. Schedule

Day 1: literature gate, model setup, deterministic continuation tests, benchmark and smoke test. Day 2: baseline and branching pilot, Vendi evaluation and qualitative inspection. Day 3: equal-compute comparisons, uncertainty analysis and go/no-go decision. The schedule is for feasibility, not a publication-ready manuscript; actual runtime must be measured.

## 33. Final research statement

The scientific question is how creative freedom evolves along a generation trajectory and whether alternative trajectories remain accessible from intermediate states. The engineering question is whether this property can reduce repeated generation cost without materially degrading diversity, quality or semantic consistency. The intended contribution is a training-free, empirically validated diversity-constrained trajectory reuse method that is preferable to simpler alternatives at equivalent cost. All thresholds, hardware choices and sample sizes are preliminary design decisions; no experiments have yet been run.
