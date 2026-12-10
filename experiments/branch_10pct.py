"""Completeness extension: noise-resample branching at 10% (step 4 of 40). Resumable.

1. Branching: re-run each root only to cache its step-4 state (the logged root image is kept),
   then 5 noise-resample branches per root into the `branching` experiment.
2. Equal compute: the equal-compute experiment uses the same root, reference and branch seeds as
   `branching`, so the step-4 branches are shared (rows copied, `shared_from` recorded) rather than
   regenerated. Adds the matched arm: independent generation with 36 steps.
3. Re-runs the standard analyses: `branching.py` and `equal_compute.py` skip generation because
   everything exists, then recompute summaries, figures and paired tests including the new rows.
"""
import json
import subprocess
import sys

from _common import ROOT, load_all, parse_args  # noqa: F401

from src.runner import Store, get_context, results_dir, run_generation


def main():
    args = parse_args(__doc__)
    cfg, pilot, prompts = load_all()
    pl, ext = pilot["pilot"], pilot["extension_10pct"]
    prompts = prompts[: (args.prompts or pl["prompts"])]
    ctx = get_context(cfg, prompts, fake=args.fake)
    k = ctx.schedule.step_index(ext["branch_fraction"])
    F = ctx.schedule.num_steps
    n_b = pl["branches_per_root"]
    print(f"branch step {k} (sigma={ctx.schedule.sigma_at(k):.3f}); matched budget {F - k} evals")

    run_generation(ctx, "branching", prompts, pl["roots"], [k], ext["operators"], pilot["magnitudes"], n_b,
                   n_extra_ref=pl["n_extra_ref"], seed=pilot["seed"])

    md = results_dir(args.fake) / "metrics"
    src = Store(md / "branching_generation.jsonl")
    dst = Store(md / "equal_compute_generation.jsonl")
    copied = 0
    for r in src.rows:
        if r["kind"] == "branch" and r["branch_step"] == k and r["operator"] in ext["operators"] \
                and not dst.has(r["key"]):
            dst.add({**r, "exp": "equal_compute", "shared_from": "branching"})
            copied += 1
    print(f"shared {copied} step-{k} branch rows into equal_compute")

    run_generation(ctx, "equal_compute", prompts, pl["roots"], [], [], {}, n_b, n_extra_ref=pl["n_extra_ref"],
                   reduced_steps=[F - k], n_reduced=n_b * pl["roots"], seed=pilot["seed"])
    del ctx  # free the model before the analysis scripts load their own copies

    extra = ["--fake"] if args.fake else []
    for script in ("branching.py", "equal_compute.py"):
        subprocess.run([sys.executable, str(ROOT / "experiments" / script), *extra], check=True)
    print(json.dumps(json.loads((md / "equal_compute_paired_vs_reduced.json").read_text()), indent=1))


if __name__ == "__main__":
    main()
