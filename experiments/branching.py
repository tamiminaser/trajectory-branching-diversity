"""Experiments 1-2: branching-point pilot with Gaussian and noise-aware operators. Resumable."""
from _common import ROOT, load_all, parse_args  # noqa: F401

from src.analysis import (compute_image_metrics, make_figures, metrics_table, reference_summary,
                          summarize_branching)
from src.runner import get_context, results_dir, run_generation


def main():
    args = parse_args(__doc__)
    cfg, pilot, prompts = load_all()
    pl = pilot["pilot"]
    prompts = prompts[: (args.prompts or pl["prompts"])]
    ctx = get_context(cfg, prompts, fake=args.fake)
    steps = [ctx.schedule.step_index(f) for f in pl["branch_fractions"]]
    exp = "branching"
    run_generation(ctx, exp, prompts, pl["roots"], steps, pl["operators"], pilot["magnitudes"],
                   pl["branches_per_root"], n_extra_ref=pl["n_extra_ref"], seed=pilot["seed"])
    have = compute_image_metrics(exp, args.fake)
    df = metrics_table(exp, args.fake, have)
    summ = summarize_branching(df, have)
    md = results_dir(args.fake) / "metrics"
    summ.to_csv(md / f"{exp}_summary.csv", index=False)
    ref = reference_summary(df, have)
    (md / f"{exp}_reference.json").write_text(__import__("json").dumps(ref, indent=2))
    print(summ.round(3).to_string())
    make_figures(summ, exp, args.fake, ref)


if __name__ == "__main__":
    main()
