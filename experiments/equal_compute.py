"""Experiment 3: reuse vs independent reduced-step generation at matched denoiser evaluations."""
import json

from _common import ROOT, load_all, parse_args  # noqa: F401

from src.analysis import (compute_image_metrics, make_equal_compute_figure, metrics_table,
                          paired_reuse_vs_reduced, reference_summary, summarize_equal_compute)
from src.runner import get_context, results_dir, run_generation


def main():
    args = parse_args(__doc__)
    cfg, pilot, prompts = load_all()
    pl, ec = pilot["pilot"], pilot["equal_compute"]
    prompts = prompts[: (args.prompts or pl["prompts"])]
    ctx = get_context(cfg, prompts, fake=args.fake)
    F = ctx.schedule.num_steps
    branch_steps = [F - b for b in ec["reduced_steps"]]          # remaining evals == reduced budget
    n_b = pl["branches_per_root"]
    exp = "equal_compute"
    run_generation(ctx, exp, prompts, pl["roots"], branch_steps, pl["operators"], pilot["magnitudes"], n_b,
                   n_extra_ref=pl["n_extra_ref"], reduced_steps=ec["reduced_steps"], n_reduced=n_b * pl["roots"],
                   seed=pilot["seed"])
    have = compute_image_metrics(exp, args.fake)
    df = metrics_table(exp, args.fake, have)
    md = results_dir(args.fake) / "metrics"
    # budget bookkeeping: both arms must spend the same evaluations per image
    reuse_evals = sorted(df[df.kind == "branch"].model_evals.unique())
    red_evals = sorted(df[df.kind == "reduced"].model_evals.unique())
    assert set(ec["reduced_steps"]) <= set(reuse_evals), (reuse_evals, red_evals)
    assert red_evals == reuse_evals, (reuse_evals, red_evals)   # every reuse budget has a matched arm
    eq = summarize_equal_compute(df, have)
    eq.to_csv(md / f"{exp}_equal_compute.csv", index=False)
    (md / f"{exp}_reference.json").write_text(json.dumps(reference_summary(df, have), indent=2))
    print(eq.round(3).to_string())
    make_equal_compute_figure(eq, exp, args.fake)
    paired = {}
    for op in pl["operators"]:
        for b in sorted(red_evals, reverse=True):
            if df[(df.kind == "branch") & (df.operator == op) & (df.branch_step == F - b)].empty:
                continue
            r = paired_reuse_vs_reduced(df, have, op, F - b, int(b))
            if r:
                paired[f"{op}@{b}"] = {"mean_diff_drr": r[0], "ci": list(r[1])}
    (md / f"{exp}_paired_vs_reduced.json").write_text(json.dumps(paired, indent=2))
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
