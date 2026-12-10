"""Calibrate perturbation magnitude alpha on a development prompt (resumable).

Small sweep: 2 roots, 2 branch points, both operators, 3 branches per root, several alphas.
Pick the alpha used in configs/pilot.yaml from the resulting table and grid.
"""
import json

import pandas as pd

from _common import ROOT, image_grid, load_all, parse_args  # noqa: F401

from src.analysis import compute_image_metrics, metrics_table, reference_summary, summarize_branching
from src.runner import get_context, results_dir, run_generation


def extra(ap):
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--prompt-index", type=int, default=0)
    ap.add_argument("--operators", nargs="+", default=["gaussian", "noise_aware"])


def main():
    args = parse_args(__doc__, extra)
    cfg, pilot, prompts = load_all()
    prompts = [prompts[args.prompt_index]]
    ctx = get_context(cfg, prompts, fake=args.fake)
    steps = [ctx.schedule.step_index(f) for f in (0.25, 0.55)]
    exp = "calibration"
    for a in args.alphas:
        run_generation(ctx, exp, prompts, 2, steps, args.operators, a, 3,
                       n_extra_ref=4, seed=pilot["seed"])
    have = compute_image_metrics(exp, args.fake)
    df = metrics_table(exp, args.fake, have)
    rows = []
    for a, g in df[df.kind == "branch"].groupby("alpha"):
        s = summarize_branching(pd.concat([df[df.kind != "branch"], g]), have, n_boot=300)
        s.insert(0, "alpha", a)
        rows.append(s)
    out = pd.concat(rows)
    md = results_dir(args.fake) / "metrics"
    out.to_csv(md / "calibration_summary.csv", index=False)
    ref = reference_summary(df, have)
    (md / "calibration_reference.json").write_text(json.dumps(ref, indent=2))
    cols = ["alpha", "operator", "branch_step", "rms_ratio", "drr_dino", "drr_dino_lo", "drr_dino_hi",
            "dist_to_original", "clip_score", "artifact_rate", "artifact_score"]
    print(out[cols].round(3).to_string(index=False))
    print("independent reference:", json.dumps(ref))
    br = df[(df.kind == "branch") & (df.root_id == "r0") & df.operator.isin(args.operators)].sort_values(["alpha", "operator", "branch_step", "key"])
    paths = []
    for _, g in br.groupby(["alpha", "operator", "branch_step"], sort=False):
        paths += [df[(df.kind == "root") & (df.root_id == "r0")].image.iloc[0]] + g.image.tolist()
    fig_dir = results_dir(args.fake) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    image_grid(paths, cols=4).save(fig_dir / f"calibration_grid_{'_'.join(args.operators)}.png")


if __name__ == "__main__":
    main()
