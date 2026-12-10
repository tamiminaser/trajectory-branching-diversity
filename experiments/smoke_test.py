"""Experiment 0: smoke test (1 prompt, 2 roots, 2 branch points, 2 operators, 3 branches = 24 branches)."""
import json

from _common import ROOT, image_grid, load_all, parse_args  # noqa: F401  (sets sys.path)

from src.analysis import (compute_image_metrics, make_figures, metrics_table, reference_summary,
                          summarize_branching)
from src.runner import get_context, results_dir, run_generation

REQUIRED = ["key", "prompt_id", "root_id", "root_seed", "branch_seed", "branch_step", "branch_sigma",
            "operator", "alpha", "rms_ratio", "model_evals", "forward_passes", "denoise_s", "decode_s",
            "image", "model_revision", "resolution", "guidance", "dtype", "device"]


def main():
    args = parse_args(__doc__)
    cfg, pilot, prompts = load_all()
    sm = pilot["smoke"]
    prompts = prompts[: (args.prompts or sm["prompts"])]
    ctx = get_context(cfg, prompts, fake=args.fake)
    steps = [ctx.schedule.step_index(f) for f in sm["branch_fractions"]]
    exp = "smoke"
    store = run_generation(ctx, exp, prompts, sm["roots"], steps, sm["operators"], pilot["magnitudes"],
                           sm["branches_per_root"], n_extra_ref=sm["n_extra_ref"], seed=pilot["seed"])
    rows = [r for r in store.rows if r["kind"] == "branch"]
    expected = len(prompts) * sm["roots"] * len(steps) * len(sm["operators"]) * sm["branches_per_root"]
    assert len(rows) == expected, f"expected {expected} branch rows, got {len(rows)}"
    missing = [(r["key"], c) for r in rows for c in REQUIRED if c not in r or r[c] is None]
    assert not missing, f"missing metadata: {missing[:5]}"
    print(f"OK: {len(rows)} branch rows with complete metadata")

    have = compute_image_metrics(exp, args.fake)
    df = metrics_table(exp, args.fake, have)
    summ = summarize_branching(df, have, n_boot=500)
    summ.to_csv(results_dir(args.fake) / "metrics" / f"{exp}_summary.csv", index=False)
    print(summ.round(3).to_string())
    make_figures(summ, exp, args.fake, reference_summary(df, have))

    # qualitative grid: per prompt, root image followed by its branches (row per root/step/operator)
    paths = []
    for _, g in df[df.kind == "branch"].groupby(["prompt_id", "root_id", "branch_step", "operator"]):
        root = df[(df.kind == "root") & (df.prompt_id == g.prompt_id.iloc[0]) & (df.root_id == g.root_id.iloc[0])]
        paths += [root.image.iloc[0]] + g.sort_values("key").image.tolist()
    out = results_dir(args.fake) / "figures" / "smoke_grid.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image_grid(paths, cols=1 + sm["branches_per_root"]).save(out)
    print("grid:", out)

    ind = df[df.kind == "root"]
    br = df[df.kind == "branch"]
    note = {"sec_per_full_image": float(ind.total_s.mean()),
            "sec_per_branch_mean": float(br.total_s.mean()),
            "projected_pilot_hours": None}
    pil = pilot["pilot"]
    n_pilot_branches = pil["prompts"] * pil["roots"] * len(pil["branch_fractions"]) * len(pil["operators"]) * pil["branches_per_root"]
    n_pilot_roots = pil["prompts"] * (pil["roots"] + pil["n_extra_ref"])
    note["projected_pilot_hours"] = (n_pilot_branches * note["sec_per_branch_mean"]
                                     + n_pilot_roots * note["sec_per_full_image"]) / 3600
    note["pilot_branch_images"] = n_pilot_branches
    (results_dir(args.fake) / "metrics" / "smoke_go_no_go.json").write_text(json.dumps(note, indent=2))
    print(json.dumps(note, indent=2))


if __name__ == "__main__":
    main()
