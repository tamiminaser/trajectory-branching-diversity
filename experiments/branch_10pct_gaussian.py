"""Follow-up condition (added after the exploratory pilot): additive Gaussian (alpha = 0.25) at 10%.

Design (configs/pilot.yaml: extension_10pct_gaussian):
  * Branch step 4 of the 40-step schedule, 5 prompts x 3 roots x 5 branches = 75 branches.
  * Branches start from the SAME cached step-4 states used by the 10% noise-resample extension
    (written by that extension's same-seed root reruns). Roots are NOT regenerated: the script
    stops if any state is missing or would be rewritten.
  * Branch seeds follow the existing scheme (independent of the operator), so each Gaussian branch
    b_i receives the same noise as noise-resample branch b_i of the same root: a paired comparison.
  * Rows go into the `branching` log; equal_compute receives copies with shared_from = branching
    (same images; never pool the two experiments without deduplicating).

Safety (reversible): before generating, results/metrics and results/figures are copied to
results/archive/pre_gaussian_10pct/. Afterwards the script checks that every pre-existing log row
is unchanged and that the step-4 state files are byte-identical.
"""
import hashlib
import json
import shutil
import subprocess
import sys

from _common import ROOT, load_all, parse_args  # noqa: F401

from src.runner import Store, get_context, results_dir, run_generation
from src.trajectory import load_state

ARCHIVE = "pre_gaussian_10pct"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    args = parse_args(__doc__)
    cfg, pilot, prompts = load_all()
    pl, ext = pilot["pilot"], pilot["extension_10pct_gaussian"]
    prompts = prompts[: (args.prompts or pl["prompts"])]
    rd = results_dir(args.fake)
    md = rd / "metrics"
    ctx = get_context(cfg, prompts, fake=args.fake)
    k = ctx.schedule.step_index(ext["branch_fraction"])
    assert k == 4, k
    n_b = pl["branches_per_root"]

    # --- pre-checks: states exist, match the schedule, roots logged; no root regeneration allowed
    src = Store(md / "branching_generation.jsonl")
    states = {}
    for p in prompts:
        for r in range(pl["roots"]):
            f = rd / "trajectories" / p["id"] / f"r{r}" / f"step{k:03d}.pt"
            if not f.exists():
                sys.exit(f"BLOCKER: missing cached state {f}; refusing to regenerate roots (would change provenance)")
            s = load_state(f)
            if s.schedule_fingerprint != ctx.schedule.fingerprint() or s.step_idx != k:
                sys.exit(f"BLOCKER: state {f} does not match the 40-step schedule")
            if not src.has(f"root|{p['id']}|r{r}|{ctx.schedule.num_steps}"):
                sys.exit(f"BLOCKER: root r{r} of {p['id']} not in the branching log")
            states[f] = sha(f)
    print(f"{len(states)} step-{k} states found (sigma={ctx.schedule.sigma_at(k):.4f}); roots will not be rerun")

    # --- reversible snapshot of everything the pipeline rewrites
    arch = rd / "archive" / ARCHIVE
    if not arch.exists():
        for sub in ("metrics", "figures"):
            shutil.copytree(rd / sub, arch / sub)
        print("snapshot written to", arch)
    before = {e: (md / f"{e}_generation.jsonl").read_text().splitlines() for e in ("branching", "equal_compute")}

    # --- generate the condition (resumable: existing keys are skipped)
    run_generation(ctx, "branching", prompts, pl["roots"], [k], ext["operators"], pilot["magnitudes"], n_b,
                   n_extra_ref=pl["n_extra_ref"], seed=pilot["seed"])

    # --- share into equal_compute (36 evaluations), labeled
    src = Store(md / "branching_generation.jsonl")
    dst = Store(md / "equal_compute_generation.jsonl")
    copied = 0
    for r in src.rows:
        if r["kind"] == "branch" and r["branch_step"] == k and r["operator"] in ext["operators"] \
                and not dst.has(r["key"]):
            dst.add({**r, "exp": "equal_compute", "shared_from": "branching"})
            copied += 1
    print(f"shared {copied} step-{k} Gaussian rows into equal_compute")

    # --- provenance checks
    for f, h in states.items():
        assert sha(f) == h, f"state file changed: {f}"
    for e, old in before.items():
        new = (md / f"{e}_generation.jsonl").read_text().splitlines()
        assert new[:len(old)] == old, f"pre-existing rows changed in {e}_generation.jsonl"
    print("checks passed: step-4 states byte-identical; pre-existing log rows unchanged")
    del ctx

    # --- standard summaries, figures and paired tests over all rows (existing pipeline)
    extra = ["--fake"] if args.fake else []
    for script in ("branching.py", "equal_compute.py"):
        subprocess.run([sys.executable, str(ROOT / "experiments" / script), *extra], check=True)
    print(json.dumps(json.loads((md / "equal_compute_paired_vs_reduced.json").read_text()), indent=1))


if __name__ == "__main__":
    main()
