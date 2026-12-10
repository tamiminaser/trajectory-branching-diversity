"""Task 1 benchmark: load SD 3.5 Medium on MPS, generate one 512px image, log speed/memory/NaNs.

Usage:  .venv/bin/python scripts/benchmark.py [--no-t5] [--dtype bfloat16|float16] [--steps 40]
Requires: accepted SD 3.5 license + `huggingface-cli login` (see README).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.cache import embed_prompts, load_prompts  # noqa: E402
from src.models import load_config, load_sampler, load_scheduler, to_pil, latent_shape  # noqa: E402
from src.scheduler import make_schedule  # noqa: E402


def mem_gb() -> float:
    return torch.mps.driver_allocated_memory() / 1e9 if torch.backends.mps.is_available() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-t5", action="store_true")
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config()
    if a.no_t5:
        cfg["use_t5"] = False
    if a.dtype:
        cfg["dtype"] = a.dtype
    if a.steps:
        cfg["num_steps"] = a.steps
    prompt = load_prompts()[0]
    report = {"config": cfg}

    t0 = time.perf_counter()
    embed_prompts(cfg, [prompt])
    report["embed_seconds"] = time.perf_counter() - t0

    sampler = load_sampler(cfg)
    report["mem_after_load_gb"] = mem_gb()
    from src.cache import load_embeds
    emb = load_embeds(cfg, prompt["id"], sampler.device, getattr(torch, cfg["dtype"]))
    sched = make_schedule(cfg["num_steps"], load_scheduler(cfg))
    z, img, _, st = sampler.generate(1234, emb, sched, latent_shape(cfg))
    report["peak_mem_gb"] = mem_gb()
    pil = to_pil(img)
    arr = np.asarray(pil)
    report.update({
        "latent_has_nan": bool(torch.isnan(z).any()),
        "image_has_nan": bool(torch.isnan(img).any()),
        "image_std": float(arr.std()),
        "image_non_constant": bool(arr.std() > 5),
        "denoise_seconds": st.denoise_seconds, "decode_seconds": st.decode_seconds,
        "seconds_per_step": st.denoise_seconds / st.steps,
        "model_evals": st.steps, "forward_passes": st.forward_passes,
    })
    out = ROOT / "results" / "images" / "benchmark.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    pil.save(out)

    pilot = yaml.safe_load((ROOT / "configs" / "pilot.yaml").read_text())["pilot"]
    full_s = report["seconds_per_step"] * cfg["num_steps"] + report["decode_seconds"]
    n_branch = pilot["prompts"] * pilot["roots"] * len(pilot["branch_fractions"]) * len(pilot["operators"]) * pilot["branches_per_root"]
    mean_frac_left = 1 - np.mean(pilot["branch_fractions"])
    n_full = pilot["prompts"] * (pilot["roots"] + pilot["branches_per_root"])
    report["projection"] = {
        "full_image_seconds": full_s, "pilot_branch_images": n_branch,
        "pilot_hours_estimate": (n_branch * (report["seconds_per_step"] * cfg["num_steps"] * mean_frac_left
                                             + report["decode_seconds"]) + n_full * full_s) / 3600,
    }
    (ROOT / "results" / "metrics").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "metrics" / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    ok = report["image_non_constant"] and not report["latent_has_nan"] and not report["image_has_nan"]
    print("BENCHMARK", "PASS" if ok else "FAIL (see NaN/constant-image flags; try --dtype or --no-t5)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
