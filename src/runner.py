"""Experiment orchestration: roots -> cached trajectories -> branches, with resumable logging."""
from __future__ import annotations

import json
import platform
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import torch
import torch.nn.functional as F

from src import perturbations as P
from src.generation import Embeds, RunStats, Sampler
from src.models import ROOT, latent_shape, to_pil
from src.scheduler import Schedule, make_schedule
from src.trajectory import load_state, make_states, resume, save_state


# ---------------------------------------------------------------- context

@dataclass
class Context:
    cfg: dict
    sampler: Sampler
    schedule: Schedule
    shape: tuple
    embeds: Callable[[str], Embeds]
    model_revision: str
    make_sched: Callable[[int], Schedule]
    fake: bool = False


def _fake_transformer(hidden_states, timestep, encoder_hidden_states, pooled_projections, return_dict=False):
    c = encoder_hidden_states.float().mean(dim=(1, 2)).view(-1, 1, 1, 1)
    t = timestep.float().view(-1, 1, 1, 1) / 1000.0
    z = hidden_states.float()
    return (torch.tanh(2 * z) * (1 - t) - 0.2 * z + 0.1 * c,)


def get_context(cfg: dict, prompts: List[dict], fake: bool = False) -> Context:
    if fake:
        cfg = {**cfg, "resolution": 64, "device": "cpu", "dtype": "float32", "revision": "fake"}
        W = torch.randn(16, 3, generator=torch.Generator().manual_seed(0))

        def decode(z):
            img = torch.einsum("bchw,cd->bdhw", z.float(), W)
            return torch.tanh(F.interpolate(img, size=(64, 64), mode="bilinear"))

        def embeds(pid: str) -> Embeds:
            g = torch.Generator().manual_seed(zlib.crc32(pid.encode()))
            return Embeds(torch.randn(1, 4, 8, generator=g), torch.randn(1, 8, generator=g),
                          torch.randn(1, 4, 8, generator=g), torch.randn(1, 8, generator=g))

        sampler = Sampler(_fake_transformer, torch.device("cpu"), decode_fn=decode,
                          guidance_scale=cfg["guidance_scale"], compute_dtype=torch.float32)
        make_sched = lambda n: make_schedule(n, shift=3.0)  # noqa: E731
    else:
        from src.cache import embed_prompts, load_embeds
        from src.models import DTYPES, load_sampler, load_scheduler
        embed_prompts(cfg, prompts)
        sampler = load_sampler(cfg)
        scheduler = load_scheduler(cfg)
        dev, dt = sampler.device, DTYPES[cfg["dtype"]]
        embeds = lambda pid: load_embeds(cfg, pid, dev, dt)  # noqa: E731
        make_sched = lambda n: make_schedule(n, scheduler)   # noqa: E731
    return Context(cfg, sampler, make_sched(cfg["num_steps"]), latent_shape(cfg), embeds,
                   cfg["revision"], make_sched, fake)


def results_dir(fake: bool) -> Path:
    return ROOT / ("results_fake" if fake else "results")


# ---------------------------------------------------------------- storage

class Store:
    """Append-only JSONL log of generated images; supports resume by key."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
        self.keys = {r["key"] for r in self.rows}

    def has(self, key: str) -> bool:
        return key in self.keys

    def add(self, row: dict) -> None:
        self.rows.append(row)
        self.keys.add(row["key"])
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def seed_for(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def env_manifest(ctx: Context) -> dict:
    return {"torch": torch.__version__, "platform": platform.platform(), "device": str(ctx.sampler.device),
            "dtype": ctx.cfg["dtype"], "model": ctx.cfg["model_id"], "revision": ctx.model_revision,
            "resolution": ctx.cfg["resolution"], "num_steps": ctx.cfg["num_steps"],
            "guidance": ctx.cfg["guidance_scale"], "fake": ctx.fake}


# ---------------------------------------------------------------- generation

def _save_img(ctx: Context, img: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    to_pil(img).save(path)


def run_generation(ctx: Context, exp: str, prompts: List[dict], n_roots: int, branch_steps: List[int],
                   operators: List[str], alpha, n_branches: int, n_extra_ref: int = 0,
                   reduced_steps: Optional[List[int]] = None, n_reduced: int = 0,
                   seed: int = 1234, log: Callable[[str], None] = print) -> Store:
    """Generate independent roots (+extra references), branches from cached states, and
    optional independent reduced-step images (baseline C).

    ``alpha`` is one magnitude for all operators or a dict {operator: magnitude}."""
    mags = {op: float(alpha[op] if isinstance(alpha, dict) else alpha) for op in operators}
    rd = results_dir(ctx.fake)
    store = Store(rd / "metrics" / f"{exp}_generation.jsonl")
    (rd / "metrics").mkdir(parents=True, exist_ok=True)
    (rd / "metrics" / f"{exp}_env.json").write_text(json.dumps(env_manifest(ctx), indent=2))
    sched = ctx.schedule
    cfgs = ctx.cfg

    def base_row(**kw) -> dict:
        return {"exp": exp, "model_revision": ctx.model_revision, "resolution": cfgs["resolution"],
                "guidance": cfgs["guidance_scale"], "dtype": cfgs["dtype"], "device": str(ctx.sampler.device),
                "full_steps": sched.num_steps, **kw}

    for prompt in prompts:
        pid = prompt["id"]
        emb = ctx.embeds(pid)

        def independent(kind: str, root_id: str, sd: int, steps: int, record: set) -> dict:
            key = f"{kind}|{pid}|{root_id}|{steps}"
            if store.has(key) and not record:
                return {}
            s = sched if steps == sched.num_steps else ctx.make_sched(steps)
            z, img, rec, st = ctx.sampler.generate(sd, emb, s, ctx.shape, record_at=record)
            path = rd / "images" / exp / pid / f"{kind}_{root_id}_s{steps}.png"
            if not (store.has(key) and path.exists()):
                # A root rerun only to cache extra states must not replace the logged image:
                # bf16 on MPS is not guaranteed to be bit-identical across runs.
                _save_img(ctx, img, path)
            t_cache = 0.0
            if record:
                t0 = time.perf_counter()
                for stt in make_states(pid, root_id, sd, rec, s, ctx.sampler.guidance_scale,
                                       ctx.model_revision, st.velocities).values():
                    save_state(stt, rd / "trajectories")
                t_cache = time.perf_counter() - t0
            row = base_row(key=key, kind=kind, prompt_id=pid, prompt=prompt["text"], root_id=root_id,
                           root_seed=sd, num_steps=steps, model_evals=st.steps,
                           forward_passes=st.forward_passes, denoise_s=st.denoise_seconds,
                           decode_s=st.decode_seconds, cache_write_s=t_cache, image=str(path.relative_to(ROOT)))
            if not store.has(key):
                store.add(row)
            return row

        pi = [p["id"] for p in prompts].index(pid)

        # roots (full independent generation = baseline A) with trajectory recording
        for r in range(n_roots):
            rid = f"r{r}"
            sd = seed + 1000 * pi + r
            first = rd / "trajectories" / pid / rid
            need_v = bool(set(operators) & P.NEEDS_VELOCITY)
            have_states = all(
                (first / f"step{k:03d}.pt").exists()
                and (not need_v or load_state(first / f"step{k:03d}.pt").velocity is not None)
                for k in branch_steps)
            if not (store.has(f"root|{pid}|{rid}|{sched.num_steps}") and have_states):
                log(f"[{pid}] root {rid}")
                independent("root", rid, sd, sched.num_steps, set(branch_steps))
        for j in range(n_extra_ref):
            sd = seed + 1000 * pi + 500 + j
            independent("ref", f"e{j}", sd, sched.num_steps, set())
        for steps in (reduced_steps or []):
            for j in range(n_reduced):
                independent("reduced", f"c{j}", seed + 1000 * pi + 700 + j, steps, set())

        # branches
        for r in range(n_roots):
            rid = f"r{r}"
            for k in branch_steps:
                state = load_state(rd / "trajectories" / pid / rid / f"step{k:03d}.pt")
                for op in operators:
                    alpha = mags[op]
                    for b in range(n_branches):
                        key = f"branch|{pid}|{rid}|{k}|{op}|{alpha}|{b}"
                        if store.has(key):
                            continue
                        bseed = seed_for(pid, rid, k, b, seed)   # same noise across operators (paired)
                        t0 = time.perf_counter()
                        pr = P.apply(op, state.latent, state.sigma, alpha, bseed, velocity=state.velocity)
                        t_pert = time.perf_counter() - t0
                        z, img, st = resume(ctx.sampler, state, emb, sched, ctx.model_revision,
                                            latent_override=pr.latent)
                        path = rd / "images" / exp / pid / f"branch_{rid}_k{k}_{op}_a{alpha}_b{b}.png"
                        _save_img(ctx, img, path)
                        t0 = time.perf_counter()
                        load_state(rd / "trajectories" / pid / rid / f"step{k:03d}.pt")
                        t_read = time.perf_counter() - t0
                        store.add(base_row(
                            key=key, kind="branch", prompt_id=pid, prompt=prompt["text"], root_id=rid,
                            root_seed=state.root_seed, branch_seed=bseed, branch_step=k, branch_sigma=state.sigma,
                            branch_frac=k / sched.num_steps, operator=op, alpha=alpha, rms_ratio=pr.rms_ratio,
                            num_steps=sched.num_steps, model_evals=st.steps, forward_passes=st.forward_passes,
                            denoise_s=st.denoise_seconds, decode_s=st.decode_seconds, perturb_s=t_pert,
                            cache_read_s=t_read, image=str(path.relative_to(ROOT))))
                log(f"[{pid}] {rid} step {k} done")
    return store
