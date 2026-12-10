"""Prompt-embedding cache. Text encoders are loaded once (on CPU), then freed."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Iterable

import torch

from src.generation import Embeds
from src.models import DTYPES, ROOT


def _path(cfg: dict, prompt_id: str) -> Path:
    tag = "t5" if cfg.get("use_t5", True) else "not5"
    return ROOT / cfg["embedding_cache_dir"] / f"{prompt_id}.{tag}.pt"


def embed_prompts(cfg: dict, prompts: Iterable[dict], force: bool = False) -> None:
    """Encode prompts (cond + empty negative) and save to disk, then free the encoders."""
    todo = [p for p in prompts if force or not _path(cfg, p["id"]).exists()]
    if not todo:
        return
    from diffusers import StableDiffusion3Pipeline
    kwargs = dict(transformer=None, vae=None, revision=cfg["revision"],
                  torch_dtype=DTYPES[cfg["dtype"]])
    if not cfg.get("use_t5", True):
        kwargs.update(text_encoder_3=None, tokenizer_3=None)
    pipe = StableDiffusion3Pipeline.from_pretrained(cfg["model_id"], **kwargs)
    for p in todo:
        with torch.no_grad():
            pe, npe, pp, npp = pipe.encode_prompt(
                prompt=p["text"], prompt_2=None, prompt_3=None, negative_prompt="",
                do_classifier_free_guidance=True, device="cpu")
        out = _path(cfg, p["id"])
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"prompt_embeds": pe.cpu(), "pooled": pp.cpu(),
                    "neg_prompt_embeds": npe.cpu(), "neg_pooled": npp.cpu(),
                    "text": p["text"]}, out)
    del pipe
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_embeds(cfg: dict, prompt_id: str, device, dtype) -> Embeds:
    d = torch.load(_path(cfg, prompt_id), weights_only=False)
    return Embeds(d["prompt_embeds"], d["pooled"], d["neg_prompt_embeds"], d["neg_pooled"]).to(device, dtype)


def load_prompts(path: str | Path = ROOT / "prompts" / "development.json") -> list:
    return json.loads(Path(path).read_text())
