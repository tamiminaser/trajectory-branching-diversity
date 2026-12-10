"""Loading SD 3.5 Medium components for the custom sampler (MPS, 16 GB)."""
from __future__ import annotations

from pathlib import Path

import torch
import yaml
from PIL import Image

from src.generation import Sampler

ROOT = Path(__file__).resolve().parents[1]
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def load_config(path: str | Path = ROOT / "configs" / "model.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def pick_device(cfg: dict) -> torch.device:
    want = cfg.get("device", "mps")
    if want == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    return torch.device(want)


def load_scheduler(cfg: dict):
    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler.from_pretrained(
        cfg["model_id"], subfolder="scheduler", revision=cfg["revision"])


def load_sampler(cfg: dict) -> Sampler:
    """Transformer (bf16) + fp32 VAE; text encoders are NOT loaded (use src.cache)."""
    from diffusers import AutoencoderKL, SD3Transformer2DModel
    device = pick_device(cfg)
    dtype = DTYPES[cfg["dtype"]]
    transformer = SD3Transformer2DModel.from_pretrained(
        cfg["model_id"], subfolder="transformer", revision=cfg["revision"], torch_dtype=dtype
    ).to(device).eval()
    vae = AutoencoderKL.from_pretrained(
        cfg["model_id"], subfolder="vae", revision=cfg["revision"],
        torch_dtype=DTYPES[cfg["vae_dtype"]]).to(device).eval()
    vdtype = DTYPES[cfg["vae_dtype"]]
    scale, shift = vae.config.scaling_factor, (vae.config.shift_factor or 0.0)

    @torch.no_grad()
    def decode(z: torch.Tensor) -> torch.Tensor:
        z = (z.to(device, vdtype) / scale) + shift
        return vae.decode(z, return_dict=False)[0].float().cpu()

    return Sampler(transformer, device, decode_fn=decode,
                   guidance_scale=cfg["guidance_scale"], compute_dtype=dtype)


def to_pil(img: torch.Tensor) -> Image.Image:
    """Decoder output in [-1, 1], shape (1, 3, H, W) -> PIL image."""
    x = (img[0].clamp(-1, 1) * 0.5 + 0.5).mul(255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(x)


def latent_shape(cfg: dict) -> tuple:
    r = cfg["resolution"] // 8
    return (1, 16, r, r)
