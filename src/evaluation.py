"""Image embeddings (DINOv2, CLIP), CLIPScore, quality proxy and diversity extras."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
from PIL import Image

DINO_ID = "facebook/dinov2-small"
CLIP_ID = "openai/clip-vit-base-patch32"


def _device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Embedder:
    """Fixed-version DINOv2 + CLIP feature extractor (fp32)."""

    def __init__(self, device: torch.device | None = None):
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
        self.device = device or _device()
        self.dino_proc = AutoImageProcessor.from_pretrained(DINO_ID)
        self.dino = AutoModel.from_pretrained(DINO_ID).to(self.device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.clip = CLIPModel.from_pretrained(CLIP_ID).to(self.device).eval()

    @property
    def versions(self) -> dict:
        return {"dino": DINO_ID, "clip": CLIP_ID}

    @torch.no_grad()
    def dino_embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        x = self.dino_proc(images=list(images), return_tensors="pt").to(self.device)
        out = self.dino(**x)
        return out.last_hidden_state[:, 0].float().cpu().numpy()      # CLS token

    @torch.no_grad()
    def clip_embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        x = self.clip_proc(images=list(images), return_tensors="pt").to(self.device)
        f = self.clip.get_image_features(**x)
        f = f if isinstance(f, torch.Tensor) else f.pooler_output
        return f.float().cpu().numpy()

    @torch.no_grad()
    def clip_score(self, images: Sequence[Image.Image], text: str) -> np.ndarray:
        """Cosine similarity x 100 between image and prompt (CLIPScore without clipping at 0)."""
        x = self.clip_proc(text=[text], images=list(images), return_tensors="pt", padding=True,
                           truncation=True).to(self.device)
        i = self.clip.get_image_features(pixel_values=x["pixel_values"])
        t = self.clip.get_text_features(input_ids=x["input_ids"], attention_mask=x["attention_mask"])
        i = i if isinstance(i, torch.Tensor) else i.pooler_output
        t = t if isinstance(t, torch.Tensor) else t.pooler_output
        i = i / i.norm(dim=-1, keepdim=True)
        t = t / t.norm(dim=-1, keepdim=True)
        return (100.0 * (i @ t.T).squeeze(-1)).float().cpu().numpy()


def sharpness_quality(images: Sequence[Image.Image]) -> np.ndarray:
    """No-reference artifact proxy: log variance of the Laplacian (higher = sharper) combined
    with a flat-image check. This is a crude screen, NOT an aesthetic or artifact detector;
    pair it with blinded manual review (see README)."""
    out = []
    for im in images:
        g = np.asarray(im.convert("L"), dtype=np.float64)
        lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        out.append(np.log1p(lap.var()))
    return np.asarray(out)


def block_hf_energy(images: Sequence[Image.Image], block: int = 8) -> np.ndarray:
    """Latent-scale high-frequency energy: mean |Laplacian| of the block-averaged image.

    Off-schedule latent noise decodes to 8x8-pixel colored blocks; per-pixel noise estimators
    miss this (calibration showed they even decrease). Compare against the same prompt's
    independent images via ``artifact_score``.
    """
    out = []
    for im in images:
        a = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
        h, w = (a.shape[0] // block) * block, (a.shape[1] // block) * block
        b = a[:h, :w].reshape(h // block, block, w // block, block, 3).mean(axis=(1, 3))
        lap = 4 * b[1:-1, 1:-1] - b[:-2, 1:-1] - b[2:, 1:-1] - b[1:-1, :-2] - b[1:-1, 2:]
        out.append(np.abs(lap).mean())
    return np.asarray(out)


ARTIFACT_THRESHOLD = 1.4   # block_hf / median(independent block_hf); calibrated on open_soccer


def pairwise_cosine_distance(E: np.ndarray) -> np.ndarray:
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    return 1.0 - E @ E.T


def mean_pairwise_distance(E: np.ndarray) -> float:
    D = pairwise_cosine_distance(E)
    n = len(E)
    return float(D[np.triu_indices(n, 1)].mean()) if n > 1 else 0.0


def near_duplicate_frequency(E: np.ndarray, threshold: float = 0.05) -> float:
    """Fraction of images whose nearest neighbor within the group is closer than ``threshold``."""
    n = len(E)
    if n < 2:
        return 0.0
    D = pairwise_cosine_distance(E)
    np.fill_diagonal(D, np.inf)
    return float((D.min(axis=1) < threshold).mean())


def distance_to_original(E_branches: np.ndarray, e_original: np.ndarray) -> np.ndarray:
    a = E_branches / np.maximum(np.linalg.norm(E_branches, axis=1, keepdims=True), 1e-12)
    b = e_original / max(np.linalg.norm(e_original), 1e-12)
    return 1.0 - a @ b
