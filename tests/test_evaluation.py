"""Evaluation tests (downloads public DINOv2-small / CLIP-B32 on first run)."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.evaluation import (Embedder, distance_to_original, mean_pairwise_distance,
                            near_duplicate_frequency, sharpness_quality)


def red_square_image(seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(200, 255, (224, 224, 3), dtype=np.uint8)
    im = Image.fromarray(base)
    ImageDraw.Draw(im).rectangle([60, 60, 160, 160], fill=(255, 0, 0))
    return im


@pytest.fixture(scope="module")
def emb():
    return Embedder()


def test_clip_score_prefers_matching_prompt(emb):
    # CLIP should rate a plain red image closer to "a red square" than to "a green forest"
    im = Image.new("RGB", (224, 224), (255, 0, 0))
    match = emb.clip_score([im], "a solid red image")[0]
    mismatch = emb.clip_score([im], "a dense green forest at night")[0]
    assert match > mismatch


def test_embeddings_shapes_and_identical_images(emb):
    ims = [red_square_image(0), red_square_image(0), Image.new("RGB", (224, 224), (0, 0, 255))]
    d = emb.dino_embed(ims)
    c = emb.clip_embed(ims)
    assert d.shape[0] == 3 and c.shape[0] == 3
    assert near_duplicate_frequency(d[:2], 0.01) == 1.0
    assert mean_pairwise_distance(d) > 0
    assert distance_to_original(d[:2], d[0])[0] < 1e-5


def test_sharpness_flat_vs_textured():
    flat = Image.new("RGB", (64, 64), (128, 128, 128))
    assert sharpness_quality([flat])[0] < sharpness_quality([red_square_image()])[0]
