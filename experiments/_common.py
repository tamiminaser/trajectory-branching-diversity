import argparse
import sys
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cache import load_prompts  # noqa: E402
from src.models import load_config  # noqa: E402


def parse_args(desc: str, extra=None):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--fake", action="store_true",
                    help="use a tiny fake transformer (tests orchestration without model weights)")
    ap.add_argument("--prompts", type=int, default=None, help="limit number of development prompts")
    if extra:
        extra(ap)
    return ap.parse_args()


def load_all():
    return load_config(), yaml.safe_load((ROOT / "configs" / "pilot.yaml").read_text()), load_prompts()


def image_grid(paths, cols, size=160):
    rows = (len(paths) + cols - 1) // cols
    grid = Image.new("RGB", (cols * size, rows * size), "white")
    for i, p in enumerate(paths):
        im = Image.open(ROOT / p).convert("RGB").resize((size, size))
        grid.paste(im, ((i % cols) * size, (i // cols) * size))
    return grid
