"""Outils partagés par les trois expériences génératives.

Les images viennent du même manifeste que le classifieur (``data/processed``),
redimensionnées en 64×64, au format ``(N, 64, 64, 3)`` de Keras.
"""

from __future__ import annotations

import json
from pathlib import Path

import keras
import numpy as np
from PIL import Image

from deepfake_shield.models.dataset import read_manifest
from deepfake_shield.models.metrics import compute_metrics

IMAGES_DIR = Path("data/processed")
OUTPUT_DIR = Path("reports/generative")
WEIGHTS_DIR = Path("models/generative")
SIZE = 64
SEED = 42


def setup() -> None:
    """Fixe les graines et crée les dossiers de sortie."""
    keras.utils.set_random_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def load_images(split: str, label: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Charge un split en ``float32`` dans [0, 1], avec ses labels (0 = réelle)."""
    rows = read_manifest(IMAGES_DIR, split)
    if label is not None:
        rows = [row for row in rows if int(row["label"]) == label]
    images = np.empty((len(rows), SIZE, SIZE, 3), dtype=np.float32)
    for index, row in enumerate(rows):
        with Image.open(IMAGES_DIR / row["path"]) as image:
            small = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            images[index] = np.asarray(small, dtype=np.float32) / 255
    return images, np.array([int(row["label"]) for row in rows])


def save_grid(images: np.ndarray, path: Path, columns: int = 8) -> None:
    """Enregistre des images ``(N, H, W, 3)`` dans [0, 1] sous forme de grille PNG."""
    pixels = (np.clip(images, 0, 1) * 255).astype(np.uint8)
    rows = -(-len(pixels) // columns)
    grid = np.zeros((rows * SIZE, columns * SIZE, 3), dtype=np.uint8)
    for index, image in enumerate(pixels):
        row, column = divmod(index, columns)
        grid[row * SIZE : (row + 1) * SIZE, column * SIZE : (column + 1) * SIZE] = image
    Image.fromarray(grid).save(path)


def anomaly_report(score_fn) -> dict[str, float]:
    """Évalue un score d'anomalie (erreur de reconstruction).

    Le seuil τ est le 95e percentile des erreurs sur les images **réelles** de
    validation. Le jeu de test ne sert qu'à mesurer.
    """
    valid_real, _ = load_images("valid", 0)
    test, labels = load_images("test")
    threshold = float(np.quantile(score_fn(valid_real), 0.95))
    scores = score_fn(test)
    metrics = compute_metrics(labels, scores, threshold)
    return {
        "threshold": threshold,
        "mean_error_real": float(scores[labels == 0].mean()),
        "mean_error_fake": float(scores[labels == 1].mean()),
        **metrics,
    }


def write_json(name: str, content: dict) -> None:
    """Écrit un résultat dans ``reports/generative/<name>.json``."""
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")
    print(f"{name} : {json.dumps(content)}", flush=True)
