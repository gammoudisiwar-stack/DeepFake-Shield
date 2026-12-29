"""Chargement des images préparées et prétraitement commun (entraînement et inférence).

``preprocess`` n'utilise que NumPy et Pillow : l'API pourra l'importer sans
dépendre de PyTorch, et le modèle ONNX recevra exactement les mêmes entrées
qu'à l'entraînement.
"""

from __future__ import annotations

import csv
import io
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from deepfake_shield.data.prepare import MANIFEST_NAME

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image: Image.Image, image_size: int) -> np.ndarray:
    """Convertit une image en tableau normalisé ``(3, image_size, image_size)``.

    Args:
        image: Image Pillow, dans n'importe quel mode et à n'importe quelle taille.
        image_size: Côté de l'image attendue par le modèle.

    Returns:
        Tableau ``float32`` normalisé avec les statistiques ImageNet.
    """
    rgb = image.convert("RGB")
    if rgb.size != (image_size, image_size):
        rgb = rgb.resize((image_size, image_size), Image.Resampling.LANCZOS)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(array.transpose(2, 0, 1))


def read_manifest(images_dir: str | Path, split: str | None = None) -> list[dict[str, str]]:
    """Lit le manifeste produit par l'étape « prepare ».

    Args:
        images_dir: Dossier qui contient ``manifest.csv``.
        split: Ne garde que ce split (``train``, ``valid``, ``test``...) si fourni.

    Returns:
        Les lignes du manifeste.
    """
    with open(Path(images_dir) / MANIFEST_NAME, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


def degrade(image: Image.Image) -> Image.Image:
    """Augmentation : flou léger et recompression JPEG, chacun avec une chance sur cinq.

    Elle évite que le modèle se fie à la seule netteté ou compression de l'image.
    """
    image = image.convert("RGB")
    if random.random() < 0.2:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
    if random.random() < 0.2:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=random.randint(60, 95))
        image = Image.open(buffer)
    return image


class FaceDataset(Dataset):
    """Images d'un split, renvoyées sous forme de couples ``(tenseur, label)``.

    Args:
        images_dir: Dossier produit par l'étape « prepare ».
        split: Split à charger.
        image_size: Côté des images en entrée du modèle.
        augment: Applique retournement, flou et JPEG aléatoires (entraînement).
    """

    def __init__(
        self, images_dir: str | Path, split: str, image_size: int, augment: bool = False
    ) -> None:
        self.images_dir = Path(images_dir)
        self.rows = read_manifest(images_dir, split)
        if not self.rows:
            raise ValueError(f"Aucune image pour le split « {split} » dans {images_dir}")
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        with Image.open(self.images_dir / row["path"]) as image:
            array = preprocess(degrade(image) if self.augment else image, self.image_size)
        if self.augment and random.random() < 0.5:
            array = np.ascontiguousarray(array[:, :, ::-1])
        return torch.from_numpy(array), torch.tensor(float(row["label"]))
