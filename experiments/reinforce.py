"""Renforce le détecteur avec les images de l'AE et du VAE, puis le teste sur le DCGAN.

* AE et VAE reconstruisent des visages réels d'entraînement : ces images sont des fakes.
* Témoin : autant de visages réels passés par la même réduction 64×64 puis agrandis,
  étiquetés « réels », pour que le modèle n'apprenne pas « flou = fake ».
* Le DCGAN n'est **jamais** utilisé à l'entraînement : il sert de générateur inconnu.

Le champion en production n'est pas modifié. Usage :
    python -m experiments.reinforce
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from deepfake_shield.models.architectures import build_model
from deepfake_shield.models.dataset import FaceDataset, preprocess
from deepfake_shield.models.metrics import compute_metrics
from deepfake_shield.models.train import calibrate_threshold, predict_proba, set_seed

DATA = Path("data/processed")
GENERATED = Path("data/reinforced")
OUTPUT = Path("models/reinforced")
REPORT = Path("reports/generative/reinforce.json")
PER_GENERATOR = 3000


def save_images(images: np.ndarray, folder: str, label: int) -> list[dict[str, str]]:
    """Enregistre des images ``(N, 64, 64, 3)`` dans [0, 1] comme les données (128, JPEG 95)."""
    target = GENERATED / folder
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, array in enumerate((np.clip(images, 0, 1) * 255).round().astype(np.uint8)):
        path = (target / f"{index:05d}.jpg").resolve()
        image = Image.fromarray(array).resize((128, 128), Image.Resampling.LANCZOS)
        image.save(path, "JPEG", quality=95)
        rows.append({"path": str(path), "label": str(label)})
    return rows


def generate() -> dict[str, list[dict[str, str]]]:
    """Produit les images d'entraînement supplémentaires et les images de test."""
    from experiments.autoencoders import LATENT, build_model as build_autoencoder
    from experiments.common import WEIGHTS_DIR, load_images, setup
    from experiments.dcgan import NOISE, WEIGHTS, build_generator

    setup()
    autoencoders = {}
    for name in ("ae", "vae"):
        model, _, decoder = build_autoencoder(name == "vae")
        model.load_weights(WEIGHTS_DIR / f"{name}.weights.h5")
        autoencoders[name] = (model, decoder)

    train_real, _ = load_images("train", 0)
    order = np.random.default_rng(42).permutation(len(train_real))
    # Trois parts disjointes des visages réels : AE, VAE et témoin.
    parts = [train_real[order[i * PER_GENERATOR : (i + 1) * PER_GENERATOR]] for i in range(3)]
    control = parts.pop()

    sets = {}
    for (name, (model, _)), part in zip(autoencoders.items(), parts, strict=True):
        sets[f"train_{name}"] = save_images(model.predict(part, verbose=0), f"train_{name}", 1)
    sets["train_control"] = save_images(control, "train_control", 0)

    test_real, _ = load_images("test", 0)
    for name, (model, _) in autoencoders.items():
        sets[f"test_{name}"] = save_images(model.predict(test_real, verbose=0), f"test_{name}", 1)
    sets["test_control"] = save_images(test_real, "test_control", 0)
    random = np.random.default_rng(7)
    noise = random.standard_normal((2000, LATENT)).astype("float32")
    samples = autoencoders["vae"][1].predict(noise, verbose=0)
    sets["test_vae_samples"] = save_images(samples, "test_vae_samples", 1)
    generator = build_generator()
    generator.load_weights(WEIGHTS)
    noise = random.standard_normal((2000, 1, 1, NOISE)).astype("float32")
    images = (generator.predict(noise, batch_size=256, verbose=0) + 1) / 2
    sets["test_dcgan"] = save_images(images, "test_dcgan", 1)
    return sets


def loader_for(rows: list[dict[str, str]]) -> DataLoader:
    """Chargeur d'images pour une liste de fichiers générés (chemins absolus)."""
    dataset = FaceDataset(DATA, "test", 128)
    dataset.rows = rows
    return DataLoader(dataset, batch_size=128)


def evaluate(
    model: nn.Module, threshold: float, sets: dict, extra: list[Path]
) -> dict[str, object]:
    """Mesure le modèle sur le test d'origine et sur chaque famille d'images générées."""
    test = DataLoader(FaceDataset(DATA, "test", 128), batch_size=128)
    result: dict[str, object] = {
        "threshold": threshold,
        "test": compute_metrics(*predict_proba(model, test), threshold),
    }
    for name, rows in sets.items():
        if name.startswith("test_"):
            labels, scores = predict_proba(model, loader_for(rows))
            result[name] = float((scores >= threshold).mean())
    device = next(model.parameters()).device
    for path in extra:
        with Image.open(io.BytesIO(path.read_bytes())) as image:
            batch = torch.from_numpy(preprocess(image, 128))[None].to(device)
        with torch.no_grad():
            result[f"probabilite_fake_{path.name}"] = float(torch.sigmoid(model(batch)).item())
    return result


def main() -> None:
    """Génère, mesure avant, réentraîne, mesure après."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--image", type=Path, action="append", default=[])
    args = parser.parse_args()

    champion = json.loads(Path("models/champion.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)
    sets = generate()

    model = build_model("mobilenet_v2", pretrained=False)
    model.load_state_dict(
        torch.load("models/mobilenet_v2.pt", map_location="cpu", weights_only=True)
    )
    model.to(device)
    before = evaluate(model, champion["threshold"], sets, args.image)
    print(f"Avant : {json.dumps(before)}", flush=True)

    set_seed(42)
    train_set = FaceDataset(DATA, "train", 128, augment=True)
    for name in ("train_ae", "train_vae", "train_control"):
        train_set.rows.extend(sets[name])
    # 6 000 fakes générés pour 3 000 témoins : on répète les témoins pour équilibrer.
    train_set.rows.extend(sets["train_control"])
    loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=4)
    valid = DataLoader(FaceDataset(DATA, "valid", 128), batch_size=128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(images.to(device)).squeeze(1), targets.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()
        metrics = compute_metrics(*predict_proba(model, valid), 0.5)
        print(f"Époque {epoch} : validation {metrics}", flush=True)

    threshold = calibrate_threshold(*predict_proba(model, valid), 0.035)
    after = evaluate(model, threshold, sets, args.image)
    print(f"Après : {json.dumps(after)}", flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUTPUT / "mobilenet_v2.pt")
    report = {"epochs": args.epochs, "train_size": len(train_set), "before": before, "after": after}
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
