"""Étape DVC « train ».

Entraîne chaque modèle listé dans ``params.yaml``, suit chaque entraînement
dans un run MLflow (paramètres, métriques par époque, matrice de confusion,
courbe ROC), puis retient le champion : le meilleur F1 sur la validation.

Le champion est exporté en ONNX (``models/champion.onnx``) et enregistré dans
le MLflow Model Registry avec l'alias ``candidate``. L'étape « evaluate »
le promeut ensuite en ``production`` s'il atteint les objectifs.

Usage :
    python -m deepfake_shield.models.train --params params.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import onnx
import torch
from mlflow import MlflowClient
from torch import nn
from torch.utils.data import DataLoader

from deepfake_shield.config import load_params, protect_console
from deepfake_shield.models.architectures import build_model
from deepfake_shield.models.dataset import FaceDataset
from deepfake_shield.models.metrics import compute_metrics, save_evaluation_plots, sigmoid
from deepfake_shield.models.tracking import configure_mlflow

CHAMPION_ONNX = "champion.onnx"
CHAMPION_INFO = "champion.json"
CANDIDATE_ALIAS = "candidate"


@dataclass
class TrainResult:
    """Résultat de l'entraînement d'un modèle."""

    model: str
    run_id: str
    best_epoch: int
    valid_metrics: dict[str, float]
    weights_path: str


def set_seed(seed: int) -> None:
    """Fixe toutes les graines aléatoires pour un entraînement reproductible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie les labels et les probabilités prédites d'être fake."""
    model.eval()
    device = next(model.parameters()).device
    labels, logits = [], []
    for images, targets in loader:
        logits.append(model(images.to(device)).squeeze(1).cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(labels), sigmoid(np.concatenate(logits))


def calibrate_threshold(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    """Seuil laissant au plus ``max_fpr`` des images réelles au-dessus de lui.

    À appliquer sur la **validation** : le jeu de test ne doit servir qu'à mesurer.
    """
    real = np.sort(y_prob[np.asarray(y_true) == 0])
    allowed = int(max_fpr * len(real))
    # Juste au-dessus de la (allowed + 1)-ième plus grande probabilité d'une image réelle.
    return float(np.nextafter(real[len(real) - allowed - 1], np.inf))


def train_model(
    name: str,
    cfg: dict[str, Any],
    threshold: float,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    output_dir: Path,
) -> TrainResult:
    """Entraîne un modèle et suit l'entraînement dans un run MLflow.

    Args:
        name: Nom de l'architecture.
        cfg: Section ``train`` de ``params.yaml``.
        threshold: Seuil de décision pour les métriques.
        train_loader: Lots d'entraînement.
        valid_loader: Lots de validation.
        output_dir: Dossier où enregistrer les meilleurs poids.

    Returns:
        Le résultat de la meilleure époque (F1 de validation maximal).
    """
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(name, pretrained=cfg["pretrained"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    criterion = nn.BCEWithLogitsLoss()
    weights_path = output_dir / f"{name}.pt"
    max_batches = cfg.get("max_train_batches")

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tag("model_family", name)
        mlflow.log_params(
            {
                "model": name,
                "epochs": cfg["epochs"],
                "batch_size": cfg["batch_size"],
                "learning_rate": cfg["learning_rate"],
                "pretrained": cfg["pretrained"] and name != "cnn",
                "image_size": cfg["image_size"],
                "threshold": threshold,
                "train_size": len(train_loader.dataset),
                "parameters": sum(p.numel() for p in model.parameters()),
            }
        )

        best: tuple[int, dict[str, float], np.ndarray, np.ndarray] | None = None
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            total_loss, seen = 0.0, 0
            for batch_index, (images, targets) in enumerate(train_loader):
                if max_batches and batch_index >= max_batches:
                    break
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad()
                loss = criterion(model(images).squeeze(1), targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(targets)
                seen += len(targets)

            scheduler.step()
            y_true, y_prob = predict_proba(model, valid_loader)
            metrics = compute_metrics(y_true, y_prob, threshold)
            mlflow.log_metric("train_loss", total_loss / max(seen, 1), step=epoch)
            mlflow.log_metrics(
                {f"valid_{key}": value for key, value in metrics.items()}, step=epoch
            )
            print(
                f"[{name}] époque {epoch} : loss={total_loss / max(seen, 1):.4f} {metrics}",
                flush=True,
            )

            if best is None or metrics["f1"] > best[1]["f1"]:
                best = (epoch, metrics, y_true, y_prob)
                torch.save(model.state_dict(), weights_path)

        assert best is not None  # au moins une époque
        best_epoch, best_metrics, y_true, y_prob = best
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_metrics({f"best_valid_{key}": value for key, value in best_metrics.items()})
        with tempfile.TemporaryDirectory() as plots_dir:
            for plot in save_evaluation_plots(y_true, y_prob, threshold, Path(plots_dir), name):
                mlflow.log_artifact(str(plot), artifact_path="validation")

    return TrainResult(name, run.info.run_id, best_epoch, best_metrics, str(weights_path))


def export_onnx(model: nn.Module, image_size: int, destination: Path) -> None:
    """Exporte un modèle en ONNX, avec une taille de lot variable.

    Args:
        model: Modèle PyTorch entraîné.
        image_size: Côté des images d'entrée.
        destination: Fichier ``.onnx`` à créer.
    """
    model.eval()
    dummy = torch.randn(2, 3, image_size, image_size)
    torch.onnx.export(
        model,
        (dummy,),
        str(destination),
        input_names=["image"],
        output_names=["logit"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        # Les messages de l'exportateur contiennent des emojis qui font planter
        # la console Windows (encodage cp1252) : on les désactive.
        verbose=False,
        external_data=False,
    )


def register_champion(champion: TrainResult, onnx_path: Path, registered_model: str) -> str | None:
    """Enregistre le modèle ONNX du champion dans le Model Registry.

    Returns:
        Le numéro de version créé, ou ``None`` si l'enregistrement a échoué.
    """
    with mlflow.start_run(run_id=champion.run_id):
        mlflow.set_tag("champion", "true")
        info = mlflow.onnx.log_model(
            onnx.load(str(onnx_path)), name="model", registered_model_name=registered_model
        )
    version = info.registered_model_version
    if version is None:
        return None
    MlflowClient().set_registered_model_alias(registered_model, CANDIDATE_ALIAS, str(version))
    return str(version)


def run(params: dict[str, Any]) -> TrainResult:
    """Exécute l'étape d'entraînement à partir des paramètres du projet."""
    cfg = dict(params["train"])
    cfg["image_size"] = params["prepare"]["image_size"]
    threshold = params["evaluate"]["threshold"]
    images_dir = params["prepare"]["output_dir"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg["seed"])
    train_set = FaceDataset(images_dir, "train", cfg["image_size"], augment=True)
    valid_set = FaceDataset(images_dir, "valid", cfg["image_size"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(
        train_set,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        generator=generator,
    )
    valid_loader = DataLoader(valid_set, batch_size=cfg["batch_size"] * 2)

    configure_mlflow(params["mlflow"])
    results = [
        train_model(name, cfg, threshold, train_loader, valid_loader, output_dir)
        for name in cfg["models"]
    ]
    champion = max(
        results, key=lambda result: (result.valid_metrics["f1"], result.valid_metrics["roc_auc"])
    )

    model = build_model(champion.model, pretrained=False)
    model.load_state_dict(torch.load(champion.weights_path, map_location="cpu", weights_only=True))
    calibration_fpr = params["evaluate"].get("calibration_fpr")
    if calibration_fpr is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        y_true, y_prob = predict_proba(model.to(device), valid_loader)
        threshold = calibrate_threshold(y_true, y_prob, calibration_fpr)
        model.cpu()
        print(f"Seuil calibré sur la validation : {threshold:.4f}")
    onnx_path = output_dir / CHAMPION_ONNX
    export_onnx(model, cfg["image_size"], onnx_path)
    registered_model = params["mlflow"]["registered_model"]
    version = register_champion(champion, onnx_path, registered_model)

    info = {
        **asdict(champion),
        "image_size": cfg["image_size"],
        "threshold": threshold,
        "calibrated": calibration_fpr is not None,
        "onnx_path": str(onnx_path),
        "registered_model": registered_model,
        "registered_version": version,
    }
    (output_dir / CHAMPION_INFO).write_text(json.dumps(info, indent=2), encoding="utf-8")

    reports_dir = Path(params["evaluate"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison = {
        result.model: {"best_epoch": result.best_epoch, **result.valid_metrics}
        for result in results
    }
    comparison_path = reports_dir / "train_metrics.json"
    comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"Champion : {champion.model} (F1 validation = {champion.valid_metrics['f1']:.4f})")
    return champion


def main(argv: Sequence[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml", help="Fichier de paramètres")
    args = parser.parse_args(argv)
    protect_console()
    run(load_params(args.params))


if __name__ == "__main__":
    main()
