"""Étape DVC « evaluate ».

Évalue le champion exporté en ONNX sur le jeu de test (jamais vu pendant
l'entraînement), mesure la latence d'inférence, compare les résultats aux
objectifs du synopsis et écrit ``reports/metrics.json`` et les graphiques.

Si tous les objectifs sont atteints, la version du champion reçoit l'alias
``production`` dans le MLflow Model Registry.

Usage :
    python -m deepfake_shield.models.evaluate --params params.yaml
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import onnxruntime as ort
from mlflow import MlflowClient
from PIL import Image

from deepfake_shield.config import load_params, protect_console
from deepfake_shield.models.dataset import preprocess, read_manifest
from deepfake_shield.models.metrics import (
    check_targets,
    compute_metrics,
    save_evaluation_plots,
    sigmoid,
)
from deepfake_shield.models.tracking import configure_mlflow
from deepfake_shield.models.train import CHAMPION_INFO

PRODUCTION_ALIAS = "production"


def load_session(onnx_path: str | Path) -> ort.InferenceSession:
    """Ouvre le modèle ONNX pour l'inférence sur CPU."""
    return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])


def predict_batch(session: ort.InferenceSession, batch: np.ndarray) -> np.ndarray:
    """Renvoie les probabilités d'être fake pour un lot ``(N, 3, H, W)``."""
    logits = session.run(None, {"image": batch.astype(np.float32)})[0]
    return sigmoid(np.asarray(logits).reshape(-1))


def evaluate_split(
    session: ort.InferenceSession,
    images_dir: Path,
    split: str,
    image_size: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Prédit tout un split. Renvoie les labels et les probabilités."""
    rows = read_manifest(images_dir, split)
    if not rows:
        raise ValueError(f"Aucune image pour le split « {split} » dans {images_dir}")
    labels, probabilities = [], []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        arrays = []
        for row in chunk:
            with Image.open(images_dir / row["path"]) as image:
                arrays.append(preprocess(image, image_size))
        probabilities.append(predict_batch(session, np.stack(arrays)))
        labels.extend(int(row["label"]) for row in chunk)
    return np.array(labels), np.concatenate(probabilities)


def measure_latency_ms(
    session: ort.InferenceSession, image_paths: Sequence[Path], image_size: int
) -> float:
    """Latence médiane (ms) pour une image : ouverture, prétraitement et prédiction."""
    durations = []
    for path in image_paths:
        start = time.perf_counter()
        with Image.open(path) as image:
            batch = preprocess(image, image_size)[np.newaxis]
        predict_batch(session, batch)
        durations.append((time.perf_counter() - start) * 1000)
    return float(statistics.median(durations))


def run(params: dict[str, Any]) -> dict[str, Any]:
    """Exécute l'étape d'évaluation à partir des paramètres du projet."""
    cfg = params["evaluate"]
    champion = json.loads(
        (Path(params["train"]["output_dir"]) / CHAMPION_INFO).read_text(encoding="utf-8")
    )
    images_dir = Path(params["prepare"]["output_dir"])
    image_size = champion["image_size"]
    # Seuil choisi à l'entraînement (calibré sur la validation), sinon celui des paramètres.
    threshold = champion.get("threshold", cfg["threshold"])
    reports_dir = Path(cfg["reports_dir"])

    session = load_session(champion["onnx_path"])
    y_true, y_prob = evaluate_split(session, images_dir, "test", image_size, cfg["batch_size"])
    metrics = compute_metrics(y_true, y_prob, threshold)

    test_rows = read_manifest(images_dir, "test")[: cfg["latency_samples"]]
    metrics["latency_ms"] = measure_latency_ms(
        session, [images_dir / row["path"] for row in test_rows], image_size
    )
    targets = check_targets(metrics, cfg["targets"])
    promoted = all(targets.values())

    plots = save_evaluation_plots(
        y_true, y_prob, threshold, reports_dir / "plots", f"test — {champion['model']}"
    )
    report = {
        "model": champion["model"],
        "test_size": int(len(y_true)),
        "threshold": threshold,
        **metrics,
        "targets_met": targets,
        "promoted_to_production": promoted,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    configure_mlflow(params["mlflow"])
    with mlflow.start_run(run_id=champion["run_id"]):
        mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})
        mlflow.set_tag("targets_met", str(promoted).lower())
        for plot in plots:
            mlflow.log_artifact(str(plot), artifact_path="test")
    if promoted and champion.get("registered_version"):
        MlflowClient().set_registered_model_alias(
            champion["registered_model"], PRODUCTION_ALIAS, champion["registered_version"]
        )

    status = "promu en production" if promoted else "non promu (objectifs non atteints)"
    print(f"Test {champion['model']} : {metrics} -> {status}")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml", help="Fichier de paramètres")
    args = parser.parse_args(argv)
    protect_console()
    run(load_params(args.params))


if __name__ == "__main__":
    main()
