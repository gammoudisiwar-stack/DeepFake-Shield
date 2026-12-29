"""Tests des modèles, de l'entraînement, de l'évaluation et du suivi MLflow."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import mlflow
import numpy as np
import pytest
import torch
import yaml
from mlflow import MlflowClient
from PIL import Image

from deepfake_shield.data.prepare import run as run_prepare
from deepfake_shield.models import evaluate, train
from deepfake_shield.models.architectures import MODEL_NAMES, build_model
from deepfake_shield.models.dataset import FaceDataset, preprocess
from deepfake_shield.models.metrics import check_targets, compute_metrics, sigmoid
from tests.conftest import make_image

TARGETS = {
    "min_f1": 0.9,
    "min_roc_auc": 0.95,
    "min_recall": 0.9,
    "max_false_positive_rate": 0.05,
    "max_latency_ms": 200,
}


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_build_model_outputs_one_logit(name: str) -> None:
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 64, 64))
    assert output.shape == (2, 1)


def test_build_model_unknown_name() -> None:
    with pytest.raises(ValueError, match="Modèle inconnu"):
        build_model("resnet")


def test_preprocess_shape_and_normalisation() -> None:
    array = preprocess(make_image(1, size=50).convert("L"), 32)
    assert array.shape == (3, 32, 32)
    assert array.dtype == np.float32
    assert -3 < array.mean() < 3


def test_compute_metrics_perfect_and_inverted() -> None:
    y_true = np.array([0, 0, 1, 1])
    perfect = compute_metrics(y_true, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert perfect["f1"] == 1.0
    assert perfect["roc_auc"] == 1.0
    assert perfect["false_positive_rate"] == 0.0
    inverted = compute_metrics(y_true, np.array([0.9, 0.8, 0.2, 0.1]), 0.5)
    assert inverted["recall"] == 0.0
    assert inverted["false_positive_rate"] == 1.0


def test_compute_metrics_single_class() -> None:
    metrics = compute_metrics(np.array([1, 1]), np.array([0.7, 0.4]), 0.5)
    assert np.isnan(metrics["roc_auc"])
    assert metrics["recall"] == 0.5


def test_check_targets() -> None:
    good = {"f1": 0.95, "roc_auc": 0.99, "recall": 0.93, "false_positive_rate": 0.02}
    assert all(check_targets({**good, "latency_ms": 20}, TARGETS).values())
    checks = check_targets({**good, "false_positive_rate": 0.05, "latency_ms": 250}, TARGETS)
    assert checks["false_positive_rate"] is False
    assert checks["latency_ms"] is False


def test_sigmoid() -> None:
    assert sigmoid(np.array([0.0]))[0] == pytest.approx(0.5)


@pytest.fixture
def pipeline_params(
    params_factory: Callable[..., dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict:
    """Paramètres complets, avec MLflow isolé dans le dossier temporaire."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    params = params_factory(per_class={"train": 4, "valid": 2, "test": 2})
    params["train"] = {
        "models": ["cnn"],
        "pretrained": False,
        "epochs": 2,
        "batch_size": 4,
        "learning_rate": 0.001,
        "seed": 0,
        "num_workers": 0,
        "max_train_batches": None,
        "output_dir": str(tmp_path / "models"),
    }
    params["evaluate"] = {
        "threshold": 0.5,
        "batch_size": 3,
        "latency_samples": 3,
        "reports_dir": str(tmp_path / "reports"),
        "targets": TARGETS,
    }
    params["mlflow"] = {
        "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        "experiment": "test-experiment",
        "registered_model": "test-detector",
    }
    run_prepare(params)
    yield params
    mlflow.set_tracking_uri(None)


def test_face_dataset(pipeline_params: dict) -> None:
    dataset = FaceDataset(pipeline_params["prepare"]["output_dir"], "train", 32, augment=True)
    image, label = dataset[0]
    assert len(dataset) == 8
    assert image.shape == (3, 32, 32)
    assert label.item() in (0.0, 1.0)
    with pytest.raises(ValueError, match="Aucune image"):
        FaceDataset(pipeline_params["prepare"]["output_dir"], "absent", 32)


def test_train_then_evaluate(pipeline_params: dict, tmp_path: Path) -> None:
    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(pipeline_params))

    train.main(["--params", str(params_path)])

    models_dir = Path(pipeline_params["train"]["output_dir"])
    champion = json.loads((models_dir / train.CHAMPION_INFO).read_text(encoding="utf-8"))
    assert champion["model"] == "cnn"
    assert champion["registered_version"] == "1"
    assert (models_dir / "champion.onnx").exists()
    comparison = json.loads((tmp_path / "reports" / "train_metrics.json").read_text())
    assert set(comparison) == {"cnn"}

    # Le modèle ONNX donne les mêmes prédictions que le modèle PyTorch.
    model = build_model("cnn", pretrained=False)
    model.load_state_dict(torch.load(champion["weights_path"], weights_only=True))
    model.eval()
    with Image.open(next((tmp_path / "out" / "processed" / "test").rglob("*.jpg"))) as image:
        batch = preprocess(image, 32)[np.newaxis]
    with torch.no_grad():
        expected = sigmoid(model(torch.from_numpy(batch)).numpy().reshape(-1))
    session = evaluate.load_session(models_dir / "champion.onnx")
    np.testing.assert_allclose(evaluate.predict_batch(session, batch), expected, atol=1e-4)

    evaluate.main(["--params", str(params_path)])

    report = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert report["test_size"] == 4
    assert {"f1", "roc_auc", "recall", "false_positive_rate", "latency_ms"} <= set(report)
    assert (tmp_path / "reports" / "plots" / "confusion_matrix.png").exists()

    client = MlflowClient()
    version = client.get_model_version_by_alias("test-detector", "candidate")
    assert str(version.version) == "1"
    run = client.get_run(champion["run_id"])
    assert "test_f1" in run.data.metrics
    assert run.data.params["model"] == "cnn"
    aliases = client.get_registered_model("test-detector").aliases
    assert ("production" in aliases) == report["promoted_to_production"]


def test_evaluate_promotes_when_targets_met(
    pipeline_params: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    train.run(pipeline_params)
    monkeypatch.setattr(
        evaluate,
        "check_targets",
        lambda metrics, targets: {name: True for name in ("f1", "roc_auc")},
    )
    report = evaluate.run(pipeline_params)
    assert report["promoted_to_production"] is True
    version = MlflowClient().get_model_version_by_alias("test-detector", "production")
    assert str(version.version) == "1"


def test_calibrate_threshold_limits_false_positives() -> None:
    y_true = np.array([0] * 100 + [1] * 10)
    y_prob = np.concatenate([np.linspace(0, 0.99, 100), np.full(10, 0.999)])
    threshold = train.calibrate_threshold(y_true, y_prob, 0.05)
    metrics = compute_metrics(y_true, y_prob, threshold)
    assert metrics["false_positive_rate"] == pytest.approx(0.05)
    assert metrics["recall"] == 1.0
