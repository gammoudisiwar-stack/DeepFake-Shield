"""Erreurs du champion par source, au seuil calibré (validation et test).

Lancement : ``python -m experiments.errors_by_source``
"""

import csv
import json
from pathlib import Path
import numpy as np
from deepfake_shield.models.evaluate import evaluate_split, load_session

champion = json.loads(Path("models/champion.json").read_text(encoding="utf-8"))
data = Path("data/processed")
rows = list(csv.DictReader(open(data / "manifest.csv", encoding="utf-8")))
session = load_session(champion["onnx_path"])
out = {"model": champion["model"], "threshold": champion["threshold"]}
for split in ("valid", "test"):
    y, p = evaluate_split(session, data, split, champion["image_size"], 64)
    src = np.array([r["source"] for r in rows if r["split"] == split])
    pred = p >= champion["threshold"]
    out[split] = {
        s: {
            "false_positive_rate": float(pred[(src == s) & (y == 0)].mean()),
            "recall": float(pred[(src == s) & (y == 1)].mean()),
        }
        for s in sorted(set(src))
    }
    out[split]["global"] = {
        "false_positive_rate": float(pred[y == 0].mean()),
        "recall": float(pred[y == 1].mean()),
    }
Path("reports/errors_by_source.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
