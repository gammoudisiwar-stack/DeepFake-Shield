# DeepFake Shield AI

[![CI](https://github.com/HadilMhadhbi/mlops-Deeplearning-project-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/HadilMhadhbi/mlops-Deeplearning-project-2026/actions/workflows/ci.yml)

Plateforme MLOps de bout en bout pour détecter automatiquement les images de visages deepfake : données versionnées, expériences tracées, modèle servi par une API, surveillé en production et réentraîné automatiquement en cas de dérive.

## Équipe

| Membre | Rôle |
|---|---|
| **Hadil Mhadhbi** | Lead Data, DVC & Modeling : données, features, pipeline DVC, modèles deep learning, MLflow |
| **Siwar Gammoudi** | Lead Serving, CI/CD & Observabilité : FastAPI, Docker, GitHub Actions + CML, Prefect, dérive, Prometheus |

**Encadrant :** M. Haythem Ghazouani — Module MLOps & Industrialisation de l'IA 2026/2027

## Objectif

Les visages générés par IA sont devenus impossibles à distinguer à l'œil nu et servent à la fraude à l'identité, au contournement du KYC et à la désinformation.
DeepFake Shield AI classe chaque image comme **réelle** ou **fake** pour bloquer ou signaler les images suspectes avant leur publication ou leur validation.

| Objectif | Cible |
|---|---|
| Deepfakes détectés (rappel) | ≥ 90 % |
| Faux positifs | < 5 % |
| F1-score / ROC-AUC | ≥ 0.90 / ≥ 0.95 |
| Latence d'inférence | < 200 ms par image |

Le cadrage complet se trouve dans [SYNOPSIS.md](SYNOPSIS.md).

## Résultats

<!-- RESULTATS -->
Données : 28 000 images équilibrées (20 000 train, 4 000 validation, 4 000 test).

**Comparaison des modèles** (validation, seuil 0,5)

| Modèle | Accuracy | Rappel | F1 | ROC-AUC | Faux positifs |
|---|---|---|---|---|---|
| CNN de base | 66,1 % | 74,6 % | 0,688 | 0,727 | 42,4 % |
| **MobileNetV2** (champion) | 95,8 % | 95,9 % | 0,958 | 0,991 | 4,2 % |
| EfficientNet-B0 | 95,7 % | 96,1 % | 0,957 | 0,990 | 4,8 % |

**Champion sur le test** (seuil 0,61 calibré sur la validation)

| Mesure | Objectif | Résultat | Atteint |
|---|---|---|---|
| F1 | ≥ 0,90 | 0,934 | oui |
| ROC-AUC | ≥ 0,95 | 0,979 | oui |
| Rappel | ≥ 90 % | 94,8 % | oui |
| Faux positifs | < 5 % | 8,25 % | **non** |
| Latence (CPU) | < 200 ms | 2,4 ms | oui |

L'objectif de faux positifs n'étant pas atteint, le modèle n'est pas promu en production.

![Matrice de confusion](reports/plots/confusion_matrix.png)
![Courbe ROC](reports/plots/roc_curve.png)

**Expériences génératives** ([experiments/](experiments/), Keras 3, moteur PyTorch)

| Expérience | Résultat |
|---|---|
| Autoencodeur (détection d'anomalies) | ROC-AUC 0,395 : ne détecte pas les fakes |
| VAE (détection d'anomalies) | ROC-AUC 0,381 : ne détecte pas les fakes |
| DCGAN contre le champion | 15 % des images générées détectées |

**Renforcement avec l'AE et le VAE** (`python -m experiments.reinforce`, expérience : le champion
n'est pas remplacé)

| Mesure | Avant | Après |
|---|---|---|
| Reconstructions AE / VAE détectées | 25,7 % / 53,7 % | 99,95 % / 99,95 % |
| F1 / faux positifs sur le test | 0,934 / 8,25 % | 0,935 / 7,0 % |
| DCGAN (jamais appris) détecté | 14,6 % | 3,8 % |

Le détecteur apprend les générateurs qu'on lui montre, sans se généraliser à un générateur inconnu.

<!-- /RESULTATS -->

## Architecture

```mermaid
flowchart LR
    subgraph Données
        RAW[(Datasets Kaggle<br/>140k + DeepDetect-2025 + OpenForensics)] --> PREP[prepare<br/>28 000 images 128×128]
        PREP --> FEAT[features<br/>12 variables]
    end
    subgraph Expérimentation
        PREP --> TRAIN[train<br/>CNN · MobileNetV2 · EfficientNet-B0]
        TRAIN --> EVAL[evaluate<br/>test + objectifs]
        TRAIN -. runs .-> MLF[(MLflow Tracking<br/>+ Model Registry)]
        EVAL -. alias production .-> MLF
    end
    subgraph Service
        EVAL --> ONNX[champion.onnx]
        ONNX --> BLUE[api-blue]
        ONNX --> GREEN[api-green]
        NGINX[Nginx] --> BLUE
        NGINX --> GREEN
        GRADIO[Démo Gradio] --> NGINX
    end
    subgraph Monitoring
        FEAT --> DRIFT[Analyse de dérive<br/>KS · χ² · PSI]
        DRIFT --> HTML[Rapport HTML]
        DRIFT --> PROM[Prometheus<br/>alertes]
        DRIFT -- dérive critique --> RETRAIN[Flow Prefect<br/>réentraînement]
        RETRAIN --> PREP
    end
    NGINX -. /metrics .-> PROM
```

| Pilier | Outils |
|---|---|
| 1. Qualité du code | Package `src/deepfake_shield`, typage, docstrings, `flake8`, `black` |
| 2. Données | DVC : pipeline `dvc.yaml`, paramètres `params.yaml`, stockage distant |
| 3. Expérimentation | MLflow Tracking & Model Registry (alias `candidate` / `production`), export ONNX |
| 4. Service | FastAPI + Pydantic, ONNX Runtime, Docker multi-stage non-root, `docker-compose` |
| 5. CI/CD | GitHub Actions : lint, Pytest (couverture ≥ 75 %), build Docker, rapport CML sur PR |
| 6. Orchestration & déploiement | Prefect 3 (flows, tâches avec retries, Work Pool, CRON), Blue/Green avec Nginx |
| 7. Monitoring | KS, χ² et PSI calculés explicitement, rapport HTML, Prometheus + alertes, réentraînement automatique |
| Bonus | Démo Gradio connectée à l'API |

## Démarrage rapide

```bash
git clone https://github.com/HadilMhadhbi/mlops-Deeplearning-project-2026.git
dvc pull
pytest
```

Avant `pytest`, installez les dépendances (Python 3.11) :

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 1. Données et pipeline DVC

Les datasets bruts vont dans `data/raw/` (exclu de Git) ; leurs chemins se règlent dans [params.yaml](params.yaml).

| Dataset | Rôle | Licence |
|---|---|---|
| [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) | Entraînement (FFHQ + StyleGAN) | CC BY-NC-SA 4.0 (FFHQ) |
| [Deepfake and Real Images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) | Production simulée (dérive) | CC BY 4.0 (OpenForensics) |

```bash
dvc repro          # exécute les étapes dont les entrées ont changé
dvc metrics show   # métriques de validation et de test
dvc push           # envoie données et modèles vers le stockage DVC
```

| Étape | Produit |
|---|---|
| `prepare` | `data/processed/` : 28 000 images 128×128 équilibrées (train / valid / test) ; `data/drift/` : 2 000 images de production simulée |
| `features` | `data/features/reference.csv` et `production.csv` : 12 variables par image (8 numériques, 4 catégorielles) |
| `train` | Un run MLflow par modèle ; le meilleur F1 de validation devient le champion, exporté en `models/champion.onnx` et enregistré dans le Model Registry (alias `candidate`) |
| `evaluate` | Évalue le champion sur le jeu de test ; `reports/metrics.json` et `reports/plots/` ; alias `production` si tous les objectifs sont atteints |

## 2. Suivi des expériences (MLflow)

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

http://127.0.0.1:5000 : expérience `deepfake-shield` (paramètres, courbes par époque, matrices de confusion, courbes ROC), expérience `deepfake-shield-monitoring` (analyses de dérive) et onglet **Models** → `deepfake-shield-detector`.

## 3. API d'inférence

| Endpoint | Rôle |
|---|---|
| `GET /health` | État du service, modèle et couleur de déploiement |
| `POST /predict` | Analyse d'une image (champ `file`) |
| `POST /predict/batch` | Analyse d'un lot d'images (champ `files`, 16 au maximum) |
| `GET /metrics` | Métriques Prometheus : prédictions, latence, erreurs, probabilités, dérive |
| `GET /docs` | Documentation Swagger interactive |

```bash
uvicorn deepfake_shield.api.app:app --host 127.0.0.1 --port 8000   # sans Docker
curl -F "file=@visage.jpg;type=image/jpeg" http://127.0.0.1:8000/predict
```

```json
{
  "filename": "visage.jpg",
  "label": "fake",
  "is_fake": true,
  "probability_fake": 0.973,
  "threshold": 0.5,
  "action": "bloquer",
  "model_name": "mobilenet_v2"
}
```

Les fichiers sont validés (JPEG, PNG ou WebP ; 5 Mo au maximum ; au moins 32×32 pixels). Sans modèle, l'API démarre en mode dégradé : `/health` le signale et les prédictions renvoient 503.

## 4. Docker et déploiement Blue/Green

L'image ([Dockerfile](Dockerfile)) est construite en deux étapes sur `python:3.11-slim`, s'exécute avec un utilisateur non-root et ne contient ni PyTorch ni MLflow : seulement ONNX Runtime. Le modèle est monté au lancement.

```bash
python deploy/blue_green.py deploy     # déploie models/ sur la couleur inactive puis bascule Nginx
python deploy/blue_green.py status     # couleur active
python deploy/blue_green.py rollback   # retour instantané à la version précédente
docker compose up -d prometheus
```

Le déploiement copie le champion vers la couleur inactive, la redémarre, attend que `/health` confirme le modèle chargé, puis recharge Nginx (`nginx -s reload`) : aucune requête n'est perdue. Si le contrôle de santé échoue, le trafic reste sur l'ancienne version.

| Service | Adresse |
|---|---|
| API (via Nginx) | http://127.0.0.1:8000/docs |
| api-blue / api-green | http://127.0.0.1:8001 / http://127.0.0.1:8002 |
| Prometheus | http://127.0.0.1:9090 (onglet **Alerts**) |

## 5. Surveillance de la dérive et réentraînement

Le scénario du synopsis : la production reçoit des deepfakes d'autres générateurs (OpenForensics), plus compressés et plus flous que les images d'entraînement.

- **Tests** ([drift.py](src/deepfake_shield/monitoring/drift.py)) : Kolmogorov-Smirnov (numériques), χ² (catégorielles) et PSI calculé explicitement : `PSI = Σ (p_prod − p_ref) × ln(p_prod / p_ref)`.
- **Règle** : une variable dérive si p < 0.05 et PSI ≥ 0.1. L'alerte est **critique** si le PSI d'une variable clé (netteté, énergie haute fréquence, niveau de compression) atteint 0.20 ou si au moins 30 % des variables dérivent.
- **Simulateur** ([simulator.py](src/deepfake_shield/monitoring/simulator.py)) : lots mêlant une part `drift_ratio` d'images de production, et dégradation d'images (compression JPEG, flou).
- **Sorties** (`reports/drift/`) : `drift_report.html` (tableau triable, distributions référence / production), `latest.json` (lu par l'API et exposé à Prometheus), `history.csv`.

### Flows Prefect

```bash
python -m pipelines.monitoring_flow     # une analyse, avec réentraînement si dérive critique
```

Pour la planification :

```bash
prefect server start                                    # UI : http://127.0.0.1:4200
prefect work-pool create deepfake-pool --type process
prefect deploy --all                                    # lit prefect.yaml
prefect worker start --pool deepfake-pool
```

| Déploiement | Flow | Déclenchement |
|---|---|---|
| `surveillance-quotidienne` | [monitoring_flow.py](pipelines/monitoring_flow.py) : simulation → KS/χ²/PSI → rapports → MLflow → réentraînement si critique | CRON tous les jours à 6 h |
| `reentrainement-manuel` | [retraining_flow.py](pipelines/retraining_flow.py) : `dvc exp run` en ajoutant des images de production à l'entraînement → `dvc push` → Model Registry | À la demande ou par le flow de surveillance |

Les tâches qui lancent DVC sont réessayées deux fois en cas d'échec.

## 6. Intégration continue

Le workflow [.github/workflows/ci.yml](.github/workflows/ci.yml) s'exécute à chaque push sur `main` et à chaque Pull Request :

1. **Lint + tests** : `flake8`, `black --check`, Pytest avec une couverture minimale de 75 % ;
2. **Docker** : build de l'image et test de démarrage ;
3. **Rapport CML** (Pull Requests) : métriques du champion, comparaison des modèles, matrice de confusion et courbe ROC en commentaire de la PR.

## 7. Démo Gradio

```bash
python -m demo.gradio_app     # http://127.0.0.1:7860 (l'API doit tourner)
```

## Structure du dépôt

```text
.
├── .github/workflows/ci.yml        # CI : lint, tests, Docker, rapport CML
├── data/                           # Données (DVC) : raw/, processed/, drift/, features/
├── deploy/
│   ├── blue_green.py               # Déploiement Blue/Green
│   ├── nginx/                      # Proxy (couleur active : conf.d/upstream.conf)
│   └── prometheus/                 # Collecte et règles d'alerte
├── demo/gradio_app.py              # Interface de démonstration
├── models/                         # Modèles entraînés (DVC) : champion.onnx, champion.json
├── pipelines/                      # Flows Prefect : surveillance et réentraînement
├── reports/                        # Métriques, graphiques, rapports de dérive
├── src/deepfake_shield/
│   ├── data/                       # Inventaire des datasets, étape prepare
│   ├── features/                   # 12 variables par image, étape features
│   ├── models/                     # Architectures, entraînement, évaluation, MLflow
│   ├── monitoring/                 # KS / χ² / PSI, simulateur, rapport HTML
│   ├── api/                        # FastAPI
│   ├── inference.py                # Inférence ONNX (sans PyTorch)
│   └── report.py                   # Rapport CML
├── tests/                          # Tests Pytest
├── dvc.yaml · params.yaml          # Pipeline et paramètres
├── Dockerfile · docker-compose.yml
├── prefect.yaml                    # Déploiements Prefect
└── requirements.txt · requirements-api.txt · pyproject.toml
```

## Avancement

- [x] **Jalon 1 (S2)** : synopsis, dépôt, datasets
- [x] **Jalon 2 (S4)** : pipeline DVC, MLflow Tracking & Model Registry, tests Pytest
- [x] **Jalon 3 (S5)** : FastAPI, Docker, CI GitHub Actions + CML
- [x] **Jalon 4 (S6)** : flows Prefect, détection de dérive, rapport HTML, Prometheus, Blue/Green
- [ ] **Livrable final (S7/S8)** : tag `v1.0-release`, rapport PDF, soutenance

---

*Projet de module MLOps 2026/2027*
