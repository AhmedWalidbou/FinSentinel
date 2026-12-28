# 📈 FinSentinel

**A financial sentiment model served with full production monitoring, from fine-tuning to drift alerts.**

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

FinSentinel classifies financial text as bearish, bullish or neutral. The point of the project is what happens after training: every real prediction is measured, and an alert fires when the model starts behaving differently.

![Grafana dashboard](docs/grafana_dashboard.png)

## Architecture

```mermaid
flowchart LR
    DATA[Labelled financial text] --> FT[CamemBERT fine-tuning] --> HF[Hugging Face Hub]
    HF --> API[FastAPI service]
    USER[Client] --> API
    API -- /metrics --> PROM[Prometheus<br/>7 alert rules] --> GRAF[Grafana dashboard]
    API --> PSI[Drift detector<br/>PSI on last 100 predictions] --> PROM
```

## Results

| Measure | Value |
|---|---|
| Accuracy | 0.781 |
| Weighted F1 | 0.776 |
| Drift index after a deliberate shift | **1.39**, for an alert threshold of 0.25 |

**What monitoring revealed.** During validation the model never predicted "bearish", even for "imminent bankruptcy". The accuracy score had hidden it. Two causes are likely: the training data is in English while the test sentences are in French, and some training labels are inconsistent. The [model card](docs/model-card.md) gives the details.

## Quick start

```bash
git clone https://github.com/AhmedWalidbou/FinSentinel.git
cd FinSentinel/docker
docker compose up --build -d
```

| Service | Address |
|---|---|
| API | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (`admin` / `finsentinel2026`, local demo only) |
| MLflow | http://localhost:5000 |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"Shares fall after weak results\"}"
```

To run the code without Docker:

```bash
conda create -n finsentinel python=3.11 -y
conda activate finsentinel
pip install -r requirements.txt
python scripts/generate_traffic.py   # replays the drift scenario against the running API
```

## Documentation

| Document | Content |
|---|---|
| [Model card](docs/model-card.md) | Data, training, metrics, limits |
| [Monitoring](docs/monitoring.md) | Metrics, drift method, validation, findings |

## Project layout

| Path | Content |
|---|---|
| `src/ingestion/`, `src/nlp/` | Data collection and cleaning |
| `src/training/` | Fine-tuning and evaluation |
| `src/api/` | Inference service |
| `src/monitoring/` | Prometheus metrics, drift detection, Streamlit dashboard |
| `configs/`, `docker/` | Prometheus, Grafana, alert rules, Compose stack |

## Next steps

1. Correct the FiQA label mapping and retrain.
2. Evaluate on a labelled French set, with recall per class.
3. Monitor the inputs as well as the predictions.
4. Send alerts through Alertmanager.

## License

[MIT](LICENSE)
