[Back to the README](../README.md)

# Module 3: Monitoring

Observability for a model in production: what it predicts, how fast, and whether its behaviour is drifting away from what the training data led us to expect.

## Architecture

Four containers, orchestrated by Docker Compose:

- `finsentinel-api` (8000) - the instrumented API. It owns the model and is the single source of application metrics.
- `finsentinel-prometheus` (9090) - scrapes `/metrics` every 10 seconds, 15-day retention, alert rules loaded from `configs/alert_rules.yml`.
- `finsentinel-grafana` (3000) - datasource and dashboard both provisioned from `configs/grafana/provisioning`, so a fresh stack comes up with a working dashboard and no manual setup.
- `finsentinel-mlflow` (5000) - experiment tracking.

## Design decisions

Metrics are emitted by the API itself, not by a side service. An earlier design ran the monitoring module as a separate container; it exposed metrics derived from hardcoded sample predictions, so Prometheus was scraping numbers that said nothing about real traffic. The monitoring module is now a pure library imported by the API, which calls it on every inference. A monitoring stack that has never been exercised by real requests is an untested hypothesis, not a monitoring stack.

The metric definitions and the PSI computation live in one module. `src/monitoring/prometheus_metrics.py` owns the fourteen metrics and the drift logic; `src/api/main.py` calls into it and exposes the registry. Neither file duplicates the other's responsibility.

A middleware tracks every request, not just predictions. Endpoint, method, status code and in-flight count are recorded for all traffic, `/metrics` excluded to avoid self-observation inflating the counters on each scrape.

PSI is computed on a sliding window of the last 100 predictions, and only above 20 samples. Below that, the index is dominated by sampling noise. The alert threshold is 0.25, the standard reading for significant drift, deliberately left untuned.

## Metrics

| Family | Metrics |
|--------|---------|
| Predictions | total by label and use case, latency histogram, last confidence, confidence summary |
| Sentiment | count and sliding-window ratio per label |
| Model | accuracy, F1, metadata gauge |
| API | requests by endpoint/method/status, errors by type, active requests |
| Drift | PSI score, drift alert flag |

## Validation protocol

`scripts/generate_traffic.py` drives a two-phase scenario against the running stack, so the result is reproducible rather than a one-off manual test.

| Phase | Traffic | Predicted labels | PSI | Alert |
|-------|---------|------------------|-----|-------|
| 1 - mixed baseline | 12 varied financial statements | 10 neutral, 2 bullish | 0.0 (below the 20-sample floor) | 0 |
| 2 - deliberate shift | 10 strongly negative statements | 10 neutral | 1.3904 | 1 |

Phase 1 confirms the noise guard: with 12 samples the index is not computed at all. Phase 2 confirms the detector reacts to a distribution shift, well above the 0.25 threshold.

![Grafana dashboard](grafana_dashboard.png)

## Findings

The drift detector works, and it caught something other than what it was pointed at. PSI is computed on the model's *predictions*, not on its *inputs*. In phase 2 the input distribution shifted violently while the model kept returning the same label, and the index still fired - because uniformity itself is a departure from the expected 16/19/64 split. A genuine input-drift monitor (text length, vocabulary, embedding distance) would measure something different. The distinction matters for anyone reading the dashboard: this panel reports that the model's behaviour has changed, not that the incoming text has.

The model never predicted bearish once. Across the requests sent during this validation - including "collapse of the share price", "imminent bankruptcy", "accounting fraud revealed by auditors" and "default on bond debt" - the negative class was never returned. This is a clear bias toward the majority class of the training set, and it is invisible in the 78 percent accuracy figure. Monitoring surfaced in one afternoon a weakness that offline metrics had hidden since training - which is the argument for the module. The test sentences are French while the training data is English, and part of the training labels are inconsistent: both are likely contributors, and both are described in the [model card](model-card.md).

The error panel was validated by accident. Malformed requests sent during testing were correctly captured and labelled `http_422` by the middleware, which proves the error tracking path works without a fault having to be simulated on purpose.

## Reproducing

```bash
# Bring up the full stack (API, Prometheus, Grafana, MLflow)
cd docker && docker compose up --build -d

# Run the two-phase validation scenario
python scripts/generate_traffic.py

# Grafana: http://localhost:3000 (admin / finsentinel2026)
# Prometheus: http://localhost:9090
```
