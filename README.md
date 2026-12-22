# ml-model-serving-mlops

[![CI](https://github.com/Brahimi-Hachem/ml-model-serving-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Brahimi-Hachem/ml-model-serving-mlops/actions)

A fraud classifier trained with MLflow tracking, served by FastAPI in Docker, tested and built by GitHub Actions.

**Status: v1, work in progress. Not deployed (no live URL).** The Docker image is built in CI, and I ran it locally on 2026-12-14 (see "Container run").

## Why this repo
Most of my models used to stop at the notebook. I built this repo to show the part that comes after: a model that is tracked, versioned, served behind a validated API, tested and containerised, so anyone can rerun it and get the same result. The hardest parts were MLflow and Docker. MLflow 3 no longer accepts the plain local file store, so I moved tracking to SQLite, and its default safe model format rejected scikit-learn's histogram trees. Getting the same model to load the same way on my machine, in CI and in a container took more care than training it. In production, the first things I would add are monitoring (log inputs and compare their distribution to the training data) and automatic retraining when that drift crosses a threshold.

## Data
Reuses the dataset of [fraud-detection-cost-threshold](https://github.com/Brahimi-Hachem/fraud-detection-cost-threshold): Credit Card Fraud Detection (ULB; Dal Pozzolo et al., 2015), OpenML 1597, 284,807 rows, 492 frauds. Licence: DbCL 1.0 per a secondary source, not confirmed on Kaggle; see `data/README.md`. Not committed; `data/download_data.py` fetches it and checks a SHA-256.

## What v1 does
- `mlops_serving.train`: time-based 80/20 split, `HistGradientBoostingClassifier`; logs params, metrics (PR-AUC, ROC-AUC, precision/recall at a fixed 0.5 threshold) and the model to MLflow; registers it as `fraud-classifier` with alias `champion`; also saves a portable copy to `artifacts/model`.
- `mlops_serving.api`: `GET /health`, `POST /predict` (30 features, Pydantic-validated: all fields required, no extras, finite numbers, `Time` >= 0, `Amount` from 0 to 50000). Loads from the MLflow registry or from a path (`MODEL_URI`).
- 10 pytest tests on a tiny synthetic model (no real dataset needed in CI).
- CI: `ruff check`, `pytest`, then `docker build`.

## Results
One local run on the real data (time split, last 20% of transactions), threshold 0.5:
PR-AUC 0.512, ROC-AUC 0.822, precision 0.500, recall 0.707. Single run, no tuning, no cost-based threshold (that is the topic of fraud-detection-cost-threshold). These are not claims about production quality.

## How to run
```powershell
./tasks.ps1 setup
./tasks.ps1 test
./tasks.ps1 download      # fetch data into data/raw/
./tasks.ps1 train         # logs to ./mlflow.db, writes artifacts/model
./tasks.ps1 ui            # MLflow UI on http://localhost:5000
./tasks.ps1 serve         # API on http://localhost:8000 (docs at /docs)
./tasks.ps1 docker        # build + run the image with the model mounted
```
Example: `curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @txn.json` where `txn.json` has the 30 fields `Time, V1..V28, Amount`.

Config (env): `MODEL_URI` (default `models:/fraud-classifier@champion`; the Docker image uses `/models/model`), `MLFLOW_TRACKING_URI` (default `sqlite:///mlflow.db`), `PREDICT_THRESHOLD` (default 0.5).

Tested locally with `ruff` and `pytest`.

## Container run
Run locally on 2026-12-14 with Docker: `docker build`, then `docker run` with `artifacts/model` mounted at `/models/model`. The inputs below are made up to exercise the API; they are not rows from the dataset, and the outputs say nothing about model quality.

```
$ curl localhost:8011/health
{"status":"ok"}

# 30 fields: Time, V1..V28, Amount. Values chosen by hand, fraud-like pattern.
$ curl -X POST localhost:8011/predict -H "Content-Type: application/json" -d @txn.json
{"fraud_probability":1.0,"is_fraud":true,"threshold":0.5}

# Time=406, Amount=25, V1..V28 all 0
$ curl -X POST localhost:8011/predict -H "Content-Type: application/json" -d @txn_zero.json
{"fraud_probability":0.0006648038805889609,"is_fraud":false,"threshold":0.5}
```

## MLflow UI
MLflow tracking (`./tasks.ps1 ui`):

![MLflow runs](figures/mlflow-runs.png)

![MLflow run detail: metrics and parameters](figures/mlflow-run-detail.png)

## Drift: what v1 does not do
v1 does not detect drift. It does not even record the inputs it receives. Next step: log each request's features (sampled) and compare their distributions with the training set (e.g. PSI or a KS test per feature), then alert when a threshold is crossed. Label delay for fraud makes input drift the first signal available.

## Project structure
```
src/mlops_serving/   features, train, api
tests/               pytest (synthetic fixtures)
data/                download script + licence notes (raw data git-ignored)
Dockerfile           API image; model is mounted, not baked in
.github/workflows/   CI: lint, test, docker build
```

## Limits
- The container was run once on a local machine (see "Container run"); it is not deployed anywhere.
- Model is serialised with cloudpickle (MLflow's default skops format rejects scikit-learn's histogram trees). Only load models you trained yourself.
- Registry is a local SQLite store, single user, no auth. MLflow 3 no longer allows the plain `./mlruns` file store by default, so SQLite is used.
- Registry paths are host-specific, so the container uses the exported copy in `artifacts/model`, not the registry.
- Fixed 0.5 threshold; anonymised PCA features; 2013 data.
- No auth, rate limit or request logging on the API.

## Next steps
Drift monitoring as described above; deploy to a free tier; push the image to a registry from CI.

## Licence
Code: MIT (see LICENSE). Data: see Data section, licensed separately.

## Built with AI assistance
Built with AI assistance for scaffolding and review; data choices, analysis and write-up are mine.
