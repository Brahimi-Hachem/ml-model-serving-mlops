param([Parameter(Position=0)][ValidateSet("setup","lint","test","download","train","serve","ui","docker")][string]$Task = "test")
switch ($Task) {
  "setup"    { py -3.12 -m venv .venv; .\.venv\Scripts\python -m pip install -e ".[dev]" }
  "lint"     { .\.venv\Scripts\ruff check . }
  "test"     { .\.venv\Scripts\ruff check .; .\.venv\Scripts\python -m pytest }
  "download" { .\.venv\Scripts\python data\download_data.py }
  "train"    { .\.venv\Scripts\python -m mlops_serving.train }
  "serve"    { .\.venv\Scripts\python -m uvicorn mlops_serving.api:app_factory --factory --port 8000 }
  "ui"       { .\.venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 }
  "docker"   { docker build -t ml-model-serving-mlops .; docker run --rm -p 8000:8000 -v "${PWD}/artifacts/model:/models/model:ro" ml-model-serving-mlops }
}
