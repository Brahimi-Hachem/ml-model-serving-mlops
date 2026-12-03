"""FastAPI service: /health and /predict.

Model source (env MODEL_URI): an MLflow URI such as "models:/fraud-classifier@champion"
(tracking store from MLFLOW_TRACKING_URI, default sqlite:///mlflow.db) or a path to a saved model.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, create_model

from mlops_serving.features import FEATURES

DEFAULT_MODEL_URI = "models:/fraud-classifier@champion"

_fields: dict[str, Any] = {f: (float, Field(allow_inf_nan=False)) for f in FEATURES}
_fields["Time"] = (float, Field(ge=0, allow_inf_nan=False, description="Seconds since first txn"))
_fields["Amount"] = (float, Field(ge=0, allow_inf_nan=False, description="Transaction amount"))
# TODO(CEO): add one validation rule of your own here (e.g. an upper bound on Amount, or a
# cross-field check) and a test for it in tests/test_api.py.
Transaction = create_model("Transaction", __config__=ConfigDict(extra="forbid"), **_fields)


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float


def load_model(uri: str | None = None):
    uri = uri or os.environ.get("MODEL_URI", DEFAULT_MODEL_URI)
    if uri.startswith("models:/"):
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return mlflow.sklearn.load_model(uri)


def create_app(model=None) -> FastAPI:
    """Build the app. Pass a model for tests; otherwise it is loaded at startup."""
    threshold = float(os.environ.get("PREDICT_THRESHOLD", "0.5"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = model if model is not None else load_model()
        yield

    app = FastAPI(title="fraud-serving", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok" if getattr(app.state, "model", None) is not None else "no_model"}

    @app.post("/predict", response_model=Prediction)
    def predict(txn: Transaction) -> Prediction:  # type: ignore[valid-type]
        m = getattr(app.state, "model", None)
        if m is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        frame = pd.DataFrame([txn.model_dump()])[FEATURES]
        p = float(m.predict_proba(frame)[0, 1])
        return Prediction(fraud_probability=p, is_fraud=p >= threshold, threshold=threshold)

    return app


def app_factory() -> FastAPI:
    return create_app()
