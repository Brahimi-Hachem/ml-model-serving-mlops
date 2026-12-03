import numpy as np
import pandas as pd
import pytest

from mlops_serving.features import FEATURES, TARGET


@pytest.fixture(scope="session")
def tiny_df() -> pd.DataFrame:
    """Synthetic frame with the real schema; fraud shifts V1/V2 so a model can learn it."""
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df["Time"] = np.arange(n, dtype=float)
    df["Amount"] = rng.uniform(1, 200, n)
    df[TARGET] = (rng.random(n) < 0.15).astype(int)
    df.loc[df[TARGET] == 1, ["V1", "V2"]] += 3.0
    return df


@pytest.fixture(scope="session")
def tiny_model(tiny_df):
    from mlops_serving.train import fit_model

    return fit_model(tiny_df, {"max_iter": 30, "random_state": 0})


@pytest.fixture
def sample_txn() -> dict:
    row = {f: 0.0 for f in FEATURES}
    row["Amount"] = 25.0
    return row
