import numpy as np
import pandas as pd
import pytest

from cs_model.clean import clean_chemistry, clean_cs
from cs_model.features import E1, RATIO, build_table
from cs_model.load import data_files, load_chemistry, load_cs


@pytest.fixture(scope="session")
def realdata():
    missing = [p for p in data_files().values() if not p.exists()]
    if missing:
        pytest.skip(f"Excel files not found: {missing}")


@pytest.fixture(scope="session")
def clean_data(realdata):
    chem = {source: clean_chemistry(df, source)[0] for source, df in load_chemistry().items()}
    return chem, clean_cs(load_cs())[0]


@pytest.fixture
def a2_table(clean_data):
    return build_table(*clean_data, "A2")


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 60
    t = pd.DataFrame({"client": ["a", "b"] * 30,
                      "month": np.repeat(pd.period_range("2020-01", periods=30, freq="M"), 2),
                      E1: rng.normal(57, 1, n), RATIO: rng.normal(.75, .01, n)})
    t["cs"] = np.where(t.client == "a", 5.0, 6.0) + 0.1 * (t[E1] - 57)
    t["prev_cs"] = t.groupby("client").cs.shift(1)
    return t
