import numpy as np
import pandas as pd
import pytest

from cs_model.evaluate import PERIOD_B, rolling_predict, scores
from cs_model.features import A2_FEATURES, build_bags
from cs_model.gp import AggregateGP
from cs_model.models import ClientMean


def test_gp_learns_a_curve_from_bag_averages():
    rng = np.random.default_rng(0)
    bags = [rng.normal(rng.uniform(-3, 3), 0.3, (20, 1)) for _ in range(40)]
    t = pd.DataFrame({"client": "a", "month": pd.period_range("2020-01", periods=40, freq="M"), "bag": bags})
    t["cs"] = [np.sin(b).mean() + rng.normal(0, 0.02) for b in bags]
    train, test = t[:30], t[30:]
    error = lambda m: np.abs(m.fit(train).predict(test) - test.cs).mean()
    assert error(AggregateGP(["x"])) < error(ClientMean()) / 2


def test_gp_accepts_missing_values():
    rng = np.random.default_rng(0)
    bags = [rng.normal(size=(5, 2)) for _ in range(15)]
    bags[3][0, 1] = np.nan
    t = pd.DataFrame({"client": "a", "bag": bags, "cs": rng.normal(5, 0.1, 15)})
    assert np.isfinite(AggregateGP(["x", "y"]).fit(t).predict(t)).all()


@pytest.mark.realdata
def test_gp_reproduces_spec(clean_data, a2_table):
    table = a2_table.assign(bag=build_bags(clean_data[0], a2_table))
    out = scores(rolling_predict(table, lambda: AggregateGP(A2_FEATURES), *PERIOD_B))
    assert out["mae"] == pytest.approx(0.050, abs=0.004)
