import numpy as np
import pandas as pd
import pytest

from cs_model.features import E1, RATIO
from cs_model.models import ClientMean, LastValue, LinearRef, RidgeCs


def test_ridge_learns_client_level_and_slope(toy):
    m = RidgeCs([E1, RATIO]).fit(toy)
    assert np.abs(m.predict(toy) - toy.cs).mean() < 0.02
    assert m.coef_[E1] > 0.05 and abs(m.coef_[RATIO]) < 0.02


def test_ridge_fills_missing_with_training_median(toy):
    m = RidgeCs([E1, RATIO]).fit(toy)
    blank = m.predict(toy.head(1).assign(**{E1: np.nan}))
    median = m.predict(toy.head(1).assign(**{E1: toy[E1].median()}))
    assert blank == pytest.approx(median)


def test_ridge_remembers_training_ranges(toy):
    m = RidgeCs([E1, RATIO]).fit(toy)
    assert m.ranges_.loc[E1, "min"] == toy[E1].min() and m.ranges_.loc[E1, "max"] == toy[E1].max()


def test_client_by_client_learns_opposite_slopes(toy):
    toy["cs"] = 5 + np.where(toy.client == "a", 0.1, -0.1) * (toy[E1] - 57)
    m = RidgeCs([E1], pooled=False).fit(toy)
    assert np.abs(m.predict(toy) - toy.cs).mean() < 0.02


def test_client_by_client_uses_the_mean_when_history_is_short(toy):
    short = toy[(toy.client == "a") | (toy.month >= "2022-01")]
    m = RidgeCs([E1], pooled=False).fit(short)
    b = short[short.client == "b"]
    assert m.predict(b) == pytest.approx(np.full(len(b), b.cs.mean()))


def test_last_months_limits_training(toy):
    m = RidgeCs([E1], last_months=6).fit(toy)
    assert m.client_means_["a"] == pytest.approx(toy[(toy.client == "a") & (toy.month >= "2022-01")].cs.mean())


def test_last_value_is_the_previous_cs(toy):
    assert LastValue().fit(toy).predict(toy.iloc[2:]).tolist() == toy.prev_cs.iloc[2:].tolist()


@pytest.mark.parametrize("model", [ClientMean(), LinearRef(), RidgeCs([E1]), RidgeCs([E1], pooled=False)])
def test_unknown_client(toy, model):
    with pytest.raises(ValueError, match="a, b"):
        model.fit(toy).predict(toy.head(1).assign(client="zzz"))


def test_coefficients_use_the_spread_inside_a_client():
    rng = np.random.default_rng(0)
    x = rng.normal(size=80)
    client = np.repeat(["a", "b"], 40)
    table = pd.DataFrame({"client": client, "month": list(pd.period_range("2020-01", periods=40, freq="M")) * 2,
                          "x": x + np.where(client == "b", 100, 0), "cs": 5 + 0.1 * x})
    model = RidgeCs(["x"]).fit(table)
    slope = model.predict(table.assign(x=table.x + 1))[0] - model.predict(table)[0]
    inside = (table.x - table.groupby("client").x.transform("mean")).std()
    assert model.coef_["x"] == pytest.approx(slope * inside, rel=1e-6)


def test_ranges_are_kept_per_client(toy):
    m = RidgeCs([E1, RATIO]).fit(toy)
    client = toy.client.iloc[0]
    assert m.client_ranges_.loc[client, (E1, "max")] == toy[toy.client == client][E1].max()
