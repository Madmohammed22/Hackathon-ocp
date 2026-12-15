import numpy as np
import pandas as pd
import pytest

from cs_model.evaluate import PERIOD_A, PERIOD_B, add_intervals, change_tracking, rolling_predict, scores
from cs_model.features import A2_FEATURES
from cs_model.models import ClientMean, LastValue, LinearRef, RidgeCs


def test_training_never_sees_test_or_future(toy):
    seen = []

    class Spy(ClientMean):
        def fit(self, t):
            seen.append(t.month.max())
            return super().fit(t)

    out = rolling_predict(toy, Spy, "2021-01", "2021-06")
    months = sorted(out.month.unique())
    assert len(seen) == len(months) == 6
    assert all(s < m for s, m in zip(seen, months))


def test_client_without_history_is_skipped(toy):
    late = toy[(toy.client == "a") | (toy.month >= "2021-03")]
    out = rolling_predict(late, ClientMean, "2021-03", "2021-04")
    assert out.attrs["skipped"] == 1 and len(out) == 3


def test_scores():
    p = pd.DataFrame({"client": ["a", "b"], "month": "m", "cs": [5.0, 5.0], "pred": [5.1, 4.7]})
    s = scores(p)
    assert s["n"] == 2 and s["mae"] == pytest.approx(0.2) and s["bias"] == pytest.approx(-0.1)
    assert s["mae_a"] == pytest.approx(0.1) and s["mae_b"] == pytest.approx(0.3)


def test_intervals_use_only_past_errors():
    p = pd.DataFrame({"client": "a", "month": pd.period_range("2021-01", periods=12, freq="M"),
                      "pred": 5.0, "cs": [5.1] * 11 + [9.0]})
    out = add_intervals(p)
    assert out.lo[:10].isna().all()
    assert out.hi.iloc[11] == pytest.approx(5.1)


@pytest.mark.realdata
def test_reproduces_spec(a2_table):
    ridge = scores(rolling_predict(a2_table, lambda: RidgeCs(A2_FEATURES), *PERIOD_B))
    ref = scores(rolling_predict(a2_table, LinearRef, *PERIOD_B))
    assert ridge["n"] == 54
    assert ridge["mae"] == pytest.approx(0.0521, abs=0.002)
    assert ref["mae"] == pytest.approx(0.0650, abs=0.002)
    a = scores(rolling_predict(a2_table, lambda: RidgeCs(A2_FEATURES), *PERIOD_A))
    assert a["n"] == 26 and a["mae"] == pytest.approx(0.0330, abs=0.002)
    last = scores(rolling_predict(a2_table, LastValue, *PERIOD_A))
    assert last["mae"] == pytest.approx(0.0312, abs=0.002)


def test_change_tracking_compares_monthly_moves_inside_each_client():
    months = list(pd.period_range("2025-01", periods=4, freq="M"))
    pred = pd.DataFrame({"client": ["a"] * 4 + ["b"] * 4, "month": months * 2,
                         "cs": [1, 2, 1, 3, 9, 8, 9, 7], "pred": [1, 3, 2, 5, 1, 0, 1, -1]})
    out = change_tracking(pred)
    assert out["n"] == 6 and out["same_direction"] == 1.0 and out["spearman"] > 0.9
