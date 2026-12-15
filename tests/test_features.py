import numpy as np
import pandas as pd
import pytest

from cs_model.features import A2_FEATURES, E1, E4, RATIO, build_bags, build_table, monthly


def analyses(dates, **cols):
    d = pd.to_datetime(dates)
    return pd.DataFrame({**cols, "date": d, "month": d.to_period("M")})


def test_monthly_stats():
    df = analyses(["2023-01-01", "2023-01-01", "2023-01-09", "2023-02-01"], **{E1: [50.0, 60.0, 100.0, 7.0]})
    out = monthly(df, [E1], ("median", "mean", "iqr"))
    jan = out.loc[pd.Period("2023-01", "M")]
    assert jan[E1] == 60 and jan[f"{E1}|mean"] == 70 and jan[f"{E1}|iqr"] == 25
    assert jan.n_obs == 3 and jan.n_days == 2


def test_month_without_chemistry_is_not_invented():
    df = analyses(["2023-01-01", "2023-03-01"], **{E1: [50.0, 60.0]})
    assert pd.Period("2023-02", "M") not in monthly(df, [E1]).index


def test_previous_cs_skips_gaps_and_never_uses_the_same_month():
    other = [c for c in A2_FEATURES if c not in (E1, E4, RATIO)]
    df = analyses(["2023-01-05", "2023-03-05"], **{E1: [50.0, 60.0], E4: [40.0, 45.0], **{c: [1.0, 1.0] for c in other}})
    cs = pd.DataFrame({"source": "A2_C1", "client": "c", "month": pd.period_range("2023-01", periods=3, freq="M"), "cs": [5.1, np.nan, 5.3]})
    out = build_table({"A2_C1": df}, cs, "A2")
    assert out.month.astype(str).tolist() == ["2023-01", "2023-03"]
    assert np.isnan(out.prev_cs[0]) and out.prev_cs[1] == 5.1
    assert out[RATIO].tolist() == [0.8, 0.75]


@pytest.mark.realdata
def test_real_table_sizes(clean_data):
    chem, cs = clean_data
    a2, a1 = build_table(chem, cs, "A2"), build_table(chem, cs, "A1")
    assert a2.groupby("client").size().to_dict() == {"Client01_Axe02": 44, "Client02_Axe02": 43, "Client03_Axe02": 24}
    assert len(a1) == 47 and set(a1.client) == {"A1"}
    assert a2.n_obs.min() == 3


@pytest.mark.realdata
def test_bags_hold_every_analysis_of_the_month(clean_data, a2_table):
    bags = build_bags(clean_data[0], a2_table)
    assert [len(b) for b in bags] == a2_table.n_obs.tolist()
    assert bags[0].shape[1] == 13
