import numpy as np
import pandas as pd
import pytest

from cs_model.clean import clean_chemistry, clean_cs
from cs_model.load import load_chemistry, load_cs

E5T, E5R = "Element 5 (total) (%)", "Element 5 (réactif) (%)"


def frame(**cols):
    n = len(next(iter(cols.values())))
    return pd.DataFrame({**cols, "month": pd.Period("2023-01", "M"), "date": pd.Timestamp("2023-01-05")}, index=range(n))


def test_negative_becomes_missing():
    out, log = clean_chemistry(frame(**{"Element 3 (%)": [0.8, -0.7, 0.9]}), "A1")
    assert out["Element 3 (%)"].isna().tolist() == [False, True, False]
    assert (log.rule == "negative").sum() == 1


def test_input_is_not_modified():
    df = frame(**{"Element 3 (%)": [0.8, -0.7, 0.9]})
    clean_chemistry(df, "A1")
    assert df["Element 3 (%)"].tolist() == [0.8, -0.7, 0.9]


def test_reactive_above_total_is_flagged_not_removed():
    out, log = clean_chemistry(frame(**{E5T: [7.7, 1.9], E5R: [2.1, 2.5]}), "A2_C1")
    assert out[[E5T, E5R]].notna().all().all()
    assert (log.rule == "reactive_above_total").sum() == 1


def test_extreme_is_flagged_not_removed():
    out, log = clean_chemistry(frame(**{"Element 7 (%)": list(np.linspace(1, 2, 100)) + [500.0]}), "A1")
    assert out["Element 7 (%)"].max() == 500.0
    assert log[log.rule == "extreme"].action.tolist() == ["flagged"]


def cs_rows(source, values, start="2025-01"):
    months = pd.period_range(start, periods=len(values), freq="M")
    return pd.DataFrame({"source": source, "client": "c", "month": months, "cs": values})


def test_2026_is_dropped_by_default_and_kept_on_request():
    cs = cs_rows("A2_C1", [5.5] * 13)
    assert len(clean_cs(cs)[0]) == 12
    assert len(clean_cs(cs, include_2026=True)[0]) == 13


def test_zero_cs_becomes_missing():
    out, _ = clean_cs(cs_rows("A2_C1", [5.5, 0.0, 5.6]))
    assert out.cs.isna().tolist() == [False, True, False]


def test_cs_outlier_rule_is_for_axis_1_only():
    assert (clean_cs(cs_rows("A1", [2.7, 2.7, 3.5]))[1].rule == "a1_outlier").sum() == 1
    assert (clean_cs(cs_rows("A2_C1", [5.5, 5.5, 6.3]))[1].rule == "a1_outlier").sum() == 0


@pytest.mark.realdata
def test_real_cs(realdata):
    out, log = clean_cs(load_cs())
    assert sorted(log[log.rule == "a1_outlier"].value.round(3)) == [2.378, 3.130, 3.558, 6.756]
    assert set(log[log.rule == "a1_outlier"].action) == {"flagged"}
    assert (log.rule == "non_positive").sum() == 1
    assert out.month.max() < pd.Period("2026-01", "M")


@pytest.mark.realdata
def test_real_negative_count(realdata):
    _, log = clean_chemistry(load_chemistry()["A1"], "A1")
    assert (log.rule == "negative").sum() == 140
