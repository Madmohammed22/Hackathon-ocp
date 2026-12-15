import pandas as pd
import pytest

from cs_model.load import load_chemistry, load_cs, parse_date, to_number


@pytest.mark.parametrize("raw, want", [
    ("05/10/2023", "2023-10-05"), ("29/032023", "2023-03-29"),
    (" 24/02-2023", "2023-02-24"), ("03/ 11/ 2023", "2023-11-03"),
    ("19-07-2024", "2024-07-19"), (" 10/09/224", "2024-09-10"),
])
def test_parse_date(raw, want):
    assert parse_date(raw) == pd.Timestamp(want)


def test_parse_date_rejects_nonsense():
    assert pd.isna(parse_date("abc")) and pd.isna(parse_date(None))


def test_to_number():
    out = to_number(pd.Series(["1,5", " 2.0 ", "-", None]))
    assert out[:2].tolist() == [1.5, 2.0] and out[2:].isna().all()


@pytest.mark.realdata
def test_real_shapes(realdata):
    chem, cs = load_chemistry(), load_cs()
    assert {k: len(v) for k, v in chem.items()} == {"A1": 2040, "A2_C1": 2388, "A2_C2": 2442, "A2_C3": 1170}
    assert chem["A1"]["date"].notna().all()
    assert not cs.duplicated(["client", "month"]).any()
    row = cs[(cs.client == "Client01_Axe02") & (cs.month == pd.Period("2025-11", "M"))]
    assert row.cs.item() == pytest.approx(5.858695, abs=1e-6)
