import json

import pandas as pd
import pytest

from cs_model.__main__ import main
from cs_model.features import A2_FEATURES, E1, E4, RATIO
from cs_model.models import RidgeCs
from cs_model.report import _grade, _quarterly, _verdict, build_report, predict_profile


@pytest.fixture
def typical(a2_table):
    return a2_table[a2_table.client == "Client01_Axe02"][A2_FEATURES].median().to_dict()


@pytest.mark.realdata
def test_predict_typical(typical):
    out = predict_profile(typical, "Client01_Axe02")
    assert 5.4 < out["cs"] < 5.9 and out["lo"] < out["cs"] < out["hi"] and out["warnings"] == []


@pytest.mark.realdata
def test_missing_and_out_of_range_warn(typical):
    typical.pop("Element 9 (%)")
    typical["Element 11 (%)"] = 50.0
    w = " ".join(predict_profile(typical, "Client01_Axe02")["warnings"])
    assert "Element 9 (%)" in w and "Element 11 (%)" in w and "range" in w and "unusual combination" in w


@pytest.mark.realdata
def test_ratio_is_computed_when_absent(typical):
    typical[RATIO] = typical[E4] / typical[E1]
    with_ratio = predict_profile(typical, "Client01_Axe02")
    typical.pop(RATIO)
    assert predict_profile(typical, "Client01_Axe02") == with_ratio


@pytest.mark.realdata
def test_misspelled_element_is_reported(typical):
    typical["Elment 11"] = 5.0
    assert "Elment 11" in " ".join(predict_profile(typical, "Client01_Axe02")["warnings"])


@pytest.mark.realdata
def test_profile_without_any_known_element_is_refused(realdata):
    with pytest.raises(ValueError, match="no known element"):
        predict_profile({"foo": 1.0}, "Client01_Axe02")


@pytest.mark.realdata
def test_predict_command(typical, tmp_path, capsys):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(typical))
    assert main(["predict", "--client", "Client01_Axe02", "--profile", str(path)]) == 0
    shown = capsys.readouterr().out
    assert "Cs" in shown and "last 12 months" in shown
    assert main(["predict", "--client", "nobody", "--profile", str(path)]) == 2
    assert "Client02_Axe02" in capsys.readouterr().err


@pytest.mark.realdata
def test_report(tmp_path):
    text = build_report(tmp_path).read_text(encoding="utf-8")
    for s in ["Dependency Map", "Feature Importance Map", "Target Response Map", "Feasible Composition Map",
              "Period A", "Period B", "With 2026", "coverage", "already inspected", "not proven causes",
              "No interaction is confirmed", "When the gain appears",
              "Does the model follow the pulp?", "Date only"]:
        assert s in text
    card = (tmp_path / "model_card.md").read_text(encoding="utf-8")
    assert "Ranking pulps is not validated" in card and "Ranking pulp profiles inside" not in card
    assert len(pd.read_csv(tmp_path / "cleaning_log.csv")) > 140
    assert len(list((tmp_path / "figures").glob("*.png"))) == 3
    assert "nan" not in text


@pytest.mark.realdata
def test_prediction_uses_2025_as_last_training_year_and_the_90_percent_width(typical, a2_table):
    assert str(a2_table.month.max()) == "2025-12"
    out = predict_profile(typical, "Client01_Axe02")
    row = pd.DataFrame([{**typical, "client": "Client01_Axe02"}])
    assert out["cs"] == pytest.approx(RidgeCs(A2_FEATURES).fit(a2_table).predict(row)[0])
    assert out["hi"] - out["cs"] == pytest.approx(0.157, abs=0.001)


@pytest.mark.realdata
def test_recent_record_shows_that_client_1_has_shifted(typical):
    one, two = (predict_profile(typical, f"Client0{i}_Axe02")["recent"] for i in (1, 2))
    assert one["months"] == two["months"] == 12
    assert one["held"] == 2 and one["gap"] > 0.1  # only 2025-01 and 2025-12 were inside
    assert two["held"] == 12 and abs(two["gap"]) < 0.05


@pytest.mark.realdata
def test_pulp_of_another_client_warns(a2_table):
    other = a2_table[a2_table.client == "Client03_Axe02"][A2_FEATURES].median().to_dict()
    warnings = " ".join(predict_profile(other, "Client01_Axe02")["warnings"])
    assert "Element 10 (%)" in warnings and "range seen for Client01_Axe02" in warnings
    assert predict_profile(other, "Client03_Axe02")["warnings"] == []


@pytest.mark.parametrize("content", ["[]", "[1, 2]", "null", "5", '"x"'])
def test_json_that_is_not_an_object_is_refused(content, tmp_path, capsys):
    path = tmp_path / "profile.json"
    path.write_text(content)
    assert main(["predict", "--client", "Client01_Axe02", "--profile", str(path)]) == 2
    assert "JSON object" in capsys.readouterr().err


@pytest.mark.parametrize("value", [-4.9, 0, float("inf")])
def test_impossible_values_are_refused(value):
    with pytest.raises(ValueError, match="Element 1 .*positive"):
        predict_profile({E1: value}, "Client01_Axe02")


def comparison(**mae):
    names = {"last": "Last value", "mean": "Client mean", "ref": "BPL + ratio (reference)", "ridge": "Ridge, median"}
    return pd.DataFrame([{"name": names[k], "mae_A": a, "mae_B": b} for k, (a, b) in mae.items()])


def test_verdict_names_only_models_better_in_both_periods():
    text = _verdict(comparison(last=(0.02, 0.02), mean=(0.05, 0.05), ref=(0.01, 0.05), ridge=(0.03, 0.03)))
    assert "in both periods: Last value." in text and "does not beat the simple references" in text


def test_verdict_when_ridge_wins():
    text = _verdict(comparison(last=(0.05, 0.05), mean=(0.05, 0.05), ref=(0.05, 0.05), ridge=(0.03, 0.03)))
    assert "in both periods: none." in text and "does not beat the simple references" not in text


def test_grade_gives_the_direction_that_lowers_cs():
    up, down = [0.5, 0.4, 0.2, 0.4], [-0.5, -0.4, -0.2, -0.4]
    assert _grade(up, 0.005) == ("same sign throughout", "moderate", "plant trial: lower")
    assert _grade(down, 0.005) == ("same sign throughout", "moderate", "plant trial: raise")


def test_grade_needs_a_measured_gain_and_a_stable_sign():
    assert _grade([0.5, 0.4, 0.2, 0.4], None)[1:] == ("low (exploratory)", "none")
    assert _grade([0.5, 0.4, 0.2, 0.4], 0.0)[1:] == ("low", "none")
    assert _grade([0.5, 0.4, -0.2, 0.4], 0.005) == ("sign changes", "low", "none")


def test_quarterly_gain_is_positive_when_ridge_is_closer():
    months = pd.PeriodIndex(["2025-01", "2025-04"], freq="M")
    actual = {"client": "a", "month": months, "cs": [5.0, 5.0]}
    rows = _quarterly(pd.DataFrame({**actual, "pred": [5.1, 5.3]}), pd.DataFrame({**actual, "pred": [5.1, 5.1]}))
    assert rows["Ridge gain"].round(3).tolist() == [0.0, 0.2]
