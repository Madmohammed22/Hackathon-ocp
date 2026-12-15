import json

import pandas as pd
import pytest

from cs_model.__main__ import main
from cs_model.features import A2_FEATURES, E1, E4, RATIO
from cs_model.report import build_report, predict_profile


@pytest.fixture
def typical(a2_table):
    return a2_table[a2_table.client == "Client01_Axe02"][A2_FEATURES].median().to_dict()


@pytest.mark.realdata
def test_predict_typical(typical):
    out = predict_profile(typical, "Client01_Axe02")
    assert 5.4 < out["cs"] < 5.9 and out["lo"] < out["cs"] < out["hi"] and out["warnings"] == []
    assert 0 < out["coverage"] < 1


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
    assert "Cs" in shown and "past months" in shown
    assert main(["predict", "--client", "nobody", "--profile", str(path)]) == 2
    assert "Client02_Axe02" in capsys.readouterr().err


@pytest.mark.realdata
def test_report(tmp_path):
    text = build_report(tmp_path).read_text(encoding="utf-8")
    for s in ["Dependency Map", "Feature Importance Map", "Target Response Map", "Feasible Composition Map",
              "Period A", "Period B", "With 2026", "coverage", "already inspected", "not proven causes",
              "No interaction is confirmed", "When the gain appears"]:
        assert s in text
    assert (tmp_path / "model_card.md").exists()
    assert len(pd.read_csv(tmp_path / "cleaning_log.csv")) > 140
    assert len(list((tmp_path / "figures").glob("*.png"))) == 3
    assert "nan" not in text
