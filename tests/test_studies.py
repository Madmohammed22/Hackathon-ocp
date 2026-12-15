import numpy as np
import pandas as pd
import pytest

from cs_model.features import A2_FEATURES
from cs_model.studies import ablation, feature_comparison, forward_selection, pair_interactions

P = (("2021-01", "2021-12"), ("2022-01", "2022-12"))


@pytest.fixture
def product():
    rng = np.random.default_rng(0)
    n = 200
    t = pd.DataFrame({"client": ["a", "b"] * 100,
                      "month": np.repeat(pd.period_range("2015-01", periods=100, freq="M"), 2),
                      "x": rng.normal(size=n), "y": rng.normal(size=n), "z": rng.normal(size=n)})
    t["cs"] = 5 + 0.1 * t.x * t.y + 0.1 * t.z
    t["prev_cs"] = t.groupby("client").cs.shift(1)
    return t


def test_pair_interactions_find_the_product(product):
    out = pair_interactions(product, ["x", "y", "z"], P).set_index(["a", "b"])
    assert len(out) == 3
    assert out.inter_A.idxmax() == ("x", "y") and out.inter_B.idxmax() == ("x", "y")


def test_ablation_finds_the_useful_element(product):
    out = ablation(product, ["x", "y", "z"], P).set_index("element")
    assert out.gain_A.idxmax() == "z" and out.gain_B.idxmax() == "z"


def test_forward_selection_finds_the_useful_element(product):
    assert forward_selection(product, ["x", "y", "z"], pd.Period("2021-01", "M"))[0] == "z"


def test_forward_selection_ignores_the_future(product):
    cut = pd.Period("2021-01", "M")
    changed = product.assign(cs=np.where(product.month >= cut, 99.0, product.cs))
    assert forward_selection(product, ["x", "y", "z"], cut) == forward_selection(changed, ["x", "y", "z"], cut)


@pytest.mark.realdata
def test_element_11_matters_most_in_b(a2_table):
    out = ablation(a2_table, A2_FEATURES).set_index("element")
    assert out.gain_B.idxmax() == "Element 11 (%)"
    assert out.gain_B.max() == pytest.approx(0.0054, abs=0.002)


@pytest.mark.realdata
def test_feature_comparison_uses_the_same_rows_everywhere(clean_data):
    out = feature_comparison(*clean_data).set_index("name")
    assert set(out.n_A) == {26} and set(out.n_B) == {54}
    assert out.mae_B["Ridge, median"] == pytest.approx(0.0521, abs=0.002)
    assert out.mae_B["Ridge, median + std"] > out.mae_B["Ridge, median"]
