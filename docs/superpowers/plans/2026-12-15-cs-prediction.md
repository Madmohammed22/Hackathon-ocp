# Cs Prediction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A tested Python package that cleans the two OCP Excel files, studies which elements and interactions matter, compares Cs models honestly over time, and predicts Cs with an interval for a given monthly pulp profile.

**Architecture:** A one-way pipeline: load → clean → monthly features → models → rolling evaluation → studies → report and prediction. Every model has the same `fit` / `predict` interface, so the evaluation code treats baselines and challengers alike. Axis 01 and Axis 02 never mix.

**Tech Stack:** Python 3.9+, pandas, numpy, scipy, scikit-learn, openpyxl, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-cs-prediction-analysis.md`

## Global Constraints

- Excel files are read-only and never committed. Their folder comes from env var `OCP_DATA_DIR`, default `~/Downloads`.
- 2026 Cs is excluded from the main results (`include_2026=False`) and shown in a separate "with 2026" table.
- Calendar-month matching only: no lag, no mixing memory.
- Extremes are flagged, never removed automatically.
- Every comparison uses the same rows for every model.
- For test month `m`, everything learned (scaling, client means, λ, γ, interval width, feature selection) uses months `< m` only.
- Cs is never copied onto daily rows; chemistry and Cs are never interpolated.
- Element names stay anonymized in code and outputs; likely identities appear only as "to confirm".
- Random seeds fixed to 0.
- Tests needing the Excel files use the marker `realdata` and skip if the files are absent.

## Review Focus

1. A pulp profile with a missing element → predict using the training median, and name the element in a warning. (Task 7)
2. A profile outside the range seen in training → still predict, but warn with the element and the range. (Task 7)
3. An unknown client name → clear `ValueError` listing valid clients. (Task 4)
4. A decimal comma or `"-"` in an Excel cell → parsed as a number, or as missing. (Task 1)
5. A client with no earlier month at the test date (client 3 starts in 2024) → that row is skipped and counted. (Task 5)

## File Structure

| File | Responsibility |
|---|---|
| `cs_model/load.py` | Read Excel, parse dates and numbers, reshape Cs to one row per client-month |
| `cs_model/clean.py` | Cleaning rules 3–9 of the spec, with a log |
| `cs_model/features.py` | Monthly summaries, coverage, join with Cs |
| `cs_model/models.py` | Baselines, Ridge and scikit-learn comparators |
| `cs_model/gp.py` | Aggregate GP |
| `cs_model/evaluate.py` | Rolling evaluation, metrics, intervals |
| `cs_model/studies.py` | Feature comparison, ablation, pair interactions, forward selection |
| `cs_model/report.py`, `cs_model/__main__.py` | The five deliverables, `report` and `predict` commands |

Source keys everywhere: `"A1"`, `"A2_C1"`, `"A2_C2"`, `"A2_C3"`. Months are `pd.Period` with freq `"M"`.

---

### Task 1: Load the Excel files

**Files:** Create `requirements.txt`, `pytest.ini`, `.gitignore`, `cs_model/__init__.py`, `cs_model/load.py`, `tests/conftest.py`, `tests/test_load.py`

**Interfaces (produces):**
- `parse_date(v) -> pd.Timestamp | NaT`
- `to_number(s: pd.Series) -> pd.Series`
- `load_chemistry() -> dict[str, pd.DataFrame]`: element columns + `date`, `month`
- `load_cs() -> pd.DataFrame`: columns `source, client, month, cs`

- [ ] **Step 1: Set up.** Run `git init`, create a virtual environment in `.venv`, and install the Tech Stack packages. `.gitignore` contains `.venv/`, `*.xlsx`, `outputs/`, `__pycache__/`. `conftest.py` provides a `realdata` fixture that skips if either Excel file is absent.

- [ ] **Step 2: Write the failing tests**

```python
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
```

- [ ] **Step 3: Run `pytest tests/test_load.py -v`.** Expected: FAIL, functions not defined.
- [ ] **Step 4: Implement `load.py`.** Date columns: `Date` (A1), `record_day` (A2). In `KPIs client`, dates are on the second row and clients below. In `CS Spec_Clients`, each year block has a year in column 2, then three rows always in the order client 1, 2, 3; the 2026 block has a header row in between. Do not read `Sheet_01`. `10/09/224` is an explicit one-entry override.
- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: Commit** `feat: load OCP chemistry and Cs`

### Task 2: Clean the data

**Files:** Create `cs_model/clean.py`, `tests/test_clean.py`

**Interfaces:**
- Consumes: the outputs of `load_chemistry()` and `load_cs()`
- Produces: `clean_chemistry(df, source) -> tuple[pd.DataFrame, pd.DataFrame]`; `clean_cs(cs, include_2026=False) -> tuple[pd.DataFrame, pd.DataFrame]`. The second item is a log with columns `rule, source, column, month, value, action` (`action` is `"removed"` or `"flagged"`).

- [ ] **Step 1: Write the failing tests**

```python
E5T, E5R = "Element 5 (total) (%)", "Element 5 (réactif) (%)"

def frame(**cols):
    n = len(next(iter(cols.values())))
    return pd.DataFrame({**cols, "month": pd.Period("2023-01", "M"), "date": pd.Timestamp("2023-01-05")}, index=range(n))

def test_negative_becomes_missing():
    out, log = clean_chemistry(frame(**{"Element 3 (%)": [0.8, -0.7, 0.9]}), "A1")
    assert out["Element 3 (%)"].isna().tolist() == [False, True, False]
    assert (log.rule == "negative").sum() == 1

def test_reactive_above_total_is_flagged_not_removed():
    out, log = clean_chemistry(frame(**{E5T: [7.7, 1.9], E5R: [2.1, 2.5]}), "A2_C1")
    assert out[[E5T, E5R]].notna().all().all()
    assert (log.rule == "reactive_above_total").sum() == 1

def test_extreme_is_flagged_not_removed():
    out, log = clean_chemistry(frame(**{"Element 7 (%)": list(np.linspace(1, 2, 100)) + [500.0]}), "A1")
    assert out["Element 7 (%)"].max() == 500.0
    assert log[log.rule == "extreme"].action.tolist() == ["flagged"]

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
```

- [ ] **Step 2: Run `pytest tests/test_clean.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `clean.py`.** Rule order: negative, reactive > total, extremes. Only negative concentrations and non-positive Cs become missing; everything else is flagged. Robust z = `|x − median| / (1.4826 × MAD)`, limit 8; skip columns with MAD = 0. The 0.3 Cs limit uses the client median and applies to `A1` only.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: clean chemistry and Cs with an audit log`

### Task 3: Build monthly features

**Files:** Create `cs_model/features.py`, `tests/test_features.py`

**Interfaces:**
- Consumes: cleaned frames from Task 2
- Produces:
  - constants `E1 = "Element 1 (%)"`, `E4 = "Element 4 (%)"`, `RATIO = "Element 4 / Element 1"`, `A2_FEATURES` (the 13 of spec section 4), `A1_FEATURES` (the 4 of spec section 4)
  - `STATS = ("median", "mean", "std", "iqr", "q10", "q90")`
  - `monthly(df, cols, stats=("median",)) -> pd.DataFrame`, indexed by month. Median columns keep the element name; others are `"<element>|<stat>"`. Also `n_obs` and `n_days`.
  - `build_table(chem, cs, axis: Literal["A1", "A2"], stats=("median",)) -> pd.DataFrame` with columns `client, month, cs, prev_cs, n_obs, n_days` + features; only rows with Cs and chemistry
  - `build_bags(chem, table) -> list[np.ndarray]`: raw rows per table row, columns in `A2_FEATURES` order

- [ ] **Step 1: Write the failing tests**

```python
def test_monthly_stats():
    d = pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-09", "2023-02-01"])
    df = pd.DataFrame({E1: [50.0, 60.0, 100.0, 7.0], "date": d, "month": d.to_period("M")})
    out = monthly(df, [E1], ("median", "mean", "iqr"))
    jan = out.loc[pd.Period("2023-01", "M")]
    assert jan[E1] == 60 and jan[f"{E1}|mean"] == 70 and jan[f"{E1}|iqr"] == 25
    assert jan.n_obs == 3 and jan.n_days == 2

def test_month_without_chemistry_is_not_invented():
    d = pd.to_datetime(["2023-01-01", "2023-03-01"])
    df = pd.DataFrame({E1: [50.0, 60.0], "date": d, "month": d.to_period("M")})
    assert pd.Period("2023-02", "M") not in monthly(df, [E1]).index

@pytest.mark.realdata
def test_real_table_sizes(clean_data):
    chem, cs = clean_data
    a2, a1 = build_table(chem, cs, "A2"), build_table(chem, cs, "A1")
    assert a2.groupby("client").size().to_dict() == {"Client01_Axe02": 44, "Client02_Axe02": 43, "Client03_Axe02": 24}
    assert len(a1) == 47 and set(a1.client) == {"A1"}
    assert a2.n_obs.min() == 3
```

Add two fixtures to `conftest.py`, both depending on `realdata`: `clean_data` (cleaned chemistry dict, cleaned Cs) and `a2_table` (`build_table(*clean_data, "A2")`). Tasks 5 to 7 use `a2_table`.

- [ ] **Step 2: Run `pytest tests/test_features.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `features.py`.** The ratio is computed per analysis (`E4 / E1`), then summarized. `prev_cs` is the latest valid Cs before the month, even if that month has no chemistry. Axis 01 `cs` = median across clients.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: monthly features and coverage`

### Task 4: Baselines and Ridge

**Files:** Create `cs_model/models.py`, `tests/test_models.py`

**Interfaces (produces):** each class has `fit(table) -> self` and `predict(table) -> np.ndarray`.
- `ClientMean()`, `LastValue()`, `LinearRef()` (client mean + least squares on `E1`, `RATIO`)
- `SklearnCs(features, make_estimator, pooled=True, last_months=None)`: fits any scikit-learn regressor on `cs − client mean`. With `pooled=False`, one model per client, and the client mean alone below 12 training months.
- `RidgeCs(features, pooled=True, last_months=None)`, a `SklearnCs`; after a pooled `fit`: `coef_` (Series, effect on Cs of +1 standard deviation), `client_means_`, `medians_`, `ranges_` (DataFrame `min, max` per feature)

- [ ] **Step 1: Write the failing tests**

```python
@pytest.fixture
def toy():
    rng = np.random.default_rng(0); n = 60
    t = pd.DataFrame({"client": ["a", "b"] * 30, "month": np.repeat(pd.period_range("2020-01", periods=30, freq="M"), 2),
                      E1: rng.normal(57, 1, n), RATIO: rng.normal(.75, .01, n)})
    t["cs"] = np.where(t.client == "a", 5.0, 6.0) + 0.1 * (t[E1] - 57)
    t["prev_cs"] = t.groupby("client").cs.shift(1)
    return t

def test_ridge_learns_client_level_and_slope(toy):
    m = RidgeCs([E1, RATIO]).fit(toy)
    assert np.abs(m.predict(toy) - toy.cs).mean() < 0.02
    assert m.coef_[E1] > 0.05 and abs(m.coef_[RATIO]) < 0.02

def test_ridge_fills_missing_with_training_median(toy):
    m = RidgeCs([E1, RATIO]).fit(toy)
    assert np.isfinite(m.predict(toy.head(1).assign(**{E1: np.nan}))).all()

def test_client_by_client_learns_opposite_slopes(toy):
    toy["cs"] = 5 + np.where(toy.client == "a", 0.1, -0.1) * (toy[E1] - 57)
    m = RidgeCs([E1], pooled=False).fit(toy)
    assert np.abs(m.predict(toy) - toy.cs).mean() < 0.02

def test_last_months_limits_training(toy):
    m = RidgeCs([E1], last_months=6).fit(toy)
    assert m.client_means_["a"] == pytest.approx(toy[(toy.client == "a") & (toy.month >= "2022-01")].cs.mean())

@pytest.mark.parametrize("model", [ClientMean(), LinearRef(), RidgeCs([E1])])
def test_unknown_client(toy, model):
    with pytest.raises(ValueError, match="a, b"):
        model.fit(toy).predict(toy.head(1).assign(client="zzz"))
```

- [ ] **Step 2: Run `pytest tests/test_models.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `models.py`.** Ridge = median imputation → standardization → `RidgeCV(alphas=np.logspace(-2, 4, 25))` on `cs − client mean`. `LastValue` returns `prev_cs`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: baselines and Ridge Cs model`

### Task 5: Rolling evaluation and the GP challenger

**Files:** Create `cs_model/evaluate.py`, `cs_model/gp.py`, `tests/test_evaluate.py`, `tests/test_gp.py`

**Interfaces:**
- Consumes: Task 3 tables and bags, Task 4 models
- Produces:
  - `PERIOD_A = ("2023-07", "2024-06")`, `PERIOD_B = ("2024-07", "2025-12")`
  - `rolling_predict(table, make_model, start, end) -> pd.DataFrame` with `client, month, cs, pred`; `.attrs["skipped"]` = number of rows with no history
  - `scores(pred) -> dict` with `n, mae, bias` and `mae_<client>`
  - `add_intervals(pred, level=0.9, min_history=10) -> pd.DataFrame` adding `lo, hi`
  - `AggregateGP(features)` in `gp.py`, with the same `fit` / `predict`; its tables carry a `bag` column filled from `build_bags`

- [ ] **Step 1: Write the failing tests**

```python
def test_training_never_sees_test_or_future(toy):
    seen = []
    class Spy(ClientMean):
        def fit(self, t): seen.append(t.month.max()); return super().fit(t)
    out = rolling_predict(toy, Spy, "2021-01", "2021-06")
    assert all(s < m for s, m in zip(seen, sorted(out.month.unique())))

def test_client_without_history_is_skipped(toy):
    late = toy[(toy.client == "a") | (toy.month >= "2021-03")]
    out = rolling_predict(late, ClientMean, "2021-03", "2021-04")
    assert out.attrs["skipped"] == 1 and len(out) == 3

def test_intervals_use_only_past_errors():
    p = pd.DataFrame({"client": "a", "month": pd.period_range("2021-01", periods=12, freq="M"), "pred": 5.0, "cs": [5.1] * 11 + [9.0]})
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
```

Move the `toy` fixture from Task 4 into `conftest.py` so both test files can use it. In `test_gp.py`: on 40 synthetic bags whose target is the bag mean of `sin(x)` plus noise of 0.02, train on 30 and check that the MAE on the other 10 is below half that of `ClientMean`; with `realdata`, check period B MAE is `0.050 ± 0.004`.

- [ ] **Step 2: Run `pytest tests/test_evaluate.py tests/test_gp.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `evaluate.py`.** `LastValue` rows with no `prev_cs` are skipped. Interval half-width = the `level` quantile of absolute errors from strictly earlier months, all clients pooled.
- [ ] **Step 4: Implement `gp.py`** using the kernel of spec section 7. Standardize rows on training bags and clip to ±4. Scale the target by its training standard deviation. For each γ in `(0.003, 0.01, 0.03, 0.1)`, maximize the marginal likelihood over the log variances with L-BFGS-B, and keep the best γ. Use Cholesky, not an explicit inverse.
- [ ] **Step 5: Run the tests.** Expected: PASS. If a spec number is not reproduced, stop and report it. Do not widen the tolerance.
- [ ] **Step 6: Commit** `feat: rolling evaluation and aggregate GP`

### Task 6: Element studies

**Files:** Create `cs_model/studies.py`, `tests/test_studies.py`

**Interfaces:**
- Consumes: `rolling_predict`, `scores`, `PERIOD_A`, `PERIOD_B`, `RidgeCs`, `SklearnCs`
- Produces (each returns a DataFrame with one row per item and columns for A and B):
  - `feature_comparison(chem, cs)`: the mappings, pooling, 18-month and model rows of spec section 6
  - `ablation(table, features, periods=(PERIOD_A, PERIOD_B))`: `element, gain_A, gain_B`, where gain = MAE without it − MAE with everything. Removing Element 1 or 4 also removes the ratio.
  - `pair_interactions(table, features, periods=...)`: `a, b, curve_A, inter_A, curve_B, inter_B`, where curve = MAE(linear) − MAE(+ squares) and inter = MAE(+ squares) − MAE(+ product)
  - `forward_selection(table, features, before, max_features=4) -> list[str]`: scored on the last 9 months before `before`, stops when nothing improves

- [ ] **Step 1: Write the failing tests**

```python
@pytest.fixture
def product():
    rng = np.random.default_rng(0); n = 200
    t = pd.DataFrame({"client": ["a", "b"] * 100, "month": np.repeat(pd.period_range("2015-01", periods=100, freq="M"), 2),
                      "x": rng.normal(size=n), "y": rng.normal(size=n), "z": rng.normal(size=n)})
    t["cs"] = 5 + 0.1 * t.x * t.y + 0.1 * t.z
    t["prev_cs"] = t.groupby("client").cs.shift(1)
    return t

P = (("2021-01", "2021-12"), ("2022-01", "2022-12"))

def test_pair_interactions_find_the_product(product):
    out = pair_interactions(product, ["x", "y", "z"], P).set_index(["a", "b"])
    assert out.inter_A.idxmax() == ("x", "y") and out.inter_B.idxmax() == ("x", "y")

def test_ablation_finds_the_useful_element(product):
    out = ablation(product, ["x", "y", "z"], P).set_index("element")
    assert out.gain_A.idxmax() == "z" and out.gain_B.idxmax() == "z"

def test_forward_selection_ignores_the_future(product):
    cut = pd.Period("2021-01", "M")
    changed = product.assign(cs=np.where(product.month >= cut, 99.0, product.cs))
    assert forward_selection(product, ["x", "y", "z"], cut) == forward_selection(changed, ["x", "y", "z"], cut)

@pytest.mark.realdata
def test_element_11_matters_most_in_b(a2_table):
    out = ablation(a2_table, A2_FEATURES).set_index("element")
    assert out.gain_B.idxmax() == "Element 11 (%)"
    assert out.gain_B.max() == pytest.approx(0.0054, abs=0.002)
```

- [ ] **Step 2: Run `pytest tests/test_studies.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `studies.py`.** Squares and products are built from values standardized on the training months of each fold.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: feature comparison, ablation and interaction studies`

### Task 7: Deliverables and prediction command

**Files:** Create `cs_model/report.py`, `cs_model/__main__.py`, `tests/test_cli.py`, `README.md`

**Interfaces:**
- Consumes: everything above
- Produces:
  - `predict_profile(profile: dict[str, float], client: str) -> dict` with keys `cs, lo, hi, warnings`
  - `build_report(out_dir: Path) -> Path`
  - `python -m cs_model report` → `outputs/report.md`, `outputs/model_card.md`, `outputs/cleaning_log.csv`, `outputs/figures/*.png`
  - `python -m cs_model predict --client Client01_Axe02 --profile profile.json`

- [ ] **Step 1: Write the failing tests**

```python
@pytest.fixture
def typical(a2_table):
    return a2_table[a2_table.client == "Client01_Axe02"][A2_FEATURES].median().to_dict()

@pytest.mark.realdata
def test_predict_typical(typical):
    out = predict_profile(typical, "Client01_Axe02")
    assert 5.4 < out["cs"] < 5.9 and out["lo"] < out["cs"] < out["hi"] and out["warnings"] == []

@pytest.mark.realdata
def test_missing_and_out_of_range_warn(typical):
    typical.pop("Element 9 (%)"); typical["Element 11 (%)"] = 50.0
    w = " ".join(predict_profile(typical, "Client01_Axe02")["warnings"])
    assert "Element 9 (%)" in w and "Element 11 (%)" in w and "range" in w and "unusual combination" in w

@pytest.mark.realdata
def test_report(tmp_path):
    text = build_report(tmp_path).read_text()
    for s in ["Dependency Map", "Feature Importance Map", "Target Response Map", "Feasible Composition Map",
              "Period A", "Period B", "With 2026", "coverage", "already inspected", "not proven causes"]:
        assert s in text
    assert (tmp_path / "model_card.md").exists()
```

- [ ] **Step 2: Run `pytest tests/test_cli.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `predict_profile`.** Fit `RidgeCs(A2_FEATURES)` on all Axis 02 months before 2026. Interval width comes from its rolling errors over periods A and B. The ratio is computed from Elements 1 and 4 when not given. "Unusual combination" = Ledoit–Wolf Mahalanobis distance above the 99th percentile of the training rows. Axis 02 clients only.
- [ ] **Step 4: Implement `build_report`.** Sections, in order:
  1. Cleaning log totals and monthly coverage, including the result without months under 10 analyses.
  2. **Dependency Map:** Spearman and shrunk partial correlations per source, with sample counts, and PCA loadings without duplicate columns.
  3. **Model comparison:** MAE and bias in A and B, overall and per client, for the baselines, Ridge and every row of `feature_comparison`, plus the GP. State that period B was already inspected. Add a "With 2026" table (test 2026-01 → 2026-11) with the warning that these may be targets.
  4. **Feature Importance Map:** ablation, Ridge coefficients, forward selection, and interaction gains, showing only pairs with a gain in both periods, or the sentence "no interaction is confirmed".
  5. **Target Response Map:** per axis and element, the sign of the association overall, within the same year and in each half, plus a plot limited to observed values. Include the sentence "associations, not proven causes".
  6. **Feasible Composition Map:** 5–95% range per element and client, and the share of months flagged as unusual.
  7. Axis 01, labelled exploratory: baselines and Ridge on `A1_FEATURES` for 2022-07 → 2023-06 and 2023-07 → 2024-11.
  8. Interval coverage and mean width.
  9. Summary table with the context's columns: element, mapping, internal relation, signed association, validated gain, stability, confidence, candidate action, validation needed.
- [ ] **Step 5: Write `model_card.md` from `build_report`:** input and output contract (spec section 7), training data, scores, limits, allowed use.
- [ ] **Step 6: Run `pytest -v`, then both commands.** Expected: all tests PASS, and the report opens with every table filled.
- [ ] **Step 7: Write `README.md`:** setup, the two commands, where the data goes, and the open questions for OCP (spec section 11).
- [ ] **Step 8: Commit** `feat: deliverables and Cs prediction command`

## Choosing the final model

Ridge on monthly medians stays the main model unless a challenger has a lower MAE in **both** periods A and B. If nothing beats the baselines in both, the report says so.
