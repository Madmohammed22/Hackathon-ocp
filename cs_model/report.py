"""Write the report, the model card, the cleaning log and the figures."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import figures
from .clean import clean_chemistry, clean_cs
from .evaluate import PERIOD_A, PERIOD_B, add_intervals, change_tracking, rolling_predict, scores
from .features import A1_FEATURES, A2_FEATURES, E1, RATIO, build_bags, build_table
from .gp import AggregateGP
from .load import element_columns, load_chemistry, load_cs
from .models import ClientMean, LastValue, LinearRef, RidgeCs
from .predict import predict_profile  # noqa: F401  (public name of this module)
from .studies import Domain, ablation, associations, compare, confirmed_pairs, feature_comparison, forward_selection, pair_interactions

MEANINGFUL = 0.001  # a smaller MAE difference is treated as no difference
MIN_ANALYSES = 10
MAIN = "Ridge, median"
E11 = "Element 11 (%)"
SHIFT = "2025-02"  # client 1's Cs jumped this month and stayed high


def md(df: pd.DataFrame, digits: int = 3) -> str:
    """Markdown table; missing numbers are shown as a dash."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(map(cell, row)) + " |" for row in df.itertuples(index=False)])


def build_report(out_dir) -> Path:
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    raw = load_chemistry()
    cleaned = {source: clean_chemistry(df, source) for source, df in raw.items()}
    chem = {source: pair[0] for source, pair in cleaned.items()}
    cs, cs_log = clean_cs(load_cs())
    log = pd.concat([pair[1] for pair in cleaned.values()] + [cs_log], ignore_index=True)
    log.to_csv(out / "cleaning_log.csv", index=False)

    table, axis1 = build_table(chem, cs, "A2"), build_table(chem, cs, "A1")
    comparison = _comparison(chem, cs, table)
    gains = ablation(table, A2_FEATURES)
    links = {"A2": associations(table, A2_FEATURES), "A1": associations(axis1, A1_FEATURES)}
    pred = add_intervals(rolling_predict(table, lambda: RidgeCs(A2_FEATURES), PERIOD_A[0], PERIOD_B[1]))
    ridge = RidgeCs(A2_FEATURES).fit(table)

    figures.predicted_vs_actual(pred, out / "figures" / "predicted_vs_actual.png")
    figures.coefficients(ridge.coef_, out / "figures" / "coefficients.png")
    figures.responses([_panel(table, E11, "Axis 02"), _panel(axis1, RATIO, "Axis 01")], out / "figures" / "responses.png")

    sections = [
        "# Cs prediction report",
        "Period A = 2023-07 to 2024-06. Period B = 2024-07 to 2025-12. Every month is predicted from earlier "
        "months only. Lower MAE (mean absolute error) is better. Period B was already inspected while the models "
        "were being designed, so it is **not an untouched test**.",
        _verdict(comparison),
        _pulp_check(table, pred),
        _data(log, table),
        _dependency_map(chem),
        _model_section(comparison, load_cs(), chem),
        _timing_section(table, pred),
        _importance_map(table, ridge, gains),
        _response_map(links),
        _composition_map(chem, table),
        _axis1_section(axis1),
        _interval_section(pred),
        _summary(chem, links, gains),
    ]
    path = out / "report.md"
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    (out / "model_card.md").write_text(_model_card(table, comparison, pred), encoding="utf-8")
    return path


def _comparison(chem, cs, table) -> pd.DataFrame:
    with_bags = table.assign(bag=build_bags(chem, table))
    gp = compare("Aggregate GP", with_bags, lambda: AggregateGP(A2_FEATURES))
    return pd.concat([feature_comparison(chem, cs), pd.DataFrame([gp])], ignore_index=True)


def _verdict(comparison) -> str:
    c = comparison.set_index("name")
    better = [name for name in c.index if name != MAIN
              and all(c.loc[MAIN, f"mae_{p}"] - c.loc[name, f"mae_{p}"] > MEANINGFUL for p in "AB")]
    reference, main = c.loc["BPL + ratio (reference)"], c.loc[MAIN]
    lines = [
        "## Result",
        f"- **Main model: Ridge on monthly medians.** MAE {main.mae_A:.3f} in period A and {main.mae_B:.3f} in period B.",
        f"- Reference requested by the brief: {reference.mae_A:.3f} and {reference.mae_B:.3f}.",
        f"- Client mean: {c.loc['Client mean'].mae_A:.3f} and {c.loc['Client mean'].mae_B:.3f}.",
        f"- Better than Ridge by more than {MEANINGFUL} in both periods: {', '.join(better) if better else 'none'}.",
    ]
    if "Last value" in better:
        lines.append("- The last known Cs is the best **forecast**, but it says nothing about the pulp.")
    if not all(min(c.loc["Client mean", f"mae_{p}"], reference[f"mae_{p}"]) - main[f"mae_{p}"] > MEANINGFUL for p in "AB"):
        lines.append("- **Chemistry does not beat the simple references in both periods.** "
                     "The signal is promising but not confirmed.")
    return "\n".join(lines)


def _data(log, table) -> str:
    totals = log.groupby(["rule", "source", "action"]).size().rename("values").reset_index()
    cover = table.groupby("client").agg(months=("month", "size"), first=("month", "min"), last=("month", "max"),
                                        median_analyses=("n_obs", "median"), min_analyses=("n_obs", "min")).reset_index()
    dense = compare("Without these months", table[table.n_obs >= MIN_ANALYSES], lambda: RidgeCs(A2_FEATURES))
    few = table[table.n_obs < MIN_ANALYSES]
    names = ", ".join(f"{r.client} {r.month} ({r.n_obs})" for r in few.itertuples())
    return "\n\n".join([
        "## Data and cleaning", md(totals), "Months usable on Axis 02:", md(cover, 0),
        f"Months with fewer than {MIN_ANALYSES} analyses: {names}. Without them, Ridge MAE is "
        f"{dense['mae_A']:.3f} in A and {dense['mae_B']:.3f} in B."])


def _unique_elements(df) -> list:
    """Measured elements only: no supplied ratio, no repeated unit, at least 65% filled."""
    return [c for c in element_columns(df) if "/ Element" not in c and "mg/kg" not in c
            and c.startswith("Element") and df[c].notna().mean() >= 0.65 and df[c].nunique() > 1]


def _partial(df) -> pd.DataFrame:
    """Shrunk partial rank correlations: links left once the other elements are accounted for."""
    precision = LedoitWolf().fit(StandardScaler().fit_transform(df.rank())).precision_
    scale = np.sqrt(np.diag(precision))
    return pd.DataFrame(-precision / np.outer(scale, scale), df.columns, df.columns)


def _dependency_map(chem) -> str:
    parts = ["## Dependency Map",
             "What moves together, per analysis. These links do not show what causes what."]
    for source, df in chem.items():
        data = df[_unique_elements(df)].dropna()
        spearman, partial = data.corr(method="spearman"), _partial(data)
        pairs = [(a, b, spearman.loc[a, b], partial.loc[a, b])
                 for i, a in enumerate(data.columns) for b in data.columns[i + 1:]]
        strongest = pd.DataFrame(pairs, columns=["element", "with", "Spearman", "partial"])
        strongest = strongest.reindex(strongest.partial.abs().sort_values(ascending=False).index).head(6)
        clipped = data.clip(data.quantile(0.005), data.quantile(0.995), axis=1)
        pca = PCA().fit(StandardScaler().fit_transform(clipped))
        share = pca.explained_variance_ratio_
        loadings = pd.DataFrame(pca.components_[:2].T, columns=["PC1", "PC2"])
        loadings.insert(0, "element", data.columns)
        parts += [f"### {source} ({len(data)} complete analyses)", md(strongest, 2),
                  f"PCA: PC1 {share[0]:.0%}, PC2 {share[1]:.0%}; "
                  f"{int((share.cumsum() < 0.8).sum()) + 1} components for 80% of the variance.", md(loadings, 2)]
    return "\n\n".join(parts)


def _model_section(comparison, cs_raw, chem) -> str:
    clients = [c[:-2] for c in comparison if c.startswith("mae_Client") and c.endswith("_A")]
    overall = comparison[["name", "mae_A", "bias_A", "mae_B", "bias_B"]]
    by_client = comparison[["name"] + [f"{c}_{p}" for p in "AB" for c in clients]]
    by_client = by_client.rename(columns=lambda c: c.replace("mae_", "").replace("_Axe02", ""))

    table = build_table(chem, clean_cs(cs_raw, include_2026=True)[0], "A2")
    table = table.assign(bag=build_bags(chem, table))
    models = {"Last value": LastValue, "Client mean": ClientMean, "BPL + ratio (reference)": LinearRef,
              MAIN: lambda: RidgeCs(A2_FEATURES), "Aggregate GP": lambda: AggregateGP(A2_FEATURES)}
    late = []
    for name, make in models.items():
        s = scores(rolling_predict(table, make, "2026-01", "2026-11"))
        late.append((name, s["n"], s["mae"], s["bias"]))
    return "\n\n".join([
        "## Model comparison",
        f"Period A: {comparison.n_A[0]} client-months. Period B: {comparison.n_B[0]}. Same rows for every model.",
        md(overall, 4), "MAE per client:", md(by_client, 4),
        "![Predicted and actual Cs](figures/predicted_vs_actual.png)",
        "### With 2026",
        "The 2026 values may be **targets rather than measurements**: they sit on a rounded grid. "
        "Do not use this table to choose a model until OCP confirms.",
        md(pd.DataFrame(late, columns=["name", "n", "MAE", "bias"]), 4)])


def _pulp_check(table, pred) -> str:
    """Is the score due to the pulp, or would the date alone do as well?"""
    recent = pred[pred.month >= PERIOD_B[0]]
    ridge, date, mean = (scores(p)["mae"] for p in (
        recent, rolling_predict(table.assign(date=table.month.dt.year * 12 + table.month.dt.month),
                                lambda: RidgeCs(["date"]), *PERIOD_B), rolling_predict(table, ClientMean, *PERIOD_B)))
    moves = change_tracking(recent)
    rows = pd.DataFrame([("Client mean", mean), ("Date only, no chemistry", date), ("Ridge, 13 elements", ridge)],
                        columns=["model", "MAE in period B"])
    return "\n\n".join([
        "## Does the model follow the pulp?",
        "Not shown so far. The same model given **only the date** matches "
        f"{(mean - date) / (mean - ridge):.0%} of the gain over the client mean.", md(rows, 4),
        f"Predicted month-to-month changes do not track the actual ones either: Spearman {moves['spearman']:.2f}, same "
        f"direction {moves['same_direction']:.0%} of the time ({moves['n']} changes in period B). "
        "So using the model to rank pulps is **not validated**."])


def _quarterly(mean, pred) -> pd.DataFrame:
    """MAE per quarter; both predictions hold the same rows."""
    rows = pd.DataFrame({"quarter": pred.month.dt.asfreq("Q"), "Client mean": (mean.pred - mean.cs).abs(),
                         "Ridge": (pred.pred - pred.cs).abs()}).groupby("quarter").mean().reset_index()
    rows["Ridge gain"] = rows["Client mean"] - rows["Ridge"]
    return rows


def _timing_section(table, pred) -> str:
    rows = _quarterly(rolling_predict(table, ClientMean, PERIOD_A[0], PERIOD_B[1]), pred)
    first = rows[rows["Ridge gain"] > MEANINGFUL].quarter.min()
    return "\n\n".join([
        "### When the gain appears",
        f"Ridge first beats the client mean in **{first}**. Client 1's Cs jumped in February 2025 and stayed high, so part "
        "of the gain may come from the model learning that new level through slowly drifting elements, "
        "not from a direct effect of the pulp.", md(rows, 4)])


def _importance_map(table, ridge, gains) -> str:
    coef = ridge.coef_.rename("Cs change for +1 sd within a client").rename_axis("element").reset_index()
    merged = gains.merge(coef, on="element").sort_values("gain_B", ascending=False)
    chosen = {p: forward_selection(table, A2_FEATURES, pd.Period(start, "M"))
              for p, start in (("A", PERIOD_A[0]), ("B", PERIOD_B[0]))}
    picked = "; ".join(f"before period {p}: {', '.join(v) if v else 'nothing beats the client mean'}" for p, v in chosen.items())
    pairs = pair_interactions(table, A2_FEATURES)
    real = confirmed_pairs(pairs, MEANINGFUL)
    verdict = md(real, 4) if len(real) else "**No interaction is confirmed.**"
    return "\n\n".join([
        "## Feature Importance Map",
        "`gain` = how much the error rises when the element is removed. Positive means it helps.",
        md(merged, 4), "![Coefficients](figures/coefficients.png)",
        f"Forward selection, {picked}.",
        f"Interactions: {len(pairs)} pairs tested; a pair counts if its product beats both the squares model "
        f"and the plain linear model by more than {MEANINGFUL} in both periods.", verdict])


def _panel(table, element, axis):
    """Both values as differences from the client's yearly mean, like the same_year correlation."""
    keys = [table.client, table.month.dt.year]
    x, y = (table[c] - table[c].groupby(keys).transform("mean") for c in (element, "cs"))
    return f"{axis}: {element}", x, y, f"{element}, difference from the client's yearly mean"


def _response_map(links) -> str:
    return "\n\n".join([
        "## Target Response Map",
        "Spearman correlation with Cs. Positive: more of the element goes with a higher (worse) Cs. "
        "`same_year` removes slow drift. These are associations, not proven causes.",
        "### Axis 02", md(links["A2"], 2), "### Axis 01 (exploratory)", md(links["A1"], 2),
        "![Observed responses](figures/responses.png)"])


def _composition_map(chem, table) -> str:
    rows = []
    for element in A2_FEATURES:
        by_client = table.groupby("client")[element].quantile([0.05, 0.95]).unstack()
        rows.append({"element": element, **{c.replace("_Axe02", ""): f"{low:.3g} – {high:.3g}"
                                            for c, (low, high) in by_client.iterrows()}})
    all_cs = clean_cs(load_cs(), include_2026=True)[0]
    full = build_table(chem, all_cs, "A2")
    domain = Domain(A2_FEATURES).fit(full[full.month < PERIOD_B[0]])
    recent = full[full.month >= PERIOD_B[0]]
    share = pd.Series(domain.unusual(recent)).groupby(recent.client.to_numpy()).mean()
    flagged = ", ".join(f"{c} {v:.0%}" for c, v in share.items())
    return "\n\n".join([
        "## Feasible Composition Map",
        "Range holding 90% of the monthly medians. This is what was observed, not what the mine can or cannot do.",
        md(pd.DataFrame(rows)),
        f"Months since {PERIOD_B[0]} whose combination of elements is unusual compared with earlier months: {flagged}."])


def _axis1_section(axis1) -> str:
    periods = {"2022-07 to 2023-06": ("2022-07", "2023-06"), "2023-07 to 2024-11": ("2023-07", "2024-11")}
    models = {"Last value": LastValue, "Client mean": ClientMean, "BPL + ratio (reference)": LinearRef,
              "Ridge, 4 elements": lambda: RidgeCs(A1_FEATURES)}
    rows = [{"name": name, **{label: scores(rolling_predict(axis1, make, *p))["mae"] for label, p in periods.items()}}
            for name, make in models.items()]
    return "\n\n".join([
        "## Axis 01 (exploratory)",
        "One series: the median Cs of the 8 clients, because they share one pulp profile. The 4 elements were "
        "chosen on the whole period, so these scores are optimistic.", md(pd.DataFrame(rows), 4)])


def _coverage(pred):
    known = pred.dropna(subset=["lo"])
    inside = known.cs.between(known.lo, known.hi)
    return known, inside


def _interval_section(pred) -> str:
    known, inside = _coverage(pred)
    since = known.month >= SHIFT
    rows = pd.DataFrame([(c, *(f"{inside[(known.client == c) & part].sum()} of {((known.client == c) & part).sum()}"
                               for part in (~since, since))) for c in sorted(known.client.unique())],
                        columns=["client", f"before {SHIFT}", f"since {SHIFT}"])
    return (f"## Interval coverage\n\nThe 90% intervals contained the actual Cs in **{inside.mean():.0%}** of "
            f"{len(known)} client-months. Mean half-width: {((known.hi - known.lo) / 2).mean():.3f}. The average hides "
            f"client 1, whose Cs jumped in {SHIFT}:\n\n{md(rows)}")


def _grade(links, gain) -> tuple:
    """links: overall, same_year, first_half, second_half. gain: error added without the element, None if not measured."""
    overall, same_year, first, second = links
    stable = len(set(np.sign(links))) == 1
    stability = "same sign throughout" if stable else "sign changes"
    if gain is None:
        return stability, "low (exploratory)", "none"
    if stable and min(abs(first), abs(second)) >= 0.1 and abs(same_year) >= 0.3 and gain > MEANINGFUL:
        return stability, "moderate", f"plant trial: {'lower' if overall > 0 else 'raise'}"
    return stability, "low", "none"


def _summary(chem, links, gains) -> str:
    rows = []
    gain = gains.set_index("element")
    for axis, source, label in (("A2", "A2_C1", "02"), ("A1", "A1", "01")):
        data = chem[source]
        data = data[_unique_elements(data)]
        related = data.corr(method="spearman")
        for r in links[axis].itertuples():
            if r.element in related:
                others = related[r.element].drop(r.element)
                partner = f"{others.abs().idxmax()} ({others[others.abs().idxmax()]:+.2f})"
            else:
                partner = "computed from Elements 4 and 1"
            gain_b = gain.gain_B[r.element] if axis == "A2" else None
            stability, confidence, action = _grade([r.overall, r.same_year, r.first_half, r.second_half], gain_b)
            validated = "not measured" if gain_b is None else f"B only ({gain_b:+.4f})" if gain_b > MEANINGFUL else "none"
            rows.append((label, r.element, "monthly median", partner, r.overall, validated,
                         stability, confidence, action,
                         "new measured months; controlled trial"))
    columns = ["axis", "element", "mapping", "strongest internal link", "link with Cs", "gain when tested", "stability",
               "confidence", "candidate action", "validation needed"]
    return ("## Summary by element\n\nActions are hypotheses to test at the plant, not recommendations to apply.\n\n"
            + md(pd.DataFrame(rows, columns=columns), 2))


def _model_card(table, comparison, pred) -> str:
    c = comparison.set_index("name")
    known, inside = _coverage(pred)
    per_client = md(pd.DataFrame([(k[4:-2], c.loc[MAIN, k], c.loc[MAIN, k[:-1] + "B"]) for k in c
                                  if k.startswith("mae_Client") and k.endswith("_A")],
                                 columns=["client", "MAE A", "MAE B"]), 3)
    late = (known.client == "Client01_Axe02") & (known.month >= SHIFT)
    shifted = f"its interval held the actual Cs in {inside[late].sum()} of {late.sum()} months"
    return f"""# Model card: Cs from the pulp profile (Axis 02)

**Model:** Ridge regression on 13 monthly medians, plus each client's mean Cs.

**Trained on:** {len(table)} client-months, {table.month.min()} to {table.month.max()}. 2026 is excluded: it may hold targets.

## Input and output
- **Input:** one monthly profile (13 values) and a client: {', '.join(sorted(table.client.unique()))}.
- A single analysis is accepted only as "a month entirely like this profile".
- **Output:** expected monthly Cs in the Axis 02 unit, a 90% interval, and warnings.
- **Warnings:** missing element, value outside the range seen for that client, unusual combination, unknown name.

Expected names: {', '.join(A2_FEATURES)}

## Scores
MAE {c.loc[MAIN, 'mae_A']:.3f} (2023-07 to 2024-06) and {c.loc[MAIN, 'mae_B']:.3f} (2024-07 to 2025-12).
Reference from the brief: {c.loc['BPL + ratio (reference)', 'mae_A']:.3f} and {c.loc['BPL + ratio (reference)', 'mae_B']:.3f}.
The 90% intervals held the actual value {inside.mean():.0%} of the time on {len(known)} past client-months.

{per_client}

## Limits
- **Ranking pulps is not validated.** With only the date and no chemistry, the same model does almost as well,
  and its month-to-month changes do not track the actual ones.
- Chemistry improves on the client mean only from April 2025, after client 1's Cs jumped in February. Part of the
  gain may be the model following that jump. See "When the gain appears" in the report.
- The last known Cs forecasts better. Do not use this model to forecast next month.
- The links are associations, not proven causes. Plant conditions are not in the data.
- The interval has the same width for every client, although client 1 has been much
  harder to predict since its Cs jumped in February 2025: {shifted}.

## Allowed use
Exploration: choosing questions and plant trials to discuss with OCP.
Not for choosing between pulps, automatic control, contracts, Axis 01, or clients that are not listed above.
"""
