"""One row per client and calendar month: chemistry summaries next to Cs."""
import numpy as np
import pandas as pd

E1, E4, RATIO = "Element 1 (%)", "Element 4 (%)", "Element 4 / Element 1"
A2_FEATURES = [
    E1, E4, RATIO, "Element 2 (ppm)", "Element 3 (%)", "Element 5 (total) (%)",
    "Element 5 (réactif) (%)", "Element 6 (%)", "Element 7 (%)", "Element 8 (%)",
    "Element 9 (%)", "Element 10 (%)", "Element 11 (%)",
]
A1_FEATURES = [E1, RATIO, "Element 8 (%)", "Element 3 (%)"]  # chosen on the whole period: exploratory
FEATURES = {"A1": A1_FEATURES, "A2": A2_FEATURES}

_SUMMARIES = {
    "median": lambda g: g.median(),
    "mean": lambda g: g.mean(),
    "std": lambda g: g.std(),
    "iqr": lambda g: g.quantile(0.75) - g.quantile(0.25),
    "q10": lambda g: g.quantile(0.10),
    "q90": lambda g: g.quantile(0.90),
}
STATS = tuple(_SUMMARIES)


def _with_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Same definition of the ratio on both axes: one value per analysis."""
    return df.assign(**{RATIO: df[E4] / df[E1]})


def monthly(df: pd.DataFrame, cols, stats=("median",)) -> pd.DataFrame:
    cols, groups = list(cols), df.groupby("month")
    parts = []
    for stat in stats:
        part = _SUMMARIES[stat](groups[cols])
        parts.append(part if stat == "median" else part.add_suffix(f"|{stat}"))
    out = pd.concat(parts, axis=1)
    out["n_obs"] = groups.size()
    out["n_days"] = groups["date"].agg(lambda d: d.dt.normalize().nunique())
    return out


def build_table(chem: dict, cs: pd.DataFrame, axis: str, stats=("median",)) -> pd.DataFrame:
    parts = []
    for source in sorted(s for s in chem if s.startswith(axis)):
        rows = cs[cs.source == source]
        if axis == "A1":  # one shared pulp profile, so one series: the median client
            client, series = "A1", rows.groupby("month").cs.median()
        else:
            client, series = rows.client.iloc[0], rows.set_index("month").cs
        series = series.dropna().sort_index()
        table = monthly(_with_ratio(chem[source]), FEATURES[axis], stats)
        table = table.join(series.rename("cs"), how="inner")
        table.insert(0, "prev_cs", [_last_before(series, m) for m in table.index])
        table.insert(0, "client", client)
        parts.append(table.rename_axis("month").reset_index())
    return pd.concat(parts, ignore_index=True).sort_values(["month", "client"], ignore_index=True)


def _last_before(series: pd.Series, month) -> float:
    past = series[series.index < month]
    return past.iloc[-1] if len(past) else np.nan


def build_bags(chem: dict, table: pd.DataFrame) -> list:
    """Every analysis of the month for each Axis 02 row, columns in A2_FEATURES order."""
    groups = {}
    for client in table.client.unique():
        source = f"A2_C{int(client[6:8])}"
        groups[client] = dict(list(_with_ratio(chem[source]).groupby("month")[A2_FEATURES]))
    return [groups[r.client][r.month].to_numpy() for r in table.itertuples()]
