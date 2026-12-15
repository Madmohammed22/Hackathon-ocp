"""Cleaning rules. Only impossible values are removed; unusual ones are flagged."""
import pandas as pd

from .load import element_columns

Z_LIMIT = 8
A1_CS_LIMIT = 0.3
FIRST_SUSPECT_MONTH = pd.Period("2026-01", "M")  # 2026 Cs may be targets, not measurements
LOG_COLUMNS = ["rule", "source", "column", "month", "value", "action"]


def _entries(rule, source, column, months, values, action) -> pd.DataFrame:
    return pd.DataFrame({"rule": rule, "source": source, "column": column,
                         "month": months.to_numpy(), "value": values.to_numpy(), "action": action},
                        columns=LOG_COLUMNS)


def _join(parts) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LOG_COLUMNS)


def clean_chemistry(df: pd.DataFrame, source: str):
    out, log = df.copy(), []

    def note(rule, col, mask, action):
        log.append(_entries(rule, source, col, df.loc[mask, "month"], df.loc[mask, col], action))

    cols = element_columns(df)
    for col in cols:
        negative = df[col] < 0
        note("negative", col, negative, "removed")
        out[col] = df[col].mask(negative)

    total, reactive = "Element 5 (total) (%)", "Element 5 (réactif) (%)"
    if total in cols and reactive in cols:
        note("reactive_above_total", reactive, out[reactive] > out[total], "flagged")

    for col in cols:
        distance = (out[col] - out[col].median()).abs()
        mad = 1.4826 * distance.median()
        if mad > 0:
            note("extreme", col, distance / mad > Z_LIMIT, "flagged")
    return out, _join(log)


def clean_cs(cs: pd.DataFrame, include_2026: bool = False):
    out, log = cs.copy(), []

    def note(rule, mask, action):
        for source, g in cs[mask].groupby("source"):
            log.append(_entries(rule, source, "cs", g.month, g.cs, action))

    bad = out.cs <= 0
    note("non_positive", bad, "removed")
    out["cs"] = out.cs.mask(bad)

    typical = out.groupby("client").cs.transform("median")
    note("a1_outlier", (out.source == "A1") & ((out.cs - typical).abs() > A1_CS_LIMIT), "flagged")

    if not include_2026:
        late = out.month >= FIRST_SUSPECT_MONTH
        note("suspected_target_2026", late & out.cs.notna(), "removed")
        out = out[~late]
    return out.reset_index(drop=True), _join(log)
