"""Honest evaluation over time: every month is predicted from earlier months only."""
import numpy as np
import pandas as pd

PERIOD_A = ("2023-07", "2024-06")
PERIOD_B = ("2024-07", "2025-12")


def rolling_predict(table: pd.DataFrame, make_model, start: str, end: str) -> pd.DataFrame:
    parts, skipped = [], 0
    for month in pd.period_range(start, end, freq="M"):
        train, test = table[table.month < month], table[table.month == month]
        usable = test[test.client.isin(train.client)]
        skipped += len(test) - len(usable)
        if usable.empty:
            continue
        part = usable[["client", "month", "cs"]].copy()
        part["pred"] = make_model().fit(train).predict(usable)
        parts.append(part)
    columns = ["client", "month", "cs", "pred"]
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    known = out.pred.notna()
    out, skipped = out[known].reset_index(drop=True), skipped + int((~known).sum())
    out.attrs["skipped"] = skipped
    return out


def scores(pred: pd.DataFrame) -> dict:
    error = pred.pred - pred.cs
    by_client = error.abs().groupby(pred.client).mean()
    return {"n": len(pred), "mae": error.abs().mean(), "bias": error.mean(),
            **{f"mae_{client}": value for client, value in by_client.items()}}


def add_intervals(pred: pd.DataFrame, level: float = 0.9, min_history: int = 10) -> pd.DataFrame:
    """Half-width = quantile of the absolute errors of strictly earlier months, all clients."""
    out, error = pred.copy(), (pred.pred - pred.cs).abs()
    width = []
    for month in pred.month:
        past = error[pred.month < month]
        width.append(past.quantile(level) if len(past) >= min_history else np.nan)
    out["lo"], out["hi"] = out.pred - width, out.pred + width
    return out


def change_tracking(pred: pd.DataFrame) -> dict:
    """Do predicted month-to-month moves follow the actual ones, inside each client?"""
    moves = pred.sort_values(["client", "month"]).groupby("client")[["pred", "cs"]].diff().dropna()
    return {"n": len(moves), "spearman": moves.pred.corr(moves.cs, method="spearman"),
            "same_direction": float((np.sign(moves.pred) == np.sign(moves.cs)).mean())}
