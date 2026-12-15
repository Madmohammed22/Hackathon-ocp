"""Predict the Cs of one Axis 02 client for one monthly pulp profile."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .clean import clean_chemistry, clean_cs
from .evaluate import PERIOD_A, PERIOD_B, add_intervals, rolling_predict
from .features import A2_FEATURES, E1, E4, RATIO, build_table
from .load import load_chemistry, load_cs
from .models import RidgeCs
from .studies import Domain

LEVEL = 0.9
RECENT = 12  # months


def cleaned(include_2026: bool = False):
    chem = {source: clean_chemistry(df, source)[0] for source, df in load_chemistry().items()}
    return chem, clean_cs(load_cs(), include_2026)[0]


@lru_cache(maxsize=1)
def _trained():
    table = build_table(*cleaned(), "A2")
    past = rolling_predict(table, lambda: RidgeCs(A2_FEATURES), PERIOD_A[0], PERIOD_B[1])
    width = (past.pred - past.cs).abs().quantile(LEVEL)
    known = add_intervals(past, LEVEL).dropna(subset=["lo"])
    recent = {}
    for client, g in known.sort_values("month").groupby("client"):
        g = g.tail(RECENT)
        recent[client] = {"months": len(g), "held": int(g.cs.between(g.lo, g.hi).sum()), "gap": float((g.cs - g.pred).mean())}
    return RidgeCs(A2_FEATURES).fit(table), Domain(A2_FEATURES).fit(table), float(width), recent


def predict_profile(profile: dict, client: str) -> dict:
    """Return cs, lo, hi (90% interval), warnings, and `recent`: how the model did on this client's last months
    (months, held = months inside their interval, gap = mean of actual minus predicted)."""
    if not isinstance(profile, dict):
        raise ValueError("The profile must be a JSON object: element name -> value")
    unknown = sorted(set(profile) - set(A2_FEATURES))
    values = {f: _number(f, profile.get(f)) for f in A2_FEATURES}
    if np.isnan(values[RATIO]) and values[E1]:
        values[RATIO] = values[E4] / values[E1]
    if all(np.isnan(v) for v in values.values()):
        raise ValueError(f"The profile has no known element. Expected names: {', '.join(A2_FEATURES)}")

    model, domain, width, recent = _trained()
    row = pd.DataFrame([{**values, "client": client}])
    cs = float(model.predict(row)[0])

    warnings = [f"{name}: not an element the model knows, ignored" for name in unknown]
    for f, value in values.items():
        low, high = model.client_ranges_.loc[client, f]
        if np.isnan(value):
            warnings.append(f"{f}: missing, replaced by the training median {model.medians_[f]:.3g}")
        elif not low <= value <= high:
            warnings.append(f"{f}: {value:.3g} is outside the range seen for {client}, {low:.3g} to {high:.3g}")
    if domain.unusual(row)[0]:
        warnings.append("unusual combination of elements compared with the training months")
    return {"cs": cs, "lo": cs - width, "hi": cs + width, "recent": recent[client], "warnings": warnings}


def _number(name: str, value) -> float:
    if value is None:
        return np.nan
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: {value!r} is not a number") from None
    if number <= 0 or np.isinf(number):
        raise ValueError(f"{name}: {value!r} must be a positive, finite number")
    return number
