"""Which elements, summaries and interactions help predict Cs, tested on months never seen in training."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

from .evaluate import PERIOD_A, PERIOD_B, rolling_predict, scores
from .features import A2_FEATURES, E1, E4, RATIO, STATS, build_table
from .models import ALPHAS, ClientMean, LastValue, LinearRef, RidgeCs, SklearnCs

PERIODS = (PERIOD_A, PERIOD_B)
MIN_GAIN = 1e-5


def _mae(table, make_model, period) -> float:
    return scores(rolling_predict(table, make_model, *period))["mae"]


def _scaled(*steps):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *steps)


COMPARATORS = {
    "Elastic Net": lambda: _scaled(ElasticNetCV(l1_ratio=[.2, .5, .8], cv=5, n_alphas=30, max_iter=20000)),
    "PLS (2 components)": lambda: _scaled(PLSRegression(2)),
    "Additive splines": lambda: _scaled(
        SplineTransformer(n_knots=3, degree=2, extrapolation="linear"), StandardScaler(), RidgeCV(alphas=ALPHAS)),
    "Gradient boosting": lambda: _scaled(GradientBoostingRegressor(
        n_estimators=100, max_depth=2, learning_rate=.05, subsample=.7, random_state=0)),
    "Random Forest": lambda: _scaled(RandomForestRegressor(300, min_samples_leaf=4, random_state=0)),
}


def feature_comparison(chem: dict, cs: pd.DataFrame) -> pd.DataFrame:
    table = build_table(chem, cs, "A2", STATS)

    def stat(*names):
        return [f if n == "median" else f"{f}|{n}" for n in names for f in A2_FEATURES]

    models = {
        "Last value": LastValue,
        "Client mean": ClientMean,
        "BPL + ratio (reference)": LinearRef,
        "Ridge, median": lambda: RidgeCs(A2_FEATURES),
        "Ridge, mean": lambda: RidgeCs(stat("mean")),
        "Ridge, q10": lambda: RidgeCs(stat("q10")),
        "Ridge, q90": lambda: RidgeCs(stat("q90")),
        "Ridge, median + std": lambda: RidgeCs(stat("median", "std")),
        "Ridge, median + iqr": lambda: RidgeCs(stat("median", "iqr")),
        "Ridge, median, client by client": lambda: RidgeCs(A2_FEATURES, pooled=False),
        "Ridge, median, last 18 months": lambda: RidgeCs(A2_FEATURES, last_months=18),
        **{name: (lambda make=make: SklearnCs(A2_FEATURES, make)) for name, make in COMPARATORS.items()},
    }
    return pd.DataFrame([compare(name, table, make) for name, make in models.items()])


def compare(name: str, table: pd.DataFrame, make_model) -> dict:
    """One row of scores over periods A and B."""
    row = {"name": name}
    for label, period in zip("AB", PERIODS):
        row.update({f"{key}_{label}": value for key, value in
                    scores(rolling_predict(table, make_model, *period)).items()})
    return row


def ablation(table, features, periods=PERIODS) -> pd.DataFrame:
    full = [_mae(table, lambda: RidgeCs(features), p) for p in periods]
    rows = []
    for element in features:
        removed = {element} | ({RATIO} if element in (E1, E4) else set())
        kept = [f for f in features if f not in removed]
        gains = [_mae(table, lambda: RidgeCs(kept), p) - base for p, base in zip(periods, full)]
        rows.append((element, *gains))
    return pd.DataFrame(rows, columns=["element", "gain_A", "gain_B"])


def _squares(x):
    return np.column_stack([x, x ** 2])


def _squares_and_product(x):
    return np.column_stack([x, x ** 2, x[:, 0] * x[:, 1]])


def _expanded(terms):
    return lambda: _scaled(FunctionTransformer(terms), StandardScaler(), RidgeCV(alphas=ALPHAS))


def pair_interactions(table, features, periods=PERIODS) -> pd.DataFrame:
    rows = []
    for a, b in combinations(features, 2):
        row = [a, b]
        for period in periods:
            linear = _mae(table, lambda: RidgeCs([a, b]), period)
            squares = _mae(table, lambda: SklearnCs([a, b], _expanded(_squares)), period)
            product = _mae(table, lambda: SklearnCs([a, b], _expanded(_squares_and_product)), period)
            row += [linear - squares, squares - product]
        rows.append(row)
    return pd.DataFrame(rows, columns=["a", "b", "curve_A", "inter_A", "curve_B", "inter_B"])


def forward_selection(table, features, before, max_features: int = 4) -> list:
    """Add the best element while it beats the client mean, using months before `before` only."""
    past = table[table.month < before]
    recent = (str(pd.Period(before, "M") - 9), str(pd.Period(before, "M") - 1))
    chosen, best = [], _mae(past, ClientMean, recent)
    while len(chosen) < max_features:
        candidates = [f for f in features if f not in chosen]
        if not candidates:
            break
        mae, element = min((_mae(past, lambda: RidgeCs(chosen + [f]), recent), f) for f in candidates)
        if mae >= best - MIN_GAIN:
            break
        chosen, best = chosen + [element], mae
    return chosen
