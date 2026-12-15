"""Which elements, summaries and interactions help predict Cs, tested on months never seen in training."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

from .evaluate import PERIOD_A, PERIOD_B, rolling_predict, scores
from .features import A2_FEATURES, E1, E4, RATIO, STATS, build_table
from .models import ALPHAS, ClientMean, LastValue, LinearRef, RidgeCs, SklearnCs

PERIODS = (PERIOD_A, PERIOD_B)
MIN_GAIN = 1e-5
FOLDS = 10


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


def confirmed_pairs(pairs, margin: float) -> pd.DataFrame:
    """Pairs whose product beats both the squares model and the plain linear model, in both periods."""
    good = [(pairs[f"inter_{p}"] > margin) & (pairs[f"curve_{p}"] + pairs[f"inter_{p}"] > margin) for p in "AB"]
    return pairs[good[0] & good[1]]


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


def associations(table, features) -> pd.DataFrame:
    """Spearman with Cs. `same_year` removes each client's yearly level; halves split it in time."""
    def center(keys):
        cols = [*features, "cs"]
        return table[cols] - table.groupby(keys)[cols].transform("mean")

    overall, same_year = center(["client"]), center(["client", table.month.dt.year])
    months = sorted(table.month.unique())
    first = table.month < months[len(months) // 2]
    parts = {"overall": overall, "same_year": same_year,
             "first_half": same_year[first], "second_half": same_year[~first]}
    return pd.DataFrame([{"element": f, **{name: part[f].corr(part.cs, method="spearman")
                                          for name, part in parts.items()}} for f in features])


class Domain:
    """Which profiles look like the training months (regularized Mahalanobis distance)."""

    def __init__(self, features, quantile=0.99):
        self.features, self.quantile = list(features), quantile

    def fit(self, table):
        x = table[self.features]
        # The limit comes from rows left out of the fit: distances of fitted rows are too small.
        left_out = []
        for fit, rest in KFold(FOLDS, shuffle=True, random_state=0).split(x):
            left_out.append(self._learn(x.iloc[fit])._distance(x.iloc[rest]))
        self.limit_ = np.quantile(np.concatenate(left_out), self.quantile)
        return self._learn(x)

    def _learn(self, x):
        self._prepare = _scaled().fit(x)
        self._shape = LedoitWolf().fit(self._prepare.transform(x))
        return self

    def _distance(self, x) -> np.ndarray:
        return self._shape.mahalanobis(self._prepare.transform(x))

    def unusual(self, table) -> np.ndarray:
        return self._distance(table[self.features]) > self.limit_
