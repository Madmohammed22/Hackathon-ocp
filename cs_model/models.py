"""Cs models. Each one learns `cs - client mean`, so the client level is always present."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import E1, RATIO

MIN_MONTHS_PER_CLIENT = 12
ALPHAS = np.logspace(-2, 4, 25)


class ClientMean:
    def fit(self, table):
        self.client_means_ = table.groupby("client").cs.mean()
        return self

    def _level(self, table) -> np.ndarray:
        unknown = sorted(set(table.client) - set(self.client_means_.index))
        if unknown:
            known = ", ".join(self.client_means_.index)
            raise ValueError(f"Unknown client {', '.join(unknown)}. Valid clients: {known}")
        return table.client.map(self.client_means_).to_numpy(dtype=float)

    def predict(self, table) -> np.ndarray:
        return self._level(table)


class LastValue:
    def fit(self, table):
        return self

    def predict(self, table) -> np.ndarray:
        return table.prev_cs.to_numpy(dtype=float)


class SklearnCs(ClientMean):
    """Any scikit-learn regressor, for all clients together or one per client."""

    def __init__(self, features, make_estimator, pooled=True, last_months=None):
        self.features = list(features)
        self.make_estimator = make_estimator
        self.pooled = pooled
        self.last_months = last_months

    def fit(self, table):
        if self.last_months:
            table = table[table.month > table.month.max() - self.last_months]
        super().fit(table)
        target = table.cs - self._level(table)
        x = table[self.features]
        self.medians_ = x.median()
        self.ranges_ = x.agg(["min", "max"]).T
        self.client_ranges_ = x.groupby(table.client).agg(["min", "max"])
        self.within_sd_ = (x - x.groupby(table.client).transform("mean")).std()
        if self.pooled:
            self.estimator_ = self.make_estimator().fit(x, target)
        else:
            self.estimators_ = {
                client: self.make_estimator().fit(x.loc[g.index], target.loc[g.index])
                for client, g in table.groupby("client") if len(g) >= MIN_MONTHS_PER_CLIENT}
        return self

    def predict(self, table) -> np.ndarray:
        level, x = self._level(table), table[self.features]
        if self.pooled:
            return level + np.ravel(self.estimator_.predict(x))
        effect = np.zeros(len(table))
        for client, estimator in self.estimators_.items():
            mask = (table.client == client).to_numpy()
            if mask.any():
                effect[mask] = np.ravel(estimator.predict(x[mask]))
        return level + effect


def ridge_pipeline():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=ALPHAS))


class RidgeCs(SklearnCs):
    def __init__(self, features, pooled=True, last_months=None):
        super().__init__(features, ridge_pipeline, pooled, last_months)

    @property
    def coef_(self) -> pd.Series:
        """Effect on Cs of one within-client standard deviation more of each element (pooled fit only).

        The pooled deviation would mix in differences between clients, up to 15 times larger.
        """
        slope = self.estimator_[-1].coef_ / self.estimator_[1].scale_
        return pd.Series(slope, index=self.features) * self.within_sd_


class LinearRef(SklearnCs):
    """The brief's reference: Element 1 and the Element 4 / Element 1 ratio."""

    def __init__(self):
        super().__init__([E1, RATIO], lambda: make_pipeline(SimpleImputer(strategy="median"), LinearRegression()))
