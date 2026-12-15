"""Gaussian process on a hidden per-analysis Cs, observed only as a monthly average."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .models import ClientMean

GAMMAS = (0.003, 0.01, 0.03, 0.1)
CLIP = 4
JITTER = 1e-6
START = (0.0, -2.0, -1.0)  # log variances: chemistry, client, noise
BOUNDS = ((-6, 7), (-8, 2), (-5, 1))


class AggregateGP(ClientMean):
    """Tables need a `bag` column: one (analyses x features) array per row."""

    def __init__(self, features):
        self.features = list(features)

    def fit(self, table):
        super().fit(table)
        rows = np.vstack(list(table.bag))
        self._median = np.nanmedian(rows, axis=0)
        filled = np.where(np.isnan(rows), self._median, rows)
        self._mean, self._sd = filled.mean(axis=0), filled.std(axis=0)
        self._sd[self._sd == 0] = 1
        self._bags = self._standardize(table)
        self._clients = table.client.to_numpy()
        target = table.cs.to_numpy() - self._level(table)
        self._scale = target.std() or 1.0
        target = target / self._scale

        same_client = (self._clients[:, None] == self._clients[None]).astype(float)
        best = np.inf
        for gamma in GAMMAS:
            chem = _mean_kernel(self._bags, self._bags, gamma)
            fit = minimize(_negative_log_likelihood, START, args=(chem, same_client, target),
                           method="L-BFGS-B", bounds=BOUNDS)
            if fit.fun < best:
                best, self._gamma, self._log_var = fit.fun, gamma, fit.x
        chem = _mean_kernel(self._bags, self._bags, self._gamma)
        self._alpha = cho_solve(_factor(self._log_var, chem, same_client), target)
        return self

    def predict(self, table) -> np.ndarray:
        level = self._level(table)
        chem = _mean_kernel(self._standardize(table), self._bags, self._gamma)
        same_client = table.client.to_numpy()[:, None] == self._clients[None]
        cross = np.exp(self._log_var[0]) * chem + np.exp(self._log_var[1]) * same_client
        return level + cross @ self._alpha * self._scale

    def _standardize(self, table) -> list:
        return [np.clip((np.where(np.isnan(b), self._median, b) - self._mean) / self._sd, -CLIP, CLIP)
                for b in table.bag]


def _mean_kernel(left: list, right: list, gamma: float) -> np.ndarray:
    """Average RBF similarity between every analysis of one month and every analysis of another."""
    a, b = np.vstack(left), np.vstack(right)
    sq = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    k = np.exp(-gamma * np.maximum(sq, 0))
    size_a, size_b = np.array([len(x) for x in left]), np.array([len(x) for x in right])
    start_a, start_b = np.r_[0, size_a.cumsum()[:-1]], np.r_[0, size_b.cumsum()[:-1]]
    total = np.add.reduceat(np.add.reduceat(k, start_a, axis=0), start_b, axis=1)
    return total / np.outer(size_a, size_b)


def _factor(log_var, chem, same_client):
    k = np.exp(log_var[0]) * chem + np.exp(log_var[1]) * same_client
    return cho_factor(k + (np.exp(log_var[2]) + JITTER) * np.eye(len(k)), lower=True)


def _negative_log_likelihood(log_var, chem, same_client, target) -> float:
    factor = _factor(log_var, chem, same_client)
    return 0.5 * target @ cho_solve(factor, target) + np.log(np.diag(factor[0])).sum()
