from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

RIDGE = 1e-3


@dataclass(frozen=True)
class Ranking:
    features: np.ndarray
    order: np.ndarray


class ReversePlackettLuce:
    def __init__(self, coefficients: np.ndarray) -> None:
        self.coefficients = coefficients

    @classmethod
    def fit(cls, rankings: Sequence[Ranking]) -> ReversePlackettLuce:
        usable = [r for r in rankings if r.order.size > 1]
        width = usable[0].features.shape[1]

        def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
            loss, grad = RIDGE * float(beta @ beta), 2 * RIDGE * beta
            for ranking in usable:
                value, gradient = negative_log_likelihood(beta, ranking)
                loss += value
                grad = grad + gradient
            return loss, grad

        result = minimize(objective, np.zeros(width), jac=True, method="L-BFGS-B")
        if not result.success:
            raise RuntimeError(f"model fit did not converge: {result.message}")
        return cls(result.x)

    def utilities(self, features: np.ndarray) -> np.ndarray:
        return np.asarray(features @ self.coefficients)

    def sample(self, utilities: np.ndarray, retirement: np.ndarray, draws: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        performance = utilities - rng.gumbel(size=(draws, utilities.size))
        out = rng.random((draws, utilities.size)) < retirement
        performance = np.where(out, performance - 1e6, performance)
        positions: np.ndarray = np.argsort(np.argsort(-performance, axis=1), axis=1) + 1
        return positions


def negative_log_likelihood(beta: np.ndarray, ranking: Ranking) -> tuple[float, np.ndarray]:
    x = -ranking.features[ranking.order[::-1]]
    u = x @ beta
    tail = np.logaddexp.accumulate(u[::-1])[::-1]
    loss = -float(np.sum(u - tail))
    weights = np.exp(u[None, :] - tail[:, None]) * np.triu(np.ones((u.size, u.size)))
    gradient = -(x.sum(axis=0) - (weights @ x).sum(axis=0))
    return loss, gradient
