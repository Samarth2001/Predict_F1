from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from gpforecast.forecast import Forecast, Forecaster
from gpforecast.stages import BASELINES, MODELS, Stage

FLOOR = 1e-3
METRICS = ("log_loss", "winner_log_loss", "brier", "rank_correlation", "winner_hit")


@dataclass(frozen=True)
class Score:
    log_loss: float
    winner_log_loss: float
    brier: float
    rank_correlation: float
    winner_hit: float


@dataclass(frozen=True)
class Scored:
    year: int
    round: int
    event: str
    model: Score
    baseline: Score


def score(forecast: Forecast, place: np.ndarray) -> Score:
    hits = [(place == 1), (place >= 1) & (place <= 3), (place >= 1) & (place <= 10)]
    probabilities = [forecast.p1, forecast.top3, forecast.top10]
    losses, squares = [], []
    for p, hit in zip(probabilities, hits, strict=True):
        p = np.clip(p, FLOOR, 1 - FLOOR)
        losses.append(-np.where(hit, np.log(p), np.log(1 - p)))
        squares.append((p - hit) ** 2)
    winner = np.flatnonzero(place == 1)
    classified = place > 0
    correlation = (
        float(spearmanr(forecast.expected[classified], place[classified]).statistic)
        if classified.sum() > 2
        else float("nan")
    )
    return Score(
        log_loss=float(np.mean(losses)),
        winner_log_loss=float(-np.log(max(forecast.p1[winner[0]], FLOOR))) if winner.size else float("nan"),
        brier=float(np.mean(squares)),
        rank_correlation=correlation,
        winner_hit=float(np.argmax(forecast.p1) == winner[0]) if winner.size else float("nan"),
    )


def walk_forward(forecaster: Forecaster, stage: Stage, years: Iterable[int]) -> Iterator[Scored]:
    fields = forecaster.fields
    for year in years:
        for event in forecaster.corpus.events(year):
            if fields.cutoff(stage, event) is None:
                continue
            entrants = fields.entrants(stage, event)
            outcome = fields.outcome(stage, event, tuple(entrants))
            if not entrants or outcome is None or outcome.order.size < 2:
                continue
            model = forecaster.forecast(stage, event, MODELS[stage], entrants)
            baseline = forecaster.forecast(stage, event, BASELINES[stage], entrants)
            yield Scored(year, event.round, event.name, score(model, outcome.place), score(baseline, outcome.place))


def mean(scores: list[Score]) -> dict[str, float]:
    return {name: float(np.nanmean([getattr(s, name) for s in scores])) for name in METRICS}


def paired_interval(results: list[Scored], draws: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    difference = np.array([r.model.log_loss - r.baseline.log_loss for r in results])
    rng = np.random.default_rng(seed)
    boot = difference[rng.integers(0, difference.size, (draws, difference.size))].mean(axis=1)
    return float(difference.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
