import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpforecast import Corpus, Forecaster, Stage
from gpforecast.backtest import score
from gpforecast.corpus import Event


def event(root: Path, year: int, rnd: int) -> tuple[Corpus, Event]:
    corpus = Corpus(root, url=None)
    return corpus, next(e for e in corpus.events(year) if e.round == rnd)


def test_race_forecast_is_a_coherent_distribution_led_by_the_fastest_car(corpus_root: Path) -> None:
    corpus, target = event(corpus_root, 2025, 5)

    forecast = Forecaster(corpus, draws=4000).forecast(Stage.RACE, target)

    assert forecast.p1.sum() == pytest.approx(1.0)
    assert forecast.top3.sum() == pytest.approx(3.0)
    assert forecast.field.drivers[int(np.argmax(forecast.p1))] in {"AAA", "AAB"}
    assert forecast.trained_on == 9


@pytest.mark.parametrize("stage", list(Stage))
def test_forecast_ignores_everything_from_the_cutoff_onwards(corpus_root: Path, stage: Stage) -> None:
    corpus, target = event(corpus_root, 2025, 3)
    before = Forecaster(corpus, draws=4000).forecast(stage, target)

    cutoff_session = target.session(stage.cutoff_session)
    assert cutoff_session is not None
    for session in Corpus(corpus_root, url=None).sessions(2025):
        if session.start >= cutoff_session.start:
            path = corpus_root / session.key / "results.json"
            payload = json.loads(path.read_text())
            payload["results"].reverse()
            for rank, row in enumerate(payload["results"], start=1):
                row["position"] = rank
            path.write_text(json.dumps(payload))
            (corpus_root / session.key / "laps2.json").unlink()

    corpus, target = event(corpus_root, 2025, 3)
    after = Forecaster(corpus, draws=4000).forecast(stage, target)

    assert after.field.drivers == before.field.drivers
    assert np.array_equal(after.p1, before.p1)


def test_score_matches_a_hand_computed_example() -> None:
    forecast = SimpleNamespace(
        p1=np.array([0.6, 0.3, 0.1]),
        top3=np.ones(3),
        top10=np.ones(3),
        expected=np.array([1.4, 1.9, 2.7]),
    )

    result = score(forecast, np.array([2, 1, 3]))

    certain = -np.log(1 - 1e-3)
    assert result.winner_log_loss == pytest.approx(-np.log(0.3))
    assert result.log_loss == pytest.approx((-np.log(0.4) - np.log(0.3) - np.log(0.9) + 6 * certain) / 9)
    assert result.winner_hit == 0.0
    assert result.rank_correlation == pytest.approx(0.5)
