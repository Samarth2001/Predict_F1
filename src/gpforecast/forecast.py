from __future__ import annotations

import zlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from gpforecast.corpus import Corpus, Event
from gpforecast.evidence import Evidence
from gpforecast.model import Ranking, ReversePlackettLuce
from gpforecast.stages import MODELS, FeatureSet, Field, FieldBuilder, Outcome, Stage

DRAWS = 20_000


@dataclass(frozen=True)
class Forecast:
    field: Field
    features: FeatureSet
    coefficients: np.ndarray
    trained_on: int
    p1: np.ndarray
    top3: np.ndarray
    top10: np.ndarray
    expected: np.ndarray

    def ranked(self) -> list[int]:
        return sorted(range(len(self.field.drivers)), key=lambda i: (self.expected[i], -self.p1[i]))

    def to_dict(self) -> dict[str, Any]:
        event = self.field.event
        return {
            "event": {"year": event.year, "round": event.round, "name": event.name},
            "stage": self.field.stage.value,
            "cutoff": self.field.cutoff.isoformat(),
            "model": {
                "trained_on": self.trained_on,
                "coefficients": dict(zip(self.features.names, map(float, self.coefficients), strict=True)),
            },
            "drivers": [
                {
                    "driver": self.field.drivers[i],
                    "team": self.field.teams[i],
                    "p1": round(float(self.p1[i]), 4),
                    "top3": round(float(self.top3[i]), 4),
                    "top10": round(float(self.top10[i]), 4),
                    "expected_position": round(float(self.expected[i]), 2),
                    "retirement": round(float(self.field.retirement[i]), 4),
                }
                for i in self.ranked()
            ],
        }


class Forecaster:
    def __init__(self, corpus: Corpus, draws: int = DRAWS) -> None:
        self.corpus = corpus
        self.draws = draws
        self.fields = FieldBuilder(corpus, Evidence(corpus))
        self._history: dict[tuple[Stage, tuple[str, ...], str], tuple[Field, Outcome] | None] = {}

    def forecast(
        self, stage: Stage, event: Event, features: FeatureSet | None = None, entrants: dict[str, str] | None = None
    ) -> Forecast:
        features = features or MODELS[stage]
        entrants = entrants or self.fields.entrants(stage, event)
        if not entrants:
            raise ValueError(f"no entry list is published yet for {event.name} {event.year}")
        field = self.fields.build(stage, event, features, entrants)
        training = self.training(stage, features, field.cutoff)
        model = ReversePlackettLuce.fit(training)
        seed = zlib.crc32(f"{event.key}:{stage.value}".encode())
        positions = model.sample(model.utilities(field.features), field.retirement, self.draws, seed)
        return Forecast(
            field=field,
            features=features,
            coefficients=model.coefficients,
            trained_on=len(training),
            p1=(positions == 1).mean(axis=0),
            top3=(positions <= 3).mean(axis=0),
            top10=(positions <= 10).mean(axis=0),
            expected=positions.mean(axis=0),
        )

    def training(self, stage: Stage, features: FeatureSet, before: datetime) -> list[Ranking]:
        rankings = []
        for year in self.corpus.seasons():
            if year > before.year:
                break
            for event in self.corpus.events(year):
                target = event.session(stage.target_session)
                if target is None or target.start >= before:
                    continue
                example = self._example(stage, features, event)
                if example is not None:
                    rankings.append(Ranking(example[0].features, example[1].order))
        if not rankings:
            raise ValueError(f"no completed events before {before:%Y-%m-%d} to fit on")
        return rankings

    def _example(self, stage: Stage, features: FeatureSet, event: Event) -> tuple[Field, Outcome] | None:
        key = (stage, features.names, event.key)
        if key not in self._history:
            self._history[key] = None
            participants = self.fields.participants(stage, event)
            if participants and self.fields.cutoff(stage, event) is not None:
                field = self.fields.build(stage, event, features, participants)
                outcome = self.fields.outcome(stage, event, field.drivers)
                if outcome is not None and outcome.order.size > 1:
                    self._history[key] = (field, outcome)
        return self._history[key]
