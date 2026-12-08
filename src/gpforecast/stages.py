from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

import numpy as np

from gpforecast.corpus import Corpus, Entry, Event
from gpforecast.evidence import NOT_STARTED, Evidence, classified


class Stage(StrEnum):
    QUALIFYING = "qualifying"
    RACE_PRE_QUALIFYING = "race-pre-qualifying"
    RACE = "race"

    @property
    def target_session(self) -> str:
        return "Q" if self is Stage.QUALIFYING else "R"

    @property
    def cutoff_session(self) -> str:
        return "R" if self is Stage.RACE else "Q"


@dataclass(frozen=True)
class Context:
    evidence: Evidence
    event: Event
    cutoff: datetime
    entrants: dict[str, str]


Feature = Callable[[Context], np.ndarray]


@dataclass(frozen=True)
class FeatureSet:
    names: tuple[str, ...]
    columns: tuple[Feature, ...]

    def matrix(self, context: Context) -> np.ndarray:
        return np.column_stack([column(context) for column in self.columns])


def _log(values: np.ndarray) -> np.ndarray:
    return np.asarray(np.log(values), dtype=float)


def _log_grid(c: Context) -> np.ndarray:
    return _log(c.evidence.grid(c.event, c.entrants))


def _race_pace(c: Context) -> np.ndarray:
    return c.evidence.race_pace(c.event.year, c.cutoff, c.entrants)


def _practice_pace(c: Context) -> np.ndarray:
    return c.evidence.practice_pace(c.event, c.cutoff, c.entrants)


def _log_practice_rank(c: Context) -> np.ndarray:
    return _log(c.evidence.practice_rank(c.event, c.cutoff, c.entrants))


def _log_championship_rank(c: Context) -> np.ndarray:
    return _log(c.evidence.championship_rank(c.event.year, c.cutoff, c.entrants))


MODELS = {
    Stage.QUALIFYING: FeatureSet(("practice pace", "race pace"), (_practice_pace, _race_pace)),
    Stage.RACE_PRE_QUALIFYING: FeatureSet(("practice pace", "race pace"), (_practice_pace, _race_pace)),
    Stage.RACE: FeatureSet(("log grid", "race pace"), (_log_grid, _race_pace)),
}
BASELINES = {
    Stage.QUALIFYING: FeatureSet(("log practice rank",), (_log_practice_rank,)),
    Stage.RACE_PRE_QUALIFYING: FeatureSet(("log championship rank",), (_log_championship_rank,)),
    Stage.RACE: FeatureSet(("log grid",), (_log_grid,)),
}


@dataclass(frozen=True)
class Field:
    stage: Stage
    event: Event
    cutoff: datetime
    drivers: tuple[str, ...]
    teams: tuple[str, ...]
    features: np.ndarray
    retirement: np.ndarray


@dataclass(frozen=True)
class Outcome:
    order: np.ndarray
    place: np.ndarray


class FieldBuilder:
    def __init__(self, corpus: Corpus, evidence: Evidence) -> None:
        self.corpus = corpus
        self.evidence = evidence

    def cutoff(self, stage: Stage, event: Event) -> datetime | None:
        session = event.session(stage.cutoff_session)
        return session.start if session else None

    def build(self, stage: Stage, event: Event, features: FeatureSet, entrants: dict[str, str]) -> Field:
        cutoff = self.cutoff(stage, event)
        if cutoff is None:
            raise ValueError(f"{event.name} {event.year} has no {stage.cutoff_session} session")
        context = Context(self.evidence, event, cutoff, entrants)
        retirement = (
            np.zeros(len(entrants))
            if stage is Stage.QUALIFYING
            else self.evidence.retirement_risk(event.year, cutoff, entrants)
        )
        return Field(
            stage=stage,
            event=event,
            cutoff=cutoff,
            drivers=tuple(entrants),
            teams=tuple(entrants.values()),
            features=features.matrix(context),
            retirement=retirement,
        )

    def entrants(self, stage: Stage, event: Event) -> dict[str, str]:
        cutoff = self.cutoff(stage, event)
        if cutoff is None:
            return {}
        if stage is Stage.RACE:
            qualifying = event.session("Q")
            return self._lineup(self.corpus.results(qualifying) if qualifying else None)
        for session in sorted(event.sessions, key=lambda s: s.start, reverse=True):
            if session.start < cutoff and session.kind != "FP1":
                lineup = self._lineup(self.corpus.results(session))
                if lineup:
                    return lineup
        for year in (event.year, event.year - 1):
            for session in reversed(self.corpus.sessions(year)):
                if session.kind == "R" and session.start < cutoff:
                    lineup = self._lineup(self.corpus.results(session))
                    if lineup:
                        return lineup
        return {}

    def participants(self, stage: Stage, event: Event) -> dict[str, str]:
        session = event.session(stage.target_session)
        entries = self.corpus.results(session) if session else None
        if not entries:
            return {}
        if stage is Stage.QUALIFYING:
            return self._lineup(entries)
        return {e.driver: e.team for e in entries if e.status not in NOT_STARTED}

    def outcome(self, stage: Stage, event: Event, drivers: tuple[str, ...]) -> Outcome | None:
        session = event.session(stage.target_session)
        entries = self.corpus.results(session) if session else None
        if not entries:
            return None
        if stage is Stage.QUALIFYING:
            finishers = {e.driver: e.position for e in entries if e.position}
        else:
            finishers = {e.driver: e.position for e in entries if e.position and classified(e.status)}
        ranked = sorted((i for i, d in enumerate(drivers) if d in finishers), key=lambda i: finishers[drivers[i]])
        place = np.full(len(drivers), 0)
        for rank, i in enumerate(ranked, start=1):
            place[i] = rank
        return Outcome(np.array(ranked, dtype=int), place)

    @staticmethod
    def _lineup(entries: tuple[Entry, ...] | None) -> dict[str, str]:
        return {e.driver: e.team for e in entries or ()}
