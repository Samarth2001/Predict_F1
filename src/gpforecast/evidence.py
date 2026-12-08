from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import cache

import numpy as np
from scipy.stats import rankdata

from gpforecast.corpus import Corpus, Entry, Event, Session
from gpforecast.timing import Pace, best_lap_gaps, race_pace

RACES = ("R", "S")
PRACTICE = ("FP1", "FP2", "FP3", "SQ", "SS")
RACE_RECENCY = 0.9
FULL_SAMPLE_LAPS = 30
DRIVER_SHRINKAGE = 2.0
TEAM_SHRINKAGE = 2.0
CARRYOVER = 0.5
CARRYOVER_RACES = 8
PRACTICE_RECENCY = 0.5
PRACTICE_GAP_CAP = 3.0
PRACTICE_SHRINKAGE = 0.5
RETIREMENT_SHRINKAGE = 30.0
RETIREMENT_PRIOR = 0.1
NOT_STARTED = frozenset({"", "Did not start", "Withdrew"})
LINEAGE = {
    "Force India": "Aston Martin",
    "Racing Point": "Aston Martin",
    "Sauber": "Audi",
    "Alfa Romeo Racing": "Audi",
    "Alfa Romeo": "Audi",
    "Kick Sauber": "Audi",
    "Toro Rosso": "Racing Bulls",
    "AlphaTauri": "Racing Bulls",
    "RB": "Racing Bulls",
    "Renault": "Alpine",
}


def classified(status: str) -> bool:
    return status in ("Finished", "Lapped") or status.startswith("+")


def retired(status: str) -> bool:
    return status not in NOT_STARTED and not classified(status) and status != "Disqualified"


@dataclass
class Tally:
    total: float = 0.0
    weight: float = 0.0

    def add(self, value: float, weight: float) -> None:
        self.total += weight * value
        self.weight += weight

    def shrink(self, prior: float, strength: float) -> float:
        return (self.total + strength * prior) / (self.weight + strength)


class Evidence:
    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self._race_pace = cache(self._session_race_pace)
        self._lap_gaps = cache(self._session_lap_gaps)
        self._closing_pace = cache(self._season_closing_pace)

    def race_pace(self, year: int, cutoff: datetime, entrants: dict[str, str]) -> np.ndarray:
        races = self._before(year, cutoff, RACES)
        drivers: dict[tuple[str, str], Tally] = {}
        teams: dict[str, Tally] = {}
        for age, session in enumerate(reversed(races)):
            team_of = self._teams(session)
            for driver, pace in self._race_pace(session).items():
                team = team_of.get(driver, "")
                weight = RACE_RECENCY**age * min(pace.laps / FULL_SAMPLE_LAPS, 1.0)
                drivers.setdefault((driver, team), Tally()).add(pace.gap, weight)
                teams.setdefault(team, Tally()).add(pace.gap, weight)
        closing = self._closing_pace(year - 1)
        values = []
        for driver, team in entrants.items():
            prior = CARRYOVER * closing.get(LINEAGE.get(team, team), 0.0)
            car = teams.get(team, Tally()).shrink(prior, TEAM_SHRINKAGE)
            values.append(drivers.get((driver, team), Tally()).shrink(car, DRIVER_SHRINKAGE))
        return np.array(values)

    def grid(self, event: Event, entrants: dict[str, str]) -> np.ndarray:
        session = event.session("Q")
        positions = {
            e.driver: e.position for e in (self.corpus.results(session) if session else None) or () if e.position
        }
        back = len(positions) + 1
        return np.array([positions.get(driver) or back for driver in entrants], dtype=float)

    def practice_pace(self, event: Event, cutoff: datetime, entrants: dict[str, str]) -> np.ndarray:
        sessions = [s for s in event.sessions if s.kind in PRACTICE and s.start < cutoff]
        drivers: dict[str, Tally] = {}
        teams: dict[str, Tally] = {}
        for age, session in enumerate(reversed(sessions)):
            team_of = self._teams(session)
            for driver, gap in self._lap_gaps(session).items():
                weight = PRACTICE_RECENCY**age
                value = min(gap, PRACTICE_GAP_CAP)
                drivers.setdefault(driver, Tally()).add(value, weight)
                teams.setdefault(team_of.get(driver, ""), Tally()).add(value, weight)
        neutral = PRACTICE_GAP_CAP / 2
        return np.array(
            [
                drivers.get(driver, Tally()).shrink(
                    teams.get(team, Tally()).shrink(neutral, PRACTICE_SHRINKAGE), PRACTICE_SHRINKAGE
                )
                for driver, team in entrants.items()
            ]
        )

    def practice_rank(self, event: Event, cutoff: datetime, entrants: dict[str, str]) -> np.ndarray:
        sessions = [s for s in event.sessions if s.kind in PRACTICE and s.start < cutoff]
        gaps = self._lap_gaps(sessions[-1]) if sessions else {}
        worst = max(gaps.values(), default=0.0) + 1.0
        return np.asarray(rankdata([gaps.get(driver, worst) for driver in entrants]), dtype=float)

    def championship_rank(self, year: int, cutoff: datetime, entrants: dict[str, str]) -> np.ndarray:
        points = dict.fromkeys(entrants, 0.0)
        for session in self._before(year, cutoff, RACES):
            for entry in self.corpus.results(session) or ():
                if entry.driver in points:
                    points[entry.driver] += entry.points
        return np.asarray(rankdata([-points[driver] for driver in entrants]), dtype=float)

    def retirement_risk(self, year: int, cutoff: datetime, entrants: dict[str, str]) -> np.ndarray:
        season = self._before(year, cutoff, ("R",))
        field = Tally()
        for session in self._before(year - 1, cutoff, ("R",)) + season:
            for entry in self._starters(session):
                field.add(float(retired(entry.status)), 1.0)
        rate = field.shrink(RETIREMENT_PRIOR, 1.0)
        teams: dict[str, Tally] = {}
        for session in season:
            for entry in self._starters(session):
                teams.setdefault(entry.team, Tally()).add(float(retired(entry.status)), 1.0)
        return np.array([teams.get(team, Tally()).shrink(rate, RETIREMENT_SHRINKAGE) for team in entrants.values()])

    def _before(self, year: int, cutoff: datetime, kinds: tuple[str, ...]) -> list[Session]:
        return [s for s in self.corpus.sessions(year) if s.kind in kinds and s.start < cutoff]

    def _teams(self, session: Session) -> dict[str, str]:
        return {entry.driver: entry.team for entry in self.corpus.results(session) or ()}

    def _starters(self, session: Session) -> list[Entry]:
        return [entry for entry in self.corpus.results(session) or () if entry.status not in NOT_STARTED]

    def _session_race_pace(self, session: Session) -> dict[str, Pace]:
        laps = self.corpus.laps(session)
        return race_pace(laps) if laps else {}

    def _session_lap_gaps(self, session: Session) -> dict[str, float]:
        laps = self.corpus.laps(session)
        return best_lap_gaps(laps) if laps else {}

    def _season_closing_pace(self, year: int) -> dict[str, float]:
        races = [s for s in self.corpus.sessions(year) if s.kind == "R"][-CARRYOVER_RACES:]
        gaps: dict[str, list[float]] = {}
        for session in races:
            team_of = self._teams(session)
            for driver, pace in self._race_pace(session).items():
                team = team_of.get(driver, "")
                gaps.setdefault(LINEAGE.get(team, team), []).append(pace.gap)
        return {team: float(np.mean(values)) for team, values in gaps.items()}
