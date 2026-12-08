from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any

import httpx

DEFAULT_URL = "https://data.thef1pitwall.com/data"
RESULTS = "results.json"
LAPS = "laps2.json"
SESSION_FILES = (RESULTS, LAPS)
REFRESH_WINDOW = timedelta(days=14)

Laps = dict[str, dict[str, list[Any]]]


@dataclass(frozen=True)
class Session:
    key: str
    year: int
    round: int
    kind: str
    event: str
    circuit: str
    start: datetime


@dataclass(frozen=True)
class Entry:
    driver: str
    team: str
    position: int | None
    status: str
    points: float


@dataclass(frozen=True)
class Event:
    year: int
    round: int
    name: str
    circuit: str
    sessions: tuple[Session, ...]

    @property
    def key(self) -> str:
        return f"{self.year}_{self.round}"

    def session(self, kind: str) -> Session | None:
        return next((s for s in self.sessions if s.kind == kind), None)


class Corpus:
    def __init__(self, root: Path, url: str | None = DEFAULT_URL) -> None:
        self.root = root
        self.url = url.rstrip("/") if url else None
        self._client: httpx.Client | None = None
        self.sessions = cache(self._sessions)
        self.results = cache(self._results)

    def seasons(self) -> list[int]:
        index = self._read("index.json")
        return sorted(int(year["year"]) for year in index["years"]) if index else []

    def events(self, year: int) -> list[Event]:
        rounds: dict[int, list[Session]] = {}
        for session in self.sessions(year):
            rounds.setdefault(session.round, []).append(session)
        return [Event(year, rnd, ss[0].event, ss[0].circuit, tuple(ss)) for rnd, ss in sorted(rounds.items())]

    def laps(self, session: Session) -> Laps | None:
        payload = self._read(f"{session.key}/{LAPS}")
        return payload["laps"] if payload else None

    def sync(self, now: datetime) -> int:
        self._fetch("index.json")
        paths = []
        for year in self.seasons():
            self._fetch(f"{year}.json")
            self.sessions.cache_clear()
            paths += [
                f"{s.key}/{name}"
                for s in self.sessions(year)
                if s.start < now
                for name in SESSION_FILES
                if now - s.start < REFRESH_WINDOW or not (self.root / s.key / name).exists()
            ]
        with ThreadPoolExecutor(max_workers=16) as pool:
            fetched = sum(payload is not None for payload in pool.map(self._fetch, paths))
        self.results.cache_clear()
        return fetched

    def _sessions(self, year: int) -> tuple[Session, ...]:
        payload = self._read(f"{year}.json")
        sessions = [_session(row) for row in payload["sessions"]] if payload else []
        return tuple(sorted(sessions, key=lambda s: s.start))

    def _results(self, session: Session) -> tuple[Entry, ...] | None:
        payload = self._read(f"{session.key}/{RESULTS}")
        if not payload or not payload["results"]:
            return None
        return tuple(
            Entry(
                driver=row["abbreviation"],
                team=row.get("team_name") or "",
                position=row["position"],
                status=row.get("status") or "",
                points=float(row.get("points") or 0.0),
            )
            for row in payload["results"]
            if row.get("abbreviation")
        )

    def _read(self, rel: str) -> Any:
        path = self.root / rel
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return self._fetch(rel)

    def _fetch(self, rel: str) -> Any:
        if self.url is None:
            return None
        if self._client is None:
            self._client = httpx.Client(timeout=60, headers={"User-Agent": "gpforecast"})
        for attempt in range(4):
            try:
                response = self._client.get(f"{self.url}/{rel}")
                if response.status_code == 404:
                    return None
                if response.status_code < 500:
                    response.raise_for_status()
                    payload = response.json()
                    path = self.root / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    partial = path.with_name(f"{path.name}.part")
                    partial.write_bytes(response.content)
                    partial.replace(path)
                    return payload
            except (httpx.TransportError, json.JSONDecodeError):
                pass
            time.sleep(2**attempt)
        raise RuntimeError(f"{self.url}/{rel} is unavailable")


def _session(row: dict[str, Any]) -> Session:
    year, rnd, kind = row["session_key"].split("_")
    return Session(
        key=row["session_key"],
        year=int(year),
        round=int(rnd),
        kind=kind,
        event=row["event_name"],
        circuit=row.get("circuit_key") or row["event_name"],
        start=datetime.fromisoformat(row["date_start"]).replace(tzinfo=UTC),
    )
