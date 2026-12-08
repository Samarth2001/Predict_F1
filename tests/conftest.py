import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

LAP_TIME = {"AAA": 90.0, "AAB": 90.3, "BBA": 90.8, "BBB": 91.0, "CCA": 91.6, "CCB": 92.0}
TEAM = {"AAA": "Alpha", "AAB": "Alpha", "BBA": "Beta", "BBB": "Beta", "CCA": "Gamma", "CCB": "Gamma"}
SEASONS = (2024, 2025)
ROUNDS = 5
SESSIONS = ("FP1", "FP2", "FP3", "Q", "R")


def write(root: Path, rel: str, payload: Any) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def session_payloads(key: str, kind: str, rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    count = 30 if kind == "R" else 8
    laps, totals = {}, {}
    for driver, base in LAP_TIME.items():
        times = base + rng.normal(0.0, 0.4, count)
        totals[driver] = times.sum() if kind == "R" else times.min()
        laps[driver] = {
            "lap_number": list(range(1, count + 1)),
            "lap_time": times.round(3).tolist(),
            "deleted": [False] * count,
            "pit_in": [None] * count,
            "pit_out": [None] * count,
            "track_status": ["1"] * count,
        }
    order = sorted(totals, key=totals.__getitem__)
    results = [
        {
            "abbreviation": driver,
            "team_name": TEAM[driver],
            "position": rank,
            "status": "Finished" if kind == "R" else "",
            "points": float(max(0, 7 - rank)) if kind == "R" else None,
        }
        for rank, driver in enumerate(order, start=1)
    ]
    return {"session_key": key, "results": results}, {"session_key": key, "laps": laps}


@pytest.fixture
def corpus_root(tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    write(tmp_path, "index.json", {"years": [{"year": year} for year in SEASONS]})
    for year in SEASONS:
        sessions = []
        for rnd in range(1, ROUNDS + 1):
            weekend = datetime(year, 3, 1, 12, tzinfo=UTC) + timedelta(weeks=2 * rnd)
            for day, kind in enumerate(SESSIONS):
                key = f"{year}_{rnd}_{kind}"
                start = weekend + timedelta(hours=12 * day)
                sessions.append(
                    {
                        "session_key": key,
                        "event_name": f"Round {rnd} Grand Prix",
                        "session_type": kind,
                        "date_start": start.strftime("%Y-%m-%d %H:%M:%S"),
                        "circuit_key": f"circuit{rnd}",
                    }
                )
                results, laps = session_payloads(key, kind, rng)
                write(tmp_path, f"{key}/results.json", results)
                write(tmp_path, f"{key}/laps2.json", laps)
        write(tmp_path, f"{year}.json", {"year": year, "sessions": sessions})
    return tmp_path
