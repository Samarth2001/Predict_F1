from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from gpforecast.corpus import Laps

RACING_STATUSES = frozenset("12")
OUTLIER_RATIO = 1.07
MIN_FIELD_SAMPLES = 5
MIN_DRIVER_LAPS = 5


@dataclass(frozen=True)
class Pace:
    gap: float
    laps: int


def race_pace(laps: Laps) -> dict[str, Pace]:
    by_lap: dict[int, list[float]] = {}
    timed: list[tuple[str, int, float]] = []
    for driver, columns in laps.items():
        for i, lap in enumerate(columns["lap_number"]):
            time = columns["lap_time"][i]
            if time is None or lap <= 1 or not _clean(columns, i):
                continue
            timed.append((driver, lap, time))
            by_lap.setdefault(lap, []).append(time)
    reference = {lap: median(times) for lap, times in by_lap.items() if len(times) >= MIN_FIELD_SAMPLES}
    gaps: dict[str, list[float]] = {}
    for driver, lap, time in timed:
        ref = reference.get(lap)
        if ref is not None and time <= OUTLIER_RATIO * ref:
            gaps.setdefault(driver, []).append(100 * (time - ref) / ref)
    return {d: Pace(median(g), len(g)) for d, g in gaps.items() if len(g) >= MIN_DRIVER_LAPS}


def best_lap_gaps(laps: Laps) -> dict[str, float]:
    best = {}
    for driver, columns in laps.items():
        times = [t for i, t in enumerate(columns["lap_time"]) if t is not None and not columns["deleted"][i]]
        if times:
            best[driver] = min(times)
    if not best:
        return {}
    fastest = min(best.values())
    return {driver: 100 * (time - fastest) / fastest for driver, time in best.items()}


def _clean(columns: dict[str, list[object]], i: int) -> bool:
    status = columns["track_status"][i]
    return (
        not columns["deleted"][i]
        and columns["pit_in"][i] is None
        and columns["pit_out"][i] is None
        and (status is None or set(str(status)) <= RACING_STATUSES)
    )
