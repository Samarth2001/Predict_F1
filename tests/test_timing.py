import pytest

from gpforecast.timing import best_lap_gaps, race_pace


def stint(times: list[float]) -> dict[str, list[object]]:
    count = len(times)
    return {
        "lap_number": list(range(1, count + 1)),
        "lap_time": list(times),
        "deleted": [False] * count,
        "pit_in": [None] * count,
        "pit_out": [None] * count,
        "track_status": ["1"] * count,
    }


def test_race_pace_uses_only_clean_racing_laps() -> None:
    laps = {name: stint([base] * 12) for name, base in zip("ABCDEF", (100, 101, 102, 103, 104, 105), strict=True)}
    laps["A"]["pit_in"][2] = 1234.5
    laps["A"]["track_status"][3] = "14"
    laps["A"]["deleted"][4] = True
    laps["A"]["lap_time"][5] = 115.0

    pace = race_pace(laps)

    assert pace["A"].laps == 7
    assert pace["A"].gap == pytest.approx(100 * (100 - 102.5) / 102.5)


def test_best_lap_gaps_ignore_deleted_laps() -> None:
    laps = {"A": stint([80.0, 79.0]), "B": stint([79.5, 81.0])}
    laps["A"]["deleted"][1] = True

    gaps = best_lap_gaps(laps)

    assert gaps["B"] == 0.0
    assert gaps["A"] == pytest.approx(100 * 0.5 / 79.5)
