import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from gpforecast.cli import main
from gpforecast.corpus import Corpus


def refuse(**kwargs: Any) -> httpx.Client:
    raise AssertionError("the network was used")


def test_sync_refreshes_recent_sessions_and_never_stores_a_truncated_download(
    corpus_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested: list[str] = []
    truncate = {"2025_5_R/laps2.json"}

    def serve(request: httpx.Request) -> httpx.Response:
        rel = request.url.path.removeprefix("/data/")
        requested.append(rel)
        path = corpus_root / rel
        if not path.exists():
            return httpx.Response(404)
        body = path.read_bytes()
        if rel in truncate:
            truncate.discard(rel)
            body = body[: len(body) // 2]
        return httpx.Response(200, content=body)

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(serve), **kwargs))
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    mirror = tmp_path / "mirror"
    now = datetime(2025, 5, 15, tzinfo=UTC)

    Corpus(mirror, "https://example.test/data").sync(now)
    for key in ("2025_4_R", "2025_5_R"):
        path = corpus_root / key / "results.json"
        corrected = json.loads(path.read_text())
        corrected["results"].reverse()
        path.write_text(json.dumps(corrected))
    requested.clear()
    Corpus(mirror, "https://example.test/data").sync(now)

    assert (mirror / "2025_5_R/laps2.json").read_bytes() == (corpus_root / "2025_5_R/laps2.json").read_bytes()
    assert (mirror / "2025_5_R/results.json").read_bytes() == (corpus_root / "2025_5_R/results.json").read_bytes()
    assert (mirror / "2025_4_R/results.json").read_bytes() != (corpus_root / "2025_4_R/results.json").read_bytes()
    assert not any(rel.startswith("2025_4_") for rel in requested)


def test_offline_forecast_reads_only_the_mirror(
    corpus_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(httpx, "Client", refuse)

    code = main(["--data", str(corpus_root), "--offline", "forecast", "2025", "5"])

    assert code == 0
    assert capsys.readouterr().out.startswith("Round 5 Grand Prix 2025, race, after qualifying")
