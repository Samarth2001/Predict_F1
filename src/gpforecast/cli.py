from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

from gpforecast.backtest import Scored, mean, paired_interval, walk_forward
from gpforecast.corpus import DEFAULT_URL, Corpus, Event
from gpforecast.forecast import Forecast, Forecaster
from gpforecast.stages import Stage

TEST_FROM = 2023


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "forecast" and args.year is not None and args.round is None:
        parser.error("ROUND is required with YEAR")
    corpus = Corpus(Path(args.data), None if args.offline else args.url)
    now = datetime.now(UTC)
    try:
        fetched = 0 if args.offline else corpus.sync(now)
        if args.command == "sync":
            print(f"{fetched} files downloaded to {args.data}")
            return 0
        if args.command == "forecast":
            return _forecast(corpus, args, now)
        return _backtest(corpus, args)
    except (ValueError, RuntimeError, httpx.HTTPError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpforecast", description="Formula 1 race and qualifying forecasts.")
    parser.add_argument("--data", default="data", help="local mirror of the timing corpus (default: data)")
    parser.add_argument("--url", default=DEFAULT_URL, help="base URL of the published timing corpus")
    parser.add_argument("--offline", action="store_true", help="use the local mirror without refreshing it")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sync", help="download every published session not yet mirrored")

    forecast = commands.add_parser("forecast", help="forecast one event")
    forecast.add_argument("year", type=int, nargs="?")
    forecast.add_argument("round", type=int, nargs="?")
    forecast.add_argument("--stage", type=Stage, choices=list(Stage), default=Stage.RACE)
    forecast.add_argument("--json", type=Path, help="also write the forecast to this file")

    backtest = commands.add_parser("backtest", help="walk-forward evaluation against the calibrated baseline")
    backtest.add_argument("--stage", type=Stage, choices=list(Stage), default=Stage.RACE)
    backtest.add_argument("--from", dest="first", type=int, default=TEST_FROM)
    backtest.add_argument("--to", dest="last", type=int)
    backtest.add_argument("--json", type=Path, help="also write per-event scores to this file")
    return parser


def _forecast(corpus: Corpus, args: argparse.Namespace, now: datetime) -> int:
    event = _event(corpus, args.stage, args.year, args.round, now)
    result = Forecaster(corpus).forecast(args.stage, event)
    print(_render_forecast(result))
    if args.json:
        args.json.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


def _event(corpus: Corpus, stage: Stage, year: int | None, rnd: int | None, now: datetime) -> Event:
    if year is not None:
        match = next((e for e in corpus.events(year) if e.round == rnd), None)
        if match is None:
            raise ValueError(f"round {rnd} of {year} is not in the published calendar")
        return match
    for season in corpus.seasons()[-2:]:
        for event in corpus.events(season):
            target = event.session(stage.target_session)
            if target is not None and target.start > now:
                return event
    raise ValueError("no upcoming event in the published calendar; pass YEAR and ROUND")


def _backtest(corpus: Corpus, args: argparse.Namespace) -> int:
    last = args.last or max(corpus.seasons())
    results = list(walk_forward(Forecaster(corpus), args.stage, range(args.first, last + 1)))
    if not results:
        raise ValueError("no scorable events in that range")
    print(_render_backtest(args.stage, results))
    if args.json:
        rows = [
            {"year": r.year, "round": r.round, "event": r.event, "model": vars(r.model), "baseline": vars(r.baseline)}
            for r in results
        ]
        args.json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


def _render_forecast(result: Forecast) -> str:
    field = result.field
    title = {
        Stage.QUALIFYING: "qualifying",
        Stage.RACE_PRE_QUALIFYING: "race, before qualifying",
        Stage.RACE: "race, after qualifying",
    }[field.stage]
    terms = ", ".join(f"{n} {c:+.3f}" for n, c in zip(result.features.names, result.coefficients, strict=True))
    lines = [
        f"{field.event.name} {field.event.year}, {title}",
        f"Data before {field.cutoff:%Y-%m-%d %H:%M} UTC; fitted on {result.trained_on} events ({terms})",
        "",
        f"{'':>3}  {'Driver':<6}  {'Team':<18}  {'P1':>6}  {'Top 3':>6}  {'Top 10':>6}  {'Mean':>5}  {'DNF':>5}",
    ]
    for rank, i in enumerate(result.ranked(), start=1):
        lines.append(
            f"{rank:>3}  {field.drivers[i]:<6}  {field.teams[i][:18]:<18}  {result.p1[i]:>6.1%}  "
            f"{result.top3[i]:>6.1%}  {result.top10[i]:>6.1%}  {result.expected[i]:>5.1f}  {field.retirement[i]:>5.1%}"
        )
    return "\n".join(lines)


def _render_backtest(stage: Stage, results: list[Scored]) -> str:
    header = (
        f"{'Season':<8}  {'Events':>6}  {'Log loss':>17}  {'Winner log loss':>17}  "
        f"{'Brier':>15}  {'Rank corr':>13}  {'Winner hit':>13}"
    )
    lines = [f"Walk-forward backtest, {stage.value} (model / baseline)", "", header]
    seasons = sorted({r.year for r in results})
    for label, subset in [(str(y), [r for r in results if r.year == y]) for y in seasons] + [("All", results)]:
        m, b = mean([r.model for r in subset]), mean([r.baseline for r in subset])
        lines.append(
            f"{label:<8}  {len(subset):>6}  {m['log_loss']:>8.4f} {b['log_loss']:>8.4f}  "
            f"{m['winner_log_loss']:>8.3f} {b['winner_log_loss']:>8.3f}  {m['brier']:>7.4f} {b['brier']:>7.4f}  "
            f"{m['rank_correlation']:>6.3f} {b['rank_correlation']:>6.3f}  "
            f"{m['winner_hit']:>6.3f} {b['winner_hit']:>6.3f}"
        )
    difference, low, high = paired_interval(results)
    lines += [
        "",
        f"Log loss difference, model minus baseline: {difference:+.4f} (95% interval {low:+.4f} to {high:+.4f})",
    ]
    return "\n".join(lines)
