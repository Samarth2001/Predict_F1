# grand-prix-forecast

Probabilistic Formula 1 race and qualifying forecasts, fitted and backtested on lap-level timing data.

Every Grand Prix weekend gets three forecasts, each a full probability distribution over the finishing order.

| Forecast | Cutoff | Evidence |
| --- | --- | --- |
| Qualifying | start of qualifying | this weekend's practice pace, season race pace |
| Race, before qualifying | start of qualifying | this weekend's practice pace, season race pace |
| Race, after qualifying | start of the race | qualifying position, season race pace |

For each driver a forecast gives the probability of winning, of a top three and of a top ten finish, the expected position and, for races, the probability of retiring.

## Results

Walk-forward evaluation over 2023 to 2026, 92 events per forecast. Before each event the model is refitted on every earlier event and sees only data from before that event's cutoff. Features and constants were selected on 2019 to 2022.

Each forecast is compared with a baseline from the same model family, fitted to a single ordering: practice order for qualifying, championship order for the race before qualifying, and qualifying order for the race after qualifying.

| Forecast | Log loss | Baseline | Difference (95% interval) | Winner log loss | Baseline |
| --- | --- | --- | --- | --- | --- |
| Qualifying | 0.2644 | 0.3149 | −0.0505 (−0.0675 to −0.0339) | 1.61 | 2.07 |
| Race, before qualifying | 0.2829 | 0.3149 | −0.0320 (−0.0439 to −0.0195) | 1.48 | 1.88 |
| Race, after qualifying | 0.2500 | 0.2728 | −0.0228 (−0.0330 to −0.0126) | 1.05 | 1.28 |

Log loss is the mean binary log loss of the win, top three and top ten probabilities over every driver and event. Winner log loss is the negative log of the probability given to the eventual winner. Lower is better for both. The interval is a paired bootstrap over events.

## Method

**Pace.** A lap counts when it is not the opening lap, runs without a safety car, virtual safety car or red flag, is neither an in nor an out lap, was not deleted, and is within 107% of the field median for that lap. A driver's pace in one race is the median percent gap to the field median over those laps. Practice pace is the gap of a driver's best lap to the fastest lap of the session.

**Pooling.** Season race pace is a recency-weighted mean, discounting each earlier race by 0.9, and a race with fewer than 30 clean laps counts proportionally less. Each driver is shrunk toward their car, and each car toward half of its team's average gap over the last eight races of the previous season. Renamed teams are linked across seasons. Practice pace weights the latest session most, halving the weight for each earlier session, caps gaps at 3% and shrinks drivers toward their team.

**Ranking.** The finishing order is a reverse Plackett-Luce ranking, built from last place upward: each remaining driver is the next eliminated with probability proportional to the exponential of minus their utility. Utility is linear in the features and fitted by maximum likelihood on the order of classified finishers, with a small ridge penalty.

**Retirements.** A team's retirement rate this season is shrunk toward the field rate with a prior weight of 30 starts. Retired drivers are placed at the back.

**Simulation.** Each of 20,000 draws subtracts Gumbel noise from the utilities, which samples the ranking exactly, and applies retirements. Probabilities are frequencies over draws, with a fixed seed per event.

## Usage

Requires Python 3.11 or later.

```sh
pip install git+https://github.com/Samarth2001/grand-prix-forecast
gpforecast forecast
gpforecast forecast 2026 22 --stage qualifying
gpforecast backtest --stage race-pre-qualifying
```

Every command first mirrors newly published and recently updated sessions into `./data`, about 80 MB on the first run. Pass `--offline` to use the mirror as it is. Without a year and round, `forecast` picks the next event. Stages are `qualifying`, `race-pre-qualifying` and `race`, the default. `--json PATH` also writes the forecast or the per-event scores to a file.

```text
Qatar Grand Prix 2026, race, after qualifying
Data before 2026-11-29 16:00 UTC; fitted on 193 events (log grid -1.374, race pace -1.584)

     Driver  Team                    P1   Top 3  Top 10   Mean    DNF
  1  RUS     Mercedes             52.2%   78.6%   88.0%    3.8  11.6%
  2  ANT     Mercedes             31.7%   72.0%   87.5%    4.4  11.6%
  3  NOR     McLaren               9.2%   51.3%   86.5%    5.5  12.1%
  4  PIA     McLaren               2.1%   26.2%   85.6%    6.6  12.1%
  5  VER     Red Bull Racing       2.3%   27.2%   83.3%    6.8  14.3%
```

For development, install with `pip install -e ".[dev]"`, then run `ruff check .`, `ruff format --check .`, `mypy src` and `pytest`.

## Data

Forecasts read the [Pitwall](https://thef1pitwall.com) timing corpus: static JSON for every session from 2018 onward, with classified results and every lap's time, pit, deletion and track status flags.

## Layout

```text
src/gpforecast/
  corpus.py     calendar, results and laps, with a local mirror
  timing.py     clean-lap filtering and pace gaps
  evidence.py   pooled pace, grid, championship order, retirement risk
  model.py      reverse Plackett-Luce fit and sampling
  stages.py     the three forecasts and their features
  forecast.py   training sets and Monte Carlo probabilities
  backtest.py   walk-forward evaluation and scores
  cli.py        command line
```
