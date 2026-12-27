# NFL game model

Predicts win probability, margin and total points for every NFL game shortly before kickoff, and shows the reasons. It never uses betting lines as an input. Lines are only used to grade it.

**It does not beat the betting market.** Bets are on paper only.

## How it did (2015 to Dec 21, 2026: 3,252 games)

Each season was predicted using earlier seasons only. Settings were chosen on 2006 to 2014.

| | Model | Closing market |
|---|---|---|
| Winners picked | 64.8% | 66.2% |
| Average miss, margin | 10.03 points | 9.78 points |
| Average miss, total | 10.56 points | 10.44 points |

Paper bets where the model saw at least a 5% edge:

| Market | Bets | Return | 95% range |
|---|---|---|---|
| Spread | 1,974 | +0.4% | -3.9% to +4.7% |
| Total | 1,826 | +0.7% | -3.5% to +5.2% |
| Moneyline | 2,106 | -4.3% | -10.3% to +2.1% |

Which inputs help? Each group was removed in turn to see if predictions got worse.

| Input | Margin | Total |
|---|---|---|
| Team strength | Helps most | Helps most |
| Quarterback | Helps | Helps |
| Weather and stadium | No clear effect | Helps |
| Injuries and lineup | Probably helps, not certain | Helps |
| Home field, rest and travel | Helps | No clear effect |
| Referee crew | No clear effect | No clear effect |

One bug (unlisted referees being pooled together) was found and fixed after these seasons were first tested. It changed the results by less than 0.01 points. The one other change after that first test made the margin model symmetric, for clearer reasons.

Two later ideas, valuing missing players by salary and adjusting for offseason roster changes, did not pass a pre-set test and were left out. Neither did detailed time zone, body clock and road-trip inputs, luck-adjusted scoring, special teams, or late-season stakes. Special teams came closest. See `experiments/`.

## Turn on the automatic runs

1. In the repository: **Settings > Pages > Source > GitHub Actions**.
2. **Actions > Predict > Run workflow** to run it once.

It then predicts about 75 minutes before each kickoff and refreshes once a day, from September to February. GitHub skips many scheduled jobs and starts others hours late, so a run that starts up to five and a half hours before a kickoff window waits for it. One more run can queue behind it for the next window, which is why some runs show as cancelled. A game can still be missed if no run starts in time. Missed games are left out of the live record and never filled in.

GitHub emails you if a run fails. GitHub also turns off schedules after 60 days without activity in a public repository, so re-enable the workflow each September.

## Run it yourself

```bash
pip install -r requirements.txt
```
```bash
python -m nflmodel predict --no-log
```
The page is written to `site/index.html`. `python -m nflmodel backtest` repeats the test above.

## Fixing an input by hand

Add a line to `overrides.csv` for a late quarterback change or a referee, and the next run uses it.

## Rules set before any live game was graded

- A paper bet needs at least a 5% edge at the listed price. The last prediction before kickoff counts.
- A market is only called proven after 300 live paper bets with a 95% range for its return entirely above zero.
- Do not change these after seeing results.

## Known limits

- The listed price is a free consensus line. It can lag, and it is not your sportsbook's price.
- The backtest uses the weather that actually happened. Live runs use a forecast.
- Lineup data starts in 2016. Earlier roster files include hindsight, so they are not used.
- Inactives come from the injury report and ESPN's status feed. A surprise scratch can be missed.
- If the referee is not listed before kickoff, the crew counts as neutral.

## Where things are

`sources.py` downloads data, `features.py` builds ratings in date order, `model.py` predicts, `backtest.py` grades, `live.py` handles upcoming games, `page.py` draws the page. Every live prediction is kept in `data/predictions/log.csv`.

Data: [nflverse](https://github.com/nflverse), [Open-Meteo](https://open-meteo.com), ESPN.
