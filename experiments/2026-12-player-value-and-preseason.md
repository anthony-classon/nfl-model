# Player value and preseason upgrades

## Plan (written before any results)

**A. Player value.** Weight each missing player's usual snaps by an estimate of quality: salary as a share of the cap, or a draft-position estimate for young players. Offense and defense separately, quarterbacks excluded.

**B. Preseason.** At week 1, compare the value of last season's snaps that left each team with the value that arrived, including draft picks, and flag new head coaches. The effect fades out over the season.

**Avoiding hindsight.** Contracts list only the year signed. A same-year contract is used only if the player did not play for that team the season before; extensions count from the next season.

**Choices** are made on 2016-2020: A adds to or replaces the current injury inputs; B fades over 6, 10 or 17 games.

**Test**, once, on 2021-2026, for A, B and both. Score: the average of the drops in squared error for margin and total. An upgrade ships only if:
1. the drop is above zero at the lower end of a one-sided 90% range (resampling whole weeks), and
2. neither margin nor total gets worse by more than 0.5.

If both pass alone but not together, the better one ships.

These seasons were already used to test the base model, but not these ideas.

## Result: neither ships

Numbers are the drop in squared error against the current model. Positive is better.

**Choices, 2016-2020**

| Variant | Margin | Total | Score |
|---|---|---|---|
| A adds to injury inputs | -1.21 | +0.67 | -0.27 |
| **A replaces them (chosen)** | +1.06 | +0.26 | +0.66 |
| B fades over 6 games | +0.26 | -0.40 | -0.07 |
| B fades over 10 games | +0.48 | +0.05 | +0.26 |
| **B fades over 17 games (chosen)** | +0.96 | +0.08 | +0.52 |

**Test, 2021-2026 (1,648 games, run once)**

| Upgrade | Margin | Total | Score | Low end of 90% range | Verdict |
|---|---|---|---|---|---|
| A. Player value | +0.56 | -0.18 | +0.19 | -0.46 | Fail |
| B. Preseason | -0.37 | +0.39 | +0.01 | -0.58 | Fail |
| Both | +0.25 | +0.27 | +0.26 | -0.51 | Fail |

The test cannot rule out a small benefit. It does show that any benefit is too small to detect in six seasons. Do not retune these against 2021-2026.

To rerun: download the nflverse files plus `contracts.parquet` and `draft.csv` into one folder, then `python experiments/upgrades.py FOLDER test replace 17`.
