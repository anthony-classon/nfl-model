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
