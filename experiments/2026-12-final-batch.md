# Final batch: luck, special teams, late-season stakes

## Plan (written before any results)

**L. Luck-adjusted scoring.** Scoring ratings learn from adjusted points instead of raw points. Predictions are still graded on real scores. Adjustments: remove 7 points for each defensive or return touchdown; swap field goal points for the expected points of each attempt; and treat every offensive fumble as half lost, worth 2 points to each side's score.

**S. Special teams.** A running rating of net expected points added on kickoffs, punts, field goals and extra points, plus a running rating of field goal points above expected.

**K. Late-season stakes.** Regular season, week 15 on. Flags for teams that are eliminated, and for teams whose place in the conference cannot change. Worked out from win totals only, so tiebreaker cases are missed.

**Choices**, on 2006-2014 only: L uses full or half adjustments; S uses both ratings or only the net one; K starts in week 15 or week 17.

**Test**, once each, on 2015-2026. Score: the average of the drops in squared error for margin and total. An idea ships only if:
1. the score is above zero at the lower end of a one-sided 97% range, resampling whole weeks. This is stricter than before because three ideas are tested together; and
2. neither margin nor total gets worse by more than 0.5.

If more than one passes, they are also tested together, and ship together only if the combined score beats the best single one.

No more input ideas will be tested on these seasons after this batch.

## Result: none ship

Drop in squared error against the current model. Positive is better.

**Choices, 2006-2014** (score): L full -0.69, **L half -0.19**; S both +0.18, **S net only +0.35**; **K from week 15 +0.16**, K from week 17 +0.15.

**Test, 2015-2026 (3,252 games)**

| Idea | Margin | Total | Score | Low end of 97% range | Verdict |
|---|---|---|---|---|---|
| L. Luck-adjusted scoring | -0.37 | +0.22 | -0.07 | -0.28 | Fail |
| S. Special teams | +0.50 | -0.04 | +0.23 | -0.09 | Fail |
| K. Late-season stakes | +0.35 | +0.06 | +0.21 | -0.07 | Fail |

- The first test run stopped after L because of a typing error in the pass/fail bookkeeping. It was fixed and rerun with the same choices.
- After the fact, S would have just cleared a 90% bar (low end +0.01). K would not (-0.01). The 97% bar was set in advance because three ideas were tested, so S does not ship.
- S and K helped margin in both periods, so a small real effect is plausible. If either is reconsidered, it should be judged on games played after December 24, 2026.
