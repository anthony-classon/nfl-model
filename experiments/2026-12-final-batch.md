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
