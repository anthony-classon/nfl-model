# Time zone, body clock and travel pattern

## Plan (written before any results)

The model already has miles travelled and approximate hours east for the away team. This tests better versions, for margin only.

**C. Time zone and body clock.** Replaces approximate hours east with real clock differences (daylight saving included), split into hours east and hours west, for both teams. Adds how far kickoff falls before noon, or after 7pm, on each team's home clock.

**D. Travel pattern.** Arrival times are not published, so this uses the schedule: second or later road game in a row, and time-zone hours "saved" because the team's previous game, within 8 days, was already nearer this game's time zone. The second is only a guess that a team stayed out there. Also counts miles travelled by both teams at neutral sites.

**Choice**, on 2006-2014 only: whether C and D each keep all their inputs or only the first pair (hours east and west for C; road games in a row and hours saved for D).

**Test**, once, on 2015-2026, for C, D and both. An upgrade ships only if the drop in squared margin error is above zero at the lower end of a one-sided 90% range, resampling whole weeks. If both pass alone but not together, the better one ships.

These seasons were already used to test the base model, but not these ideas.
