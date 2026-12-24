"""Player value from contracts and draft position, and what it says about injuries and roster turnover."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nflmodel.sources import FRANCHISE, GROUPS

OFF = {"ol", "skill"}
FLOOR = 0.5          # percent of the cap: a replacement-level player


def draft_value(pick):
    """Rough worth of a young player, in percent of the cap, before he has a market contract."""
    return 6.0 * np.exp(-(pick - 1) / 45) if np.isfinite(pick) else 0.0


class Values:
    """What was known about a player's worth in a given season."""

    def __init__(self, contracts, draft):
        c = contracts[contracts.gsis_id.notna() & (contracts.year_signed > 1990) & contracts.apy_cap_pct.notna()]
        self.deals = {k: sorted(zip(v.year_signed, v.apy_cap_pct * 100)) for k, v in c.groupby("gsis_id")}
        d = draft[draft.gsis_id.notna()]
        self.pick = dict(zip(d.gsis_id, zip(d.season, d.pick)))

    def get(self, pid, season, same_team_as_last_year):
        # Only the signing year is known, so an extension could be from mid-season. Wait a year for those.
        last_ok = season - 1 if same_team_as_last_year else season
        known = [v for y, v in self.deals.get(pid, []) if y <= last_ok]
        v = known[-1] if known else 0.0
        yr, pick = self.pick.get(pid, (None, np.nan))
        if yr is not None and 0 <= season - yr <= 3:
            v = max(v, draft_value(pick))
        return max(v, FLOOR)


def read_season(season, raw):
    snap = pd.read_csv(raw / f"snap_{season}.csv", low_memory=False)
    ros = pd.read_csv(raw / f"ros_{season}.csv", low_memory=False)
    for d in (snap, ros):
        d["team"] = d.team.replace(FRANCHISE)
    ids = ros[ros.pfr_id.notna() & ros.gsis_id.notna()].drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    snap["pid"] = snap.pfr_player_id.map(ids)
    snap["grp"] = snap.position.map(GROUPS)
    snap["pct"] = snap[["offense_pct", "defense_pct"]].max(axis=1)
    return snap[snap.grp.notna() & snap.pid.notna()], ros


def season_usage(snap):
    """player -> (main team, group, share of a full season's snaps)."""
    games = snap.groupby("team").game_id.nunique()
    u = snap.groupby(["pid", "team"]).agg(p=("pct", "sum"), grp=("grp", "last")).reset_index()
    u["share"] = u.p / u.team.map(games)
    u = u.sort_values("share")
    tot = u.groupby("pid").share.sum().clip(upper=1)
    main = u.drop_duplicates("pid", keep="last").set_index("pid")
    return {p: (r.team, r.grp, float(tot[p])) for p, r in main.iterrows()}


def turnover(season, prev_usage, ros, values):
    """Value arriving minus value leaving since last season, per team, for offense and defense."""
    r1 = ros[ros.week == 1]
    r1 = r1[~r1.status.isin(["CUT", "DEV", "RET"])]
    now = {}
    for pid, team, pos in zip(r1.gsis_id, r1.team, r1.position):
        now[pid] = (team, GROUPS.get(pos))
    out = {t: {"net_off": 0.0, "net_def": 0.0} for t in r1.team.unique()}

    def add(team, grp, v):
        if team in out:
            out[team]["net_off" if grp in OFF else "net_def"] += v
    for pid, (old, grp, share) in prev_usage.items():
        new = now.get(pid, (None, None))[0]
        if new == old:
            continue
        add(old, grp, -share * values.get(pid, season, True))
        if new:
            add(new, grp, share * values.get(pid, season, False))
    for pid, (team, grp) in now.items():
        yr, pick = values.pick.get(pid, (None, np.nan))
        if grp and yr == season and pid not in prev_usage:
            add(team, grp, 0.5 * draft_value(pick))
    return out


def lost_value(season, raw, games, values, lineup_missing, prev_usage):
    """Snap share times value for every unavailable player, from sources.lineups' own list."""
    rows = []
    for (gid, team), players in lineup_missing.items():
        o = d = 0.0
        for pid, grp, share in players:
            v = share * values.get(pid, season, prev_usage.get(pid, (None,))[0] == team)
            if grp in OFF:
                o += v
            else:
                d += v
        rows.append({"game_id": gid, "team": team, "lost_val_off": o, "lost_val_def": d})
    return pd.DataFrame(rows)
