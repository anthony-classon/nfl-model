"""Walk through games in date order and record what was knowable just before each kickoff.

Every rating is read first and updated afterwards, one game day at a time, so no feature can
see its own result. Betting lines are never read in this module (a test enforces that).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .sources import LINEUP_COLS
from .stadiums import hours_east, miles, stadium_key

# The only schedule columns the model may read. Prices are deliberately absent.
SAFE_COLS = ["game_id", "season", "game_type", "week", "gameday", "gametime", "home_team", "away_team",
             "home_score", "away_score", "location", "home_rest", "away_rest", "div_game", "roof",
             "surface", "temp", "wind", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name",
             "referee", "stadium_id", "stadium"]


@dataclass
class Params:
    k_points: float = 0.06      # how fast scoring ratings react to one game
    k_eff: float = 0.06         # how fast efficiency ratings react to one game
    carry: float = 0.6          # share of a team rating kept between seasons
    qb_prior_n: float = 200.0   # dropbacks of evidence before a QB's record outweighs the prior
    qb_prior: float = -0.06     # assumed EPA per dropback (vs. average) for an unknown QB
    qb_memory: float = 1200.0   # effective cap on remembered dropbacks
    ref_prior: float = 60.0     # games of evidence before a referee tendency is half believed
    crew_prior: float = 100.0


MARGIN_GROUPS = {
    "Team strength": ["d_points", "d_pass_off", "d_pass_def", "d_rush_off", "d_rush_def", "d_success"],
    "Quarterback": ["d_qb"],
    "Injuries and lineup": ["d_lost_ol", "d_lost_skill", "d_lost_front", "d_lost_back", "d_lost_yds"],
    "Home field, rest and travel": ["home", "home_playoff", "d_rest", "away_miles", "away_east", "altitude", "div"],
    "Weather and stadium": ["surface_change", "dome_team_cold", "wind_pass_edge"],
    "Referee crew": ["ref_home", "crew_home_pens"],
}
TOTAL_GROUPS = {
    "Team strength": ["t_league", "t_points_off", "t_points_def", "t_pass_off", "t_pass_def",
                      "t_rush_off", "t_rush_def", "t_success", "t_pace"],
    "Quarterback": ["t_qb"],
    "Injuries and lineup": ["t_lost_ol", "t_lost_skill", "t_lost_front", "t_lost_back", "t_lost_yds"],
    "Home field, rest and travel": ["neutral", "t_rest_short", "altitude", "div", "playoff", "late_season"],
    "Weather and stadium": ["indoor", "wind", "wind_strong", "cold", "hot", "precip", "turf"],
    "Referee crew": ["ref_total", "crew_pens"],
}
MARGIN_COLS = [c for v in MARGIN_GROUPS.values() for c in v]
TOTAL_COLS = [c for v in TOTAL_GROUPS.values() for c in v]


class Rating:
    """Opponent-adjusted offence and defence ratings for one statistic."""

    def __init__(self, k, carry, mean, k_mean=0.002):
        self.k, self.carry, self.mean, self.k_mean = k, carry, mean, k_mean
        self.off, self.dfn = defaultdict(float), defaultdict(float)

    def expect(self, team, opp):
        return self.mean + self.off[team] + self.dfn[opp]

    def update(self, team, opp, observed, adjust=0.0):
        if not np.isfinite(observed):
            return
        err = observed - adjust - self.expect(team, opp)
        self.off[team] += self.k * err
        self.dfn[opp] += self.k * err
        self.mean += self.k_mean * err

    def new_season(self):
        for d in (self.off, self.dfn):
            for t in d:
                d[t] *= self.carry


class Shrunk:
    """A running average pulled toward zero until there is enough evidence. None means unknown."""

    def __init__(self, prior):
        self.prior, self.s, self.n = prior, defaultdict(float), defaultdict(float)

    def get(self, key):
        if key is None:
            return 0.0
        return self.s[key] / (self.n[key] + self.prior)

    def add(self, key, value):
        if key is not None and np.isfinite(value):
            self.s[key] = self.s[key] * 0.99 + value
            self.n[key] = self.n[key] * 0.99 + 1


def is_indoor(roof):
    return roof in ("dome", "closed")


def typical_weather(games):
    """Fallbacks by calendar month for outdoor games with no reading (fixed constants)."""
    return {1: (36, 9), 2: (50, 8), 9: (72, 8), 10: (60, 9), 11: (49, 9), 12: (41, 9), 8: (78, 7)}


def build_features(games: pd.DataFrame, tables: dict, crews: pd.DataFrame, params: Params | None = None,
                   rating_scores: dict | None = None) -> pd.DataFrame:
    """`rating_scores` (game_id -> home, away) lets experiments teach the scoring ratings other numbers."""
    rating_scores = rating_scores or {}
    p = params or Params()
    games = games[SAFE_COLS].sort_values(["gameday", "gametime", "game_id"], kind="stable")
    team_stats = {(r.game_id, r.team): r for r in tables["team"].itertuples()}
    qb_stats = defaultdict(list)
    for r in tables["qb"].itertuples():
        qb_stats[(r.game_id, r.team)].append(r)
    wx = tables["weather"].set_index("game_id").to_dict("index")
    lost = {(r.game_id, r.team): r for r in tables["lineup"].itertuples()}
    ref_of = crews[crews.position == "Referee"].drop_duplicates("game_id").set_index("game_id").official_name.to_dict()
    crew_of = crews.groupby("game_id").official_name.apply(list).to_dict()
    typical = typical_weather(games)

    pts = Rating(p.k_points, p.carry, 21.5, 0.004)
    pas = Rating(p.k_eff, p.carry, 0.07)
    rus = Rating(p.k_eff, p.carry, -0.07)
    suc = Rating(p.k_eff, p.carry, 0.43)
    pace = Rating(p.k_eff, p.carry, 65.0)
    qb_s, qb_n = defaultdict(float), defaultdict(float)
    ref_total, ref_home = Shrunk(p.ref_prior), Shrunk(p.ref_prior)
    crew_pens, crew_home = Shrunk(p.crew_prior), Shrunk(p.crew_prior)
    hfa, pen_mean, pen_home_mean = 2.6, 12.5, -0.4
    home_base, home_roof, home_turf = {}, {}, {}

    def qb_value(q):
        return (qb_s[q] + p.qb_prior * p.qb_prior_n) / (qb_n[q] + p.qb_prior_n)

    def crew_avg(book, names):
        return float(np.mean([book.get(n) for n in names])) if names else 0.0

    rows, season = [], None
    for _, day in games.groupby("gameday", sort=True):
        s = int(day.season.iloc[0])
        if s != season:
            if season is not None:
                for r in (pts, pas, rus, suc, pace):
                    r.new_season()
            season = s
        seen = []
        for x in day.itertuples():
            h, a, gid = x.home_team, x.away_team, x.game_id
            neutral = x.location == "Neutral"
            stad = stadium_key(x.stadium_id, x.stadium)
            surface = x.surface if isinstance(x.surface, str) else None
            turf = None if surface is None else surface not in ("grass", "dessograss")
            if not neutral:
                home_base[h], home_roof[h] = stad, x.roof
                if turf is not None:
                    home_turf[h] = turf
            if turf is None:
                turf = home_turf.get(h, False)
            indoor = is_indoor(x.roof)
            w = wx.get(gid, {})
            month = x.gameday.month
            base_t, base_w = typical.get(month, (55, 9))

            def pick(*vals):
                for v in vals:
                    if v is not None and np.isfinite(v):
                        return float(v)
                return np.nan
            temp = 70.0 if indoor else pick(x.temp, w.get("wx_temp"), base_t)
            wind = 0.0 if indoor else pick(x.wind, w.get("wx_wind"), base_w)
            precip = 0.0 if indoor else pick(w.get("wx_precip"), 0.07)
            hq, aq = qb_value(x.home_qb_id), qb_value(x.away_qb_id)
            lh, la = lost.get((gid, h)), lost.get((gid, a))
            L = {c: (getattr(lh, c, 0.0), getattr(la, c, 0.0)) for c in LINEUP_COLS}
            crew = crew_of.get(gid, [])
            ref = x.referee if isinstance(x.referee, str) else ref_of.get(gid)
            exp_h, exp_a = pts.expect(h, a), pts.expect(a, h)
            playoff = x.game_type != "REG"
            rest_h = np.clip(x.home_rest, 4, 14) if np.isfinite(x.home_rest) else 7
            rest_a = np.clip(x.away_rest, 4, 14) if np.isfinite(x.away_rest) else 7
            pass_edge = (pas.expect(h, a) + hq) - (pas.expect(a, h) + aq)
            ah = home_base.get(a)
            f = {
                "game_id": gid, "season": s, "week": x.week, "gameday": x.gameday, "home_team": h, "away_team": a,
                # --- margin (home minus away)
                "d_points": exp_h - exp_a,
                "d_pass_off": pas.off[h] - pas.off[a], "d_pass_def": pas.dfn[a] - pas.dfn[h],
                "d_rush_off": rus.off[h] - rus.off[a], "d_rush_def": rus.dfn[a] - rus.dfn[h],
                "d_success": suc.expect(h, a) - suc.expect(a, h),
                "d_qb": hq - aq,
                **{"d_" + c: v[1] - v[0] for c, v in L.items()},
                "home": 0.0 if neutral else hfa, "home_playoff": float(playoff and not neutral),
                "d_rest": rest_h - rest_a,
                "away_miles": 0.0 if neutral else miles(ah, stad) / 1000,
                "away_east": 0.0 if neutral else hours_east(ah, stad),
                "altitude": float(stad in ("DEN00", "DEN99", "MEX00")), "div": float(x.div_game),
                "surface_change": float(not neutral and a in home_turf and home_turf[a] != turf),
                "dome_team_cold": max(0.0, 45 - temp) / 10 * float(is_indoor(home_roof.get(a)) and not neutral),
                "wind_pass_edge": pass_edge * max(0.0, wind - 10) / 10,
                "ref_home": 0.0 if neutral else ref_home.get(ref), "crew_home_pens": 0.0 if neutral else crew_avg(crew_home, crew),
                # --- total (home plus away)
                "t_league": 2 * pts.mean, "t_points_off": pts.off[h] + pts.off[a],
                "t_points_def": pts.dfn[h] + pts.dfn[a], "t_pass_off": pas.off[h] + pas.off[a],
                "t_pass_def": pas.dfn[h] + pas.dfn[a], "t_rush_off": rus.off[h] + rus.off[a],
                "t_rush_def": rus.dfn[h] + rus.dfn[a], "t_success": suc.expect(h, a) + suc.expect(a, h) - 2 * suc.mean,
                "t_pace": pace.expect(h, a) + pace.expect(a, h) - 2 * pace.mean, "t_qb": hq + aq,
                **{"t_" + c: v[1] + v[0] for c, v in L.items()},
                "neutral": float(neutral), "t_rest_short": float(rest_h < 6) + float(rest_a < 6),
                "playoff": float(playoff), "late_season": max(0, min(x.week, 18) - 9) / 9,
                "indoor": float(indoor), "wind": wind, "wind_strong": max(0.0, wind - 14),
                "cold": max(0.0, 40 - temp) / 10, "hot": max(0.0, temp - 80) / 10, "precip": precip, "turf": float(turf),
                "ref_total": ref_total.get(ref), "crew_pens": crew_avg(crew_pens, crew),
                # --- context for display and simple baselines
                "simple_margin": exp_h - exp_a + (0 if neutral else hfa), "simple_total": exp_h + exp_a,
                "temp_used": temp, "home_qb_value": hq, "away_qb_value": aq, "referee": ref,
                "margin": x.home_score - x.away_score, "total": x.home_score + x.away_score,
            }
            rows.append(f)
            if np.isfinite(f["margin"]):
                seen.append((x, f, neutral, crew, ref))
        # Results become visible only once the whole game day has been recorded.
        for x, f, neutral, crew, ref in seen:
            h, a, gid = x.home_team, x.away_team, x.game_id
            edge = 0.0 if neutral else hfa / 2
            ref_total.add(ref, f["total"] - f["simple_total"])
            if not neutral:
                ref_home.add(ref, f["margin"] - f["simple_margin"])
                hfa += 0.004 * (f["margin"] - f["simple_margin"])
            th, ta = team_stats.get((gid, h)), team_stats.get((gid, a))
            if th is not None and ta is not None:
                all_p, home_p = th.pens + ta.pens, th.pens - ta.pens
                for n in crew:
                    crew_pens.add(n, all_p - pen_mean)
                    if not neutral:
                        crew_home.add(n, home_p - pen_home_mean)
                pen_mean += 0.004 * (all_p - pen_mean)
                pen_home_mean += 0.004 * (home_p - pen_home_mean)
            hs, as_ = rating_scores.get(gid, (x.home_score, x.away_score))
            pts.update(h, a, hs, edge)
            pts.update(a, h, as_, -edge)
            for t, o, st in ((h, a, th), (a, h, ta)):
                if st is None:
                    continue
                rus.update(t, o, st.rush_epa)
                suc.update(t, o, st.success)
                pace.update(t, o, st.db + st.ru)
                qbs = qb_stats.get((gid, t), [])
                n_all = sum(q.n for q in qbs)
                played = sum(q.n * qb_value(q.qb) for q in qbs) / n_all if n_all else 0.0
                base = pas.expect(t, o)
                # The passing rating credits the cast only for what the quarterback does not explain.
                pas.update(t, o, st.pass_epa, played)
                for q in qbs:
                    qb_s[q.qb] += q.n * (q.epa - base)
                    qb_n[q.qb] += q.n
                    if qb_n[q.qb] > p.qb_memory:
                        qb_s[q.qb] *= p.qb_memory / qb_n[q.qb]
                        qb_n[q.qb] = p.qb_memory
    return pd.DataFrame(rows)
