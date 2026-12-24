"""Test time zone (C) and travel pattern (D). Usage: travel.py RAW_DIR design | test C_FORM D_FORM"""
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nflmodel import live, sources as src  # noqa: E402
from nflmodel.features import MARGIN_COLS, TOTAL_COLS, build_features  # noqa: E402
from nflmodel.stadiums import ZONE, miles, shift, stadium_key  # noqa: E402
from upgrades import errors  # noqa: E402

def travel(games):
    base, prev, road, rows = {}, {}, {}, []
    home = games[games.location != "Neutral"].groupby(["season", "home_team"]).stadium_id.agg(lambda s: s.value_counts().index[0]).to_dict()
    season = None
    for g in games.sort_values(["gameday", "gametime"], kind="stable").itertuples():
        if g.season != season:
            season, prev, road = g.season, {}, {}
        t = g.gametime if isinstance(g.gametime, str) else "13:00"
        when = datetime.strptime(f"{str(g.gameday)[:10]} {t}", "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("America/New_York"))
        here, r = stadium_key(g.stadium_id, g.stadium), {"game_id": g.game_id}
        for side, team in (("h", g.home_team), ("a", g.away_team)):
            hb = home.get((g.season, team), here)
            away = side == "a" or g.location == "Neutral"
            s = shift(hb, here, when) if away else 0.0
            clock = when.astimezone(ZoneInfo(ZONE[hb]))
            hour = clock.hour + clock.minute / 60
            hour += 24 if hour < 6 else 0
            road[team] = road.get(team, 0) + 1 if away else 0
            saved = 0.0
            if away and team in prev:
                p, day = prev[team]
                if (g.gameday - day).days <= 8 and p != hb:
                    saved = max(0.0, abs(s) - abs(shift(p, here, when)))
            prev[team] = (here, g.gameday)
            r |= {side + "_east": max(s, 0), side + "_west": max(-s, 0), side + "_early": max(0, 12 - hour), side + "_late": max(0, hour - 19),
                  side + "_road": float(road[team] >= 2), side + "_saved": saved, side + "_miles": miles(hb, here) / 1000 if g.location == "Neutral" else 0.0}
        rows.append(r)
    d = pd.DataFrame(rows)
    out = d[["game_id"]].copy()
    for n in ("east", "west", "early", "late", "road", "saved", "miles"):
        out["x_" + n] = d["a_" + n] - d["h_" + n]
    return out, d


FORMS = {"C": {"full": ["x_east", "x_west", "x_early", "x_late"], "short": ["x_east", "x_west"]},
         "D": {"full": ["x_road", "x_saved", "x_miles"], "short": ["x_road", "x_saved"]}}


def cols(c=None, d=None):
    m = [x for x in MARGIN_COLS if not (c and x == "away_east")]
    return m + (FORMS["C"][c] if c else []) + (FORMS["D"][d] if d else []), TOTAL_COLS


def compare(base, new):
    d = pd.DataFrame({"wk": base.season * 100 + base.week, "m": base.em - new.em})
    g = d.groupby("wk").m.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(0)
    b = [(x := g[rng.integers(0, len(g), len(g))].sum(0))[0] / x[1] for _ in range(4000)]
    return d.m.mean(), np.quantile(b, .10), np.quantile(b, .90)


if __name__ == "__main__":
    raw = Path(sys.argv[1])
    games, crews, hist, new = live.load_all(raw, 1e6)
    parts = {k: [hist[k]] for k in src.TABLES}
    for s in new:
        t = src.build_season(s, raw, games)
        for k in src.TABLES:
            parts[k].append(t[k])
    f = build_features(games, {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}, crews)
    x, detail = travel(games)
    f = f.merge(x, on="game_id")
    say = lambda n, r: print(f"{n:28s} margin error drop {r[0]:+.2f}   80% range {r[1]:+.2f} to {r[2]:+.2f}")
    if sys.argv[2] == "design":
        f, S = f[f.season <= 2014], (2006, 2014)
        base = errors(f, S, cols())
        for n, k in (("C full", ("full", None)), ("C short", ("short", None)), ("D full", (None, "full")), ("D short", (None, "short"))):
            say(n, compare(base, errors(f, S, cols(*k))))
        chk = detail.set_index("game_id")
        for gid in ("2013_01_SEA_CAR", "2014_01_SD_ARI", "2011_07_CHI_TB", "2013_17_GB_CHI"):
            if gid in chk.index:
                print(gid, chk.loc[gid].round(1).to_dict())
        print("games with hours saved:", int((detail.a_saved > 0).sum()), " road streaks:", int(detail.a_road.sum()))
    else:
        c, d = sys.argv[3:5]
        S = (2015, 2026)
        base = errors(f, S, cols())
        for n, k in (("C time zone and body clock", (c, None)), ("D travel pattern", (None, d)), ("C and D", (c, d))):
            r = compare(base, errors(f, S, cols(*k)))
            say(n, r)
            print("   ", "PASS" if r[1] > 0 else "FAIL")
        from nflmodel.model import GameModel
        m = GameModel(margin_cols=cols(c, d)[0]).fit(f[f.season < 2026])
        print("points per unit:", {k: round(float(v), 2) for k, v, in zip(m.m.cols, m.m.coef / m.m.sd) if k.startswith("x_")})
        print(len(base), "games")
