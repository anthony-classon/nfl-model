"""Luck (L), special teams (S), late-season stakes (K). Usage: final_batch.py RAW_DIR design | test L S K"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nflmodel import live, sources as src  # noqa: E402
from nflmodel.features import MARGIN_COLS, TOTAL_COLS, build_features  # noqa: E402
from upgrades import errors  # noqa: E402

COLS = ["game_id", "season", "posteam", "defteam", "play_type", "epa", "touchdown", "td_team", "pass", "rush",
        "field_goal_result", "fg_prob", "fumble", "fumble_lost", "fumbled_1_team"]
DIV = {"AFC": ["BUF MIA NE NYJ", "BAL CIN CLE PIT", "HOU IND JAX TEN", "DEN KC LV LAC"],
       "NFC": ["DAL NYG PHI WAS", "CHI DET GB MIN", "ATL CAR NO TB", "ARI LA SF SEA"]}
CONF = {t: c for c, ds in DIV.items() for d in ds for t in d.split()}
DIVN = {t: (c, i) for c, ds in DIV.items() for i, d in enumerate(ds) for t in d.split()}


def play_tables(raw, seasons):
    luck, st, fg = defaultdict(float), {}, {}
    for s in seasons:
        p = pd.read_parquet(raw / f"pbp_{s}.parquet", columns=COLS)
        for c in ("posteam", "defteam", "td_team", "fumbled_1_team"):
            p[c] = p[c].replace(src.FRANCHISE)
        scrim = (p["pass"] == 1) | (p["rush"] == 1)
        odd = p[(p.touchdown == 1) & p.td_team.notna() & ~(scrim & (p.td_team == p.posteam))]
        for g, t in zip(odd.game_id, odd.td_team):
            luck[g, t] += 7.0
        k = p[(p.play_type == "field_goal") & p.fg_prob.notna()]
        over = 3 * ((k.field_goal_result == "made") - k.fg_prob)
        for (g, t), v in over.groupby([k.game_id, k.posteam]).sum().items():
            luck[g, t] += v
            fg[g, t] = v
        f = p[scrim & (p.fumble == 1) & (p.fumbled_1_team == p.posteam)]
        for g, o, d, lost in zip(f.game_id, f.posteam, f.defteam, f.fumble_lost.fillna(0)):
            luck[g, o] -= 4 * (lost - .5)      # a lost fumble cost up to 2 points more than an average one
            luck[g, d] += 4 * (lost - .5)
        k = p[p.play_type.isin(["kickoff", "punt", "field_goal", "extra_point"]) & p.epa.notna() & p.posteam.notna()]
        e = k.epa.clip(-7, 7)
        a, b = e.groupby([k.game_id, k.posteam]).sum(), e.groupby([k.game_id, k.defteam]).sum()
        for key, v in a.items():
            st[key] = st.get(key, 0) + v
        for key, v in b.items():
            st[key] = st.get(key, 0) - v
    return luck, st, fg


def special(games, st, fg, k=0.06, carry=0.6):
    r, kick, rows, season = defaultdict(float), defaultdict(float), [], None
    for day, d in games.sort_values(["gameday", "game_id"]).groupby("gameday"):
        if d.season.iloc[0] != season:
            season = d.season.iloc[0]
            for b in (r, kick):
                for t in b:
                    b[t] *= carry
        for g in d.itertuples():
            h, a = g.home_team, g.away_team
            rows.append((g.game_id, r[h] - r[a], r[h] + r[a], kick[h] - kick[a], kick[h] + kick[a]))
        for g in d.itertuples():
            h, a = g.home_team, g.away_team
            if (g.game_id, h) in st:
                err = st[g.game_id, h] - (r[h] - r[a])
                r[h] += k * err
                r[a] -= k * err
                for t in (h, a):
                    kick[t] += k * (fg.get((g.game_id, t), 0.0) - kick[t])
    return pd.DataFrame(rows, columns=["game_id", "d_st", "t_st", "d_fg", "t_fg"])


def stakes(games):
    """Eliminated, or place in the conference fixed, judged from wins alone before each game day's week."""
    rows = []
    for s, d in games[(games.game_type == "REG") & (games.season >= 2002)].groupby("season"):
        spots = 7 if s >= 2020 else 6
        left = pd.concat([d.home_team, d.away_team]).value_counts().to_dict()
        win = dict.fromkeys(left, 0.0)
        for w, x in d.groupby("week"):
            if w >= 15:
                best = {t: win[t] + left[t] for t in win}
                flag = {}
                for t in win:
                    conf = [o for o in win if CONF[o] == CONF[t] and o != t]
                    div_max = max(win[o] for o in conf if DIVN[o] == DIVN[t])
                    out = best[t] < div_max and sum(win[o] > best[t] for o in conf) >= spots
                    ahead = sum(win[o] > best[t] for o in conf)
                    fixed = all(best[o] < win[t] or win[o] > best[t] for o in conf)
                    flag[t] = (float(out), float(fixed and ahead < spots))
                for g in x.itertuples():
                    h, a = flag[g.home_team], flag[g.away_team]
                    rows.append((g.game_id, h[0] - a[0], h[0] + a[0], h[1] - a[1], h[1] + a[1]))
            for g in x.itertuples():
                left[g.home_team] -= 1
                left[g.away_team] -= 1
                if np.isfinite(g.home_score):
                    m = g.home_score - g.away_score
                    win[g.home_team] += .5 * (1 + np.sign(m))
                    win[g.away_team] += .5 * (1 - np.sign(m))
    return pd.DataFrame(rows, columns=["game_id", "d_out", "t_out", "d_fixed", "t_fixed"])


def cols(s=None, k=False):
    m, t = list(MARGIN_COLS), list(TOTAL_COLS)
    if s:
        m, t = m + ["d_st"], t + ["t_st"]
        if s == "both":
            m, t = m + ["d_fg"], t + ["t_fg"]
    if k:
        m, t = m + ["d_out", "d_fixed"], t + ["t_out", "t_fixed"]
    return m, t


def compare(base, new, level):
    d = pd.DataFrame({"wk": base.season * 100 + base.week, "m": base.em - new.em, "t": base.et - new.et})
    d["s"] = (d.m + d.t) / 2
    g = d.groupby("wk")[["s"]].sum().assign(n=d.groupby("wk").size()).to_numpy()
    rng = np.random.default_rng(0)
    b = [(x := g[rng.integers(0, len(g), len(g))].sum(0))[0] / x[1] for _ in range(6000)]
    return d.m.mean(), d.t.mean(), d.s.mean(), np.quantile(b, 1 - level)


if __name__ == "__main__":
    raw, design = Path(sys.argv[1]), sys.argv[2] == "design"
    games, crews, hist, new = live.load_all(raw, 1e6)
    if design:
        games = games[games.season <= 2014]
    parts = {k: [hist[k]] for k in src.TABLES}
    for y in ([] if design else new):
        t = src.build_season(y, raw, games)
        for k in src.TABLES:
            parts[k].append(t[k])
    tables = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    luck, st, fg = play_tables(raw, sorted(games.season.unique()))
    extra = special(games, st, fg).merge(stakes(games), on="game_id", how="left").fillna(0.0).merge(games[["game_id", "week"]], on="game_id")

    def feats(scale=0.0, start=15):
        adj = {g.game_id: (g.home_score - scale * luck.get((g.game_id, g.home_team), 0), g.away_score - scale * luck.get((g.game_id, g.away_team), 0))
               for g in games.itertuples() if np.isfinite(g.home_score)}
        e = extra.copy()
        e.loc[e.week < start, ["d_out", "t_out", "d_fixed", "t_fixed"]] = 0.0
        return build_features(games, tables, crews, rating_scores=adj).merge(e.drop(columns="week"), on="game_id")

    say = lambda n, r: print(f"{n:26s} margin {r[0]:+.2f}  total {r[1]:+.2f}  score {r[2]:+.2f}  low end {r[3]:+.2f}", flush=True)
    S = (2006, 2014) if design else (2015, 2026)
    f0 = feats()
    base = errors(f0, S, cols())
    if design:
        for n, sc in (("L full", 1.0), ("L half", .5)):
            say(n, compare(base, errors(feats(sc), S, cols()), .9))
        for n, v in (("S both", "both"), ("S net only", "net")):
            say(n, compare(base, errors(f0, S, cols(v)), .9))
        for w in (15, 17):
            say(f"K from week {w}", compare(base, errors(feats(0, w), S, cols(k=True)), .9))
        v = pd.Series(luck)
        print("luck points per team-game: mean %.2f sd %.2f" % (v.mean(), v.std()))
        print("flags:", (extra[["t_out", "t_fixed"]].sum()).to_dict())
        x = extra[extra.game_id.str.startswith("2007_17") | extra.game_id.str.startswith("2009_17")]
        print(x[x.t_fixed > 0][["game_id", "d_out", "d_fixed"]].to_string(index=False))
    else:
        L, Sv, K = float(sys.argv[3]), sys.argv[4], int(sys.argv[5])
        passed = []
        runs = {"L": (feats(L), cols()), "S": (f0, cols(Sv)), "K": (feats(0, K), cols(k=True))}
        for n, (f, c) in runs.items():
            r = compare(base, errors(f, S, c), .97)
            say(n, r)
            ok = bool(r[3] > 0 and min(r[0], r[1]) > -.5)
            print("   ", "PASS" if ok else "FAIL")
            passed += [n] * ok
        if len(passed) > 1:
            f = feats(L if "L" in passed else 0, K)
            say("+".join(passed), compare(base, errors(f, S, cols(Sv if "S" in passed else None, "K" in passed)), .97))
        print(len(base), "games")
