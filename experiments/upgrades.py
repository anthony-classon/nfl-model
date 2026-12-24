"""Test the player-value (A) and preseason (B) upgrades. Usage: upgrades.py RAW_DIR design|test [mode fade]"""
import functools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import talent as tl  # noqa: E402
from nflmodel import backtest as bt, live, sources as src  # noqa: E402
from nflmodel.features import MARGIN_COLS, TOTAL_COLS, build_features  # noqa: E402
from nflmodel.model import GameModel  # noqa: E402

SNAP_COUNT = ["lost_ol", "lost_skill", "lost_front", "lost_back"]
A = (["d_val_off", "d_val_def"], ["t_val_off", "t_val_def"])
B = (["d_net_off", "d_net_def", "d_new_coach"], ["t_net_off", "t_net_def", "t_new_coach"])


def load(raw):
    games, crews, hist, new = live.load_all(raw, 1e6)
    parts = {k: [hist[k]] for k in src.TABLES}
    for s in new:
        t = src.build_season(s, raw, games)
        for k in src.TABLES:
            parts[k].append(t[k])
    f = build_features(games, {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}, crews)
    vals = tl.Values(pd.read_parquet(raw / "contracts.parquet"), pd.read_csv(raw / "draft.csv", low_memory=False))
    lost, net, prev = {}, {}, {}
    for s in range(2013, int(f.season.max()) + 1):
        snap, ros = tl.read_season(s, raw)
        if prev:
            for t, v in tl.turnover(s, prev, ros, vals).items():
                net[(s, t)] = v
        if s >= src.FIRST_LINEUP_SEASON:
            miss = {}
            src.lineups(s, raw, games, pd.DataFrame(columns=["game_id", "team", "pid", "share"]), collect=miss)
            for r in tl.lost_value(s, raw, games, vals, miss, prev).itertuples():
                lost[(r.game_id, r.team)] = (r.lost_val_off, r.lost_val_def)
        prev = tl.season_usage(snap)
    # A head coach is new if someone else coached the team's last game of the season before.
    coach, last, new_coach, n_games, played = games.set_index("game_id"), {}, {}, {}, {}
    for g in games.sort_values("gameday", kind="stable").itertuples():
        for t, c in ((g.home_team, g.home_coach), (g.away_team, g.away_coach)):
            if (g.season, t) not in new_coach:
                new_coach[(g.season, t)] = float(t in last and last[t] != c)
            last[t] = c
            n_games[(g.game_id, t)] = played.get((g.season, t), 0)
            played[(g.season, t)] = played.get((g.season, t), 0) + 1
    z = (0.0, 0.0)
    for i, name in enumerate(("off", "def")):
        h = np.array([lost.get((g, t), z)[i] for g, t in zip(f.game_id, f.home_team)])
        a = np.array([lost.get((g, t), z)[i] for g, t in zip(f.game_id, f.away_team)])
        f["d_val_" + name], f["t_val_" + name] = a - h, a + h
    for side in ("home", "away"):
        k = list(zip(f.season, f[side + "_team"]))
        for n in ("net_off", "net_def"):
            f[f"{side}_{n}"] = [net.get(x, {}).get(n, 0.0) for x in k]
        f[f"{side}_new_coach"] = [new_coach.get(x, 0.0) if x[0] >= 2014 else 0.0 for x in k]
        f[f"{side}_n"] = [n_games[(g, t)] for g, t in zip(f.game_id, f[side + "_team"])]
    return f, games


def with_fade(f, fade):
    f = f.copy()
    wh, wa = ((1 - f[s + "_n"] / fade).clip(lower=0) for s in ("home", "away"))
    for n in ("net_off", "net_def", "new_coach"):
        h, a = f["home_" + n] * wh, f["away_" + n] * wa
        f["d_" + n], f["t_" + n] = h - a, h + a
    return f


def columns(a=None, b=False):
    m, t = list(MARGIN_COLS), list(TOTAL_COLS)
    if a == "replace":
        m, t = ([c for c in x if c[2:] not in SNAP_COUNT] for x in (m, t))
    if a:
        m, t = m + A[0], t + A[1]
    if b:
        m, t = m + B[0], t + B[1]
    return m, t


def errors(f, seasons, cols):
    p = bt.walk_forward(f, *seasons, functools.partial(GameModel, margin_cols=cols[0], total_cols=cols[1]))
    p["em"], p["et"] = (p.margin - p.pred_margin) ** 2, (p.total - p.pred_total) ** 2
    return p


def compare(base, new, seed=0):
    d = pd.DataFrame({"wk": base.season * 100 + base.week, "m": base.em - new.em, "t": base.et - new.et})
    d["s"] = (d.m + d.t) / 2
    g = d.groupby("wk")[["m", "t", "s"]].sum().assign(n=d.groupby("wk").size()).to_numpy()
    rng = np.random.default_rng(seed)
    b = np.array([(x := g[rng.integers(0, len(g), len(g))].sum(0))[:3] / x[3] for _ in range(4000)])
    return {"margin": d.m.mean(), "total": d.t.mean(), "score": d.s.mean(), "score_low90": np.quantile(b[:, 2], .10),
            "margin_low90": np.quantile(b[:, 0], .10), "total_low90": np.quantile(b[:, 1], .10)}


if __name__ == "__main__":
    f, games = load(Path(sys.argv[1]))
    show = lambda n, r: print(f"{n:22s}" + "  ".join(f"{k} {v:+.2f}" for k, v in r.items()))
    print("Drop in squared error versus the current model (positive is better)")
    if sys.argv[2] == "design":
        f, S = f[f.season <= 2020], (2016, 2020)
        base = errors(f, S, columns())
        for mode in ("add", "replace"):
            show(f"A {mode}", compare(base, errors(f, S, columns(mode))))
        for fade in (6, 10, 17):
            show(f"B fade {fade}", compare(base, errors(with_fade(f, fade), S, columns(b=True))))
        d = f[f.season == 2019].drop_duplicates("home_team").sort_values("home_net_off")
        print(d[["season", "home_team", "home_net_off", "home_net_def", "home_new_coach"]].iloc[[0, 1, 2, -3, -2, -1]].to_string())
        print(f[f.season == 2019][["d_val_off", "d_val_def", "t_val_off", "t_val_def"]].describe().round(2).to_string())
    else:
        mode, fade = sys.argv[3], int(sys.argv[4])
        f, S = with_fade(f, fade), (2021, 2026)
        base = errors(f, S, columns())
        for n, c in (("A player value", columns(mode)), ("B preseason", columns(b=True)), ("A and B", columns(mode, True))):
            r = compare(base, errors(f, S, c))
            show(n, r)
            print("   ", "PASS" if r["score_low90"] > 0 and min(r["margin"], r["total"]) > -.5 else "FAIL")
        print(len(base), "games")
