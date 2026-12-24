"""Walk-forward test: every season is predicted by a model fitted only on earlier seasons."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import GameModel

# Settings were chosen on the tuning seasons only. The test seasons were not used to pick anything.
TUNE = (2006, 2014)
TEST = (2015, 2026)


def payout(ml):
    """Profit on a 1-unit stake at American odds."""
    ml = np.asarray(ml, float)
    return np.where(ml > 0, ml / 100, 100 / np.abs(np.where(ml == 0, np.nan, ml)))


def walk_forward(feats, first, last, model_factory=GameModel):
    out = []
    for s in range(first, last + 1):
        d = feats[(feats.season == s) & feats.margin.notna()]
        if d.empty:
            continue
        m = model_factory().fit(feats[feats.season < s])
        p = m.predict(d)
        out.append(pd.concat([d[["game_id", "season", "week", "gameday", "home_team", "away_team", "margin", "total",
                                 "simple_margin", "simple_total"]], p], axis=1).assign(sd_m=m.sd_m, sd_t=m.sd_t, _m=s))
        out[-1].attrs = {}
        walk_forward.models[s] = m
    return pd.concat(out, ignore_index=True)


walk_forward.models = {}


def attach_market(pred, games):
    cols = ["game_id", "spread_line", "total_line", "home_moneyline", "away_moneyline", "home_spread_odds",
            "away_spread_odds", "over_odds", "under_odds"]
    return pred.merge(games[cols], on="game_id", how="left")


def candidate_bets(df, models):
    """Best side in every market for every game, with the model's expected value at the listed price."""
    rows = []
    for s, d in df.groupby("season"):
        m = models[s]
        ph, push = m.cover_probs(d.pred_margin.to_numpy(), d.spread_line.to_numpy())
        ov, tpush = m.over_probs(d.pred_total.to_numpy(), d.total_line.to_numpy())
        cover, over = d.margin - d.spread_line, d.total - d.total_line
        sides = [
            ("spread", "home", ph, push, d.home_spread_odds, np.sign(cover)),
            ("spread", "away", 1 - ph - push, push, d.away_spread_odds, -np.sign(cover)),
            ("total", "over", ov, tpush, d.over_odds, np.sign(over)),
            ("total", "under", 1 - ov - tpush, tpush, d.under_odds, -np.sign(over)),
            ("moneyline", "home", d.p_home.to_numpy(), 0, d.home_moneyline, np.sign(d.margin)),
            ("moneyline", "away", 1 - d.p_home.to_numpy(), 0, d.away_moneyline, -np.sign(d.margin)),
        ]
        for market, side, p, q, odds, res in sides:
            pay = payout(odds)
            rows.append(pd.DataFrame({"game_id": d.game_id, "season": s, "week": d.week, "market": market, "side": side,
                                      "p": p, "odds": odds, "ev": p * pay - (1 - p - q), "result": res,
                                      "profit": np.where(res > 0, pay, np.where(res < 0, -1.0, 0.0))}))
    b = pd.concat(rows, ignore_index=True)
    b = b[b.ev.notna() & b.result.notna()]
    return b.sort_values("ev", ascending=False).drop_duplicates(["game_id", "market"])


def roi_table(bets, thresholds=(0.0, 0.03, 0.05, 0.10, 0.15), seed=0):
    rng, rows = np.random.default_rng(seed), []
    for mk, b in bets.groupby("market"):
        for t in thresholds:
            x = b[b.ev >= t]
            if len(x) < 2:
                continue
            pr = x.profit.to_numpy()
            boot = pr[rng.integers(0, len(pr), (2000, len(pr)))].mean(1)
            dec = x[x.result != 0]
            rows.append({"market": mk, "min_ev": t, "bets": len(x), "win_rate": (dec.result > 0).mean(),
                         "roi": pr.mean(), "lo": np.quantile(boot, .025), "hi": np.quantile(boot, .975)})
    return pd.DataFrame(rows)


def market_prob(df):
    a, b = 1 / (1 + payout(df.home_moneyline)), 1 / (1 + payout(df.away_moneyline))
    return a / (a + b)


def accuracy(df):
    d = df[df.margin != 0]
    y = (d.margin > 0).astype(float)
    def ll(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    r = {"games": len(df), "win_acc": float(((d.pred_margin > 0) == (y > 0)).mean()),
         "logloss": ll(d.p_home), "brier": float(((d.p_home - y) ** 2).mean()),
         "margin_mae": float((df.margin - df.pred_margin).abs().mean()),
         "total_mae": float((df.total - df.pred_total).abs().mean()),
         "margin_rmse": float(((df.margin - df.pred_margin) ** 2).mean() ** .5),
         "total_rmse": float(((df.total - df.pred_total) ** 2).mean() ** .5)}
    if "spread_line" in df:
        e = d[d.spread_line != 0]
        r |= {"mkt_win_acc": float(((e.spread_line > 0) == (e.margin > 0)).mean()),
              "mkt_margin_mae": float((df.margin - df.spread_line).abs().mean()),
              "mkt_total_mae": float((df.total - df.total_line).abs().mean()),
              "mkt_margin_rmse": float(((df.margin - df.spread_line) ** 2).mean() ** .5),
              "mkt_total_rmse": float(((df.total - df.total_line) ** 2).mean() ** .5)}
        k = d.home_moneyline.notna() & d.away_moneyline.notna()
        yk, pk, mk = y[k], np.clip(d.p_home[k], 1e-6, 1), np.clip(market_prob(d[k]), 1e-6, 1 - 1e-6)
        r |= {"logloss_priced": float(-(yk * np.log(pk) + (1 - yk) * np.log(1 - pk)).mean()),
              "mkt_logloss": float(-(yk * np.log(mk) + (1 - yk) * np.log(1 - mk)).mean())}
    return r


def by_season(df, bets):
    """Accuracy and paper-bet return for each season."""
    out = []
    for s, d in df.groupby("season"):
        a = accuracy(d)
        b = bets[bets.season == s].groupby("market").profit.mean()
        out.append({"season": int(s), **{k: a[k] for k in ("games", "win_acc", "mkt_win_acc", "margin_mae", "mkt_margin_mae", "total_mae", "mkt_total_mae")},
                    "roi": {m: float(b[m]) for m in b.index}})
    return out


def calibration(df):
    """When the model gave a favorite 60-70%, how often did it win?"""
    d = df[df.margin != 0]
    p = np.where(d.p_home >= .5, d.p_home, 1 - d.p_home)
    won = np.where(d.p_home >= .5, d.margin > 0, d.margin < 0)
    out = []
    for lo, hi in ((.5, .6), (.6, .7), (.7, .8), (.8, 1.0)):
        k = (p >= lo) & (p < hi)
        out.append({"lo": lo, "hi": hi, "games": int(k.sum()), "said": float(p[k].mean()), "won": float(won[k].mean())})
    return out


def game_rows(df, bets):
    """Compact per-game records for the page: one list per game, newest first."""
    picked = {}
    for b in bets.itertuples():
        picked.setdefault(b.game_id, []).append([b.market, b.side, round(float(b.profit), 2)])
    r1 = lambda v: None if pd.isna(v) else round(float(v), 1)
    d = df.sort_values(["gameday", "game_id"], ascending=False)
    return [[int(x.season), int(x.week), str(x.gameday)[:10], x.away_team, x.home_team, int(x.total - x.margin) // 2, int(x.total + x.margin) // 2,
             r1(x.pred_margin), r1(x.spread_line), r1(x.pred_total), r1(x.total_line), round(float(x.p_home), 3), picked.get(x.game_id, [])]
            for x in d.itertuples()]


def added_information(df):
    """Regress (result - line) on (model - line). Zero means the model adds nothing to the market;
    one means the model is right whenever they disagree."""
    out = {}
    for name, y, p, l in (("margin", "margin", "pred_margin", "spread_line"), ("total", "total", "pred_total", "total_line")):
        d = df[df[l].notna()]
        x, e = (d[p] - d[l]).to_numpy(), (d[y] - d[l]).to_numpy()
        X = np.column_stack([np.ones(len(x)), x])
        b, *_ = np.linalg.lstsq(X, e, rcond=None)
        r = e - X @ b
        se = np.sqrt((r @ r / (len(x) - 2)) * np.linalg.inv(X.T @ X)[1, 1])
        out[name] = {"weight": float(b[1]), "se": float(se)}
    return out
