"""python -m nflmodel [predict | backtest | history]"""
import argparse
import json
from datetime import datetime, timezone

from . import backtest as bt
from . import live, page
from . import sources as src
from .features import MARGIN_GROUPS, TOTAL_GROUPS, build_features
from .model import GameModel

BT = src.ROOT / "data" / "backtest.json"
BT_GAMES = src.ROOT / "data" / "backtest_games.json"


def run_backtest(raw):
    import functools

    import numpy as np
    import pandas as pd
    games, crews, hist, new = live.load_all(raw, 12)
    parts = {k: [hist[k]] for k in src.TABLES}
    for s in new:
        src.download_season(s, raw, 12)
        t = src.build_season(s, raw, games)
        for k in src.TABLES:
            parts[k].append(t[k])
    f = build_features(games, {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}, crews)
    p = bt.walk_forward(f, *bt.TEST)
    models = dict(bt.walk_forward.models)
    p = bt.attach_market(p, games)
    cand = bt.candidate_bets(p, models)
    roi, picks = bt.roi_table(cand), cand[cand.ev >= live.MIN_EV]
    rng, ab = np.random.default_rng(0), {}
    for g in MARGIN_GROUPS:
        fac = functools.partial(GameModel, margin_cols=[c for k, v in MARGIN_GROUPS.items() if k != g for c in v],
                                total_cols=[c for k, v in TOTAL_GROUPS.items() if k != g for c in v])
        q = bt.walk_forward(f, *bt.TEST, fac)
        for y in ("margin", "total"):
            d = ((q[y] - q["pred_" + y]) ** 2 - (p[y] - p["pred_" + y]) ** 2).to_numpy()
            b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
            ab.setdefault(g, {})[y] = [round(float(v), 2) for v in (d.mean(), np.quantile(b, .025), np.quantile(b, .975))]
    out = {"seasons": [int(p.season.min()), int(p.season.max())], "through": str(p.gameday.max())[:10], "accuracy": bt.accuracy(p),
           "added_information": bt.added_information(p), "roi": roi.to_dict("records"),
           "at_min_ev": roi[roi.min_ev == live.MIN_EV].set_index("market").drop(columns="min_ev").to_dict("index"),
           "error_added_by_removing": ab, "by_season": bt.by_season(p, picks), "calibration": bt.calibration(p)}
    BT_GAMES.write_text(json.dumps(bt.game_rows(p, picks), separators=(",", ":")))
    BT.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(prog="nflmodel", description=__doc__)
    ap.add_argument("cmd", choices=["predict", "backtest", "history"])
    ap.add_argument("--raw", type=lambda s: src.Path(s), default=live.RAW, help="download cache")
    ap.add_argument("--max-age", type=float, default=0.2, help="reuse downloads younger than this many hours")
    ap.add_argument("--no-log", action="store_true", help="do not append to the prediction log")
    ap.add_argument("--through", type=int, help="history: last finished season to store")
    a = ap.parse_args()
    if a.cmd == "history":
        src.build_history(a.raw, a.through or datetime.now().year - 1)
    elif a.cmd == "backtest":
        run_backtest(a.raw)
    else:
        now = datetime.now(timezone.utc)
        recs, _, games = live.predict(now, a.raw, max_age=a.max_age)
        if not a.no_log:
            live.log(recs, now)
        graded, bets = live.grade(games)
        site = src.ROOT / "site"
        site.mkdir(exist_ok=True)
        (site / BT_GAMES.name).write_bytes(BT_GAMES.read_bytes())
        (site / "index.html").write_text(page.render(recs, json.loads(BT.read_text()), graded, live.gate(bets), now, live.MIN_EV))
        for r in recs:
            print(f"{r['kind']:8s}{r['away']:>4s} at {r['home']:<4s} {page.by(r['home'], r['away'], r['pred_margin']):>13s}  total {r['pred_total']:.1f}  "
                  f"home win {r['p_home']:.0%}  line {r['market']['spread_line']}/{r['market']['total_line']}")


if __name__ == "__main__":
    main()
