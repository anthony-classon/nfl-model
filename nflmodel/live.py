"""Predict upcoming games, log the predictions, and grade the finished ones."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from . import backtest as bt
from . import sources as src
from .due import WINDOW, kickoff_utc
from .features import MARGIN_GROUPS, TOTAL_GROUPS, build_features, is_indoor
from .model import GameModel
from .stadiums import COORDS, ZONE, shift, stadium_key

RAW = src.ROOT / ".cache"
PRED = src.ROOT / "data" / "predictions"
LOG = PRED / "log.csv"
OVERRIDES = src.ROOT / "overrides.csv"
RETRACTABLE = {"ATL97", "DAL00", "HOU00", "IND00", "PHO00"}

# Fixed before any live game was graded. Do not loosen these after seeing results.
MIN_EV = 0.05            # smallest model edge that counts as a paper bet
GATE_BETS = 300          # live paper bets a market needs before it can pass

ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={}"
METEO = "https://api.open-meteo.com/v1/forecast"


def get_json(url, params=None):
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


# ------------------------------------------------------------- live lookups

def forecast(stadium_id, kickoff):
    """Average temperature and wind over the three hours from kickoff, and whether it is wet."""
    lat, lon = COORDS[stadium_id]
    j = get_json(METEO, {"latitude": lat, "longitude": lon, "hourly": "temperature_2m,wind_speed_10m,precipitation",
                         "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "timezone": "UTC",
                         "start_date": f"{kickoff:%Y-%m-%d}", "end_date": f"{kickoff + timedelta(hours=4):%Y-%m-%d}"})["hourly"]
    return summarize_forecast(j, kickoff)


def summarize_forecast(hourly, kickoff):
    t = pd.to_datetime(pd.Series(hourly["time"]), utc=True)
    start = pd.Timestamp(kickoff).floor("h")
    k = ((t >= start) & (t < start + pd.Timedelta(hours=3))).to_numpy()
    if not k.any():
        raise ValueError("forecast does not cover kickoff")
    avg = lambda c: float(np.mean(np.array(hourly[c], float)[k]))
    wet = float(np.sum(np.array(hourly["precipitation"], float)[k])) >= 1.0
    out = {"wx_temp": avg("temperature_2m"), "wx_wind": avg("wind_speed_10m"), "wx_precip": float(wet)}
    if not np.isfinite([out["wx_temp"], out["wx_wind"]]).all():
        raise ValueError("forecast has gaps")
    return out


def parse_espn(j):
    """Officials, and ESPN athlete ids ruled out, from a game summary."""
    crew = [(o.get("displayName") or o.get("fullName"), (o.get("position") or {}).get("name", ""))
            for o in (j.get("gameInfo") or {}).get("officials") or []]
    out = set()
    for t in j.get("injuries") or []:
        for i in t.get("injuries") or []:
            if str(i.get("status", "")).lower() in ("out", "injured reserve", "doubtful", "suspension"):
                out.add(str((i.get("athlete") or {}).get("id")))
    return [c for c in crew if c[0]], out


def body_clocks(games, game, kickoff):
    """Time zones crossed and the local time at home when the game kicks off, for each travelling team."""
    here, out = stadium_key(game.stadium_id, game.stadium), {}
    own = games[(games.season == game.season) & (games.location != "Neutral")]
    for team in (game.away_team, game.home_team):
        if team == game.home_team and game.location != "Neutral":
            continue
        base = own[own.home_team == team].stadium_id.mode()
        if len(base) and base[0] in ZONE and here in ZONE:
            out[team] = {"hours": shift(base[0], here, kickoff), "clock": f"{kickoff.astimezone(ZoneInfo(ZONE[base[0]])):%-I:%M %p}"}
    return out


def read_overrides():
    """Optional hand corrections: game_id, field (home_qb_id, away_qb_id, referee, roof), value."""
    if not OVERRIDES.exists():
        return []
    o = pd.read_csv(OVERRIDES, dtype=str, comment="#")
    return list(o.dropna().itertuples(index=False))


# ------------------------------------------------------------------ predict

def backup_qb(team, out, roster, qb_table):
    """Most-used available quarterback on the roster when the listed starter is ruled out."""
    ok = roster[(roster.team == team) & (roster.position == "QB") & (roster.status.isin(["ACT", "INA"])) & ~roster.gsis_id.isin(out)]
    if ok.empty:
        return None
    n = qb_table[qb_table.qb.isin(ok.gsis_id)].groupby("qb").n.sum()
    best = n.idxmax() if len(n) else ok.gsis_id.iloc[0]
    return best, ok.set_index("gsis_id").full_name[best]


def load_all(raw=RAW, max_age=0.2):
    games = src.load_games(raw, max_age)
    crews = src.load_officials(raw, max_age)
    hist = src.load_history()
    built_to = int(hist["team"].season.max())
    played = games[games.home_score.notna()]
    return games, crews, hist, [s for s in sorted(played.season.unique()) if s > built_to]


def predict(now=None, raw=RAW, days=8, online=True, max_age=0.2):
    now = now or datetime.now(timezone.utc)
    games, crews, hist, new_seasons = load_all(raw, max_age)
    games = games.copy()
    kick = {r.game_id: kickoff_utc(r.gameday, r.gametime) for r in games[games.home_score.isna()].itertuples()
            if isinstance(r.gametime, str)}
    soon = [g for g, k in kick.items() if now < k <= now + timedelta(days=days)]
    for r in read_overrides():
        if r.field in ("home_qb_id", "away_qb_id", "referee", "roof"):
            games.loc[games.game_id == r.game_id, r.field] = r.value
    parts = {k: [hist[k]] for k in src.TABLES}
    status, extra_out, wx_rows, crew_rows, missing = {}, {}, [], [], {}
    for s in new_seasons:
        src.download_season(s, raw, max_age)
    fresh = {s: src.compact_pbp(s, raw) for s in new_seasons}
    all_qbs = pd.concat([hist["qb"], *(t["qb"] for t in fresh.values())], ignore_index=True)
    season = int(games[games.game_id.isin(soon)].season.max()) if soon else int(games.season.max())
    roster = None
    if season in new_seasons:
        ros = pd.read_csv(raw / f"ros_{season}.csv", low_memory=False)
        ros["team"] = ros.team.replace(src.FRANCHISE)
        roster = ros[ros.week == ros.groupby("team").week.transform("max")]
        espn_ids = roster[roster.espn_id.notna()].assign(e=lambda d: d.espn_id.astype(float).astype(int).astype(str)).set_index("e").gsis_id.to_dict()
        inj = pd.read_csv(raw / f"inj_{season}.csv", low_memory=False)
        inj = inj[inj.report_status.isin(["Out", "Doubtful"])]
    available = set() if roster is None else set(roster[roster.status.isin(["ACT", "INA"])].gsis_id)
    idx = games.set_index("game_id")
    for gid in soon:
        g, st = idx.loc[gid], {"weather": "", "lineup": "", "referee": "", "qb": ""}
        stad = stadium_key(g.stadium_id, g.stadium)
        roof = g.roof
        if not isinstance(roof, str):
            roof = "closed" if stad in RETRACTABLE else "outdoors"
            games.loc[games.game_id == gid, "roof"] = roof
            st["roof"] = "assumed closed" if roof == "closed" else ""
        if is_indoor(roof):
            st["weather"] = "indoors"
        else:
            try:
                if not online:
                    raise ValueError("offline")
                wx_rows.append({"game_id": gid, **forecast(stad, kick[gid])})
                st["weather"] = "forecast"
            except (requests.RequestException, ValueError, KeyError) as e:
                print(f"weather unavailable for {gid}: {type(e).__name__}")
                st["weather"] = "typical for the month"
        out = set()
        if roster is not None:
            out = set(inj[(inj.week == g.week) & inj.team.isin([g.home_team, g.away_team])].gsis_id)
            st["lineup"] = "injury report" if (inj.week == g.week).any() else "reserve lists only"
        near = kick[gid] - now < timedelta(hours=36)
        if online and near and pd.notna(g.espn):
            try:
                crew, espn_out = parse_espn(get_json(ESPN.format(int(g.espn))))
                if crew:
                    crew_rows += [{"game_id": gid, "official_name": n, "position": p} for n, p in crew]
                    ref = [n for n, p in crew if p == "Referee"]
                    if ref and not isinstance(g.referee, str):
                        games.loc[games.game_id == gid, "referee"] = ref[0]
                if espn_out and roster is not None:
                    out |= {espn_ids[e] for e in espn_out if e in espn_ids}
                    st["lineup"] = "injury report + ESPN status"
            except (requests.RequestException, ValueError, KeyError, TypeError) as e:
                print(f"ESPN unavailable for {gid}: {type(e).__name__}")
        ref_now = games.loc[games.game_id == gid, "referee"].iloc[0]
        st["referee"] = "known" if isinstance(ref_now, str) else "not announced"
        for side in ("home", "away"):
            q = games.loc[games.game_id == gid, f"{side}_qb_id"].iloc[0]
            if roster is not None and (not isinstance(q, str) or q in out or q not in available):
                alt = backup_qb(g[f"{side}_team"], out, roster, all_qbs)
                if alt:
                    was = games.loc[games.game_id == gid, f"{side}_qb_name"].iloc[0]
                    games.loc[games.game_id == gid, [f"{side}_qb_id", f"{side}_qb_name"]] = list(alt)
                    note = f"{g[f'{side}_team']}: {was} is listed out, so the model assumes {alt[1]} starts"
                    st["qb"] = "; ".join(x for x in (st["qb"], note) if x)
        extra_out[gid], status[gid] = out, st

    for s in new_seasons:
        t = fresh[s]
        if s == season:
            t["lineup"], missing = src.lineups(s, raw, games, t["skill"], extra_out=extra_out, names=True)
        else:
            t["lineup"] = src.lineups(s, raw, games, t["skill"])
        for k in src.TABLES:
            parts[k].append(t[k])
    if wx_rows:
        parts["weather"].append(pd.DataFrame(wx_rows))
    tables = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    if crew_rows:
        c = pd.DataFrame(crew_rows)
        crews = pd.concat([crews[~crews.game_id.isin(c.game_id)], c], ignore_index=True)

    feats = build_features(games, tables, crews)
    model = GameModel().fit(feats[feats.season < season])
    d = feats[feats.game_id.isin(soon)].reset_index(drop=True)
    if d.empty:
        return [], model, games
    p = model.predict(d)
    cm, ct = model.m.contributions(d), model.t.contributions(d)
    g = d[["game_id"]].merge(games, on="game_id", how="left")
    res = []
    for i, x in d.iterrows():
        gg, k = g.loc[i], kick[x.game_id]
        mins = (k - now).total_seconds() / 60
        rec = {
            "game_id": x.game_id, "week": int(x.week), "kickoff": k.isoformat(), "home": x.home_team, "away": x.away_team,
            "kind": "final" if mins <= WINDOW[1] else "preview",
            "pred_margin": float(p.pred_margin[i]), "pred_total": float(p.pred_total[i]), "p_home": float(p.p_home[i]),
            "home_qb": gg.home_qb_name if isinstance(gg.home_qb_name, str) else None, "away_qb": gg.away_qb_name if isinstance(gg.away_qb_name, str) else None, "home_qb_value": x.home_qb_value, "away_qb_value": x.away_qb_value,
            "referee": x.referee if isinstance(x.referee, str) else None, "indoor": bool(x.indoor), "temp": x.temp_used, "wind": x.wind, "precip": x.precip,
            "neutral": bool(x.neutral), "stadium": gg.stadium, "status": status[x.game_id],
            "clocks": body_clocks(games, gg, k),
            "missing": {t: missing.get((x.game_id, t), []) for t in (x.home_team, x.away_team)},
            "why_margin": {n: float(cm.loc[i, c].sum()) for n, c in MARGIN_GROUPS.items()},
            "why_total": {n: float(ct.loc[i, c].sum()) for n, c in TOTAL_GROUPS.items()}, "avg_total": model.t.base,
            "detail": {c: [float(x[c]), float(cm.loc[i, c])] for c in cm} | {"t:" + c: [float(x[c]), float(ct.loc[i, c])] for c in ct},
            "market": {c: (None if pd.isna(gg[c]) else float(gg[c])) for c in MARKET},
        }
        rec["bets"] = price(model, rec)
        res.append(rec)
    return res, model, games


MARKET = ["spread_line", "total_line", "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds"]


def price(model, rec):
    """Best side in each market at the listed consensus price. This is the first time odds are used."""
    m, out = rec["market"], []

    def add(market, side, line, prob, push, odds):
        if odds is not None and odds != 0:
            out.append({"market": market, "side": side, "line": line, "odds": odds, "p": float(prob),
                        "ev": float(prob * bt.payout(odds) - (1 - prob - push))})
    if m["spread_line"] is not None:
        ph, push = (float(v[0]) for v in model.cover_probs(rec["pred_margin"], m["spread_line"]))
        add("spread", "home", -m["spread_line"], ph, push, m["home_spread_odds"])
        add("spread", "away", m["spread_line"], 1 - ph - push, push, m["away_spread_odds"])
    if m["total_line"] is not None:
        ov, push = (float(v[0]) for v in model.over_probs(rec["pred_total"], m["total_line"]))
        add("total", "over", m["total_line"], ov, push, m["over_odds"])
        add("total", "under", m["total_line"], 1 - ov - push, push, m["under_odds"])
    add("moneyline", "home", None, rec["p_home"], 0, m["home_moneyline"])
    add("moneyline", "away", None, 1 - rec["p_home"], 0, m["away_moneyline"])
    best = {}
    for b in out:
        if b["market"] not in best or b["ev"] > best[b["market"]]["ev"]:
            best[b["market"]] = b
    return list(best.values())


# ------------------------------------------------------------- log and grade

LOG_COLS = ["run_at", "kind", "game_id", "kickoff", "home", "away", "pred_margin", "pred_total", "p_home", "home_qb", "away_qb",
            "referee", "temp", "wind", "precip", "lineup_source", "weather_source", *MARKET,
            *[f"{m}_{f}" for m in ("spread", "total", "moneyline") for f in ("side", "p", "ev", "bet")]]


def log(recs, now, path=LOG):
    rows = []
    for r in recs:
        if datetime.fromisoformat(r["kickoff"]) <= now:
            continue   # never log a prediction for a game that has started
        row = {"run_at": now.isoformat(timespec="seconds"), "lineup_source": r["status"]["lineup"],
               "weather_source": r["status"]["weather"], **r["market"], **{k: r[k] for k in LOG_COLS if k in r}}
        for b in r["bets"]:
            row |= {f"{b['market']}_side": b["side"], f"{b['market']}_p": round(b["p"], 4), f"{b['market']}_ev": round(b["ev"], 4),
                    f"{b['market']}_bet": int(b["ev"] >= MIN_EV)}
        rows.append(row)
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=LOG_COLS).round(4).to_csv(path, mode="a", header=not path.exists(), index=False)


def grade(games, path=LOG):
    """Grade the last pre-kickoff 'final' prediction of each finished game, at the price logged then."""
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    d = pd.read_csv(path)
    d = d[d.kind == "final"].sort_values("run_at").drop_duplicates("game_id", keep="last")
    d = d.merge(games[["game_id", "home_score", "away_score"]], on="game_id")
    d = d[d.home_score.notna()]
    d["margin"], d["total"] = d.home_score - d.away_score, d.home_score + d.away_score
    bets = []
    for r in d.to_dict("records"):
        for m in ("spread", "total", "moneyline"):
            if r.get(f"{m}_bet") != 1:
                continue
            side = r[f"{m}_side"]
            sign = 1 if side in ("home", "over") else -1
            diff = {"spread": r["margin"] - r["spread_line"], "total": r["total"] - r["total_line"], "moneyline": r["margin"]}[m] * sign
            odds = r[{"spread": f"{side}_spread_odds", "total": f"{side}_odds", "moneyline": f"{side}_moneyline"}[m]]
            bets.append({"game_id": r["game_id"], "market": m, "side": side, "odds": odds, "ev": r[f"{m}_ev"], "result": np.sign(diff),
                         "profit": float(bt.payout(odds)) if diff > 0 else (-1.0 if diff < 0 else 0.0)})
    return d, pd.DataFrame(bets)


def gate(bets):
    """A market passes only with enough live bets AND a 95% range for profit that is entirely above zero."""
    out = {}
    for m in ("spread", "total", "moneyline"):
        b = bets[bets.market == m] if len(bets) else bets
        n = len(b)
        g = {"bets": n, "need": GATE_BETS, "roi": None, "lo": None, "hi": None, "passed": False}
        if n >= 2:
            pr = b.profit.to_numpy()
            half = 1.96 * pr.std(ddof=1) / np.sqrt(n)
            g |= {"roi": float(pr.mean()), "lo": float(pr.mean() - half), "hi": float(pr.mean() + half)}
            g["passed"] = bool(n >= GATE_BETS and g["lo"] > 0)
        out[m] = g
    return out
