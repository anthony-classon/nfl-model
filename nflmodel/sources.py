"""Download public nflverse files, and squeeze play-by-play into small per-game tables."""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "data" / "history"
RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA", "SL": "LA", "ARZ": "ARI", "BLT": "BAL",
             "CLV": "CLE", "HST": "HOU", "LAR": "LA", "JAC": "JAX", "WSH": "WAS"}
FIRST_SEASON = 1999
# Before 2016 the weekly roster files contain hindsight (players marked "reserve" in weeks
# they actually played), so lineup features only start here.
FIRST_LINEUP_SEASON = 2016

PBP_COLS = ["game_id", "season", "week", "posteam", "defteam", "home_team", "away_team", "epa",
            "qb_epa", "qb_dropback", "pass", "rush", "qb_kneel", "qb_spike", "play_type", "penalty",
            "penalty_team", "penalty_yards", "passer_player_id", "rusher_player_id",
            "receiver_player_id", "yards_gained", "weather", "qb_scramble", "success"]


def fetch(url: str, dest: Path, max_age_hours: float | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and max_age_hours is not None:
        if (time.time() - dest.stat().st_mtime) / 3600 < max_age_hours:
            return dest
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            return dest
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
    return dest


def download_season(season: int, raw: Path, max_age_hours: float | None = None) -> None:
    fetch(f"{RELEASES}/pbp/play_by_play_{season}.parquet", raw / f"pbp_{season}.parquet", max_age_hours)
    if season >= FIRST_LINEUP_SEASON:
        for folder, name, short in (("injuries", "injuries", "inj"), ("snap_counts", "snap_counts", "snap"),
                                    ("weekly_rosters", "roster_weekly", "ros")):
            fetch(f"{RELEASES}/{folder}/{name}_{season}.csv", raw / f"{short}_{season}.csv", max_age_hours)


def load_games(raw: Path, max_age_hours: float | None = None) -> pd.DataFrame:
    path = fetch(GAMES_URL, raw / "games.csv", max_age_hours)
    g = pd.read_csv(path, low_memory=False)
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(FRANCHISE)
    g["gameday"] = pd.to_datetime(g["gameday"])
    g["surface"] = g["surface"].astype("string").str.strip()
    return g.sort_values(["gameday", "gametime", "game_id"], kind="stable").reset_index(drop=True)


def load_officials(raw: Path, max_age_hours: float | None = None) -> pd.DataFrame:
    path = fetch(f"{RELEASES}/officials/officials.csv", raw / "officials.csv", max_age_hours)
    o = pd.read_csv(path, low_memory=False)
    on_field = {"Referee", "Umpire", "Side Judge", "Field Judge", "Line Judge", "Back Judge",
                "Head Linesman", "Down Judge"}
    return o.loc[o.position.isin(on_field), ["game_id", "official_name", "position"]]


# ---------------------------------------------------------------- weather text

def parse_weather(text) -> dict:
    """Gamebook text such as 'Rain Temp: 41 F, Humidity: 88%, Wind: N 12 mph'."""
    out = {"wx_temp": np.nan, "wx_wind": np.nan, "wx_precip": np.nan}
    if not isinstance(text, str) or not text.strip():
        return out
    if m := re.search(r"Temp:\s*(-?\d+)", text):
        out["wx_temp"] = float(m[1])
    if m := re.search(r"Wind:(.*)$", text):
        nums = [float(n) for n in re.findall(r"\d+", m[1])]
        nums = [n for n in nums if n <= 60]
        if nums:
            out["wx_wind"] = float(np.mean(nums[:2]))
        elif "calm" in m[1].lower():
            out["wx_wind"] = 0.0
    sky = text.split("Temp:")[0].lower()
    if sky.strip():
        wet = re.search(r"rain|snow|shower|drizzle|sleet|storm|flurr", sky)
        hedge = re.search(r"chance|0%|no rain|possible|threat|expected", sky)
        out["wx_precip"] = float(bool(wet) and not hedge)
    return out


# ------------------------------------------------------------ compact tables

def compact_pbp(season: int, raw: Path) -> dict[str, pd.DataFrame]:
    p = pd.read_parquet(raw / f"pbp_{season}.parquet", columns=PBP_COLS)
    for c in ("posteam", "defteam", "home_team", "away_team", "penalty_team"):
        p[c] = p[c].replace(FRANCHISE)
    wx = p.drop_duplicates("game_id")[["game_id", "weather"]]
    wx = pd.concat([wx[["game_id"]].reset_index(drop=True),
                    pd.DataFrame([parse_weather(t) for t in wx.weather])], axis=1)

    pen = p[(p.penalty == 1) & p.penalty_team.notna()]
    pen = pen.groupby(["game_id", "penalty_team"]).agg(pens=("penalty", "size"), pen_yds=("penalty_yards", "sum"))
    pen.index.names = ["game_id", "team"]

    q = p[p.epa.notna() & p.posteam.notna() & ((p["pass"] == 1) | (p["rush"] == 1))
          & (p.qb_kneel != 1) & (p.qb_spike != 1)].copy()
    # Cap single plays so one fluky return touchdown does not define a team.
    q["e"] = q.qb_epa.fillna(q.epa).clip(-4.5, 4.5)
    q["db"] = (q["pass"] == 1).astype(int)
    keys = ["game_id", "posteam", "defteam"]
    a = q[q.db == 1].groupby(keys).agg(db=("e", "size"), pass_epa=("e", "mean"))
    b = q[q.db == 0].groupby(keys).agg(ru=("e", "size"), rush_epa=("e", "mean"))
    c = q.groupby(keys).agg(success=("success", "mean"))
    team = a.join(b, how="outer").join(c, how="outer").reset_index()
    team = team.rename(columns={"posteam": "team", "defteam": "opp"})
    team = team.merge(pen.reset_index(), on=["game_id", "team"], how="left")
    team[["pens", "pen_yds", "db", "ru"]] = team[["pens", "pen_yds", "db", "ru"]].fillna(0)
    team.insert(1, "season", season)

    q["qb"] = q.passer_player_id.fillna(q.rusher_player_id.where(q.db == 1))
    qb = q[(q.db == 1) & q.qb.notna()].groupby(["game_id", "posteam", "defteam", "qb"]).agg(
        n=("e", "size"), epa=("e", "mean")).reset_index()
    qb = qb.rename(columns={"posteam": "team", "defteam": "opp"})
    qb.insert(1, "season", season)

    # Skill-player usage: the share of a team's yards that ran through each player.
    s = q.assign(pid=q.receiver_player_id.fillna(q.rusher_player_id))
    s = s[s.pid.notna() & ~((s.db == 1) & s.receiver_player_id.isna())]
    s = s.groupby(["game_id", "posteam", "pid"]).agg(yds=("yards_gained", "sum")).reset_index()
    s = s.rename(columns={"posteam": "team"})
    s["yds"] = s.yds.clip(lower=0)
    s["share"] = s.yds / s.groupby(["game_id", "team"]).yds.transform("sum").clip(lower=1)
    return {"team": team, "qb": qb, "skill": s[["game_id", "team", "pid", "share"]], "weather": wx}


GROUPS = {"T": "ol", "G": "ol", "C": "ol", "OL": "ol", "OT": "ol", "OG": "ol",
          "WR": "skill", "TE": "skill", "RB": "skill", "HB": "skill", "FB": "skill",
          "DE": "front", "DT": "front", "NT": "front", "DL": "front", "LB": "front", "OLB": "front",
          "ILB": "front", "MLB": "front", "CB": "back", "S": "back", "DB": "back", "FS": "back", "SS": "back"}
LINEUP_COLS = ["lost_ol", "lost_skill", "lost_front", "lost_back", "lost_yds"]
DECAY = 0.8


def lineups(season: int, raw: Path, games: pd.DataFrame, skill: pd.DataFrame,
            extra_out: dict[str, set] | None = None, names: bool = False,
            collect: dict | None = None):
    """For each team-game, how much recently used playing time is unavailable.

    Each player's usage is a decayed average of snap share over the team's earlier games this
    season, so long-term absences fade out as the team's own results absorb them.
    `extra_out` maps game_id -> gsis ids declared inactive today (live runs only).
    `collect`, if given, is filled with every missing player: (game_id, team) -> [(id, group, share)].
    """
    extra_out = extra_out or {}
    snap = pd.read_csv(raw / f"snap_{season}.csv", low_memory=False)
    ros = pd.read_csv(raw / f"ros_{season}.csv", low_memory=False)
    inj = pd.read_csv(raw / f"inj_{season}.csv", low_memory=False)
    for d in (snap, ros, inj):
        d["team"] = d.team.replace(FRANCHISE)
    ids = ros[ros.pfr_id.notna() & ros.gsis_id.notna()].drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    snap["pid"] = snap.pfr_player_id.map(ids).fillna(snap.pfr_player_id)
    snap["grp"] = snap.position.map(GROUPS)
    snap["pct"] = snap[["offense_pct", "defense_pct"]].max(axis=1)
    snap = snap[snap.grp.notna() & (snap.pct > 0)]
    by_game = {k: v for k, v in snap.groupby(["game_id", "team"])}
    skill_by = {k: v for k, v in skill.groupby(["game_id", "team"])}
    status = {k: dict(zip(v.gsis_id, v.status)) for k, v in ros.groupby(["week", "team"])}
    out_rep = inj[inj.report_status.isin(["Out", "Doubtful"])]
    out_rep = {k: set(v.gsis_id) for k, v in out_rep.groupby(["week", "team"])}

    label = ros.drop_duplicates("gsis_id", keep="last").set_index("gsis_id").full_name.to_dict()
    rows, missing = [], {}
    g = games[games.season == season].sort_values("gameday", kind="stable")
    usage: dict[str, dict] = {}
    yds: dict[str, dict] = {}
    for x in g.itertuples():
        for team in (x.home_team, x.away_team):
            u, y = usage.setdefault(team, {}), yds.setdefault(team, {})
            last = max((w for (w, t) in status if t == team and w <= x.week), default=None)
            st = status.get((last, team), {})
            hurt = out_rep.get((x.week, team), set()) | extra_out.get(x.game_id, set())
            played = by_game.get((x.game_id, team))
            # Anyone who took a snap was by definition available at kickoff.
            active = set(played.pid) if played is not None else set()

            # A roster from an earlier week says nothing about this week's inactive list.
            ok = ("ACT",) if last == x.week else ("ACT", "INA")

            def gone(pid):
                return pid not in active and (pid in hurt or st.get(pid, "OFF") not in ok)

            rec = dict.fromkeys(LINEUP_COLS, 0.0)
            if st:
                for pid, (grp, v) in u.items():
                    if gone(pid):
                        rec["lost_" + grp] += v
                        if collect is not None:
                            collect.setdefault((x.game_id, team), []).append((pid, grp, v))
                        if v >= 0.35:
                            missing.setdefault((x.game_id, team), []).append((label.get(pid, pid), grp, round(v, 2)))
                rec["lost_yds"] = sum(v for pid, v in y.items() if gone(pid))
            rows.append({"game_id": x.game_id, "team": team, **rec})
            if played is not None:
                now = {r.pid: (r.grp, r.pct) for r in played.itertuples()}
                first = not u
                for pid in set(u) | set(now):
                    grp = (now.get(pid) or u[pid])[0]
                    old, new = u.get(pid, (grp, 0.0))[1], now.get(pid, (grp, 0.0))[1]
                    u[pid] = (grp, new if first else DECAY * old + (1 - DECAY) * new)
                sk = skill_by.get((x.game_id, team))
                nowy = dict(zip(sk.pid, sk.share)) if sk is not None else {}
                firsty = not y
                for pid in set(y) | set(nowy):
                    y[pid] = nowy.get(pid, 0.0) if firsty else DECAY * y.get(pid, 0.0) + (1 - DECAY) * nowy.get(pid, 0.0)
    df = pd.DataFrame(rows)
    return (df, missing) if names else df


TABLES = ("team", "qb", "weather", "lineup")


def build_season(season: int, raw: Path, games: pd.DataFrame, **kw) -> dict[str, pd.DataFrame]:
    t = compact_pbp(season, raw)
    if season >= FIRST_LINEUP_SEASON:
        t["lineup"] = lineups(season, raw, games, t["skill"], **kw)
    else:
        t["lineup"] = pd.DataFrame(columns=["game_id", "team", *LINEUP_COLS])
    return t


def build_history(raw: Path, last_season: int) -> None:
    """Rebuild data/history from scratch for finished seasons."""
    games = load_games(raw, 24)
    parts = {k: [] for k in TABLES}
    for s in range(FIRST_SEASON, last_season + 1):
        download_season(s, raw, 24 * 365)
        t = build_season(s, raw, games)
        for k in TABLES:
            if len(t[k]):
                parts[k].append(t[k])
        print("built", s, flush=True)
    HISTORY.mkdir(parents=True, exist_ok=True)
    for k in TABLES:
        pd.concat(parts[k], ignore_index=True).to_parquet(HISTORY / f"{k}.parquet", index=False)


def load_history() -> dict[str, pd.DataFrame]:
    return {k: pd.read_parquet(HISTORY / f"{k}.parquet") for k in TABLES}
