"""Cheap gate for the scheduler: is a kickoff coming up that has no final prediction yet?

Standard library only, so most scheduled runs finish in seconds without installing anything.
Prints "final" (a kickoff is near), or "none".
"""
import csv
import io
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
LOG = Path(__file__).resolve().parents[1] / "data" / "predictions" / "log.csv"
WINDOW = (5, 80)  # minutes before kickoff; inactive lists are due 90 minutes before


def kickoff_utc(gameday, gametime):
    t = datetime.strptime(f"{str(gameday)[:10]} {gametime}", "%Y-%m-%d %H:%M")
    return t.replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)


def due_games(rows, now, done):
    out = []
    for r in rows:
        if r.get("result") not in ("", "NA", None) or not r.get("gametime") or r["gametime"] == "NA":
            continue
        left = (kickoff_utc(r["gameday"], r["gametime"]) - now) / timedelta(minutes=1)
        if WINDOW[0] <= left <= WINDOW[1] and r["game_id"] not in done:
            out.append(r["game_id"])
    return out


def finals_logged(path=LOG):
    if not path.exists():
        return set()
    with path.open() as f:
        return {r["game_id"] for r in csv.DictReader(f) if r["kind"] == "final"}


if __name__ == "__main__":
    with urllib.request.urlopen(GAMES_URL, timeout=60) as r:
        rows = list(csv.DictReader(io.StringIO(r.read().decode())))
    due = due_games(rows, datetime.now(timezone.utc), finals_logged())
    print("due:", due, file=sys.stderr)
    print("final" if due else "none")
