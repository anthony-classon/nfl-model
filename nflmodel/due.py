"""Cheap gate for the scheduler: is a kickoff coming up that has no final prediction yet?

Standard library only, so most scheduled runs finish in seconds without installing anything.
Prints "final" (a kickoff is near), or "none". With --wait it first holds on for the next window.
"""
import csv
import io
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
LOG = Path(__file__).resolve().parents[1] / "data" / "predictions" / "log.csv"
WINDOW = (5, 80)  # minutes before kickoff; inactive lists are due 90 minutes before
AIM = 75           # when a waiting run predicts
GRACE = 240        # seconds
MAX_WAIT = 330     # minutes; GitHub stops any job after six hours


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


def seconds_to_wait(rows, now, done):
    """How long to hold on for the next kickoff window. 0 means predict now, None means nothing is close.

    Kickoffs up to 45 minutes apart (4:05 and 4:25) share one run, timed for the later one.
    """
    kicks = sorted(kickoff_utc(r["gameday"], r["gametime"]) for r in rows
                   if r.get("result") in ("", "NA", None) and r.get("gametime") not in ("", "NA", None) and r["game_id"] not in done)
    kicks = [k for k in kicks if k - now >= timedelta(minutes=WINDOW[0])]
    if not kicks:
        return None
    last = max(k for k in kicks if k - kicks[0] <= timedelta(minutes=45))
    left = (last - timedelta(minutes=AIM) - now).total_seconds()
    return None if left > MAX_WAIT * 60 else max(0, left)


def closing_soon(rows, now, done):
    """Is a game so close that there is no time to spare?"""
    kicks = [kickoff_utc(r["gameday"], r["gametime"]) for r in rows if r["game_id"] in due_games(rows, now, done)]
    return bool(kicks) and min(kicks) - now < timedelta(minutes=20)


def fetch_rows():
    with urllib.request.urlopen(GAMES_URL, timeout=60) as r:
        return list(csv.DictReader(io.StringIO(r.read().decode())))


def wait_for_window():
    """Sleep until it is time to predict, rechecking the schedule and the saved log along the way."""
    waited = False
    stop, rows = time.monotonic() + (MAX_WAIT + 5) * 60, fetch_rows()
    while time.monotonic() < stop:
        left = seconds_to_wait(rows, datetime.now(timezone.utc), finals_logged())
        print("waiting (minutes):", None if left is None else round(left / 60), file=sys.stderr, flush=True)
        if left is None:
            return False
        if left == 0 and (waited or closing_soon(rows, datetime.now(timezone.utc), finals_logged())):
            return True
        # A window already open at the start may be another run's work in progress. Give it time to save.
        time.sleep(min(left + 1, 600) if left else GRACE)
        waited = True
        subprocess.run(["git", "pull", "-q", "--ff-only"], check=False)
        try:
            rows = fetch_rows()
        except OSError as e:
            print("schedule not refreshed:", e, file=sys.stderr)
    return False


if __name__ == "__main__":
    if "--wait" in sys.argv:
        print("final" if wait_for_window() else "none")
    else:
        due = due_games(fetch_rows(), datetime.now(timezone.utc), finals_logged())
        print("due:", due, file=sys.stderr)
        print("final" if due else "none")
