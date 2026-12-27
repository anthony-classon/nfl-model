from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from nflmodel import backtest as bt
from nflmodel import live, sources
from nflmodel.due import due_games, kickoff_utc
from nflmodel.features import MARGIN_COLS, SAFE_COLS, TOTAL_COLS, build_features
from nflmodel.model import GameModel

COLS = MARGIN_COLS + TOTAL_COLS


@pytest.fixture(scope="module")
def world():
    """Four synthetic seasons with eight teams."""
    rng = np.random.default_rng(3)
    teams = [f"T{i}" for i in range(8)]
    g, ts, qs, cr = [], [], [], []
    for s in range(2001, 2005):
        for w in range(1, 13):
            order = rng.permutation(teams)
            for i in range(4):
                h, a = order[2 * i], order[2 * i + 1]
                gid = f"{s}_{w:02d}_{a}_{h}"
                hs, as_ = int(rng.poisson(24)), int(rng.poisson(21))
                g.append(dict(game_id=gid, season=s, game_type="REG", week=w, gameday=pd.Timestamp(s, 9, 8) + pd.Timedelta(days=7 * (w - 1)),
                              gametime="13:00", home_team=h, away_team=a, home_score=hs, away_score=as_, location="Home", home_rest=7,
                              away_rest=7, div_game=0, roof="outdoors", surface="grass", temp=60., wind=float(rng.integers(0, 20)),
                              home_qb_id="Q" + h, away_qb_id="Q" + a, home_qb_name="x", away_qb_name="y", referee=f"R{i}", stadium_id="KAN00",
                              stadium="x", spread_line=3.0, total_line=44.5, home_moneyline=-150., away_moneyline=130.,
                              home_spread_odds=-110., away_spread_odds=-110., over_odds=-110., under_odds=-110.))
                cr += [dict(game_id=gid, official_name=f"R{i}", position="Referee")]
                for t, o in ((h, a), (a, h)):
                    e = rng.normal(0, .2)
                    ts.append(dict(game_id=gid, season=s, team=t, opp=o, db=35, pass_epa=e, ru=25, rush_epa=rng.normal(-.05, .1), success=.43,
                                   pens=float(rng.poisson(6)), pen_yds=50.))
                    qs.append(dict(game_id=gid, season=s, team=t, opp=o, qb="Q" + t, n=35, epa=e))
    tables = {"team": pd.DataFrame(ts), "qb": pd.DataFrame(qs), "weather": pd.DataFrame(columns=["game_id", "wx_temp", "wx_wind", "wx_precip"]),
              "lineup": pd.DataFrame(columns=["game_id", "team", *sources.LINEUP_COLS])}
    return pd.DataFrame(g), tables, pd.DataFrame(cr)


def test_betting_lines_never_reach_the_model(world):
    g, t, c = world
    odd = g.assign(spread_line=99., total_line=1., home_moneyline=5000., away_moneyline=-9999., over_odds=777.)
    pd.testing.assert_frame_equal(build_features(g, t, c), build_features(odd, t, c))
    assert not set(SAFE_COLS) & set(live.MARKET)


def test_features_cannot_see_their_own_or_later_results(world):
    g, t, c = world
    cut = g.gameday.sort_values().iloc[len(g) // 2]
    late = set(g[g.gameday >= cut].game_id)
    g2 = g.copy()
    g2.loc[g2.game_id.isin(late), ["home_score", "away_score"]] = [90, 0]
    t2 = {k: v.copy() for k, v in t.items()}
    t2["team"].loc[t2["team"].game_id.isin(late), ["pass_epa", "rush_epa", "pens"]] = 9.
    t2["qb"].loc[t2["qb"].game_id.isin(late), "epa"] = 9.
    a, b = build_features(g, t, c), build_features(g2, t2, c)
    k = a.gameday <= cut
    pd.testing.assert_frame_equal(a.loc[k, COLS], b.loc[k, COLS])
    assert not a.loc[a.gameday > cut, COLS].equals(b.loc[b.gameday > cut, COLS])


def test_reasons_add_up_to_the_prediction(world):
    f = build_features(*world)
    m = GameModel().fit(f[f.season < 2004])
    d = f[f.season == 2004]
    p = m.predict(d)
    np.testing.assert_allclose(m.m.contributions(d).sum(axis=1), p.pred_margin)
    np.testing.assert_allclose(m.t.base + m.t.contributions(d).sum(axis=1), p.pred_total)


def test_probabilities_are_coherent(world):
    f = build_features(*world)
    m = GameModel().fit(f)
    c3, p3 = m.cover_probs(4.0, 3.0)
    c10, _ = m.cover_probs(4.0, 10.0)
    c35, p35 = m.cover_probs(4.0, 3.5)
    assert 0 < c10[0] < c3[0] < 1 and p3[0] > 0 and p35[0] == 0
    assert c3[0] == pytest.approx(c35[0])
    o, push = m.over_probs(50, 44.5)
    assert o[0] > .5 and push[0] == 0


def test_unknown_referee_is_neutral(world):
    g, t, c = world
    f = build_features(g.assign(referee=None), t, c.iloc[0:0])
    assert (f[["ref_home", "ref_total", "crew_pens", "crew_home_pens"]] == 0).all().all()


def test_payout():
    np.testing.assert_allclose(bt.payout([-110, 150, 100]), [100 / 110, 1.5, 1.0])


def test_grading_uses_last_final_before_kickoff(tmp_path):
    base = dict(game_id="g", home="H", away="A", kickoff="", pred_margin=1, pred_total=40, p_home=.5, spread_line=3., total_line=44.,
                home_moneyline=-150., away_moneyline=130., home_spread_odds=-110., away_spread_odds=-105., over_odds=-110., under_odds=-110.,
                spread_ev=.1, total_ev=.1, moneyline_ev=.1, spread_bet=1, total_bet=1, moneyline_bet=1, total_side="over")
    rows = [{**base, "kind": "final", "run_at": "1", "spread_side": "home", "moneyline_side": "home"},
            {**base, "kind": "final", "run_at": "2", "spread_side": "away", "moneyline_side": "away"},
            {**base, "kind": "preview", "run_at": "3", "spread_side": "home", "moneyline_side": "home"}]
    path = tmp_path / "log.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    # Home wins 23-21: away +3 covers, the total of 44 pushes, the away moneyline loses.
    d, b = live.grade(pd.DataFrame([dict(game_id="g", home_score=23, away_score=21)]), path)
    got = b.set_index("market").profit
    assert len(d) == 1 and got["spread"] == pytest.approx(100 / 105) and got["total"] == 0 and got["moneyline"] == -1


def test_gate_needs_volume_and_a_clearly_positive_range():
    few = pd.DataFrame({"market": "spread", "profit": [.91] * 20})
    coin = pd.DataFrame({"market": "spread", "profit": [.91, -1.] * 200})
    good = pd.DataFrame({"market": "spread", "profit": [.91, .91, -1.] * 200})
    assert [live.gate(x)["spread"]["passed"] for x in (few, coin, good, pd.DataFrame())] == [False, False, True, False]


def test_due_window_and_daylight_saving():
    assert kickoff_utc("2026-10-04", "13:00").hour == 17 and kickoff_utc("2026-12-27", "13:00").hour == 18
    r = dict(game_id="g", gameday="2026-12-27", gametime="13:00", result="")
    k = kickoff_utc(r["gameday"], r["gametime"])
    at = lambda m, done=(): due_games([r], k - timedelta(minutes=m), set(done))
    assert at(75) == ["g"] and at(120) == [] and at(1) == [] and at(75, ["g"]) == []


def test_parse_espn_and_forecast():
    crew, out = live.parse_espn({"gameInfo": {"officials": [{"displayName": "Pat Doe", "position": {"name": "Referee"}}]},
                                 "injuries": [{"injuries": [{"status": "Out", "athlete": {"id": "7"}}, {"status": "Questionable", "athlete": {"id": "8"}}]}]})
    assert crew == [("Pat Doe", "Referee")] and out == {"7"}
    assert live.parse_espn({}) == ([], set())
    hrs = pd.date_range("2026-12-27", periods=48, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    h = {"time": hrs, "temperature_2m": list(range(48)), "wind_speed_10m": [10] * 48, "precipitation": [.5] * 48}
    w = live.summarize_forecast(h, datetime(2026, 12, 27, 18, 0, tzinfo=timezone.utc))
    assert w == {"wx_temp": 19., "wx_wind": 10., "wx_precip": 1.}


@pytest.mark.parametrize("text,temp,wind,wet", [
    ("Rain Temp: 41° F, Humidity: 88%, Wind: N 12 mph", 41, 12, 1), ("sunny Temp: 74° F, Wind: SE 5-12 mph", 74, 8.5, 0),
    ("0% Chance of Rain Temp: 77° F, Wind: North 7 mph mph", 77, 7, 0), ("Cloudy Temp: -6° F, Wind: Calm mph", -6, 0, 0)])
def test_parse_weather(text, temp, wind, wet):
    w = sources.parse_weather(text)
    assert (w["wx_temp"], w["wx_wind"], w["wx_precip"]) == (temp, wind, wet)


def test_backtest_page_data(world):
    g, t, c = world
    f = build_features(g, t, c)
    p = bt.attach_market(bt.walk_forward(f, 2003, 2004), g)
    b = bt.candidate_bets(p, bt.walk_forward.models)
    rows, seasons, cal = bt.game_rows(p, b), bt.by_season(p, b), bt.calibration(p)
    score = g.set_index("game_id")
    r = rows[0]
    s = score.loc[f"{r[0]}_{r[1]:02d}_{r[3]}_{r[4]}"]
    assert (r[5], r[6]) == (s.away_score, s.home_score) and len(rows) == len(p)
    assert [x["season"] for x in seasons] == [2003, 2004] and sum(x["games"] for x in seasons) == len(p)
    assert sum(x["games"] for x in cal) == (p.margin != 0).sum()


def test_time_zone_shift():
    from nflmodel.stadiums import COORDS, ZONE, shift
    assert set(ZONE) == set(COORDS)
    fall, winter = datetime(2026, 9, 20, 17, tzinfo=timezone.utc), datetime(2026, 12, 20, 18, tzinfo=timezone.utc)
    assert shift("SEA00", "CAR00", fall) == 3 and shift("CAR00", "SEA00", fall) == -3
    # Arizona does not change its clocks.
    assert shift("PHO00", "DEN00", fall) == 1 and shift("PHO00", "DEN00", winter) == 0
    assert shift("JAX00", "LON00", winter) == 5


def test_early_runs_wait_for_the_window():
    from nflmodel.due import seconds_to_wait
    game = lambda i, t: dict(game_id=i, gameday="2026-12-27", gametime=t, result="")
    rows = [game("a", "13:00"), game("b", "16:05"), game("c", "16:25"), game("d", "20:20")]
    at = lambda h, m, done=(): seconds_to_wait(rows, datetime(2026, 12, 27, h, m, tzinfo=timezone.utc), set(done))
    assert at(13, 45) == 3 * 3600          # 8:45 ET waits for 11:45 ET
    assert at(8, 0) is None                # too far off
    assert at(17, 30) == 0                 # already inside the window
    assert at(18, 0, "a") == 130 * 60      # 4:05 and 4:25 share a run at 3:10 ET
    assert at(20, 50, "a") == 0
    assert at(21, 0, "abc") == 185 * 60    # then the night game at 7:05 ET
    assert at(21, 0, "abcd") is None
    # Whenever it says go, every game in the group is inside the logging window.
    assert due_games(rows, datetime(2026, 12, 27, 20, 10, tzinfo=timezone.utc), {"a"}) == ["b", "c"]


def test_queued_run_lets_the_first_one_save(monkeypatch):
    """The second run starts while the first is still saving 1:00, and must go on to wait for 4:25."""
    from nflmodel import due
    clock = [datetime(2026, 12, 27, 16, 45, tzinfo=timezone.utc)]

    class Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0]
    rows = [dict(game_id=i, gameday="2026-12-27", gametime=t, result="") for i, t in (("a", "13:00"), ("c", "16:25"))]
    first_run_saves = [True]
    monkeypatch.setattr(due, "datetime", Now)
    monkeypatch.setattr(due, "fetch_rows", lambda: rows)
    monkeypatch.setattr(due.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(due.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + timedelta(seconds=s)))
    start = clock[0]
    monkeypatch.setattr(due, "finals_logged", lambda: {"a"} if first_run_saves[0] and clock[0] - start >= timedelta(minutes=1) else set())
    assert due.wait_for_window() and clock[0].hour == 20 and clock[0].minute >= 10
    # If the first run failed, the second one predicts 1:00 itself after the short pause.
    first_run_saves[0], clock[0] = False, start
    assert due.wait_for_window() and clock[0] - start == timedelta(minutes=4)
    # With kickoff near, it does not pause at all.
    clock[0] = datetime(2026, 12, 27, 17, 45, tzinfo=timezone.utc)
    assert due.wait_for_window() and clock[0].minute == 45
