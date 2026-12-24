"""Render the results page as one self-contained HTML file."""
from __future__ import annotations

from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


def by(home, away, m):
    return "Even" if abs(m) < 0.05 else f"{home if m > 0 else away} by {abs(m):.1f}"


def odds(o):
    return f"{o:+.0f}" if o is not None else ""


def bet_name(b, r):
    if b["market"] == "total":
        return f"{b['side'].title()} {b['line']:g}"
    team = r[b["side"]]
    return f"{team} to win" if b["market"] == "moneyline" else f"{team} {b['line']:+g}" if b["line"] else f"{team} pick'em"


def names(r, team):
    return ", ".join(f"{escape(n)} ({ {'ol': 'O-line', 'skill': 'WR/TE/RB', 'front': 'D-line/LB', 'back': 'secondary'}[g] })"
                     for n, g, _ in sorted(r["missing"].get(team, []), key=lambda x: -x[2])[:5])


def explain(group, r, which):
    """One plain sentence on what sits behind a group of inputs."""
    h, a, d = r["home"], r["away"], r["detail"]
    v = r["why_margin" if which == "margin" else "why_total"][group]
    fav, dog = (h, a) if v > 0 else (a, h)
    if group == "Team strength":
        if which == "margin":
            return f"{fav} rates better on recent scoring and per-play efficiency, adjusted for opponents."
        return f"These offenses and defenses usually combine for {'more' if v > 0 else 'fewer'} points than an average pair."
    if group == "Quarterback":
        hq, aq = f"{r['home_qb'] or 'unknown'} ({r['home_qb_value']:+.2f})", f"{r['away_qb'] or 'unknown'} ({r['away_qb_value']:+.2f})"
        swap = f" Check this: {escape(r['status']['qb'])}." if r["status"]["qb"] else ""
        return f"{escape(aq)} for {a}, {escape(hq)} for {h}. Numbers are points added per dropback versus average.{swap}"
    if group == "Injuries and lineup":
        bits = [f"{t} missing {names(r, t)}" for t in (a, h) if r["missing"].get(t)]
        return ("; ".join(bits) or "No regular starters are listed as out") + "."
    if group == "Home field, rest and travel":
        if which == "total":
            return "Division games, short rest, altitude and time of season."
        if r["neutral"]:
            return "Neutral site, so no home edge."
        rest = d["d_rest"][0]
        extra = f" {h if rest > 0 else a} has {abs(rest):.0f} more day{'s' if abs(rest) != 1 else ''} of rest." if rest else ""
        return f"{h} is at home; {a} travels about {d['away_miles'][0] * 1000:,.0f} miles.{extra}"
    if group == "Weather and stadium":
        turf = f" {a} is playing on a different type of surface than at home." if which == "margin" and d["surface_change"][0] else ""
        if r["indoor"]:
            return "Indoors, so weather plays no part." + turf
        wet = ", rain or snow likely" if r["precip"] >= .5 else ""
        return f"{r['temp']:.0f}°F, wind {r['wind']:.0f} mph{wet} ({r['status']['weather']}).{turf}"
    if not r["referee"]:
        return "Crew not announced yet, so this counts as neutral."
    return f"{escape(r['referee'])}'s crew. In testing, referee tendencies did not improve predictions."


def bars(r, which):
    vals = r["why_margin" if which == "margin" else "why_total"]
    top = max(4.0, *(abs(v) for v in vals.values()))
    out = []
    for g, v in sorted(vals.items(), key=lambda x: -abs(x[1])):
        w = abs(v) / top * 50
        pos = f"left:50%;width:{w:.1f}%" if v > 0 else f"right:50%;width:{w:.1f}%"
        if which == "margin":
            lab = f"{r['home'] if v > 0 else r['away']} +{abs(v):.1f}" if abs(v) >= .05 else "0.0"
        else:
            lab = f"{v:+.1f}" if abs(v) >= .05 else "0.0"
        out.append(f'<li><div class="row"><span class="g">{g}</span><span class="track" aria-hidden="true"><i class="{"pos" if v > 0 else "neg"}" '
                   f'style="{pos}"></i></span><b>{lab}</b></div><p>{explain(g, r, which)}</p></li>')
    return "<ul class=why>" + "".join(out) + "</ul>"


def headline(r):
    t = sorted(((g, v) for g, v in r["why_margin"].items() if abs(v) >= .3), key=lambda x: -abs(x[1]))[:3]
    m = ", ".join(f"{g.lower()} ({r['home'] if v > 0 else r['away']} +{abs(v):.1f})" for g, v in t) or "nothing separates these teams much"
    t = sorted(((g, v) for g, v in r["why_total"].items() if abs(v) >= .5), key=lambda x: -abs(x[1]))[:2]
    o = ", ".join(f"{g.lower()} ({v:+.1f})" for g, v in t) or "close to an average game"
    return f"<p class=reason><b>Winner:</b> {m}.<br><b>Total:</b> {o}.</p>"


def card(r, min_ev):
    h, a, m = r["home"], r["away"], r["market"]
    k = datetime.fromisoformat(r["kickoff"])
    fav, pf = (h, r["p_home"]) if r["p_home"] >= .5 else (a, 1 - r["p_home"])
    mk = "–"
    if m["home_moneyline"] and m["away_moneyline"]:
        q = lambda o: 100 / (100 + o) if o > 0 else -o / (100 - o)
        ph = q(m["home_moneyline"]) / (q(m["home_moneyline"]) + q(m["away_moneyline"]))
        mk = f"{fav} {100 * (ph if fav == h else 1 - ph):.0f}%"
    spread = "–" if m["spread_line"] is None else by(h, a, m["spread_line"])
    total = "–" if m["total_line"] is None else f"{m['total_line']:g}"
    picks = [b for b in r["bets"] if b["ev"] >= min_ev]
    bets = "; ".join(f"{bet_name(b, r)} at {odds(b['odds'])}" for b in picks)
    st = r["status"]
    notes = [x for x in (f"Lineups: {st['lineup']}" if st["lineup"] else "", f"Referee: {st['referee']}", f"Roof: {st['roof']}" if st.get("roof") else "") if x]
    big = m["spread_line"] is not None and abs(r["pred_margin"] - m["spread_line"]) >= 6
    warn = "<p class=warn>⚠ The model is 6 or more points from the market. It has probably missed news, so check the quarterback and injuries first.</p>" if big else ""
    if st["qb"]:
        warn += f"<p class=warn>⚠ {escape(st['qb'])}. Confirm before trusting this game.</p>"
    return f"""<article><header><h3>{a} {'vs' if r['neutral'] else 'at'} {h}</h3><span class="tag">{'Final inputs' if r['kind'] == 'final' else 'Preview'}</span>
<time datetime="{r['kickoff']}">{k.astimezone(ET):%a %b %-d, %-I:%M %p} ET</time></header>
<table><thead><tr><th></th><th>Model</th><th>Market</th></tr></thead><tbody>
<tr><th>To win</th><td>{fav} {100 * pf:.0f}%</td><td>{mk}</td></tr><tr><th>Margin</th><td>{by(h, a, r['pred_margin'])}</td><td>{spread}</td></tr>
<tr><th>Total</th><td>{r['pred_total']:.1f}</td><td>{total}</td></tr></tbody></table>{headline(r)}{warn}
<p class=paper><b>Paper bets:</b> {bets or 'none'}</p>
<details><summary>Full breakdown</summary><h4>What moves the margin</h4><p class=key>Points toward each team. They add up to {by(h, a, r['pred_margin'])}.</p>
<div class=ends><span>← {a}</span><span>{h} →</span></div>{bars(r, 'margin')}
<h4>What moves the total</h4><p class=key>Points above or below an average game ({r['avg_total']:.1f}). They add up to {r['pred_total']:.1f}.</p>
<div class=ends><span>← fewer points</span><span>more points →</span></div>{bars(r, 'total')}<p class=key>{escape(' · '.join(notes))}</p></details></article>"""


def pct(x, sign=True):
    return "–" if x is None else f"{100 * x:+.1f}%" if sign else f"{100 * x:.1f}%"


def render(recs, bt, graded, gates, now, min_ev):
    a = bt["accuracy"]
    rows = "".join(f"<tr><th>{m.title()}</th><td>{b['bets']:,}</td><td>{pct(b['win_rate'], False)}</td><td>{pct(b['roi'])}</td><td>{pct(b['lo'])} to {pct(b['hi'])}</td></tr>"
                   for m, b in bt["at_min_ev"].items())
    live = "".join(f"<tr><th>{m.title()}</th><td>{g['bets']} of {g['need']}</td><td>{pct(g['roi'])}</td><td>{'✓ Passed' if g['passed'] else 'Not proven'}</td></tr>" for m, g in gates.items())
    acc = ""
    if len(graded):
        d = graded[graded.margin != 0]
        acc = f"<p>{len(graded)} live games graded. The model picked {pct(((d.pred_margin > 0) == (d.margin > 0)).mean(), False)} of winners.</p>"
    cards = "".join(card(r, min_ev) for r in recs) or "<p>No games in the next eight days.</p>"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NFL model</title><style>
:root{{color-scheme:light dark;--bg:#f6f6f4;--s:#fff;--ink:#191919;--mut:#666;--line:#e2e2de;--pos:#2a78d6;--neg:#dc5b3d;--mid:#b9b9b4}}
@media(prefers-color-scheme:dark){{:root{{--bg:#101010;--s:#191919;--ink:#efefef;--mut:#9c9c9c;--line:#303030;--pos:#4a90e2;--neg:#e0694c;--mid:#555}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}}main{{max-width:1120px;margin:auto;padding:24px 16px 48px}}
h1{{font-size:28px;margin:0}}h2{{font-size:20px;margin:32px 0 12px}}h3{{font-size:20px;margin:0}}h4{{margin:18px 0 0;font-size:15px}}p{{margin:8px 0}}.sub,.key,time{{color:var(--mut);font-size:14px}}
.verdict,article,.box{{background:var(--s);border:1px solid var(--line);border-radius:10px;padding:16px}}.verdict{{margin-top:16px}}.grid{{display:grid;gap:16px;grid-template-columns:repeat(auto-fill,minmax(min(100%,340px),1fr));align-items:start}}
header{{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:center}}time{{width:100%}}.tag{{font-size:12px;border:1px solid var(--line);border-radius:99px;padding:1px 9px;color:var(--mut)}}
table{{width:100%;border-collapse:collapse;margin:10px 0;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:6px 8px 6px 0;border-bottom:1px solid var(--line);font-size:15px}}th{{font-weight:400;color:var(--mut)}}tbody td{{font-weight:600}}
.reason,.paper,.warn{{font-size:14px}}.warn{{border-left:3px solid #fbb315;padding-left:10px}}summary{{cursor:pointer;padding:8px 0;font-size:15px;font-weight:600}}.ends{{display:flex;justify-content:space-between;color:var(--mut);font-size:12px}}
.why{{list-style:none;margin:4px 0;padding:0}}.why li{{padding:8px 0;border-top:1px solid var(--line)}}.why p{{margin:2px 0 0;font-size:13px;color:var(--mut)}}.row{{display:grid;grid-template-columns:1fr 34% 72px;gap:10px;align-items:center;font-size:14px}}.row b{{text-align:right;font-variant-numeric:tabular-nums}}
.track{{position:relative;height:12px;border-left:0}}.track:before{{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--mid)}}.track i{{position:absolute;top:0;bottom:0}}.pos{{background:var(--pos);border-radius:0 4px 4px 0}}.neg{{background:var(--neg);border-radius:4px 0 0 4px}}.scroll{{overflow-x:auto}}.stale{{color:var(--ink);font-weight:600}}
</style></head><body><main><h1>NFL model</h1><p class=sub>Updated <span id=u data-t="{now.isoformat()}">{now.astimezone(ET):%a %b %-d, %-I:%M %p} ET</span></p>
<section class=verdict><b>Paper bets only.</b> Tested on {a['games']:,} past games, the model did not beat the betting market. It picked {pct(a['win_acc'], False)} of winners; betting favorites won {pct(a['mkt_win_acc'], False)}. Its margin was off by {a['margin_mae']:.1f} points on average, against {a['mkt_margin_mae']:.1f} for the closing line.</section>
<h2>Upcoming games</h2><div class=grid>{cards}</div>
<h2>Live record</h2><div class=box>{acc or '<p>No live games graded yet.</p>'}<div class=scroll><table><thead><tr><th>Market</th><th>Paper bets</th><th>Return</th><th>Status</th></tr></thead><tbody>{live}</tbody></table></div>
<p class=key>A market is only called proven after {next(iter(gates.values()))['need']} live paper bets, with a 95% range for its return entirely above zero.</p></div>
<h2>Backtest, {bt['seasons'][0]} to {bt['seasons'][1]}</h2><div class=box><div class=scroll><table><thead><tr><th>Market</th><th>Bets</th><th>Won</th><th>Return</th><th>95% range</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class=key>Bets where the model saw at least a {100 * min_ev:.0f}% edge, at listed prices. Every season was predicted using earlier seasons only. All three ranges include zero, which means no proven profit.</p></div>
<p class=sub>Data: nflverse, Open-Meteo, ESPN. The model never uses betting lines as an input. Not betting advice.</p></main>
<script>const u=document.getElementById('u'),h=(Date.now()-new Date(u.dataset.t))/36e5;if(h>30){{u.textContent+=' ('+Math.floor(h/24)+' day(s) ago; the automatic update may have stopped)';u.className='stale'}}</script></body></html>"""
