"""The backtest section of the page: season chart, summary tables and a browser for past games."""
from __future__ import annotations

from datetime import date

CSS = """h2{scroll-margin-top:12px}a{color:inherit}.two{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));margin-top:16px}.box h3{font-size:16px}
.num td,.num thead th{text-align:right;white-space:nowrap}.num th:first-child,.num td.l{text-align:left}.legend{display:flex;gap:16px;font-size:13px;color:var(--mut);margin:6px 0}.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.chart{position:relative}.chart svg{width:100%;height:auto;display:block;overflow:visible}.chart text{fill:var(--mut);font-size:12px}.gl{stroke:var(--line)}.lm{stroke:var(--pos);fill:none;stroke-width:2}.lk{stroke:var(--neg);fill:none;stroke-width:2}.dm{fill:var(--pos);stroke:var(--s);stroke-width:2}.dk{fill:var(--neg);stroke:var(--s);stroke-width:2}
.hit{fill:transparent}.hit:hover,.hit:focus{fill:var(--mid);fill-opacity:.18;outline:none}.tip{position:absolute;top:0;pointer-events:none;background:var(--s);border:1px solid var(--line);border-radius:6px;padding:6px 10px;font-size:13px;white-space:nowrap;box-shadow:0 2px 8px #0002}
#gb th{white-space:nowrap}.num td.l{padding-left:12px}.narrow{display:none}@media(max-width:640px){.chart.narrow{display:block}.legend.narrow{display:flex}.wide{display:none!important}.two td,.two thead th{white-space:normal}.two td .key{display:block}.two th,.two td{font-size:14px}}
.filters{display:flex;flex-wrap:wrap;gap:12px;margin:10px 0}.filters label{font-size:14px;color:var(--mut)}select,button{font:inherit;font-size:15px;color:var(--ink);background:var(--s);border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin-left:6px}
"""

JS = """
(()=>{document.querySelectorAll('.chart').forEach(chart=>{const tip=chart.querySelector('.tip');chart.querySelectorAll('.hit').forEach(e=>{const on=()=>{tip.textContent=e.dataset.t;tip.hidden=false;const c=chart.getBoundingClientRect(),r=e.getBoundingClientRect(),x=r.left-c.left+r.width/2-tip.offsetWidth/2;tip.style.left=Math.max(0,Math.min(c.width-tip.offsetWidth,x))+'px'},off=()=>tip.hidden=true;e.onmouseenter=e.onfocus=e.onclick=on;e.onmouseleave=e.onblur=off})});
const D=document.getElementById('games'),S=document.getElementById('fs'),T=document.getElementById('ft'),B=document.getElementById('gb'),C=document.getElementById('gc'),M=document.getElementById('more');let G=null,n=50;
const by=(h,a,m)=>m==null?'–':Math.abs(m)<.05?'Even':(m>0?h:a)+' by '+Math.abs(m).toFixed(1).replace(/\\.0$/,'');
const bet=(g,b)=>{const[m,s,p]=b,h=g[4],a=g[3],t=s=='home'?h:a,l=g[8];const name=m=='total'?(s=='over'?'Over ':'Under ')+g[10]:m=='moneyline'?t+' to win':t+' '+(l==0?'pick\\'em':((s=='home'?-l:l)>0?'+':'')+(s=='home'?-l:l));return name+(p>0?' ✓':p<0?' ✗':' push')};
function draw(){const r=G.filter(g=>(!S.value||g[0]==S.value)&&(!T.value||g[3]==T.value||g[4]==T.value));let w=0,k=0,u=0,q=0;r.forEach(g=>{const m=g[6]-g[5];if(m){k++;if((g[11]>=.5)==(m>0))w++}g[12].forEach(b=>{u+=b[2];q++})});
C.textContent=r.length?r.length.toLocaleString()+' games. Winners picked: '+(k?(100*w/k).toFixed(1):'–')+'%. Paper bets: '+q.toLocaleString()+', '+(u>=0?'up ':'down ')+Math.abs(u).toFixed(1)+' units at 1 unit each.':'No games match.';
B.replaceChildren(...r.slice(0,n).map(g=>{const tr=document.createElement('tr');[g[2],g[3]+' '+g[5]+', '+g[4]+' '+g[6],by(g[4],g[3],g[7]),by(g[4],g[3],g[8]),g[9].toFixed(1),g[10]==null?'–':g[10],g[12].map(b=>bet(g,b)).join('; ')||'none'].forEach((v,i)=>{const c=document.createElement(i?'td':'th');if(i==1||i==6)c.className='l';c.textContent=v;tr.append(c)});return tr}));M.hidden=r.length<=n}
if(D){D.addEventListener('toggle',()=>{if(!D.open||G)return;C.textContent='Loading games…';fetch('backtest_games.json').then(r=>{if(!r.ok)throw 0;return r.json()}).then(j=>{G=j;[...new Set(j.map(g=>g[0]))].forEach(s=>S.add(new Option(s,s)));[...new Set(j.flatMap(g=>[g[3],g[4]]))].sort().forEach(t=>T.add(new Option(t,t)));draw()}).catch(()=>{C.textContent='The game list did not load. Close this and open it again to retry.'})});S.onchange=T.onchange=()=>{n=50;if(G)draw()};M.onclick=()=>{n+=100;draw()}}
})();"""


def pct(x, sign=False):
    return "–" if x is None else f"{100 * x:+.1f}%" if sign else f"{100 * x:.1f}%"


def season_chart(rows, W, cls):
    """Winners picked per season, model against betting favorites."""
    H, L, R, T, B = 260, 44, 24, 12, 28
    short = W < 600
    vals = [r[k] for r in rows for k in ("win_acc", "mkt_win_acc")]
    lo, hi = int(min(vals) * 20) / 20, -(-max(vals) * 20 // 1) / 20
    x = lambda i: L + (W - L - R) * i / max(1, len(rows) - 1)
    y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)
    out = []
    for i in range(round((hi - lo) * 20) + 1):
        v = lo + i / 20
        out.append(f'<line class=gl x1={L} x2={W - R} y1={y(v):.1f} y2={y(v):.1f} /><text x={L - 8} y={y(v) + 4:.1f} text-anchor=end>{100 * v:.0f}%</text>')
    for key, c in (("mkt_win_acc", "k"), ("win_acc", "m")):
        out.append(f'<polyline class=l{c} points="{" ".join(f"{x(i):.1f},{y(r[key]):.1f}" for i, r in enumerate(rows))}"/>')
        out += [f'<circle class=d{c} cx={x(i):.1f} cy={y(r[key]):.1f} r=5 />' for i, r in enumerate(rows)]
    step = (W - L - R) / max(1, len(rows) - 1)
    for i, r in enumerate(rows):
        out.append(f'<text x={x(i):.1f} y={H - 6} text-anchor=middle>{"" if short and i % 2 else r["season"]}</text>')
        t = f'{r["season"]}: model {pct(r["win_acc"])}, favorites {pct(r["mkt_win_acc"])}'
        out.append(f'<rect class=hit tabindex=0 role=img aria-label="{t}" data-t="{t}" x={x(i) - step / 2:.1f} y={T} width={step:.1f} height={H - T - B} />')
    return ('<div class="legend {}"><span><i style="background:var(--pos)"></i>Model</span><span><i style="background:var(--neg)"></i>Betting favorites</span></div>'.format(cls) +
            f'<div class="chart {cls}"><svg viewBox="0 0 {W} {H}">{"".join(out)}</svg><div class=tip hidden></div></div>')


def effect(v):
    mean, lo, _ = v
    return "Helps" if lo > 0 else "No clear effect"


def section(bt, min_ev):
    a, seasons = bt["accuracy"], bt["by_season"]
    better = sum(r["win_acc"] > r["mkt_win_acc"] for r in seasons)
    ret = "".join(f"<tr><th>{m.title()}</th><td>{b['bets']:,}</td><td>{pct(b['win_rate'])}</td><td>{pct(b['roi'], True)}</td><td>{pct(b['lo'], True)} to {pct(b['hi'], True)}</td></tr>"
                  for m, b in bt["at_min_ev"].items())
    evs = sorted({r["min_ev"] for r in bt["roi"]})
    cell = {(r["market"], r["min_ev"]): r for r in bt["roi"]}
    edge = "".join(f"<tr><th>{100 * e:.0f}% or more</th>" + "".join(f"<td>{pct(cell[m, e]['roi'], True)} <span class=key>({cell[m, e]['bets']:,})</span></td>" for m in ("spread", "total", "moneyline")) + "</tr>" for e in evs)
    cal = "".join(f"<tr><th>{100 * c['lo']:.0f}–{100 * c['hi']:.0f}%</th><td>{c['games']:,}</td><td>{pct(c['said'])}</td><td>{pct(c['won'])}</td></tr>" for c in bt["calibration"])
    inp = "".join(f"<tr><th>{g}</th><td>{effect(v['margin'])}</td><td>{effect(v['total'])}</td></tr>" for g, v in bt["error_added_by_removing"].items())
    sea = "".join(f"<tr><th>{r['season']}</th><td>{r['games']}</td><td>{pct(r['win_acc'])}</td><td>{pct(r['mkt_win_acc'])}</td><td>{r['margin_mae']:.1f}</td><td>{r['mkt_margin_mae']:.1f}</td>"
                  f"<td>{r['total_mae']:.1f}</td><td>{r['mkt_total_mae']:.1f}</td>" + "".join(f"<td>{pct(r['roi'].get(m), True)}</td>" for m in ("spread", "total", "moneyline")) + "</tr>" for r in reversed(seasons))
    return f"""<h2 id=backtest>Backtest, {bt['seasons'][0]} to {bt['seasons'][1]}</h2>
<div class=box><h3>Winners picked each season</h3><p class=key>{a['games']:,} games through {date.fromisoformat(bt['through']):%b %-d, %Y}. Each season was predicted using earlier seasons only. The model beat the favorites in {better} of {len(seasons)} seasons.</p>{season_chart(seasons, 1000, "wide")}{season_chart(seasons, 330, "narrow")}
<details><summary>Season by season</summary><div class=scroll><table class=num><thead><tr><th>Season</th><th>Games</th><th>Winners, model</th><th>Winners, market</th><th>Margin miss, model</th><th>Market</th><th>Total miss, model</th><th>Market</th><th>Spread return</th><th>Total return</th><th>Moneyline return</th></tr></thead><tbody>{sea}</tbody></table></div>
<p class=key>Misses are average points off. Returns are for paper bets with at least a {100 * min_ev:.0f}% edge. One season is far too few bets to judge.</p></details></div>
<div class=two><div class=box><h3>Paper-bet returns</h3><div class=scroll><table class=num><thead><tr><th>Market</th><th>Bets</th><th>Won</th><th>Return</th><th>95% range</th></tr></thead><tbody>{ret}</tbody></table></div><p class=key>Bets with at least a {100 * min_ev:.0f}% edge, at listed prices. A range that includes zero means no proven profit.</p></div>
<div class=box><h3>Do bigger edges pay more?</h3><div class=scroll><table class=num><thead><tr><th>Model's edge</th><th>Spread</th><th>Total</th><th>Moneyline</th></tr></thead><tbody>{edge}</tbody></table></div><p class=key>Return, with the number of bets in brackets. Choosing the best-looking cell after the fact would be guessing.</p></div>
<div class=box><h3>Were the win chances honest?</h3><div class=scroll><table class=num><thead><tr><th>Chance given</th><th>Games</th><th>Average</th><th>Won</th></tr></thead><tbody>{cal}</tbody></table></div><p class=key>How often the model's pick won, by the chance it gave. The last two columns should be close.</p></div>
<div class=box><h3>Which inputs helped?</h3><div class=scroll><table class=num><thead><tr><th>Input</th><th>Margin</th><th>Total</th></tr></thead><tbody>{inp}</tbody></table></div><p class=key>Each was removed in turn. "Helps" means predictions clearly got worse without it.</p></div></div>
<div class=box style="margin-top:16px"><details id=games><summary>Browse every past game</summary><div class=filters><label>Season<select id=fs><option value="">All</option></select></label><label>Team<select id=ft><option value="">All</option></select></label></div>
<p id=gc aria-live=polite></p><div class=scroll><table class=num><thead><tr><th>Date</th><th style="text-align:left">Result</th><th>Model</th><th>Line</th><th>Model total</th><th>Total line</th><th style="text-align:left">Paper bets</th></tr></thead><tbody id=gb></tbody></table></div><button id=more hidden>Show more games</button></details></div>"""
