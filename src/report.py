#!/usr/bin/env python3
"""Generate a self-contained HTML performance-analysis report.

Input : data/bwv777/report-data.json  (results + per-bar hand velocities)
Output: reports/bwv777-haoning-vs-schiff.html

Pure standard library. Charts are inline SVG, so the report is a single
file that works offline and on a phone. All comparisons are normalized
(each performer against their own median) because absolute velocity is
not comparable across recordings.
"""
import base64, json, math, statistics, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = json.load(open(os.path.join(ROOT, "data/bwv777/report-data.json")))
R = DATA["results"]
HB = DATA["hand_by_bar"]
NB = 62

H, S = R["haoning"], R["schiff"]
CH, CE = R["choi"], R["cheng"]  # Amelia Choi, Isabella Cheng (Junior Bach 2025)
C_H, C_S = "#2563eb", "#dc2626"          # Haoning blue, Schiff red
C_CH, C_CE = "#16a34a", "#9333ea"        # Choi green, Cheng purple
C_RH, C_LH = "#2563eb", "#f59e0b"        # right / left hand


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs)


def smooth3(xs):
    out = []
    for i in range(len(xs)):
        w = [x for x in xs[max(0, i - 1):i + 2] if x is not None]
        out.append(statistics.median(w) if w else None)
    return out


def norm_pct(xs):
    m = med(xs)
    return [None if x is None else 100 * x / m for x in xs]


def mmss(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def line_chart(series, title, ylabel, ymin, ymax, height=240):
    """series: list of (label, color, [values per bar or None])"""
    W, Hh, L, Rr, T, B = 920, height, 52, 14, 26, 34
    pw, ph = W - L - Rr, Hh - T - B

    def X(bar):
        return L + pw * (bar - 1) / (NB - 1)

    def Y(v):
        return T + ph * (ymax - v) / (ymax - ymin)

    p = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="{title}">']
    p.append(f'<text x="{L}" y="16" class="ct">{title}</text>')
    # gridlines
    step = 20 if ymax - ymin > 60 else 10
    v = math.ceil(ymin / step) * step
    while v <= ymax:
        p.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W-Rr}" y2="{Y(v):.1f}" class="grid"/>')
        p.append(f'<text x="{L-6}" y="{Y(v)+4:.1f}" class="ax" text-anchor="end">{v}</text>')
        v += step
    if ymin < 100 < ymax:
        p.append(f'<line x1="{L}" y1="{Y(100):.1f}" x2="{W-Rr}" y2="{Y(100):.1f}" class="ref"/>')
    # section divider after bar 20
    p.append(f'<line x1="{X(20.5):.1f}" y1="{T}" x2="{X(20.5):.1f}" y2="{T+ph}" class="sec"/>')
    p.append(f'<text x="{X(20.5)+4:.1f}" y="{T+12}" class="ax">Section B</text>')
    for bar in (1, 10, 20, 30, 40, 50, 62):
        p.append(f'<text x="{X(bar):.1f}" y="{Hh-10}" class="ax" text-anchor="middle">{bar}</text>')
    p.append(f'<text x="{L+pw/2:.0f}" y="{Hh-0}" class="ax" text-anchor="middle"></text>')
    p.append(f'<text x="14" y="{T+ph/2:.0f}" class="ax" transform="rotate(-90 14 {T+ph/2:.0f})" text-anchor="middle">{ylabel}</text>')
    for label, color, vals in series:
        pts, run = [], []
        for i, val in enumerate(vals):
            if val is None:
                if len(run) > 1:
                    pts.append(run)
                run = []
            else:
                run.append(f"{X(i+1):.1f},{Y(max(ymin, min(ymax, val))):.1f}")
        if len(run) > 1:
            pts.append(run)
        for run in pts:
            p.append(f'<polyline points="{" ".join(run)}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round"/>')
    # legend
    lx = L + 8
    for label, color, _ in series:
        p.append(f'<line x1="{lx}" y1="{T+6}" x2="{lx+22}" y2="{T+6}" stroke="{color}" stroke-width="3"/>')
        p.append(f'<text x="{lx+27}" y="{T+10}" class="lg">{label}</text>')
        lx += 27 + 9 * len(label) + 26
    p.append("</svg>")
    return "".join(p)


def deviation_strip(rel):
    W, Hh, L, Rr = 920, 64, 52, 14
    pw = W - L - Rr
    bw = pw / NB
    p = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="Per-bar tempo deviation">']
    p.append(f'<text x="{L}" y="14" class="ct">Per-bar tempo deviation vs Schiff (relative)</text>')
    for i, v in enumerate(rel):
        d = abs(math.log(v))
        color = "#22c55e" if d < 0.05 else "#eab308" if d < 0.10 else "#f97316" if d < 0.20 else "#dc2626"
        p.append(f'<rect x="{L+i*bw:.1f}" y="24" width="{bw-0.6:.1f}" height="20" fill="{color}"><title>Bar {i+1}: {v:.2f}x</title></rect>')
        if (i + 1) in (1, 10, 20, 30, 40, 50, 62):
            p.append(f'<text x="{L+i*bw+bw/2:.1f}" y="58" class="ax" text-anchor="middle">{i+1}</text>')
    p.append("</svg>")
    return "".join(p)


# ---- derived numbers -------------------------------------------------------
hb, sb = H["bar_dur"], S["bar_dur"]
h_med, s_med = med(hb), med(sb)
rel = [(h / h_med) / (s / s_med) for h, s in zip(hb, sb)]


def cv(xs):
    return 100 * statistics.pstdev(xs) / statistics.mean(xs)


def eighth(b):
    return 60 / (b / 3)


tempo = line_chart(
    [("Haoning", C_H, smooth3(norm_pct(hb))),
     ("Choi", C_CH, smooth3(norm_pct(CH["bar_dur"]))),
     ("Cheng", C_CE, smooth3(norm_pct(CE["bar_dur"]))),
     ("Schiff (repeats averaged)", C_S, smooth3(norm_pct(sb)))],
    "Tempo curve by bar — bar duration, % of own median (higher = slower)",
    "% of median", 70, 150)
dyn = line_chart(
    [("Haoning", C_H, smooth3(norm_pct(H["vel_bar"]))),
     ("Choi", C_CH, smooth3(norm_pct(CH["vel_bar"]))),
     ("Cheng", C_CE, smooth3(norm_pct(CE["vel_bar"]))),
     ("Schiff", C_S, smooth3(norm_pct(S["vel_bar"])))],
    "Dynamics curve by bar — median velocity, % of own median",
    "% of median", 60, 150)
hands_l = line_chart(
    [("Haoning", C_H, smooth3(norm_pct(HB["haoning777"]["vel_lh_bar"]))),
     ("Choi", C_CH, smooth3(norm_pct(HB["choi777"]["vel_lh_bar"]))),
     ("Cheng", C_CE, smooth3(norm_pct(HB["cheng777"]["vel_lh_bar"]))),
     ("Schiff", C_S, smooth3(norm_pct(HB["schiff777"]["vel_lh_bar"])))],
    "Left hand dynamics by bar — Haoning vs Choi vs Cheng vs Schiff (% of own median)",
    "% of median", 60, 150, height=210)
hands_r = line_chart(
    [("Haoning", C_H, smooth3(norm_pct(HB["haoning777"]["vel_rh_bar"]))),
     ("Choi", C_CH, smooth3(norm_pct(HB["choi777"]["vel_rh_bar"]))),
     ("Cheng", C_CE, smooth3(norm_pct(HB["cheng777"]["vel_rh_bar"]))),
     ("Schiff", C_S, smooth3(norm_pct(HB["schiff777"]["vel_rh_bar"])))],
    "Right hand dynamics by bar — Haoning vs Choi vs Cheng vs Schiff (% of own median)",
    "% of median", 60, 150, height=210)
strip = deviation_strip(rel)

starts = H["bar_start"]


def bar_row(bar, what, her, ref, practice, start_bar=None):
    sb = start_bar if start_bar is not None else bar
    when = mmss(starts[sb - 1]) if isinstance(sb, int) else "—"
    return (f"<tr><td><b>{bar}</b></td><td>{when}</td>"
            f"<td>{what}</td><td>{her}</td><td>{ref}</td><td>{practice}</td></tr>")


rows = "".join([
    bar_row(62, "Final bar — no ritardando", "82% of her median bar; she hurries the ending",
            "Schiff stretches to 136%; Choi (2025 entrant) 122% — Cheng also hurried out at 73%",
            "Practice bars 59–62 alone, deliberately broadening the last two bars."),
    bar_row(21, "Start of section B — no breath", "102%, runs straight through",
            "Schiff takes 119% to reset; Cheng left a 179% breath here",
            "Lift and breathe before bar 21; let the new section start fresh."),
    bar_row("29–32", "Sequence drags, then rushes", "Bar 31 is ~20% relatively slow; bars 34–38 then run 7–8% fast",
            "Schiff keeps the sequence even",
            "Metronome work on 29–38 as one unit; the rush is compensation for the drag.", start_bar=29),
    bar_row("43–57", "Climax placed too early", "Her dynamic peak is bars 26–32; after the theme returns at 43 it stays flat (92–103%)",
            "Schiff's peak is bars 44–57; all three children peak at 26–32 and stay flat (~98%) at 44–57 where Schiff is at 112%",
            "Hold back in section B's first half; save the biggest sound for 44 onward.", start_bar=43),
    bar_row("throughout", "Left hand too weak", "Right–left velocity gap 12 (77 vs 65)",
            "Schiff's gap is 3 (61 vs 58); Choi 16 and Cheng 14 — Haoning is already closer than both entrants",
            "Left-hand-only practice at full voice, especially where the theme is in the left hand."),
    bar_row("throughout", "Everything legato", "Note-length ratio median 1.03 (notes held full value or longer)",
            "Schiff 0.90, with much wider variety (Baroque phrase articulation)",
            "Try releasing phrase ends early; small detachments between phrases."),
])

summary = f"""
<tr><td>Median bar duration (3/8)</td><td>{h_med:.2f} s</td><td>{med(CH['bar_dur']):.2f} s</td><td>{med(CE['bar_dur']):.2f} s</td><td>{s_med:.2f} s</td></tr>
<tr><td>Eighth-note tempo at median</td><td>≈{eighth(h_med):.0f}/min</td><td>≈{eighth(med(CH['bar_dur'])):.0f}/min</td><td>≈{eighth(med(CE['bar_dur'])):.0f}/min</td><td>≈{eighth(s_med):.0f}/min</td></tr>
<tr><td>Tempo stability (variation)</td><td>{cv(hb):.1f}%</td><td>{cv(CH['bar_dur']):.1f}%</td><td>{cv(CE['bar_dur']):.1f}%</td><td>{cv(sb):.1f}%</td></tr>
<tr><td>Right − left hand velocity gap</td><td>{H['hand_vel']['1']-H['hand_vel']['2']:.0f}</td><td>{CH['hand_vel']['1']-CH['hand_vel']['2']:.0f}</td><td>{CE['hand_vel']['1']-CE['hand_vel']['2']:.0f}</td><td>{S['hand_vel']['1']-S['hand_vel']['2']:.0f}</td></tr>
<tr><td>Hand synchrony (median offset)</td><td>{H['sync_ms']['median']:.1f} ms</td><td>n/a (hall)</td><td>n/a (hall)</td><td>{S['sync_ms']['median']:.1f} ms</td></tr>
<tr><td>Articulation (note length / written)</td><td>{H['artic']['median']:.2f}</td><td>n/a (hall)</td><td>n/a (hall)</td><td>{S['artic']['median']:.2f}</td></tr>
<tr><td>Dynamic range (p10–p90 velocity)</td><td>{H['vel_all']['p10']:.0f}–{H['vel_all']['p90']:.0f}</td><td>{CH['vel_all']['p10']:.0f}–{CH['vel_all']['p90']:.0f}</td><td>{CE['vel_all']['p10']:.0f}–{CE['vel_all']['p90']:.0f}</td><td>{S['vel_all']['p10']:.0f}–{S['vel_all']['p90']:.0f}</td></tr>
"""

appendix = "".join(
    f"<tr><td>{i+1}</td><td>{mmss(starts[i])}</td><td>{hb[i]:.2f}</td><td>{sb[i]:.2f}</td>"
    f"<td>{100*hb[i]/h_med:.0f}%</td><td>{100*sb[i]/s_med:.0f}%</td><td>{rel[i]:.2f}×</td></tr>"
    for i in range(NB))


# ---- interactive bar player -------------------------------------------------
# Audio is embedded as base64 so the report stays a single file. The mp3s
# live in data/bwv777/audio/ (gitignored); without them the player is omitted.
def _audio_uri(name):
    path = os.path.join(ROOT, "data/bwv777/audio", name + ".mp3")
    if not os.path.exists(path):
        return None
    return "data:audio/mpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()

PERFORMERS = {}
for _key, _label, _color, _obj in [
        ("haoning", "Haoning", C_H, H), ("choi", "Choi", C_CH, CH),
        ("cheng", "Cheng", C_CE, CE), ("schiff", "Schiff", C_S, S)]:
    _uri = _audio_uri(_key)
    if _uri:
        PERFORMERS[_key] = {"label": _label, "color": _color,
                            "starts": [round(x, 3) for x in _obj["bar_start"]],
                            "durs": [round(x, 3) for x in _obj["bar_dur"]],
                            "src": _uri}

player = ""
if PERFORMERS:
    _buttons = "".join(
        f'<button class="pbtn" data-perf="{k}" style="border-color:{v["color"]};color:{v["color"]}">'
        f'&#9654; {v["label"]}</button>' for k, v in PERFORMERS.items())
    player = f"""
<div class="card" id="player"><h2 style="margin-top:0">Listen by bar</h2>
<p class="note">Drag to a bar (or a range), then play each performer on the same bars — one at a time.
Schiff plays the first pass of each section here.</p>
<div class="prow"><label>Start bar <b id="startLbl">20</b></label>
<input type="range" id="startBar" min="1" max="62" value="20"></div>
<div class="prow"><label>End bar <b id="endLbl">24</b></label>
<input type="range" id="endBar" min="1" max="62" value="24"></div>
<div class="prow chips">
<button data-range="62,62">Bar 62 ending</button>
<button data-range="21,24">Bar 21 entry</button>
<button data-range="29,32">Bars 29–32</button>
<button data-range="43,50">Bars 43–50</button>
<button data-range="1,8">Bars 1–8</button>
<label class="loop"><input type="checkbox" id="loop"> Loop</label></div>
<div class="prow">{_buttons}<button class="pbtn stop" id="stopBtn">&#9632; Stop</button></div>
<div class="note" id="nowPlaying">Nothing playing.</div>
<audio id="audio" controls preload="auto" style="width:100%;margin-top:8px"></audio></div>
<script>
const PERFORMERS = {json.dumps(PERFORMERS)};
const audio = document.getElementById('audio');
const startBar = document.getElementById('startBar'), endBar = document.getElementById('endBar');
const startLbl = document.getElementById('startLbl'), endLbl = document.getElementById('endLbl');
const nowPlaying = document.getElementById('nowPlaying');
let current = null, stopAt = 0, timer = null;
function range() {{
  let a = +startBar.value, b = +endBar.value;
  if (b < a) {{ [a, b] = [b, a]; }}
  startLbl.textContent = a; endLbl.textContent = b;
  return [a, b];
}}
[startBar, endBar].forEach(el => el.addEventListener('input', range));
document.querySelectorAll('[data-range]').forEach(btn => btn.addEventListener('click', () => {{
  const [a, b] = btn.dataset.range.split(',').map(Number);
  startBar.value = a; endBar.value = b; range();
}}));
function play(key) {{
  const [a, b] = range();
  const p = PERFORMERS[key];
  current = key;
  if (audio.dataset.key !== key) {{
    if (!p.blobUrl) {{
      const bytes = atob(p.src.split(',')[1]);
      const buf = new Uint8Array(bytes.length);
      for (let i = 0; i < bytes.length; i++) buf[i] = bytes.charCodeAt(i);
      p.blobUrl = URL.createObjectURL(new Blob([buf], {{type: 'audio/mpeg'}}));
    }}
    audio.src = p.blobUrl; audio.dataset.key = key;
  }}
  const t0 = Math.max(0, p.starts[a - 1] - 0.12);
  stopAt = b < 62 ? p.starts[b] : p.starts[61] + p.durs[61] + 1.2;
  const begin = () => {{
    try {{ audio.currentTime = t0; }} catch (e) {{}}
    const pr = audio.play();
    if (pr && pr.catch) pr.catch(err => {{
      nowPlaying.textContent = 'Playback blocked: ' + err.name +
        ' — tap play on the audio bar below.';
    }});
  }};
  if (audio.readyState >= 2) begin();
  else {{ audio.addEventListener('canplay', begin, {{once: true}}); audio.load(); }}
  nowPlaying.textContent = 'Playing ' + p.label + ', bars ' + a + '–' + b + '…';
  document.querySelectorAll('.pbtn[data-perf]').forEach(x =>
    x.classList.toggle('active', x.dataset.perf === key));
  clearInterval(timer);
  timer = setInterval(() => {{
    if (!current) return;
    const t = audio.currentTime, starts = PERFORMERS[current].starts;
    let bar = a;
    for (let i = 0; i < 62; i++) if (t >= starts[i]) bar = i + 1;
    nowPlaying.textContent = 'Playing ' + PERFORMERS[current].label +
      ', bars ' + a + '–' + b + ' · now bar ' + bar;
    if (t >= stopAt) {{
      if (document.getElementById('loop').checked) {{ audio.currentTime = t0; }}
      else stop();
    }}
  }}, 120);
}}
function stop() {{
  audio.pause(); current = null; clearInterval(timer);
  nowPlaying.textContent = 'Stopped.';
  document.querySelectorAll('.pbtn').forEach(x => x.classList.remove('active'));
}}
document.querySelectorAll('.pbtn[data-perf]').forEach(btn =>
  btn.addEventListener('click', () => play(btn.dataset.perf)));
document.getElementById('stopBtn').addEventListener('click', stop);
range();
</script>"""

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BWV 777 — Haoning vs Choi, Cheng, Schiff | Piano Performance Analysis</title>
<style>
 body{{font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;margin:0;background:#f6f7f9;color:#1a1d21}}
 main{{max-width:960px;margin:0 auto;padding:20px 16px 48px}}
 h1{{font-size:1.5rem;margin:.2em 0}} h2{{font-size:1.15rem;margin:1.6em 0 .5em}}
 .sub{{color:#5b6470;margin-bottom:1em}}
 .card{{background:#fff;border:1px solid #e3e6ea;border-radius:12px;padding:16px 18px;margin:14px 0}}
 .cols{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
 @media(max-width:640px){{.cols{{grid-template-columns:1fr}}}}
 ul{{margin:.3em 0;padding-left:1.2em}} li{{margin:.35em 0}}
 table{{border-collapse:collapse;width:100%;font-size:.92rem}}
 th,td{{border-bottom:1px solid #e8ebee;padding:7px 8px;text-align:left;vertical-align:top}}
 th{{color:#5b6470;font-weight:600}}
 svg{{width:100%;height:auto;display:block}}
 .ct{{font-size:14px;font-weight:600;fill:#1a1d21}}
 .ax{{font-size:11px;fill:#7a828c}} .lg{{font-size:12px;fill:#333}}
 .grid{{stroke:#eceef1}} .ref{{stroke:#b9c0c9;stroke-dasharray:4 3}}
 .sec{{stroke:#c9ced6;stroke-dasharray:2 4}}
 .note{{color:#5b6470;font-size:.88rem}}
 details summary{{cursor:pointer;color:#2563eb}}
 .prow{{display:flex;align-items:center;gap:10px;margin:10px 0;flex-wrap:wrap}}
 .prow label{{min-width:110px}} .prow input[type=range]{{flex:1;min-width:160px}}
 .chips button{{border:1px solid #c9ced6;background:#fff;border-radius:999px;padding:5px 12px;cursor:pointer}}
 .loop{{min-width:0!important}}
 .pbtn{{border:2px solid #888;background:#fff;border-radius:10px;padding:9px 16px;
   font-size:1rem;font-weight:600;cursor:pointer}}
 .pbtn.active{{background:#eef2ff}} .pbtn.stop{{border-color:#5b6470;color:#5b6470}}
</style></head><body><main>
<h1>Bach Invention No. 6 in E major, BWV 777</h1>
<div class="sub">Haoning Wang (audition recording, Dec 2026) vs Amelia Choi and Isabella Cheng
(Junior Bach Festival 2025 concert, same piece) and András Schiff (reference) ·
62 bars, 3/8 · Schiff plays both repeats (124 bars), the children play none — comparison is per bar ·
generated 2026-12-26 · recording may be replaced until 2027-01-10</div>

<div class="cols">
 <div class="card"><h2 style="margin-top:0">What's working</h2><ul>
  <li><b>Tempo choice is close</b> — only ~5% faster than Schiff ({eighth(h_med):.0f} vs {eighth(s_med):.0f} per eighth note).</li>
  <li><b>Steadier than the reference</b> — bar-to-bar variation {cv(hb):.1f}% vs Schiff's {cv(sb):.1f}%. The missing piece is phrase breathing, not steadiness.</li>
  <li><b>Hands land together</b> — median synchrony offset {H['sync_ms']['median']:.1f} ms, essentially Schiff's {S['sync_ms']['median']:.1f} ms.</li>
  <li><b>Typical-to-strong for an entrant</b> — steadier than both 2025 entrants (Choi {cv(CH['bar_dur']):.1f}%, Cheng {cv(CE['bar_dur']):.1f}% variation), a touch slower than both, and her left hand is already closer to her right than either of theirs.</li>
 </ul></div>
 <div class="card"><h2 style="margin-top:0">Fix first (before re-recording)</h2><ul>
  <li><b>Ending (bar 62)</b> — no ritardando; she hurries out at 82% where Schiff stretches to 136% and Choi to 122%. This is her clearest gap vs an entrant.</li>
  <li><b>Section B entry (bar 21)</b> — no breath; Schiff takes 119%, she runs through at 102%.</li>
  <li><b>Left hand</b> — right–left gap of 12 vs Schiff's 3; the left-hand theme needs more voice.</li>
 </ul></div>
</div>

<div class="card"><h2 style="margin-top:0">Summary</h2>
<table><tr><th>Measure</th><th>Haoning</th><th>Choi (2025)</th><th>Cheng (2025)</th><th>Schiff</th></tr>{summary}</table>
<p class="note">Velocity is in each recording's own units — compare shapes and gaps, not absolute levels across recordings.</p></div>

{player}
<div class="card">{tempo}{strip}
<p class="note">Green &lt;5% relative deviation, yellow 5–10%, orange 10–20%, red &gt;20%. Hover a cell for its bar.</p></div>
<div class="card">{dyn}</div>
<div class="card">{hands_l}{hands_r}</div>

<div class="card"><h2 style="margin-top:0">Bars to work on</h2>
<table><tr><th>Bar</th><th>Her time</th><th>Issue</th><th>Haoning</th><th>Reference / peers</th><th>Practice</th></tr>
{rows}</table></div>

<div class="card"><h2 style="margin-top:0">How to read this / confidence</h2>
<p class="note">Notes were transcribed from audio by a piano-transcription model and aligned to the score
(pitch match {H['exact']}/{H['pairs']} = {100*H['exact']/H['pairs']:.0f}% for Haoning,
{S['exact']}/{S['pairs']} = {100*S['exact']/S['pairs']:.0f}% for Schiff).
Numbers are estimates: directions are reliable, exact magnitudes are approximate.
There is deliberately no total score — the useful output is where she deviates, by how much, and what to practice.
Peer columns: Choi pitch match {CH['exact']}/{CH['pairs']} = {100*CH['exact']/CH['pairs']:.0f}%,
Cheng {CE['exact']}/{CE['pairs']} = {100*CE['exact']/CE['pairs']:.0f}%; their names are inferred from the
2025 concert program order. Their recordings are concert-hall audio — reverb corrupts note offsets, so
their synchrony and articulation numbers are not trustworthy and are shown as n/a.</p>
<details><summary>Appendix — per-bar data</summary>
<table><tr><th>Bar</th><th>Her start</th><th>Her bar (s)</th><th>Schiff bar (s)</th><th>Her %</th><th>Schiff %</th><th>Relative</th></tr>
{appendix}</table></details></div>
</main></body></html>"""

out = os.path.join(ROOT, "reports/bwv777-haoning-vs-schiff.html")
open(out, "w").write(html)
print("wrote", out, len(html), "bytes")
