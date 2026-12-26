#!/usr/bin/env python3
"""Platform pipeline: analyze any piece from a run config.

Usage:
  venv/bin/python src/piano_platform.py runs/bwv775.json

Run config (JSON):
{
  "piece": "pieces/bwv775.json",
  "out": "reports/bwv775-haoning-vs-schiff.html",
  "performances": [
    {"key":"haoning","label":"Haoning","role":"student",
     "audio":"/abs/path.mp3","repeats":false},
    {"key":"schiff","label":"Schiff","role":"reference",
     "url":"https://youtu.be/...","start":0,"duration":60,"repeats":"auto"},
    {"key":"peer","label":"Peer (2025)","role":"peer","hall":true,
     "url":"https://youtu.be/...","start":3602,"duration":110,"repeats":false}
  ]
}

Piece config (JSON): title, subtitle, bars, sections [[lo,hi],...],
score_midi (path, relative to repo root), beat_label ("eighth-note"),
beats_per_bar (in beat_label units, e.g. 3 for 3/8 eighth notes).

Transcriptions are cached by audio SHA-256 in cache/transcriptions/, so a
reference/peer recording is transcribed once ever; a new student take only
transcribes itself. Report is a single self-contained HTML file with an
interactive listen-by-bar player (audio embedded, mono 64k).
"""
import base64, hashlib, json, math, os, statistics, subprocess, sys
from collections import defaultdict

import numpy as np
import mido

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
COLORS = ["#2563eb", "#16a34a", "#9333ea", "#dc2626", "#f59e0b", "#0891b2", "#db2777", "#65a30d"]


# ---------------------------------------------------------------- audio ----
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_audio(perf):
    """Return local audio path for a performance (download/trim if url)."""
    os.makedirs(os.path.join(CACHE, "audio"), exist_ok=True)
    if perf.get("audio"):
        return os.path.expanduser(perf["audio"])
    url, start = perf["url"], float(perf.get("start", 0))
    dur = perf.get("duration")
    tag = hashlib.sha256(f"{url}|{start}|{dur}".encode()).hexdigest()[:16]
    out = os.path.join(CACHE, "audio", f"dl-{tag}.mp3")
    if os.path.exists(out):
        return out
    import yt_dlp
    if os.environ.get("SSL_CERT_FILE"):
        os.environ.setdefault("REQUESTS_CA_BUNDLE", os.environ["SSL_CERT_FILE"])
    opts = {"format": "bestaudio/best", "outtmpl": out[:-4] + ".%(ext)s",
            "quiet": True, "no_warnings": True,
            # egress proxy CA is not in certifi's bundle; yt-dlp's requests
            # handler ignores REQUESTS_CA_BUNDLE
            "nocheckcertificate": bool(os.environ.get("SSL_CERT_FILE")),
            "postprocessors": [{"key": "FFmpegExtractAudio",
                                "preferredcodec": "mp3", "preferredquality": "128"}]}
    if dur:
        from yt_dlp.utils import download_range_func
        opts["download_ranges"] = download_range_func(None, [(start, start + dur)])
        opts["force_keyframes_at_cuts"] = True
    elif start:
        from yt_dlp.utils import download_range_func
        opts["download_ranges"] = download_range_func(None, [(start, start + 3600)])
        opts["force_keyframes_at_cuts"] = True
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    if not os.path.exists(out):
        raise RuntimeError(f"download failed for {url}")
    return out


def player_audio(path, trim_end=None):
    """Mono 64k mp3 for embedding, cached."""
    os.makedirs(os.path.join(CACHE, "audio"), exist_ok=True)
    tag = sha256(path)[:16] + (f"-{int(trim_end)}" if trim_end else "")
    out = os.path.join(CACHE, "audio", f"play-{tag}.mp3")
    if not os.path.exists(out):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", path]
        if trim_end:
            cmd += ["-t", str(trim_end)]
        cmd += ["-ac", "1", "-b:a", "64k", out]
        subprocess.run(cmd, check=True)
    return out


# ---------------------------------------------------------- transcription ----
TRANSCRIBE_SNIPPET = """
import librosa, json, sys, torch
_orig = torch.load
torch.load = lambda *a, **k: _orig(*a, **{**k, 'weights_only': False})
from piano_transcription_inference import PianoTranscription, sample_rate
audio, _ = librosa.load(sys.argv[1], sr=sample_rate, mono=True)
notes = PianoTranscription(device='cpu').transcribe(audio, None)['est_note_events']
json.dump([{k: (float(v) if hasattr(v, 'item') else v) for k, v in n.items()}
           for n in notes], open(sys.argv[2], 'w'))
print(len(notes), 'notes')
"""


def transcribe(path):
    """Note events for an audio file, cached by content hash."""
    os.makedirs(os.path.join(CACHE, "transcriptions"), exist_ok=True)
    out = os.path.join(CACHE, "transcriptions", sha256(path) + ".json")
    if os.path.exists(out) and os.path.getsize(out) > 100:
        return json.load(open(out)), True
    print(f"  transcribing {os.path.basename(path)} (CPU, a few minutes)…", flush=True)
    subprocess.run([sys.executable, "-c", TRANSCRIBE_SNIPPET, path, out], check=True)
    return json.load(open(out)), False


# ----------------------------------------------------------------- score ----
def load_score(piece):
    """Score notes with bar/hand; bar length in ticks from time signature."""
    mid = mido.MidiFile(os.path.join(ROOT, piece["score_midi"]))
    num, den = 4, 4
    for tr in mid.tracks:
        for m in tr:
            if m.type == "time_signature":
                num, den = m.numerator, m.denominator
    bar_ticks = int(mid.ticks_per_beat * num * 4 / den)
    notes = []
    hand_tracks = [tr for tr in mid.tracks if any(m.type == "note_on" for m in tr)]
    for hand, tr in enumerate(hand_tracks, 1):
        t, on = 0, defaultdict(list)
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                on[m.note].append(t)
            elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
                if on[m.note]:
                    s = on[m.note].pop(0)
                    notes.append(dict(tick=s, end=t, pitch=m.note, hand=hand))
    notes.sort(key=lambda n: (n["tick"], n["pitch"]))
    for n in notes:
        n["bar"] = n["tick"] // bar_ticks + 1
    return notes, bar_ticks


def expand_score(score, piece, repeats):
    seq, offset = [], 0
    bar_ticks = piece["_bar_ticks"]
    passes = []
    for lo, hi in piece["sections"]:
        passes.append((lo, hi))
        if repeats:
            passes.append((lo, hi))
    for lo, hi in passes:
        for n in score:
            if lo <= n["bar"] <= hi:
                m = dict(n)
                m["etick"] = offset + (n["tick"] - (lo - 1) * bar_ticks)
                m["eend"] = offset + (n["end"] - (lo - 1) * bar_ticks)
                seq.append(m)
        offset += (hi - lo + 1) * bar_ticks
    seq.sort(key=lambda n: (n["etick"], n["pitch"]))
    played = [b for lo, hi in passes for b in range(lo, hi + 1)]
    return seq, played


def dtw_align(score, perf):
    S = np.array([n["pitch"] for n in score])
    P = np.array([n["pitch"] for n in perf])
    n, m = len(S), len(P)
    band = int(0.35 * max(n, m)) + 50
    INF = 1e9
    D = np.full((n + 1, m + 1), INF, dtype=np.float32)
    D[0, 0] = 0
    for i in range(1, n + 1):
        jlo, jhi = max(1, int(i * m / n) - band), min(m, int(i * m / n) + band)
        si, row, prev = S[i - 1], D[i], D[i - 1]
        for j in range(jlo, jhi + 1):
            c = 0.0 if si == P[j - 1] else (0.6 if abs(int(si) - int(P[j - 1])) == 12 else 1.0)
            row[j] = c + min(prev[j - 1], prev[j] + 1.3, row[j - 1] + 1.3)
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        c = 0.0 if S[i - 1] == P[j - 1] else (0.6 if abs(int(S[i - 1]) - int(P[j - 1])) == 12 else 1.0)
        diag, up, left = D[i - 1, j - 1] + c, D[i - 1, j] + 1.3, D[i, j - 1] + 1.3
        best = min(diag, up, left)
        if best == diag:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif best == up:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


# --------------------------------------------------------------- analysis ----
def analyze(perf_cfg, notes, score, piece):
    perf = [dict(onset=n["onset_time"], offset=n["offset_time"],
                 pitch=n["midi_note"], vel=n["velocity"]) for n in notes]
    perf.sort(key=lambda n: (n["onset"], n["pitch"]))
    nb, bar_ticks = piece["bars"], piece["_bar_ticks"]

    def attempt(repeats):
        seq, played = expand_score(score, piece, repeats)
        pairs = dtw_align(seq, perf)
        exact = [(i, j) for i, j in pairs if seq[i]["pitch"] == perf[j]["pitch"]]
        return seq, played, pairs, exact, len(exact) / max(1, len(pairs))

    for _trim_round in range(3):
        if perf_cfg.get("repeats") == "auto":
            cands = [attempt(False), attempt(True)]
            repeats = cands[1][4] > cands[0][4] + 0.02
            seq, played, pairs, exact, rate = cands[1 if repeats else 0]
            print(f"  repeats auto: no-repeat {cands[0][4]:.1%} vs repeats "
                  f"{cands[1][4]:.1%} -> {'repeats' if repeats else 'no repeats'}")
        else:
            repeats = bool(perf_cfg.get("repeats"))
            seq, played, pairs, exact, rate = attempt(repeats)

        ticks = np.array([seq[i]["etick"] for i, j in exact], float)
        times = np.maximum.accumulate([perf[j]["onset"] for i, j in exact])
        bounds = np.arange(len(played) + 1) * bar_ticks
        btimes = np.interp(bounds, ticks, times)
        per_bar = defaultdict(list)
        for pb, d, t0 in zip(played, np.diff(btimes), btimes[:-1]):
            per_bar[pb].append((float(d), float(t0)))
        bar_dur = [float(np.mean([d for d, _ in per_bar[b]])) for b in range(1, nb + 1)]
        bar_start = [per_bar[b][0][1] for b in range(1, nb + 1)]
        _med = float(np.median(bar_dur))
        _worst = int(np.argmax(bar_dur))
        if bar_dur[_worst] > 3.5 * _med and _worst > nb * 0.5 and _trim_round < 2:
            _cut = bar_start[_worst] + 3 * _med
            print(f"  trimming segment at {_cut:.1f}s (bar {_worst+1} stretched "
                  f"{bar_dur[_worst]:.1f}s — likely next piece/applause)")
            perf = [n for n in perf if n["onset"] < _cut]
            continue
        break
    _pos = [d for d in bar_dur if d > 0.05]
    _fill = float(np.median(_pos)) if _pos else 1.0
    bar_dur = [d if d > 0.05 else _fill for d in bar_dur]  # boundary extrapolation guard
    # final bar has no next boundary: extrapolate from its last matched note
    _last = [(seq[i]["etick"], perf[j]["onset"]) for i, j in exact
             if seq[i]["bar"] == nb]
    if _last:
        _tick, _time = max(_last)
        _frac = (_tick - (len(played) - 1) * bar_ticks) / bar_ticks
        if 0.3 < _frac <= 1.0 and _time > bar_start[-1]:
            bar_dur[-1] = float((_time - bar_start[-1]) / _frac)
        else:  # final bar is one held note: use its sounding length
            _off = max(perf[j]["offset"] for i, j in exact if seq[i]["bar"] == nb)
            if _off > bar_start[-1]:
                bar_dur[-1] = float(min(_off - bar_start[-1], 2.5 * _fill))

    vel_bar, vel_rh, vel_lh = [], [], []
    by_bar = defaultdict(list); by_bar_hand = defaultdict(list)
    for i, j in exact:
        by_bar[seq[i]["bar"]].append(perf[j]["vel"])
        by_bar_hand[(seq[i]["bar"], seq[i]["hand"])].append(perf[j]["vel"])
    for b in range(1, nb + 1):
        vel_bar.append(float(np.median(by_bar[b])) if by_bar[b] else None)
        vel_rh.append(float(np.median(by_bar_hand[(b, 1)])) if by_bar_hand[(b, 1)] else None)
        vel_lh.append(float(np.median(by_bar_hand[(b, 2)])) if by_bar_hand[(b, 2)] else None)

    hv = {1: [], 2: []}
    for i, j in exact:
        if seq[i]["hand"] in hv:
            hv[seq[i]["hand"]].append(perf[j]["vel"])
    by_tick = defaultdict(dict)
    for i, j in exact:
        by_tick[seq[i]["etick"]][seq[i]["hand"]] = perf[j]["onset"]
    sync = [v[1] - v[2] for v in by_tick.values() if 1 in v and 2 in v]
    artic = []
    for i, j in exact:
        sd = (seq[i]["eend"] - seq[i]["etick"]) / bar_ticks * bar_dur[seq[i]["bar"] - 1]
        if sd > 0.05:
            artic.append((perf[j]["offset"] - perf[j]["onset"]) / sd)
    vels = sorted(perf[j]["vel"] for i, j in exact)

    def pct(p):
        return float(vels[min(len(vels) - 1, int(p * len(vels)))])

    return dict(
        key=perf_cfg["key"], label=perf_cfg["label"], role=perf_cfg["role"],
        hall=bool(perf_cfg.get("hall")), repeats=repeats,
        perf_notes=len(perf), exact=len(exact), pairs=len(pairs), match_rate=rate,
        bar_dur=bar_dur, bar_start=bar_start, vel_bar=vel_bar,
        vel_rh_bar=vel_rh, vel_lh_bar=vel_lh,
        hand_vel={str(k): float(np.median(v)) for k, v in hv.items() if v},
        sync_ms=dict(n=len(sync), median=float(np.median(sync) * 1000)) if sync else None,
        artic=dict(median=float(np.median(artic))) if artic else None,
        vel_all=dict(p10=pct(.1), p90=pct(.9)))


# ----------------------------------------------------------------- charts ----
def med(xs):
    return statistics.median([x for x in xs if x is not None])


def smooth3(xs):
    out = []
    for i in range(len(xs)):
        w = [x for x in xs[max(0, i - 1):i + 2] if x is not None]
        out.append(statistics.median(w) if w else None)
    return out


def norm_pct(xs):
    m = med(xs)
    return [None if x is None else 100 * x / m for x in xs]


def line_chart(series, title, ylabel, ymin, ymax, nb, sections, height=240):
    W, Hh, L, Rr, T, B = 920, height, 52, 14, 26, 34
    pw, ph = W - L - Rr, Hh - T - B
    X = lambda bar: L + pw * (bar - 1) / (nb - 1)
    Y = lambda v: T + ph * (ymax - v) / (ymax - ymin)
    p = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="{title}">',
         f'<text x="{L}" y="16" class="ct">{title}</text>']
    step = 20 if ymax - ymin > 60 else 10
    v = math.ceil(ymin / step) * step
    while v <= ymax:
        p.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W-Rr}" y2="{Y(v):.1f}" class="grid"/>')
        p.append(f'<text x="{L-6}" y="{Y(v)+4:.1f}" class="ax" text-anchor="end">{v}</text>')
        v += step
    if ymin < 100 < ymax:
        p.append(f'<line x1="{L}" y1="{Y(100):.1f}" x2="{W-Rr}" y2="{Y(100):.1f}" class="ref"/>')
    for lo, hi in sections[1:]:
        p.append(f'<line x1="{X(lo - 0.5):.1f}" y1="{T}" x2="{X(lo - 0.5):.1f}" y2="{T+ph}" class="sec"/>')
        p.append(f'<text x="{X(lo - 0.5)+4:.1f}" y="{T+12}" class="ax">Section</text>')
    for bar in sorted({1, nb // 4, nb // 2, 3 * nb // 4, nb}):
        p.append(f'<text x="{X(bar):.1f}" y="{Hh-10}" class="ax" text-anchor="middle">{bar}</text>')
    p.append(f'<text x="14" y="{T+ph/2:.0f}" class="ax" transform="rotate(-90 14 {T+ph/2:.0f})" text-anchor="middle">{ylabel}</text>')
    for label, color, vals in series:
        run, runs = [], []
        for i, val in enumerate(vals):
            if val is None:
                if len(run) > 1: runs.append(run)
                run = []
            else:
                run.append(f"{X(i+1):.1f},{Y(max(ymin, min(ymax, val))):.1f}")
        if len(run) > 1: runs.append(run)
        for run in runs:
            p.append(f'<polyline points="{" ".join(run)}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round"/>')
    lx = L + 8
    for label, color, _ in series:
        p.append(f'<line x1="{lx}" y1="{T+6}" x2="{lx+22}" y2="{T+6}" stroke="{color}" stroke-width="3"/>')
        p.append(f'<text x="{lx+27}" y="{T+10}" class="lg">{label}</text>')
        lx += 27 + 9 * len(label) + 26
    p.append("</svg>")
    return "".join(p)


def mmss(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


# ----------------------------------------------------------------- report ----
def render(piece, results, audio_paths, out_path):
    nb = piece["bars"]
    student = next(r for r in results if r["role"] == "student")
    ref = next((r for r in results if r["role"] == "reference"), results[-1])
    peers = [r for r in results if r["role"] == "peer"]
    for i, r in enumerate(results):
        r["color"] = COLORS[i % len(COLORS)]

    def cv(r):
        xs = r["bar_dur"][:-1]
        return 100 * statistics.pstdev(xs) / statistics.mean(xs)

    def beat(r):
        return 60 / (med(r["bar_dur"]) / piece["beats_per_bar"])

    def pct_at(r, bar):
        return 100 * r["bar_dur"][bar - 1] / med(r["bar_dur"])

    def gap(r):
        return r["hand_vel"].get("1", 0) - r["hand_vel"].get("2", 0)

    def climax(r):
        vals = [(v, i + 1) for i, v in enumerate(smooth3(norm_pct(r["vel_bar"]))) if v]
        return max(vals)

    s, rf = student, ref
    rel = [(a / med(s["bar_dur"])) / (b / med(rf["bar_dur"]))
           for a, b in zip(s["bar_dur"], rf["bar_dur"])]
    worst = sorted(range(nb), key=lambda i: -abs(math.log(rel[i])))[:5]

    working = [
        f"<b>Tempo choice</b> — {beat(s):.0f} vs {ref['label']}'s {beat(rf):.0f} "
        f"{piece['beat_label']}s/min ({100*(beat(s)/beat(rf)-1):+.0f}%).",
        f"<b>Steadiness</b> — bar-to-bar variation {cv(s):.1f}% "
        f"({ref['label']} {cv(rf):.1f}%"
        + (", peers " + ", ".join(f"{p['label']} {cv(p):.1f}%" for p in peers) if peers else "")
        + ").",
    ]
    if s["sync_ms"] and rf["sync_ms"]:
        working.append(f"<b>Hands together</b> — median synchrony offset "
                       f"{s['sync_ms']['median']:.1f} ms vs {ref['label']}'s {rf['sync_ms']['median']:.1f} ms.")

    fix = []
    fix.append(f"<b>Ending (bar {nb})</b> — {pct_at(s, nb):.0f}% of her median bar; "
               f"{ref['label']} {pct_at(rf, nb):.0f}%"
               + (", " + ", ".join(f"{p['label']} {pct_at(p, nb):.0f}%" for p in peers) if peers else "")
               + ".")
    for lo, hi in piece["sections"][1:]:
        fix.append(f"<b>Section entry (bar {lo})</b> — {pct_at(s, lo):.0f}% vs "
                   f"{ref['label']} {pct_at(rf, lo):.0f}%"
                   + (", " + ", ".join(f"{p['label']} {pct_at(p, lo):.0f}%" for p in peers) if peers else "")
                   + ".")
    fix.append(f"<b>Left hand</b> — right–left velocity gap {gap(s):.0f} vs "
               f"{ref['label']}'s {gap(rf):.0f}"
               + (", peers " + ", ".join(f"{p['label']} {gap(p):.0f}" for p in peers) if peers else "")
               + ".")
    sc, rc = climax(s), climax(rf)
    fix.append(f"<b>Dynamic climax</b> — hers peaks around bar {sc[1]} ({sc[0]:.0f}%); "
               f"{ref['label']}'s around bar {rc[1]} ({rc[0]:.0f}%).")

    def cell(r, fn):
        return f"<td>{fn(r)}</td>"

    rows_def = [
        ("Median bar duration", lambda r: f"{med(r['bar_dur']):.2f} s"),
        (f"{piece['beat_label'].capitalize()} tempo at median", lambda r: f"≈{beat(r):.0f}/min"),
        ("Tempo stability (variation)", lambda r: f"{cv(r):.1f}%"),
        ("Right − left hand velocity gap", lambda r: f"{gap(r):.0f}"),
        ("Hand synchrony (median offset)",
         lambda r: "n/a (hall)" if r["hall"] or not r["sync_ms"] else f"{r['sync_ms']['median']:.1f} ms"),
        ("Articulation (note length / written)",
         lambda r: "n/a (hall)" if r["hall"] or not r["artic"] else f"{r['artic']['median']:.2f}"),
        ("Dynamic range (p10–p90 velocity)",
         lambda r: f"{r['vel_all']['p10']:.0f}–{r['vel_all']['p90']:.0f}"),
        ("Final bar (% of median)", lambda r: f"{pct_at(r, nb):.0f}%"),
    ]
    summary = "".join(f"<tr><td>{name}</td>" + "".join(cell(r, fn) for r in results) + "</tr>"
                      for name, fn in rows_def)
    head = "".join(f"<th>{r['label']}</th>" for r in results)

    def series(field):
        return [(r["label"], r["color"], smooth3(norm_pct(r[field]))) for r in results]

    tempo = line_chart(series("bar_dur"),
                       "Tempo curve by bar — bar duration, % of own median (higher = slower)",
                       "% of median", 60, 170, nb, piece["sections"])
    dyn = line_chart(series("vel_bar"),
                     "Dynamics curve by bar — median velocity, % of own median",
                     "% of median", 60, 150, nb, piece["sections"])
    hands_l = line_chart(series("vel_lh_bar"),
                         "Left hand dynamics by bar (% of own median)",
                         "% of median", 60, 150, nb, piece["sections"], height=210)
    hands_r = line_chart(series("vel_rh_bar"),
                         "Right hand dynamics by bar (% of own median)",
                         "% of median", 60, 150, nb, piece["sections"], height=210)

    bar_rows = ""
    for i in sorted(worst):
        bar_rows += (f"<tr><td><b>{i+1}</b></td><td>{mmss(s['bar_start'][i])}</td>"
                     f"<td>{pct_at(s, i+1):.0f}% of her median</td>"
                     f"<td>{ref['label']} {pct_at(rf, i+1):.0f}%"
                     + (", " + ", ".join(f"{p['label']} {pct_at(p, i+1):.0f}%" for p in peers) if peers else "")
                     + f"</td><td>{rel[i]:.2f}×</td></tr>")

    appendix = "".join(
        f"<tr><td>{i+1}</td><td>{mmss(s['bar_start'][i])}</td>"
        + "".join(f"<td>{100*r['bar_dur'][i]/med(r['bar_dur']):.0f}%</td>" for r in results)
        + f"<td>{rel[i]:.2f}×</td></tr>" for i in range(nb))

    # player
    performers = {}
    for r in results:
        trim = r["bar_start"][-1] + r["bar_dur"][-1] + 4
        # first pass only when repeats: bar_start already first-pass times;
        # end of B first pass = start of last bar + its duration (approx)
        pa = player_audio(audio_paths[r["key"]], trim_end=trim + 2)
        performers[r["key"]] = {
            "label": r["label"], "color": r["color"],
            "starts": [round(x, 3) for x in r["bar_start"]],
            "durs": [round(x, 3) for x in r["bar_dur"]],
            "src": "data:audio/mpeg;base64," + base64.b64encode(open(pa, "rb").read()).decode()}
    buttons = "".join(
        f'<button class="pbtn" data-perf="{k}" style="border-color:{v["color"]};color:{v["color"]}">'
        f'&#9654; {v["label"]}</button>' for k, v in performers.items())
    chips = "".join(f'<button data-range="{a},{b}">{t}</button>' for a, b, t in
                    [(nb, nb, f"Bar {nb} ending")]
                    + [(lo, min(lo + 3, nb), f"Bar {lo} entry") for lo, _ in piece["sections"][1:]]
                    + [(1, min(8, nb), "Bars 1–8")])
    player = PLAYER_TEMPLATE.format(nb=nb, chips=chips, buttons=buttons,
                                    performers=json.dumps(performers))

    conf = "; ".join(f"{r['label']} pitch match {r['exact']}/{r['pairs']} = "
                     f"{100*r['match_rate']:.0f}%" for r in results)
    html = HTML_TEMPLATE.format(
        title=piece["title"], subtitle=piece.get("subtitle", ""),
        working="".join(f"<li>{x}</li>" for x in working),
        fix="".join(f"<li>{x}</li>" for x in fix),
        head=head, summary=summary, player=player,
        tempo=tempo, dyn=dyn, hands_l=hands_l, hands_r=hands_r,
        bar_rows=bar_rows, ref_label=ref["label"],
        appendix=appendix, conf=conf,
        student_label=s["label"])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w").write(html)
    return len(html)


PLAYER_TEMPLATE = """
<div class="card" id="player"><h2 style="margin-top:0">Listen by bar</h2>
<p class="note">Drag to a bar (or a range), then play each performer on the same bars — one at a time.</p>
<div class="prow"><label>Start bar <b id="startLbl">1</b></label>
<input type="range" id="startBar" min="1" max="{nb}" value="1"></div>
<div class="prow"><label>End bar <b id="endLbl">8</b></label>
<input type="range" id="endBar" min="1" max="{nb}" value="8"></div>
<div class="prow chips">{chips}
<label class="loop"><input type="checkbox" id="loop"> Loop</label></div>
<div class="prow">{buttons}<button class="pbtn stop" id="stopBtn">&#9632; Stop</button></div>
<div class="note" id="nowPlaying">Nothing playing.</div>
<audio id="audio" controls preload="auto" style="width:100%;margin-top:8px"></audio></div>
<script>
const PERFORMERS = {performers};
const NB = {nb};
const audio = document.getElementById('audio');
const startBar = document.getElementById('startBar'), endBar = document.getElementById('endBar');
const startLbl = document.getElementById('startLbl'), endLbl = document.getElementById('endLbl');
const nowPlaying = document.getElementById('nowPlaying');
let current = null, stopAt = 0, timer = null, rangeAB = [1, 8];
function range() {{
  let a = +startBar.value, b = +endBar.value;
  if (b < a) {{ [a, b] = [b, a]; }}
  startLbl.textContent = a; endLbl.textContent = b;
  rangeAB = [a, b];
  return rangeAB;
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
  stopAt = b < NB ? p.starts[b] : p.starts[NB - 1] + p.durs[NB - 1] + 1.2;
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
    let bar = rangeAB[0];
    for (let i = 0; i < NB; i++) if (t >= starts[i]) bar = i + 1;
    nowPlaying.textContent = 'Playing ' + PERFORMERS[current].label +
      ', bars ' + rangeAB[0] + '–' + rangeAB[1] + ' · now bar ' + bar;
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

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} | Piano Performance Analysis</title>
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
<h1>{title}</h1>
<div class="sub">{subtitle}</div>
<div class="cols">
 <div class="card"><h2 style="margin-top:0">What's working</h2><ul>{working}</ul></div>
 <div class="card"><h2 style="margin-top:0">Look at first</h2><ul>{fix}</ul></div>
</div>
<div class="card"><h2 style="margin-top:0">Summary</h2>
<table><tr><th>Measure</th>{head}</tr>{summary}</table>
<p class="note">Velocity is in each recording's own units — compare shapes and gaps, not absolute levels across recordings.</p></div>
{player}
<div class="card">{tempo}</div>
<div class="card">{dyn}</div>
<div class="card">{hands_l}{hands_r}</div>
<div class="card"><h2 style="margin-top:0">Bars with the largest tempo deviation vs {ref_label}</h2>
<table><tr><th>Bar</th><th>{student_label}'s time</th><th>{student_label}</th><th>Reference / peers</th><th>Relative</th></tr>
{bar_rows}</table></div>
<div class="card"><h2 style="margin-top:0">How to read this / confidence</h2>
<p class="note">Notes were transcribed from audio by a piano-transcription model and aligned to the score
({conf}). Numbers are estimates: directions are reliable, exact magnitudes are approximate.
Concert-hall recordings corrupt note offsets, so their synchrony/articulation are shown as n/a.
There is deliberately no total score.</p>
<details><summary>Appendix — per-bar tempo (% of own median)</summary>
<table><tr><th>Bar</th><th>{student_label}'s start</th>{head}<th>Relative</th></tr>
{appendix}</table></details></div>
</main></body></html>"""


def main():
    cfg = json.load(open(sys.argv[1]))
    piece = json.load(open(os.path.join(ROOT, cfg["piece"])))
    score, bar_ticks = load_score(piece)
    piece["_bar_ticks"] = bar_ticks
    print(piece["title"], "| score notes", len(score), "| bars", piece["bars"],
          "| bar ticks", bar_ticks)
    results, audio_paths = [], {}
    for perf in cfg["performances"]:
        print(perf["label"], "…", flush=True)
        path = fetch_audio(perf)
        audio_paths[perf["key"]] = path
        notes, cached = transcribe(path)
        print(f"  {len(notes)} notes ({'cache' if cached else 'fresh'})")
        r = analyze(perf, notes, score, piece)
        print(f"  match {r['match_rate']:.1%}, median bar {med(r['bar_dur']):.2f}s")
        results.append(r)
    data_out = os.path.join(ROOT, "data", os.path.basename(cfg["piece"]).replace(".json", ""),
                            "report-data.json")
    os.makedirs(os.path.dirname(data_out), exist_ok=True)
    json.dump({"piece": {k: v for k, v in piece.items() if not k.startswith("_")},
               "results": results}, open(data_out, "w"), indent=1)
    out = os.path.join(ROOT, cfg["out"])
    size = render(piece, results, audio_paths, out)
    print("wrote", out, size, "bytes")


if __name__ == "__main__":
    main()
