#!/usr/bin/env python3
"""Render transcribed note events back to audio (and MIDI) for A/B listening.

Usage: reconstruct.py <notes.json> <out_prefix>
Notes JSON: [{"onset_time","offset_time","midi_note","velocity"}, ...]
Synthesis is a simple harmonic-decay piano approximation — timing, pitch
and velocity come from the transcription; timbre, pedal and room do not.
"""
import json, math, struct, sys, wave

SR = 44100


def render(notes, wav_path):
    dur = max(n["offset_time"] for n in notes) + 1.5
    buf = [0.0] * int(dur * SR)
    for n in notes:
        f = 440.0 * 2 ** ((n["midi_note"] - 69) / 12)
        start = int(n["onset_time"] * SR)
        held = max(0.05, n["offset_time"] - n["onset_time"])
        # lower notes ring longer
        tau = 2.2 * (110.0 / f) ** 0.35
        total = held + min(1.2, tau)
        amp = (n["velocity"] / 127.0) ** 1.5 * 0.5
        harmonics = [(k, 1.0 / k ** 1.4) for k in range(1, 7) if f * k < 12000]
        norm = sum(a for _, a in harmonics)
        for i in range(int(total * SR)):
            idx = start + i
            if idx >= len(buf):
                break
            t = i / SR
            env = math.exp(-t / tau)
            if t > held:  # damper release
                env *= math.exp(-(t - held) / 0.06)
            attack = min(1.0, t / 0.003)
            s = sum(a * math.sin(2 * math.pi * f * k * t) for k, a in harmonics) / norm
            buf[idx] += amp * attack * env * s
    peak = max(abs(x) for x in buf) or 1.0
    scale = 0.89 / peak
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"".join(struct.pack("<h", int(max(-1, min(1, x * scale)) * 32767)) for x in buf))


def write_midi(notes, mid_path):
    import mido
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    events = []
    for n in notes:
        events.append((n["onset_time"], "on", n["midi_note"], max(1, min(127, int(n["velocity"])))))
        events.append((n["offset_time"], "off", n["midi_note"], 0))
    events.sort(key=lambda e: (e[0], e[1] == "on"))
    last = 0.0
    for t, kind, pitch, vel in events:
        delta = int(round((t - last) * 960))  # 480 ticks/beat at 120bpm = 960 ticks/sec
        last = t
        track.append(mido.Message("note_on" if kind == "on" else "note_off",
                                  note=pitch, velocity=vel, time=max(0, delta)))
    mid.save(mid_path)


if __name__ == "__main__":
    notes = json.load(open(sys.argv[1]))
    notes.sort(key=lambda n: n["onset_time"])
    render(notes, sys.argv[2] + ".wav")
    write_midi(notes, sys.argv[2] + ".mid")
    print(len(notes), "notes ->", sys.argv[2] + ".wav/.mid")
