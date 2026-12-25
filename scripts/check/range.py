"""Does the melody sit where this person's voice lives? Run it BEFORE anything is sung or converted.

    python scripts/check/range.py <work> [--voice FILE] [--shift SEMITONES]

Reads  score/tracks.json (the lead's written notes) and a recording of the person: --voice, else vocal/user_reference.wav,
       else song.json vocal.user_voice.reference
Writes reports/range.json; prints the middle of both, the distance per section and what to do

Why: a voice converter paints the person's timbre on whatever pitch it is given. A speaking voice around C#3 painted on a
melody around A4 has no natural sound to copy: weak fundamentals, hollow notes, vowels nobody can tell apart. People hear
"hoarse", "not a person", "just humming", and no equaliser, breath layer or louder fader repairs it. On one full song
the same melody an octave lower, sung and converted again, moved the likeness to the person (speaker embedding, 1 = the
same voice) from 0.67 to 0.89 in a verse, and the words a speech recogniser caught in the first chorus of the
full mix from 30 % to 93 %, with the wall of guitars as big as before.

What the distance means (middle of the sung notes above the middle of the speech, semitones):
  0 to 9     natural for most people: speech sits near the bottom of a voice, singing a few notes to an octave above it
  9 to 14    high: fine for a chorus, tiring as a whole song. Try a lower key, or write the verse lower
  over 14    out of reach. Move the melody down an octave (--shift -12 shows the result) or change the key
  under 0    very low: the words lose their carrying power
Speech is only a hint. If the person has sung a scale into a phone, use that recording: then 0 is the middle of the scale.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vocal"))
import warnings; warnings.filterwarnings("ignore", message="pkg_resources")
import numpy as np
import common as C
import vocal_lib as V

NAMES = "C C# D Eb E F F# G Ab A Bb B".split()
name = lambda m: f"{NAMES[int(round(m)) % 12]}{int(round(m)) // 12 - 1}"


def voice_midi(p: Path) -> np.ndarray:
    """the pitch of every voiced, clearly audible 5 ms of a recording, MIDI"""
    import pyworld as pw
    x = V.load_mono(p, 16000).astype(np.float64); x = x[:16000 * 180]
    f, _ = pw.harvest(x, 16000, f0_floor=60, f0_ceil=900, frame_period=5.0); k = np.minimum(np.arange(len(f)) * 80, len(x) - 1)
    c = np.concatenate([[0.0], np.cumsum(x ** 2)]); e = c[np.minimum(k + 160, len(x))] - c[np.maximum(k - 160, 0)]
    f = f[(f > 0) & (e > np.percentile(e, 90) * .02)]
    return 69 + 12 * np.log2(f / 440)


def verdict(d: float) -> str:
    if d > 14: return "out of reach: move the melody down an octave, or change the key"
    if d > 9: return "high: fine for a chorus, not for a whole song"
    if d < 0: return "very low: the words lose their carrying power"
    return "natural"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work"); ap.add_argument("--voice", help="a recording of the person (speech is enough)")
    ap.add_argument("--shift", type=float, default=0.0, help="look at the melody moved by this many semitones")
    a = ap.parse_args()
    work = C.work_dir(a.work); spec = C.load_spec(work); r = ((spec.get("vocal") or {}).get("user_voice") or {}).get("reference"); r = r[0] if isinstance(r, list) and r else r
    p = next((q for q in (C.in_work(work, a.voice) if a.voice else None, work / "vocal" / "user_reference.wav", C.in_work(work, r) if r else None) if q and q.exists()), None)
    if p is None: sys.exit("no recording of the person: give --voice FILE (half a minute of normal speech is enough)")
    notes = V.lead_notes(work)
    if not notes: sys.exit("no melody in score/tracks.json")
    m = voice_midi(p)
    if len(m) < 200: sys.exit(f"{p.name}: less than a second of voice found")
    mid = float(np.median(m)); lo, hi = np.percentile(m, [5, 95]); form = C.load_form(work); rows = {}
    for n in notes: rows.setdefault(form.section_at(n["t"], fine=False) or "?", []).append(n)
    w = lambda ns: float(np.median(np.repeat([n["midi"] + a.shift for n in ns], [max(1, int(n["wd"] * 20)) for n in ns])))
    print(f"{p.name}: speaks around {name(mid)} ({name(lo)} to {name(hi)})" + (f"; melody moved by {a.shift:+g}" if a.shift else ""))
    rep = {"voice": {"file": p.name, "middle": name(mid), "low": name(lo), "high": name(hi)}, "shift": a.shift, "sections": {}}
    for s, ns in rows.items():
        q = w(ns); d = q - mid; rep["sections"][s] = {"middle": name(q), "low": name(min(n["midi"] for n in ns) + a.shift), "high": name(max(n["midi"] for n in ns) + a.shift), "above_speech": round(d, 1)}
        print(f"  {s:20s} {rep['sections'][s]['low']:>4s} - {rep['sections'][s]['high']:<4s} middle {name(q):4s} {d:+5.1f} semitones   {verdict(d)}")
    d = w(notes) - mid; rep["above_speech"] = round(d, 1); rep["verdict"] = verdict(d); print(f"  {'whole song':20s} {d:+.1f} semitones: {verdict(d)}")
    C.write_json(work / "reports" / "range.json", rep); C.log(work, f"range.py: melody {d:+.1f} semitones above the person's speech ({verdict(d)})")


if __name__ == "__main__":
    main()
