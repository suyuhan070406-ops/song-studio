"""Build a wall of guitars from separate performances: a low pair and a colour pair on each side, every one played alone by the AI,
each through its own amp, growing from chorus to chorus.

    python scripts/band/guitar_wall.py <work> --sections "Chorus 1,Chorus 2,Final Chorus" [--ladder 1.5,3,4.5]
    ... [--rhythm "1:1.5,2.5:.5,3:1"] [--amps own|both] [--grain 0..1] [--seeds 1] [--parts-only] [--stack-only]

1. writes the parts from the chords (score/form.json): LOW = root, fifth, octave; COLOUR = the pair of notes that names the chord
   (3rd and 7th). A colour note a semitone from a note the singer holds is swapped for another chord note.
2. has every part performed alone (scripts/band/perform_part.py, needs the ACE-Step server), left and right as different guitars.
3. puts each through its amp (scripts/mix/guitar_amp.py; --amps both adds a second set through the model's own fuzz amp), gives
   left and right the same weight in every octave, and sets each section's size.
Writes band/parts/wall_*/ (parts, takes), stems/<NN> Wall Guitars.wav and reports/guitar_wall.json
Next   listen, or compare with the old distorted stem; then turn that stem down in these sections in rig.json (or keep only its
       top end) and run the mix. Check the voice afterwards: scripts/check/vocal_front.py

Why it is built like this
- A wall is many guitars that each stay simple. Four-note chords through one fuzz turn to mush; two notes a fourth or a fifth apart
  stay clear, and two such pairs through two amps are the full chord.
- Two takes of one source are nearly the same performance: they add up in the middle, where the voice, the bass and the kick are.
  Each side has its own source here, with its own timing, guitar and amp.
- Body (120-500 Hz) belongs on the sides. The bass owns everything below 100 Hz, the voice the middle at 1-4 kHz.
- Thick is not hairy. The first wall built with this tool was the right size and "too hairy" to its listener. 10 dB less into the first
  stage, 6 dB less into the second and less asked of the octaves above 2.9 kHz halved the noise between 2 and 6 kHz at the same
  loudness, and left the voice its consonants. That is now the default; --grain 1 is the old, dirty one.
- Size comes from contrast: thin and narrow the guitars in the bar or two before the entrance, and make each chorus bigger than the
  last (--ladder). Turning everything up only makes the master turn the verses down.
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0]), str(HERE.parent / "score"), str(HERE.parent / "mix"), str(HERE)]
import numpy as np
import common as C
import theory as TH

SR = 48000
OCT = (90, 180, 360, 720, 1440, 2880, 5760)
TONE = {"low": (-9, -5, -6.5, -9.5, -8, -9, -20), "colour": (-38, -19, -10, -6, -4.5, -7, -18)}      # dB per octave band
GUITAR = {("own", "L"): (27, "solo electric guitar, {}, clean direct signal, no distortion, humbucker pickup, firm downstrokes, dry studio recording"),
          ("own", "R"): (26, "solo electric guitar, {}, clean direct signal, no distortion, warm single coil neck pickup, firm downstrokes, dry studio recording"),
          ("model", "L"): (30, "solo distorted electric guitar, {}, huge saturated fuzz pedal into a loud tube amp, long singing sustain, thick and warm"),
          ("model", "R"): (29, "solo distorted electric guitar, {}, woolly vintage fuzz pushing a bright tube combo amp, long singing sustain, thick and warm")}
WORDS = {"low": "low power chords", "colour": "ringing two-note chords on the middle strings"}
AMP = {("low", "L"): dict(gain=30., second=14., cab="warm", body=2.5, scoop=-3.), ("low", "R"): dict(gain=27., second=12., cab="bright", body=3.5, scoop=-3.5, low_cut=85.),
       ("colour", "L"): dict(gain=26., second=12., cab="bright", low_cut=170., scoop=-1.), ("colour", "R"): dict(gain=24., second=11., cab="warm", low_cut=150., scoop=0., tone=2.)}
LESS = np.array([0, 0, 0, 0, -2., -9., -14.])      # how much less of each octave a smooth wall is asked for, dB (own amps get 45 % of it, they are cleaner to begin with)
PAN = {"low": 1.0, "colour": .85}; LEVEL = {"low": 0., "colour": -4.}; CUT = {"low": 100., "colour": 200.}


def low_chord(ch: dict) -> list[int]:
    """root, fifth and octave from D2 up; for a root of A2 or higher the fifth goes under it, so the chord does not thin out"""
    r = 38 + ((ch["bass"] - 38) % 12) if ch["bass"] == ch["root"] else 38 + ((ch["root"] - 38) % 12)
    f = 7 if 7 in ch["intervals"] else next((i for i in ch["intervals"] if i in (6, 8)), 7)
    return [r - (12 - f), r, r + f] if r >= 45 else [r, r + f, r + 12]


def colour_pair(ch: dict, held: list[int], prev: list[int] | None) -> list[int]:
    """two chord notes between G3 and G4 that name the chord: 3rd and 7th first, a third to a major sixth apart, close to the pair before"""
    name = {(ch["root"] + i) % 12: w for i, w in ((3, 3), (4, 3), (5, 2.5), (2, 2), (10, 3), (11, 3), (9, 2), (6, 1.5), (8, 1.5), (7, 1), (0, .5)) if i in [k % 12 for k in ch["intervals"]]}
    best = None
    for a in range(55, 66):
        for b in range(a + 3, min(a + 10, 69)):
            if a % 12 not in name or b % 12 not in name or a % 12 == b % 12: continue
            rub = sum((h - n) % 12 in (1, 11) for h in held for n in (a, b)); move = (abs(a - prev[0]) + abs(b - prev[1])) * .12 if prev else abs(a - 59) * .1
            s = name[a % 12] + name[b % 12] + (.6 if b - a in (5, 7) else 0) - 4 * rub - move
            if best is None or s > best[0]: best = (s, [a, b])
    return best[1] if best else [55 + ((ch["root"] - 55) % 12), 55 + ((ch["root"] - 55) % 12) + 7]


def write_parts(work: Path, form, bars: list[int], rhythm: list[tuple[float, float]], amps: list[str]) -> list[str]:
    voice = [e for t in C.load_tracks(work)["tracks"] if t.get("role") == "lead_vocal" for e in t["events"] if e[1] >= 1]
    notes = {"low": [], "colour": []}; prev = None; first = set(b for b in bars if b - 1 not in bars)
    for b in bars:
        ch = TH.parse_chord(form.chords[b - 1])
        if ch is None: prev = None; continue
        b0 = (b - 1) * form.beats_per_bar; held = [int(e[2]) for e in voice if e[0] < b0 + form.beats_per_bar and e[0] + e[1] > b0]
        prev = colour_pair(ch, held, prev)
        for q, d in rhythm:
            v = (106 if q == 1 else 96) + (8 if q == 1 and b in first else 0)
            notes["low"] += [[b, q, d * .97, m, v] for m in low_chord(ch)]; notes["colour"] += [[b, q, d * .97, m, v] for m in prev]
    names = []
    for kind in notes:
        for amp in amps:
            for side in "LR":
                prog, words = GUITAR[amp, side]; nm = f"wall {kind} {amp} {side}"; names.append(nm)
                p = C.sub(work, "band", "parts", nm.replace(" ", "_").lower()) / "part.json"
                C.write_json(p, {"name": nm, "program": prog, "sounds": words.format(WORDS[kind]) + f", steady {form.beats_per_bar}/{form.beat_unit} rhythm at {form.bpm:g} BPM", "notes": notes[kind]})
    return names


def bands(y: np.ndarray) -> np.ndarray:
    from scipy.signal import welch
    f, P = welch(y, SR, nperseg=8192); T = P[(f > 90) & (f < 12000)].sum() + 1e-20
    return np.array([10 * np.log10(P[(f >= a) & (f < 2 * a)].sum() / T + 1e-12) for a in OCT])


def voice_amp(x: np.ndarray, kind: str, amp: str, side: str, on: np.ndarray, grain: float = 0.) -> np.ndarray:
    """one performance through its amp, three quarters of the way to the layer's tone, 0.1 RMS where it plays"""
    import guitar_amp as A
    from scipy.signal import butter, fftconvolve, sosfiltfilt
    k = AMP[kind, side]; soft = (1 - grain) * (.45 if amp == "own" else 1.)
    if amp == "own": y = A.fuzz(x, **dict(k, gain=k["gain"] - 10 * (1 - grain), second=k["second"] - 6 * (1 - grain)))
    elif side == "R": z = x / (np.percentile(np.abs(x[on]), 99) + 1e-9); y = np.tanh(3.2 * z + .1) - np.tanh(.1)
    else: y = x
    y = sosfiltfilt(butter(4, CUT[kind], "highpass", fs=SR, output="sos"), y)
    for _ in range(2):
        d = np.clip((np.array(TONE[kind]) + soft * LESS - bands(y[on])) * .75, -10 - 6 * soft, 10); d -= d[1:6].mean(); f = [a * 1.414 for a in OCT]
        y = fftconvolve(y, A.minphase([[1, d[0]]] + [[a, b] for a, b in zip(f, d)] + [[20000, d[-1]]]))[:len(y)]
    return y / (np.sqrt(np.mean(y[on] ** 2)) + 1e-12) * .1


def hair(y: np.ndarray) -> tuple[float, float]:
    """(3-10 kHz against 120-1200 Hz in dB, how noise-like 2-6 kHz is: 0 = tones, 1 = hiss). About -11 and 0.17 was smooth, -6 and 0.31 "too hairy"."""
    W = 8192; m = y[:, 0]; m = m[:len(m) // W * W].reshape(-1, W); m = m[(m ** 2).mean(1) > .05 * (m ** 2).mean()] * np.hanning(W); S = np.abs(np.fft.rfft(m, axis=1)) ** 2 + 1e-18; f = np.fft.rfftfreq(W, 1 / SR); P = S.mean(0)
    q = S[:, (f > 2000) & (f < 6000)]; return 10 * np.log10(P[(f > 3000) & (f < 10000)].sum() / P[(f > 120) & (f < 1200)].sum()), float(np.median(np.exp(np.log(q).mean(1)) / q.mean(1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("work"); ap.add_argument("--sections", required=True, help="where the wall plays, comma separated, in order")
    ap.add_argument("--ladder", help="dB over the old distorted stem per section (default 1.5, 3, 4.5, ..)"); ap.add_argument("--rhythm", help='strums as beat:length, e.g. "1:1.5,2.5:.5,3:1"')
    ap.add_argument("--amps", choices=("own", "both"), default="own"); ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--noise", default="0.35,0.4")
    ap.add_argument("--grain", type=float, default=0., help="0 = smooth and thick (default), 1 = dirty and hairy")
    ap.add_argument("--parts-only", action="store_true"); ap.add_argument("--stack-only", action="store_true"); a = ap.parse_args()
    work = C.work_dir(a.work); form = C.load_form(work); names = [s.strip() for s in a.sections.split(",") if s.strip()]
    if bad := [n for n in names if not form.has(n)]: ap.error(f"no section called {bad}; there are {form.names(False) + [s['name'] for s in form.subsections]}")
    lad = [float(v) for v in a.ladder.split(",")] if a.ladder else [1.5 * (k + 1) for k in range(len(names))]
    if len(lad) != len(names): ap.error("--ladder needs one number per section")
    n = form.beats_per_bar; rhythm = [tuple(float(v) for v in q.split(":")) for q in a.rhythm.split(",")] if a.rhythm else [(1., n / 2), (1 + n / 2, .5), (1.5 + n / 2, n / 2 - .5)]
    if any(q < 1 or q + d > n + 1.01 for q, d in rhythm): ap.error(f"a strum runs past the bar ({n} beats)")
    span = {s: form.span(s) for s in names}; bars = sorted({b for t0, t1 in span.values() for b in range(round(form.s_to_bar(t0)), round(form.s_to_bar(t1)))}); amps = ["own"] if a.amps == "own" else ["own", "model"]
    parts = [f"wall {k} {m} {s}" for k in ("low", "colour") for m in amps for s in "LR"] if a.stack_only else write_parts(work, form, bars, rhythm, amps)
    if a.parts_only: print("parts:", ", ".join(parts)); return
    for p in parts:
        d = work / "band" / "parts" / p.replace(" ", "_").lower()
        if a.stack_only: continue
        r = subprocess.run([sys.executable, str(HERE / "perform_part.py"), str(work), "--part", str(d / "part.json"), "--seeds", str(a.seeds), "--noise", a.noise] + (["--low-hz", "200"] if p.startswith("wall low own") else []))      # the AI plays the lowest roots too softly, and the fuzz needs them
        if r.returncode: sys.exit(f"{p}: the performance failed (see above); finished takes are kept, run the same command again")
    stems = sorted((work / "stems").glob("[0-9]*.wav")); old = next((p for p in stems if any(w in p.stem.lower() for w in ("distort", "fuzz")) and "wall" not in p.stem.lower()), None)
    ref = old or next((p for p in stems if "drum" in p.stem.lower()), None)
    if ref is None: sys.exit("no distorted-guitar or drum stem in stems/ to set the level against")
    R = C.read_audio(ref, SR)[0].astype(np.float64); N = len(R); wall = np.zeros((N, 2)); t = np.arange(N) / SR; on = np.zeros(N, bool)
    for t0, t1 in span.values(): on |= (t >= t0) & (t < t1)
    for p in parts:
        _, kind, amp, side = p.split(" "); f = work / "band" / "parts" / p.replace(" ", "_").lower() / "performance.wav"
        if not f.exists(): sys.exit(f"missing {f}: run without --stack-only")
        x = C.read_audio(f, SR)[0].mean(1).astype(np.float64); x = np.pad(x, (0, max(0, N - len(x))))[:N]; y = voice_amp(x, kind, amp, side, on, min(1., max(0., a.grain)))
        ang = ((-1 if side == "L" else 1) * PAN[kind] * (1. if amp == "own" else .9) + 1) * np.pi / 4; wall += np.stack([y * np.cos(ang), y * np.sin(ang)], 1) * 1.414 * 10 ** (LEVEL[kind] / 20)
    from pedalboard import Pedalboard, PeakFilter
    m, s = wall.mean(1), (wall[:, 0] - wall[:, 1]) / 2; m = Pedalboard([PeakFilter(2200, -3, .7), PeakFilter(350, -2, .9)])(np.stack([m, m]).astype(np.float32), SR)[0]; wall = np.stack([m + s, m - s], 1)      # the middle opens for the voice
    rms = lambda z: float(np.sqrt(np.mean(np.square(z)) + 1e-20)); g = np.zeros(N); rep = {}
    for (nm, (t0, t1)), d in zip(span.items(), lad):
        i, j = int(t0 * SR), min(N, int(t1 * SR)); k = 10 ** (d / 20) * rms(R[i:j]) / rms(wall[i:j]); w = np.interp(t, [t0 - .012, t0 - .008, t1 - .012, t1 + .12], [0, 1, 1, 0]); g = np.maximum(g, k * w)
    wall *= g[:, None]
    from scipy.signal import butter, sosfiltfilt
    body = lambda z: sosfiltfilt(butter(4, [120, 500], "bandpass", fs=SR, output="sos"), z, axis=0)
    for nm, (t0, t1) in span.items():
        i, j = int(t0 * SR), min(N, int(t1 * SR)); z, q = wall[i:j], R[i:j]; b = body(z); lr = bands(z[:, 0]) - bands(z[:, 1]) + 20 * np.log10(rms(z[:, 0]) / rms(z[:, 1]))
        rep[nm] = {"over_reference_db": round(20 * np.log10(rms(z) / rms(q)), 1), "body_over_reference_db": round(20 * np.log10(rms(b) / rms(body(q))), 1), "left_right_correlation_120_500": round(float(np.corrcoef(b.T)[0, 1]), 2),
                   "fizz_db": round(hair(z)[0], 1), "noise_like_2_6k": round(hair(z)[1], 2), "left_minus_right_db_per_octave": {str(o): round(float(v), 1) for o, v in zip(OCT, lr)}}
        print(f"{nm}: {rep[nm]['over_reference_db']:+.1f} dB over {ref.stem}, body {rep[nm]['body_over_reference_db']:+.1f} dB, left/right correlation {rep[nm]['left_right_correlation_120_500']}, fizz {rep[nm]['fizz_db']} dB, noise-like {rep[nm]['noise_like_2_6k']}")
    pk = float(np.abs(wall).max()); had = next((p for p in stems if p.stem.endswith("Wall Guitars")), None); num = max([int(p.stem[:2]) for p in stems if p.stem[:2].isdigit() and int(p.stem[:2]) < 9] or [8]) + 1
    out = had or work / "stems" / f"{min(num, 8):02d}b Wall Guitars.wav"; C.write_audio(out, wall, SR, "FLOAT" if pk > .999 else "PCM_24")
    C.write_json(work / "reports" / "guitar_wall.json", {"reference": ref.name, "sections": rep, "amps": amps}); C.log(work, f"guitar_wall.py: {json.dumps(rep)}"); print("wrote", out)


if __name__ == "__main__":
    main()
