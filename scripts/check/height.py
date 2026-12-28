"""At which height does this singer sound clean? Hoarseness of every held note, sorted by how high it is.

    python scripts/check/height.py <work> [FILE ...] [--shift N ...] [--label NAME]

Reads  one or more vocals alone, not mixes, that sing the melody of the work folder (paths, or relative to it). Default:
       vocal/lead_comp.wav, else vocal/lead.wav. --shift: one number per file, for a file that sings the melody N semitones
       away from the score (a test at another height). score/tracks.json
Writes reports/height_<label>.json; prints a table: one row per band of pitches

  shake   how much the loudness above 900 Hz trembles 20-90 times a second inside a held note, %. Hoarse voices tremble.
  clean   the partials against what lies half-way between them, 1.5-4 kHz, dB. High = clean. An octave higher gains about
          3 dB for free (half as many partials share the energy), so do not read 3 dB as a cure.
  floor   what "shake" says about a perfectly clean synthetic voice that sings the same pitches. If it is close to the shake,
          the measure is seeing itself, not the singer.

A generated singer has a comfortable height like a person does. Sing one verse and one chorus at the written height, a few semitones
higher and an octave higher (or lower), look here where the shake stops falling, and let the person choose by ear from samples in the
real mix. The key of the band is a separate question: an octave needs no change to it, a few semitones move
the band too (references/vocals.md).
Takes about half a minute per song."""
from __future__ import annotations
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vocal"))
import warnings; warnings.filterwarnings("ignore", message="pkg_resources")
import numpy as np
import common as C
import vocal_lib as V
SR = 24000


def pitch(x: np.ndarray) -> np.ndarray:
    import pyworld as pw
    f, t = pw.harvest(x, SR, f0_floor=65, f0_ceil=1000, frame_period=5.0); return pw.stonemask(x, f, t, SR)


def synthetic(f: np.ndarray, n: int) -> np.ndarray:
    """partials only, falling 9 dB per octave, no noise and no trembling, on the pitch curve f (5 ms steps, 0 = silent)"""
    on = f > 0
    if on.sum() < 5: return np.zeros(n)
    i = np.arange(len(f)); g = np.interp(i, i[on], f[on]); g = np.convolve(np.pad(g, 7, mode="edge"), np.hanning(17)[1:-1] / np.hanning(17).sum(), "valid")
    T = np.arange(n) / SR; F = np.interp(T, i * .005, g); amp = np.interp(T, i * .005, on.astype(float)); ph = 2 * np.pi * np.cumsum(F) / SR; y = np.zeros(n)
    for h in range(1, int(9000 / g.min()) + 1): y += h ** -1.5 * (h * F < 9000) * np.sin(h * ph + .7 * h * h)
    return y * amp


def steady(f: np.ndarray, a: float, b: float) -> tuple[float, float]:
    """the longest stretch of a note that stays within a semitone of its own middle: slides into and out of it tremble by themselves"""
    g = f[int(a * 200):int(b * 200)]
    if (g > 0).sum() < 10: return a, a
    m = 12 * np.log2(np.maximum(g, 1)); ok = (g > 0) & (np.abs(m - np.median(m[g > 0])) < 1); e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    if not len(e): return a, a
    k = int(np.argmax(e[1::2] - e[::2])); return a + e[2 * k] / 200, a + e[2 * k + 1] / 200


def notes_of(x: np.ndarray, spans: list[tuple[float, float]], f: np.ndarray) -> list[tuple[float, float] | None]:
    """(shake %, clean dB) for every span of seconds; None where nothing is sung"""
    from scipy.signal import butter, sosfiltfilt
    hi = sosfiltfilt(butter(3, 900, "highpass", fs=SR, output="sos"), x); env = np.sqrt(sosfiltfilt(butter(2, 200, "lowpass", fs=SR, output="sos"), hi ** 2).clip(1e-14))
    sh = sosfiltfilt(butter(2, [20, 90], "bandpass", fs=SR, output="sos"), env); out = []; W = 2048; Z = 16384; win = np.hanning(W)
    for a, b in spans:
        i, j = int(a * SR), int(b * SR); g = f[int(a * 200):int(b * 200)]
        if j - i < W + 1024 or (g > 0).mean() < .6 or env[i:j].mean() < 1e-5: out.append(None); continue
        cl = []
        for c in range(i, j - W, 1024):
            q = f[int(c / SR * 200):int((c + W) / SR * 200)]; q = q[q > 0]
            if len(q) < 5: continue
            f0 = np.median(q); P = np.abs(np.fft.rfft(x[c:c + W] * win, Z)) ** 2; pk = lambda h: P[int((h * f0 - 12) / SR * Z):int((h * f0 + 12) / SR * Z) + 1].max()
            hs = range(int(1500 / f0) + 1, max(int(1500 / f0) + 2, int(4000 / f0))); cl.append(10 * np.log10((np.mean([pk(h) for h in hs]) + 1e-20) / (np.mean([pk(h + .5) for h in hs]) + 1e-20)))
        out.append((100 * float(sh[i:j].std() / env[i:j].mean()), float(np.median(cl)) if cl else float("nan")))
    return out


def one_line(job: tuple) -> list[dict]:
    y, t0, held, shift = job; f = pitch(y); sp = [steady(f, e["t"] - t0 + .10, e["t"] - t0 + min(e["d"] - .08, 2.5)) for e in held]
    s = synthetic(f, len(y)); r = notes_of(y, sp, f); q = notes_of(s / (np.abs(s).max(initial=0) + 1e-9), sp, f)
    return [dict(midi=e["midi"] + shift, t=round(e["t"], 2), syl=e["syl"], shake=u[0], clean=u[1], floor=v[0]) for e, u, v in zip(held, r, q) if u and v]


def table(path: Path, notes: list[dict], shift: int) -> tuple[list[dict], dict]:
    x = V.load_mono(path, SR).astype(np.float64); x /= np.abs(x).max(initial=0) + 1e-9; lines: dict = {}; jobs = []
    for e in notes: lines.setdefault(e["line"], []).append(e)
    for ln in lines.values():      # line by line: the pitch tracker is steadiest on short pieces, and the lines share the processor
        t0 = max(0, ln[0]["t"] - .2); y = np.ascontiguousarray(x[int(t0 * SR):int((ln[-1]["t"] + ln[-1]["d"] + .2) * SR)])
        if len(y) >= SR // 2 and np.abs(y).max() > 1e-3: jobs.append((y, t0, [e for e in ln if e["d"] >= .3], shift))
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex: rows = [r for q in ex.map(one_line, jobs) for r in q]
    bands = []
    if rows:
        m = np.array([r["midi"] for r in rows]); lo = int(m.min()) // 4 * 4
        for a in range(lo, int(m.max()) + 1, 4):
            k = [r for r, z in zip(rows, m) if a <= z < a + 4]
            if len(k) >= 3: bands.append(dict(low=a, high=a + 3, notes=len(k), **{n: round(float(np.nanmedian([r[n] for r in k])), 1) for n in ("shake", "clean", "floor")}))
    al = {n: round(float(np.nanmedian([r[n] for r in rows])), 1) for n in ("shake", "clean", "floor")} if rows else {}
    return bands, dict(notes=len(rows), **al)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("work"); ap.add_argument("files", nargs="*"); ap.add_argument("--shift", type=int, nargs="*", default=[]); ap.add_argument("--label")
    a = ap.parse_args(); work = C.work_dir(a.work); F = [C.in_work(work, f) for f in a.files] or [p for p in (work / "vocal/lead_comp.wav", work / "vocal/lead.wav") if p.exists()][:1]
    if not F or any(not f.exists() for f in F): sys.exit("no vocal to measure: " + (", ".join(str(f) for f in F if not f.exists()) or "run scripts/vocal/sing.py first, or name a file"))
    if a.shift and len(a.shift) != len(F): sys.exit("--shift needs one number per file")
    notes = V.lead_notes(work); R = {}; N = "C C# D Eb E F F# G Ab A Bb B".split(); nm = lambda m: f"{N[m % 12]}{m // 12 - 1}"
    for f, s in zip(F, a.shift or [0] * len(F)):
        b, al = table(f, notes, s); R[str(f)] = dict(shift=s, all=al, bands=b); print(f"\n{f.name}" + (f"  ({s:+d} semitones)" if s else ""))
        if not b: print("   too few held notes to measure"); continue
        print("   height        notes   shake %   floor %   clean dB")
        for q in b: print(f"   {nm(q['low']):>3s}-{nm(q['high']):<4s}  {q['notes']:9d}  {q['shake']:8.1f}  {q['floor']:8.1f}  {q['clean']:9.0f}")
        print(f"   all        {al['notes']:9d}  {al['shake']:8.1f}  {al['floor']:8.1f}  {al['clean']:9.0f}")
    p = C.sub(work, "reports") / f"height_{a.label or F[0].stem}.json"; C.write_json(p, R); print("\nwrote", p)


if __name__ == "__main__":
    main()
