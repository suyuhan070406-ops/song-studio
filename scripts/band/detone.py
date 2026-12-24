"""Take out the fixed electronic tones an AI render carries: thin, perfectly still beeps at exact multiples of 500 Hz.

    python scripts/band/detone.py <in.wav> [<out.wav>] [--check]      one file; --check only lists the tones

separate.py runs it on every band stem (--no-detone turns it off), so it is rarely needed by hand.

Reads  any wav
Writes <out.wav> (32-bit float), same length and level apart from the tones. Prints what it found.

Why: the audio decoder of the music model leaves tones at 1000, 1500, 2000 ... Hz. They were found in every
render that was checked, a few dB under the music where the arrangement is thin: a held string pad, an intro, a last
note. A listener hears a still whistle on top of the instrument and calls the recording mechanical. Played notes
near those pitches move by several cents; these stay within 0.3 Hz.

How: long frames (0.7 s) and, at each multiple of 500 Hz, the few bins around it. Where a peak sits within
0.3 Hz of the exact frequency and stands 9 dB over its surroundings, in two frames within about half a second,
those bins are pulled down to the level of their neighbours. Everything else is copied. Do it before any exciter
or saturation: they turn the tones into more tones.
Limit: a synth note without vibrato exactly on such a frequency would be taken for a tone. No note of the usual tuning
(A = 440 Hz) lies on one.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C

STEP, FRAME_S, NEAR_HZ, EXACT_HZ, STAND_DB = 500, 0.68, 3.2, 0.3, 9.0


def detone(x: np.ndarray, sr: int, fix: bool = True) -> tuple[np.ndarray, dict]:
    """x (n, ch) -> (cleaned copy, {Hz: {"seconds": how long it sounds, "over_db": how far it stood out}})"""
    W = 2 ** int(round(np.log2(FRAME_S * sr))); H = W // 4; D = sr / W; w = np.hanning(W + 1)[:-1][:, None]
    n = len(x); y = np.pad(x.astype(np.float64), ((W, W + H), (0, 0))); at = range(0, len(y) - W, H)
    fs = np.arange(STEP, min(20000, sr / 2 - 200) + 1, STEP); ic = np.round(fs / D).astype(int); ix = np.arange(len(fs))
    k = int(np.ceil(NEAR_HZ / D)); core = np.arange(-k, k + 1); r = int(60 / D)
    around = np.array([o for o in range(-r, r + 1) if abs(o * D) > 9])
    X, level, hit, over = [], np.zeros((len(at), len(fs))), np.zeros((len(at), len(fs)), bool), np.zeros((len(at), len(fs)))
    for j, i in enumerate(at):
        F = np.fft.rfft(y[i:i + W] * w, axis=0); A = np.abs(F).max(1); X.append(F.astype(np.complex64))
        level[j] = np.median(A[ic[:, None] + around], 1); L = 20 * np.log10(A[ic[:, None] + core] + 1e-12)
        p = np.clip(np.argmax(L, 1), 1, 2 * k - 1); a, b, c = L[ix, p - 1], L[ix, p], L[ix, p + 1]
        f = (ic + core[p] + 0.5 * (a - c) / (a - 2 * b + c - 1e-9)) * D                # the peak between the bins
        over[j] = b - 20 * np.log10(level[j] + 1e-12); hit[j] = (np.abs(f - fs) < EXACT_HZ) & (over[j] > STAND_DB) & (b > -60)
    e = np.pad(hit.astype(int), ((2, 2), (0, 0))); on = sum(e[q:q + len(at)] for q in range(5)) >= 2
    rep = {int(f): {"seconds": round(float(hit[:, q].sum() * H / sr), 1), "over_db": round(float(np.median(over[hit[:, q], q])), 1)}
           for q, f in enumerate(fs) if (hit[:, q] & on[:, q]).sum() >= 3}
    if not fix: return x, rep
    out = np.zeros_like(y)
    for j, i in enumerate(at):
        F = X[j].astype(np.complex128)
        if on[j].any():
            b = ic[on[j]][:, None] + core; g = np.minimum(1, 1.2 * level[j][on[j]][:, None] / (np.abs(F).max(1)[b] + 1e-12)); F[b] *= g[:, :, None]
        out[i:i + W] += np.fft.irfft(F, W, axis=0) * w
    return (out[W:W + n] / 1.5).astype(np.float32), rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wav"); ap.add_argument("out", nargs="?")
    ap.add_argument("--check", action="store_true", help="only list the tones")
    a = ap.parse_args()
    if not a.check and not a.out: ap.error("give an output file, or --check")
    x, sr = C.read_audio(Path(a.wav)); y, rep = detone(x, sr, not a.check)
    for f, r in rep.items(): print(f"  {f:6d} Hz: {r['seconds']:5.1f} s, {r['over_db']:.0f} dB over its surroundings")
    print(f"{len(rep)} fixed tone(s)" if rep else "no fixed tones")
    if not a.check: C.write_audio(Path(a.out), y, sr, "FLOAT"); print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
