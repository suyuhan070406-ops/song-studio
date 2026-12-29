"""Is a cymbal wrong? Finds the ones that ring like a whistle, that do not decay, or that are too loud for a quiet passage, and can calm them.

    python scripts/check/cymbals.py <work> [FILE] [--label NAME]
    python scripts/check/cymbals.py <work> [FILE] --fix OUT.wav [--calm START:DB[:DB_PER_S] ...]

Reads  a drum stem (default: the stem with "drum" in its name in stems/); score/form.json for the sections
Writes reports/cymbals_<label>.json, or with --fix a repaired copy (24 bit, same length). The original is never touched.

  whistle   how far the strongest single frequency (3-12 kHz) stands over what is around it, dB. Real cymbals and noise measure 9-14; an AI
            band's cymbals measured 22-28, at the same six frequencies in every hit of the song. Under a wall of guitars nobody noticed. In a
            sparse solo a listener called one "abnormally sharp".
  falls     how much it decays in 0.45 s, dB. Under 8 = it is held flat like a noise gate, then cut.
  over      its 5-14 kHz level against the song's median cymbal, dB. A crash as loud in a sparse passage as in the choruses jumps out:
            look at the hits of quiet sections first.
--fix takes every whistle down to about 5 dB over its surroundings (long windows, so attacks stay). --calm 199.0:-8:-20 also lowers everything above
1.8 kHz from second 199.0 on by 8 dB, 20 dB more per second after that, until the next strong hit. Then listen, and compare hit by hit."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C
SR = 48000


def high(x: np.ndarray, lo=5000, hi=14000) -> np.ndarray:
    """level above lo, dB, per 10 ms"""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, sosfiltfilt
    h = sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), x); return 20 * np.log10(np.sqrt(uniform_filter1d(h ** 2, 960).clip(0))[::480] + 1e-6)


def hits(x: np.ndarray) -> list[dict]:
    from scipy.ndimage import median_filter
    e = high(x); top = np.percentile(e, 97); on = e > top - 14; ed = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); out = []; f = np.fft.rfftfreq(65536, 1 / SR); b = np.flatnonzero((f > 3000) & (f < 12000))
    for u, v in zip(ed[::2], ed[1::2]):
        if v - u < 45: continue
        q = e[u:v]; k = int(np.argmax(q[:20])); m = min(len(q) - 1, k + 45); a = int((u * .01 + .05) * SR); z = x[a:a + int(min(.6, (v - u) * .01) * SR)]
        P = 20 * np.log10(np.abs(np.fft.rfft(z * np.hanning(len(z)), 65536)) + 1e-9); s = (P - median_filter(P, size=301))[b]; j = int(np.argmax(s)); out.append(dict(t=round(u * .01, 2), seconds=round((v - u) * .01, 2), whistle=round(float(s[j]), 1), hz=int(f[b[j]]), falls=round(float(q[k] - q[m]), 1), level=float(q.max())))
    md = np.median([h["level"] for h in out]) if out else 0
    for h in out: h["over"] = round(h.pop("level") - md, 1)
    return out


def dewhistle(d: np.ndarray) -> np.ndarray:
    from scipy.ndimage import median_filter, uniform_filter1d
    from scipy.signal import stft, istft
    n = 8192; h = n // 4; f, t, Z = stft(d.T, SR, nperseg=n, noverlap=n - h); k = (f > 2500) & (f < 15000); P = 20 * np.log10(np.abs(Z).mean(0)[k] + 1e-9); ex = P - median_filter(P, size=(61, 1))
    cut = np.clip((ex - 4.5) * 1.05, 0, 20); cut = uniform_filter1d(np.maximum(cut, uniform_filter1d(cut, 3, axis=0)), 5, axis=1); G = np.ones((len(f), len(t))); G[k] = 10 ** (-cut / 20)
    y = istft(Z * G[None], SR, nperseg=n, noverlap=n - h)[1].T[:len(d)]; return np.pad(y, ((0, len(d) - len(y)), (0, 0)))


def calm(d: np.ndarray, t0: float, db: float, per_s: float) -> tuple[np.ndarray, float]:
    """from t0 on, above 1.8 kHz: db lower, falling per_s dB a second, until the next strong attack (at most 1.6 s)"""
    from scipy.signal import butter, sosfiltfilt
    e = high(d.mean(1)); i = int(t0 * 100); w = e[i + 25:i + 160]; up = np.flatnonzero((w[6:] - w[:-6] > 9) & (w[6:] > e[i:i + 20].max() - 16)); t1 = min(len(d) / SR, t0 + (.25 + (up[0] + 3) * .01 if len(up) else 1.6)); a, b = int(t0 * SR), int(t1 * SR); q = np.arange(b - a) / SR
    g = (db + per_s * q) * np.clip(q / .008 + .2, 0, 1) * np.clip((q[-1] - q) / .02, 0, 1); hi = sosfiltfilt(butter(2, 1800, "highpass", fs=SR, output="sos"), d, axis=0); y = d.copy(); y[a:b] += hi[a:b] * (10 ** (g / 20) - 1)[:, None]; return y, t1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("work"); ap.add_argument("file", nargs="?"); ap.add_argument("--fix"); ap.add_argument("--calm", nargs="*", default=[]); ap.add_argument("--label"); a = ap.parse_args(); work = C.work_dir(a.work)
    src = C.in_work(work, a.file) if a.file else next((p for p in sorted((work / "stems").glob("*.wav")) if "drum" in p.stem.lower()), None)
    if src is None or not src.exists(): sys.exit("no drum stem: name a file, or run scripts/band/separate.py first")
    x, _ = C.read_audio(src, SR); x = x.astype(np.float64)
    if a.fix:
        out = C.in_work(work, a.fix)
        if out.resolve() == src.resolve(): sys.exit("--fix needs another file than the source")
        y = dewhistle(x)
        for c in a.calm:
            v = [float(q) for q in c.split(":")]; y, t1 = calm(y, v[0], v[1] if len(v) > 1 else -6., v[2] if len(v) > 2 else -10.); print(f"calmed {v[0]:.2f}-{t1:.2f} s")
        C.write_audio(out, y.astype(np.float32), SR); print("wrote", out); x = y
    secs = C.load_form(work).sections; H = hits(x.mean(1)); bad = [h for h in H if h["whistle"] >= 17 or (h["falls"] < 8 and h["seconds"] > .7)]
    print(f"{len(H)} long cymbals; {len(bad)} to look at (whistle 17 dB and more, or held flat)")
    for h in sorted(bad, key=lambda h: -h["whistle"])[:16]: s = next((s["name"] for s in secs if s["start_s"] <= h["t"] < s["end_s"]), "-"); print(f"  {int(h['t'] // 60)}:{h['t'] % 60:05.2f}  {s[:16]:16s} {h['seconds']:.2f} s  whistle {h['whistle']:4.0f} dB at {h['hz']} Hz  falls {h['falls']:4.0f} dB  over {h['over']:+.0f} dB")
    if H: print(f"  whistle, median of all: {np.median([h['whistle'] for h in H]):.0f} dB")
    p = C.sub(work, "reports") / f"cymbals_{a.label or Path(a.fix or src).stem.replace(' ', '_')}.json"; C.write_json(p, H); print("wrote", p)


if __name__ == "__main__":
    main()
