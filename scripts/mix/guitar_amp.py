"""A fuzz pedal into a loud amp and a miked 4x12 for a clean guitar performance (mono, 48 kHz). Used by scripts/band/guitar_wall.py.

    python scripts/mix/guitar_amp.py clean.wav out.wav [--gain 30] [--cab warm|bright] [--scoop -3] [--body 2.5] [--low-cut 90]

Input high-pass (tight low end) -> gate and leveller (a chord sustains as long at its end as at its start) -> two clipping stages with filters
between them -> sag -> scoop and tone -> speaker (a minimum-phase curve of a 4x12 with a dynamic microphone). 4x oversampled, so the fuzz does not alias.
Two notes a fourth or a fifth apart stay clear through it; a four-note chord does not: give the chord's two halves an amp each.
"""
from __future__ import annotations
import numpy as np, soxr
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.ndimage import uniform_filter1d, maximum_filter1d
SR = 48000; OS = 4
def _sos(o, hz, kind, fs): return butter(o, hz, kind, fs=fs, output="sos")
def minphase(points, n=4096, sr=SR):
    """FIR with the magnitude [[Hz, dB], ..] and minimum phase"""
    f = np.fft.rfftfreq(n, 1 / sr); h = np.interp(np.log(np.maximum(f, 1)), np.log([p[0] for p in points]), [p[1] for p in points]); L = h * np.log(10) / 20
    full = np.concatenate([L, L[-2:0:-1]]); c = np.fft.ifft(full).real; w = np.zeros(n); w[0] = 1; w[1:n // 2] = 2; w[n // 2] = 1; return np.fft.ifft(np.exp(np.fft.fft(c * w))).real[:1500] * np.concatenate([np.ones(900), np.hanning(1200)[600:]])
CAB = {"warm": [[1, -60], [45, -30], [75, -8], [105, 2], [140, 2.5], [220, 0], [420, -2.5], [700, -1.5], [1200, 0], [2000, 2.5], [2900, 4], [3700, 1.5], [4600, -6], [5600, -14], [7500, -26], [11000, -40], [24000, -60]],
       "bright": [[1, -60], [50, -30], [85, -8], [120, 1.5], [170, 2], [300, -1.5], [520, -3], [900, -1], [1500, 1.5], [2400, 4], [3300, 5], [4300, 2], [5300, -5], [6500, -13], [8500, -24], [12000, -38], [24000, -60]]}
def gate(x, thr_db=-46, rel=.12):
    e = uniform_filter1d(maximum_filter1d(np.abs(x), int(.004 * SR)), int(.012 * SR)); t = np.abs(x).max() * 10 ** (thr_db / 20); g = np.clip((e / t - .5) / 1.0, 0, 1); b = 64; n = len(g) // b + 1; q = np.pad(g, (0, n * b - len(g))).reshape(n, b).max(1); a = np.exp(-b / (rel * SR)); r = np.empty(n); c = 0.
    for i, v in enumerate(q): c = v if v > c else v + (c - v) * a; r[i] = c
    return x * np.interp(np.arange(len(x)), np.arange(n) * b, r)
def level_in(x, ms=250, amount=.6):
    """even out the player before the fuzz, so a chord sustains as long at the end as at the start"""
    e = np.sqrt(uniform_filter1d(x ** 2, int(ms / 1000 * SR)) + 1e-12); ref = np.percentile(e, 80); return x * np.minimum((ref / np.maximum(e, ref * .06)) ** amount, 6.)
def fuzz(x, gain=34., cab="warm", tone=0., scoop=-4., scoop_hz=650, low_cut=95, bias=.12, clean=0., sag=.25, second=16., body=0.):
    """gain: dB into the first stage; second: dB into the second; scoop dB at scoop_hz; tone: tilt above 1.8 kHz; clean: share of unclipped signal; body: dB at 180 Hz after the amp"""
    x = np.asarray(x, float); x = level_in(gate(x)); x = x / (np.percentile(np.abs(x), 99.5) + 1e-9) * .35; dry = x
    y = soxr.resample(x, SR, SR * OS); fs = SR * OS; y = sosfilt(_sos(2, low_cut, "highpass", fs), y)
    pre = y + .8 * sosfilt(_sos(1, 900, "highpass", fs), y); a = pre * 10 ** (gain / 20); s1 = np.tanh(a + bias) - np.tanh(bias); s1 = sosfilt(_sos(1, 6500, "lowpass", fs), sosfilt(_sos(1, 40, "highpass", fs), s1))
    s2 = s1 * 10 ** (second / 20) * .5; s2 = s2 / (1 + np.abs(s2) ** 2.4) ** (1 / 2.4); s2 = sosfilt(_sos(1, 7500, "lowpass", fs), s2)
    if sag: e = uniform_filter1d(np.abs(s2), int(.06 * fs)); s2 = s2 * (1 - sag * np.clip(e / (np.percentile(e, 95) + 1e-9), 0, 1) * .5)
    y = soxr.resample(s2, fs, SR)[:len(x)]; y = np.pad(y, (0, len(x) - len(y)))
    pts = [[p[0], p[1]] for p in CAB[cab]]; f = np.array([p[0] for p in pts]); d = np.array([p[1] for p in pts], float); d += scoop * np.exp(-.5 * (np.log2(f / scoop_hz) / .7) ** 2) + tone / (1 + np.exp(-(np.log2(np.maximum(f, 1) / 1800)) * 3)) + body * np.exp(-.5 * (np.log2(f / 180) / .7) ** 2)
    if clean: y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12); q = dry / (np.sqrt(np.mean(dry ** 2)) + 1e-12); y = y * (1 - clean) + q * clean
    y = fftconvolve(y, minphase([[a, b] for a, b in zip(f, d)]))[:len(x)]; return y / (np.sqrt(np.mean(y[np.abs(y) > 1e-4 * np.abs(y).max()] ** 2)) + 1e-12) * .1
def main():
    import argparse
    import soundfile as sf
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("clean"); ap.add_argument("out")
    for n, d in (("gain", 30.), ("second", 14.), ("scoop", -3.), ("body", 2.5), ("low-cut", 90.), ("tone", 0.)): ap.add_argument("--" + n, type=float, default=d)
    ap.add_argument("--cab", choices=sorted(CAB), default="warm"); a = ap.parse_args(); x, sr = sf.read(a.clean, dtype="float64", always_2d=True); x = x.mean(1)
    if sr != SR: x = soxr.resample(x, sr, SR)
    y = fuzz(x, gain=a.gain, second=a.second, scoop=a.scoop, body=a.body, low_cut=a.low_cut, tone=a.tone, cab=a.cab); y *= min(1., .9 / np.abs(y).max()); sf.write(a.out, y.astype(np.float32), SR, subtype="PCM_24"); print("wrote", a.out)


if __name__ == "__main__":
    main()
