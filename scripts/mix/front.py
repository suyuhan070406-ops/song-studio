"""Tools that put a voice in front of a band without just turning it up. Used by mix_vocal.py (rig "vocal"
-> "front"); importable by any mix script.

    env = vocal_env(lead, sr)                       # 0..1, follows the singing
    band_stem = ms_carve(band_stem, env, sr, depth_db=3)   # dip the band's CENTRE in 1-4 kHz while the voice sings
    lead = rider(lead, band_bus, sr, target_db=4)   # lift the words the band covers, tame the ones that stick out
    lead = density(lead, sr, mix=0.25)              # parallel compression + soft saturation: a denser, closer voice
    fx = duck_fx(fx, env, sr, depth_db=6)           # reverb/echo step back while the voice sings, bloom in the gaps

Why each one (measured on a rock mix whose voice sounded "blended in": voice +1.7 LU over the band, louder than
the band inside 1-4 kHz only 45% of the singing time, reverb return only 7.7 dB under the dry voice):
- The ear places a voice by its 1-4 kHz consonants and by how dry it is. Level alone makes a voice louder,
  not closer; the band covering 1-4 kHz and a loud reverb tail both push it back.
- The voice sits in the centre; most band parts are wide. Dipping only the band's mid channel keeps the band's
  width and power and opens a hole exactly where the voice is.
- A rider compares the voice with the band every 100 ms. Compression alone cannot know that the band got
  louder under a quiet word.
- A reverb that ducks under the voice keeps the space (it blooms between phrases) without smearing the words.
"""
from __future__ import annotations
import numpy as np


def _sos(kind, f, sr, order=2):
    from scipy.signal import butter
    return butter(order, f, kind, fs=sr, output="sos")


def env_follow(x: np.ndarray, sr: int, att_s: float, rel_s: float, block: int = 64) -> np.ndarray:
    """peak envelope (one-pole attack/release on block maxima), one value per sample"""
    x = np.abs(x if x.ndim == 1 else x.mean(1))
    nb = len(x) // block + 1
    b = np.pad(x, (0, nb * block - len(x))).reshape(nb, block).max(1)
    aa, ar = np.exp(-block / (att_s * sr)), np.exp(-block / (rel_s * sr))
    e = np.empty(nb); cur = 0.0
    for i, v in enumerate(b):
        cur = v + (cur - v) * (aa if v > cur else ar); e[i] = cur
    return np.interp(np.arange(len(x)), np.arange(nb) * block + block / 2, e)


def vocal_env(v: np.ndarray, sr: int, att_s=0.015, rel_s=0.25, floor_db=-40.0) -> np.ndarray:
    """0..1 'the voice is singing now' curve: the envelope relative to its loud level, soft knee at floor_db"""
    e = env_follow(v, sr, att_s, rel_s)
    ref = np.percentile(e[e > 1e-7], 95) if (e > 1e-7).any() else 1.0
    db = 20 * np.log10(e / (ref + 1e-12) + 1e-12)
    return np.clip((db - floor_db) / (-floor_db * 0.6), 0, 1).astype(np.float32)


def ms_carve(x: np.ndarray, env: np.ndarray, sr: int, lo=1000.0, hi=4000.0, depth_db=3.0) -> np.ndarray:
    """dip the mid (L+R) channel of a stereo stem by up to depth_db inside lo-hi while env is up; the side
    channel (the width) is untouched"""
    from scipy.signal import sosfiltfilt
    if depth_db <= 0 or x.ndim == 1 or x.shape[1] < 2: return x
    m = (x[:, 0] + x[:, 1]) / 2; s = (x[:, 0] - x[:, 1]) / 2
    mb = sosfiltfilt(_sos("bandpass", [lo, hi], sr), m)
    g = (10 ** (-depth_db * env[:len(m)] / 20) - 1)
    m2 = m + g * mb
    return np.stack([m2 + s, m2 - s], 1).astype(np.float32)


def rider(v: np.ndarray, band: np.ndarray, sr: int, **kw) -> tuple[np.ndarray, dict]:
    """keep the voice target_db over the band, both measured in 1-4 kHz (where consonants and "presence" live),
    window by window, only while the voice sings; mostly lifts (up to max_up), barely cuts (max_down).
    Measuring over a wide band (e.g. 300 Hz-5 kHz) is a trap: the voice's own low-mids make it look loud
    enough and the rider turns it DOWN. Returns (voice, report). Options: see rider_gain."""
    g, rep = rider_gain(v, band, sr, **kw)
    return (v * (10 ** (g / 20))[:, None] if v.ndim > 1 else v * 10 ** (g / 20)).astype(np.float32), rep


def rider_gain(v: np.ndarray, band: np.ndarray, sr: int, target_db=3.0, max_up=5.0, max_down=1.5, strength=0.8,
               win_s=0.2, hop_s=0.05, lo=1000.0, hi=4000.0) -> tuple[np.ndarray, dict]:
    """the rider's gain curve (dB per sample) and its report; apply the same curve to a harmony that follows
    the lead"""
    from scipy.signal import sosfiltfilt
    from scipy.ndimage import uniform_filter1d
    vm = sosfiltfilt(_sos("bandpass", [lo, hi], sr), v.mean(1) if v.ndim > 1 else v)
    bm = sosfiltfilt(_sos("bandpass", [lo, hi], sr), band.mean(1) if band.ndim > 1 else band)
    n, w, h = len(vm), int(win_s * sr), int(hop_s * sr)
    starts = np.arange(0, max(1, n - w), h)
    lv = np.array([10 * np.log10(np.mean(vm[i:i + w] ** 2) + 1e-12) for i in starts])
    lb = np.array([10 * np.log10(np.mean(bm[i:i + w] ** 2) + 1e-12) for i in starts])
    sing = lv > np.percentile(lv, 99) - 30
    gain = np.where(sing, np.clip(strength * (target_db - (lv - lb)), -max_down, max_up), np.nan)
    # hold the last singing value through short gaps, 0 in long ones
    idx = np.nonzero(sing)[0]
    if len(idx) == 0: return np.zeros(len(vm)), {"frames": 0}
    filled = np.interp(np.arange(len(gain)), idx, gain[idx])
    gaps = ~sing
    run = np.zeros(len(gain)); c = 0
    for i, gp in enumerate(gaps):
        c = c + 1 if gp else 0; run[i] = c
    filled[run * hop_s > 1.0] = 0.0
    sm = uniform_filter1d(filled, 4)                                   # ~200 ms smoothing, no zipper
    g = np.interp(np.arange(n), starts + w / 2, sm)
    margin_before = (lv - lb)[sing]
    return g, {"target_db": target_db, "margin_before_median_db": round(float(np.median(margin_before)), 1),
                 "gain_median_db": round(float(np.median(gain[sing])), 2),
                 "gain_p10_p90_db": [round(float(np.percentile(gain[sing], 10)), 2), round(float(np.percentile(gain[sing], 90)), 2)]}


def density(v: np.ndarray, sr: int, mix=0.25, threshold_db=-32.0, ratio=8.0, drive=1.8) -> np.ndarray:
    """parallel ('New York') compression with soft saturation, blended under the voice: quiet syllables come
    up, the tone gets denser, peaks stay where they were"""
    from pedalboard import Pedalboard, Compressor, HighpassFilter
    if mix <= 0: return v
    x = v if v.ndim > 1 else v[:, None]
    c = Pedalboard([HighpassFilter(150), Compressor(threshold_db=threshold_db, ratio=ratio, attack_ms=2, release_ms=60)])(x.T.copy(), sr).T
    pk = np.percentile(np.abs(c), 99.5) + 1e-9
    c = np.tanh(drive * c / pk) * pk / np.tanh(drive)
    rv, rc = np.sqrt(np.mean(x ** 2)) + 1e-12, np.sqrt(np.mean(c ** 2)) + 1e-12
    out = x + mix * c * (rv / rc)
    out *= rv / (np.sqrt(np.mean(out ** 2)) + 1e-12)                   # same overall level
    return (out if v.ndim > 1 else out[:, 0]).astype(np.float32)


def duck_fx(fx: np.ndarray, env: np.ndarray, sr: int, depth_db=6.0, release_s=0.35) -> np.ndarray:
    """turn the reverb/echo return down by up to depth_db while the voice sings; it comes back (release_s) in
    the gaps between phrases"""
    if depth_db <= 0: return fx
    e = env_follow(env, sr, 0.01, release_s)
    e = np.clip(e / (e.max() + 1e-9), 0, 1)
    g = (10 ** (-depth_db * e[:len(fx)] / 20)).astype(np.float32)
    return fx * (g[:, None] if fx.ndim > 1 else g)


def deess(v: np.ndarray, sr: int, lo=5000.0, hi=10000.0, thresh_db=-8.0, max_db=8.0) -> np.ndarray:
    """split-band de-esser driven by the RATIO of sibilance to voice body (300 Hz-3 kHz), so it works at any
    level: wherever the 5-10 kHz band comes within thresh_db of the body, that band is turned down by the
    excess (up to max_db). Put it LAST in the voice chain: presence, shelves, exciter, parallel compression and
    the rider all raise the 's' sounds, and a de-esser placed before them cannot catch what they add."""
    from scipy.signal import sosfiltfilt
    x = v if v.ndim > 1 else v[:, None]
    m = x.mean(1)
    hb = sosfiltfilt(_sos("bandpass", [lo, hi], sr, 4), m)
    body = sosfiltfilt(_sos("bandpass", [300, 3000], sr, 4), m)
    eh = env_follow(hb, sr, 0.002, 0.06); eb = env_follow(body, sr, 0.005, 0.15)
    ratio = 20 * np.log10((eh + 1e-9) / (eb + 1e-9))
    red = np.clip(ratio - thresh_db, 0, max_db)
    g = (10 ** (-red / 20) - 1).astype(np.float32)
    xb = sosfiltfilt(_sos("bandpass", [lo, hi], sr, 4), x, axis=0).astype(np.float32)
    out = x + xb * g[:, None]
    return (out if v.ndim > 1 else out[:, 0]).astype(np.float32)
