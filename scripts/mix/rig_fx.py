"""Pedals for the rig: the effects and amp in front of each stem, like a player's pedalboard.
Imported by master_band.py (and score_layers.py for EQ); not a command.

A stem's chain is an ordered list in rig["pedals"] (keys: stem name, bare name or "role:<role>").
Each chain's output is loudness-matched to its input (RMS), so pedals change the CHARACTER of a stem,
not its level; level belongs to rig["gains_db"] and the automation. The only exception is a "gain"
pedal (a chain that contains one is not matched). An empty chain = no pedals.

Pedal types (every parameter optional; defaults in brackets). Knob-by-knob notes: references/rig.md.
  fuzz        extra fuzz on top of what the player already played: drive_db [8], mix [0.5] (parallel
              blend), tone_hz [5000] (low-pass after the fuzz, a "tone" knob), mid_hz [700], mid_db [0]
              (negative = the classic scooped wall, positive = more cut)
  overdrive   gentle tube-like grit (bass, clean guitar): drive_db [4], mix [0.3], tone_hz [6000]
  chorus      rate_hz [0.8], depth [0.25], delay_ms [7], feedback [0], mix [0.35]
  tremolo     rate: a note value ("1/8", "1/8t", "1/16", "1/4") synced to the song's tempo, or Hz [1/8];
              depth [0.3] (0-1), shape "sine"|"square" [sine]
  reverb      room [0.5], damping [0.5], mix [0.2] (send level), predelay_ms [20], width [1.0], hp_hz [200]
  delay       note ("1/4", "1/8", "1/4.", "1/8.", "1/8t") or seconds [1/8], feedback [0.25], mix [0.15],
              hp_hz [300], lp_hz [5000]
  jet         ONE long flanger sweep over the whole stretch where the pedal is on, instead of a repeating wobble: from_ms [8],
              to_ms [0.3] (a falling delay climbs), mix [0.7], feedback [0.4], above_hz [300] (the low end stays firm),
              spread [1.15] (right channel's delay against the left). Use it with "sections", for a passage that builds
  transient   attack_db [3] (+ = more snap on each hit), sustain_db [0] (- = shorter ring)
  width       db [2]: side boost above 250 Hz (the low end stays mono)
  eq          points: [{"type": hpf|lpf|peak|lowshelf|highshelf, "hz", "db", "q"}]
  gain        db: a plain level change (the only pedal that is NOT loudness-matched)

Footswitching: any pedal can carry
  "when": {"energy_min": 0.7} / {"roles": ["chorus"]} / {"loudest": 2} / ... (see mixlib.match_when)
  "sections": ["<section name>", ...]  explicit names, for a song's own rig.json
  "on": false                          bypass
and is then on only in the selected sections, with 1-bar crossfades, like a player hitting a footswitch.
"""
from __future__ import annotations
import numpy as np


def eq_points(points):
    from pedalboard import HighpassFilter, LowpassFilter, PeakFilter, LowShelfFilter, HighShelfFilter
    out = []
    for p in points or []:
        t = p["type"]
        if t == "hpf": out.append(HighpassFilter(float(p["hz"])))
        elif t == "lpf": out.append(LowpassFilter(float(p["hz"])))
        elif t == "peak": out.append(PeakFilter(float(p["hz"]), float(p["db"]), float(p.get("q", 1.0))))
        elif t == "lowshelf": out.append(LowShelfFilter(float(p["hz"]), float(p["db"]), float(p.get("q", 0.7))))
        elif t == "highshelf": out.append(HighShelfFilter(float(p["hz"]), float(p["db"]), float(p.get("q", 0.7))))
        else: raise ValueError(f"unknown eq type {t!r}")
    return out


def _pb(x, sr, fx):
    from pedalboard import Pedalboard
    return Pedalboard(fx)(x.T.copy().astype(np.float32), sr).T


def _rms(x): return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def widen(x, sr, db):
    """M/S: raise the side signal above 250 Hz only (the low end stays mono, so it stays solid on any system)"""
    from pedalboard import HighpassFilter
    m, sd = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    hp = _pb(sd[:, None], sr, [HighpassFilter(250)])[:, 0]
    sd = sd + (10 ** (db / 20) - 1) * hp
    return np.stack([m + sd, m - sd], 1).astype(np.float32)


def _env(x, sr, ms):
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(np.abs(x).max(1), max(1, int(ms * sr / 1000))) + 1e-9


def one(x, sr, p, note_s=None):
    """one pedal. note_s(value) -> seconds converts note values at the song's tempo."""
    from pedalboard import (Distortion, Chorus, Reverb, Delay, HighpassFilter, LowpassFilter, PeakFilter)
    ns = note_s or (lambda v: float(v) if not isinstance(v, str) else {"1/4": .5, "1/8": .25}.get(v, .25))
    t = p["type"]
    if t == "gain":
        return x * 10 ** (float(p.get("db", 0)) / 20)
    if t in ("fuzz", "overdrive"):
        drive = p.get("drive_db", 8.0 if t == "fuzz" else 4.0); mix = p.get("mix", 0.5 if t == "fuzz" else 0.3)
        fx = [Distortion(drive), LowpassFilter(p.get("tone_hz", 5000 if t == "fuzz" else 6000))]
        if p.get("mid_db", 0): fx.append(PeakFilter(p.get("mid_hz", 700), p["mid_db"], 0.8))
        y = _pb(x, sr, fx); y = y * (_rms(x) / _rms(y))
        return (1 - mix) * x + mix * y
    if t == "chorus":
        return _pb(x, sr, [Chorus(rate_hz=p.get("rate_hz", 0.8), depth=p.get("depth", 0.25), centre_delay_ms=p.get("delay_ms", 7.0),
                                  feedback=p.get("feedback", 0.0), mix=p.get("mix", 0.35))])
    if t == "tremolo":
        r = p.get("rate", "1/8"); rate = 1 / ns(r) if isinstance(r, str) else float(r)
        n = np.arange(len(x)) / sr; lfo = np.sin(2 * np.pi * rate * n)
        if p.get("shape", "sine") == "square": lfo = np.tanh(4 * lfo)
        d = p.get("depth", 0.3); g = 1 - d / 2 + (d / 2) * lfo
        return x * g[:, None].astype(np.float32)
    if t == "reverb":
        wet = _pb(x, sr, [HighpassFilter(p.get("hp_hz", 200)), Delay(delay_seconds=p.get("predelay_ms", 20) / 1000, feedback=0, mix=1.0),
                          Reverb(room_size=p.get("room", 0.5), damping=p.get("damping", 0.5), wet_level=1.0, dry_level=0.0,
                                 width=p.get("width", 1.0))])
        return x + p.get("mix", 0.2) * wet
    if t == "delay":
        wet = _pb(x, sr, [HighpassFilter(p.get("hp_hz", 300)), LowpassFilter(p.get("lp_hz", 5000)),
                          Delay(delay_seconds=ns(p.get("note", "1/8")), feedback=p.get("feedback", 0.25), mix=1.0)])
        return x + p.get("mix", 0.15) * wet
    if t == "transient":
        fast, slow = _env(x, sr, 2), _env(x, sr, 40)
        att = np.clip(fast / slow - 1, 0, 3) / 3                 # 0..1 on the attack of each hit
        sus = np.clip(1 - fast / (slow * 1.5), 0, 1)              # 0..1 in the ringing tail
        gdb = p.get("attack_db", 3.0) * att + p.get("sustain_db", 0.0) * sus
        return x * (10 ** (gdb / 20)).astype(np.float32)[:, None]
    if t == "width":
        return widen(x, sr, p.get("db", 2.0))
    if t == "eq":
        return _pb(x, sr, eq_points(p["points"]))
    raise ValueError(f"unknown pedal type {t!r}")


def jet(x, sr, p, w=None):
    """a second copy of the part whose delay falls (or grows) once, exponentially, from the first to the last moment the
    pedal is on (w = its footswitch curve): the comb climbs through the sound for as long as the section lasts. Matched in
    loudness every 0.2 s, so the colour moves and the level does not."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, sosfiltfilt
    n = len(x); on = np.flatnonzero(np.asarray(w[:n]) > .01) if w is not None else np.arange(n)
    if len(on) < sr // 2: return x
    a, b = int(on[0]), int(on[-1]) + 1; z = x[a:b].astype(np.float64); m = b - a; t = np.arange(m)
    hi = sosfiltfilt(butter(2, float(p.get("above_hz", 300)), "highpass", fs=sr, output="sos"), z, axis=0)
    d = np.exp(np.linspace(np.log(float(p.get("from_ms", 8))), np.log(max(.05, float(p.get("to_ms", .3)))), m)) * sr / 1000
    fb = min(.7, float(p.get("feedback", .4))); y = z.copy()
    for c, k in zip(range(x.shape[1]), (1.0, float(p.get("spread", 1.15)))):
        at = lambda q: np.interp(t - q, t, hi[:, c])
        y[:, c] += float(p.get("mix", .7)) * (at(d * k) + fb * at(2 * d * k) + fb ** 2 * at(3 * d * k))
    e = lambda q: np.sqrt(uniform_filter1d(np.mean(q ** 2, 1), sr // 5) + 1e-12)
    out = x.copy(); out[a:b] = (y * (e(z) / e(y))[:, None]).astype(np.float32); return out


def chain(x, sr, pedals, gate=None, note_s=None):
    """apply an ordered pedal chain; loudness-matched to the input unless the chain has a "gain" pedal.
    gate(pedal) -> per-sample 0..1 curve or None (None = always on): where a pedal is footswitched."""
    pedals = [p for p in (pedals or []) if p.get("on", True)]
    if not pedals: return x
    y = x
    for p in pedals:
        w = gate(p) if gate else None
        z = jet(y, sr, p, w) if p["type"] == "jet" else one(y, sr, p, note_s)
        if w is not None:
            w = np.asarray(w[:len(z)], np.float32)[:, None]
            z = y + (z - y) * w
        y = z
    if not any(p["type"] == "gain" for p in pedals):
        y = y * (_rms(x) / _rms(y))
    return y.astype(np.float32)
