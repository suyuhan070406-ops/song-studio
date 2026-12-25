"""Band clarity at mix level: tools for a band take that sounds dull or soft-edged, and the rig block that runs them
(rig "clarity", applied by master_band.py to every band stem after the drum peak shave).

    import clarity_fx as CF
    CF.air(x, sr, mix)                    harmonics made from 2.5-6 kHz, kept above 9 kHz: a real top end (cymbal
                                          sizzle, pick edge) where an EQ boost has almost nothing to lift
    CF.transient(x, sr, db)               the attack of each hit louder than its ring (drums)
    CF.mono_low(x, sr, hz)                everything below hz in mono: a tight, centred low end
    CF.kick_duck(bass, drums, sr, db)     the bass's low end steps aside on each kick
    CF.top_end_db(x, sr)                  8-12 kHz against 1-2 kHz (dB): how much real top a signal has
    CF.apply(stems, roles, sr, cfg)       the rig block on a dict of stems; returns a report

Why (measured on a full-length rock song): an ACE-Step cover copies the tone of the soundfont demo it covers. The demo was
dull, so the band take was too: 99.5% of its energy below 6.6 kHz, 8-12 kHz 16 dB under 1-2 kHz. An EQ on the
master then pushes up almost nothing but noise. These tools at moderate settings (air 0.5, drum attack 4.5 dB,
kick duck 3 dB, mono below 140 Hz), with a second cut in the voice's 500-1000 Hz box, moved the master's 99.5%
rolloff from 12.3 to 15.2 kHz and its 12-16 kHz from -14.3 to -11.7 dB, and left the chords as they were.
The drum attack goes after master_band.py's drum peak shave (before it, the shave takes it straight back); the
master limiter then catches the new peaks, so the default is a modest 2 dB.
A band rendered from a bright demo already has its top end: "air" measures first and stays off for it.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, sosfiltfilt

AIR_ROLES = ["acoustic_guitar", "drums", "strings"]      # not electric guitars: a guitar speaker gives nothing above 6 kHz, and added harmonics there are heard as "hairy"


def _sos(kind, f, sr, order=2): return butter(order, f, kind, fs=sr, output="sos")


def _env(x, sr, att_s, rel_s, block=32):
    """peak envelope with separate attack and release, computed per block of samples and interpolated back"""
    x = np.abs(x if x.ndim == 1 else x.mean(1))
    nb = len(x) // block + 1
    b = np.pad(x, (0, nb * block - len(x))).reshape(nb, block).max(1)
    aa, ar = np.exp(-block / (att_s * sr)), np.exp(-block / (rel_s * sr))
    e = np.empty(nb); cur = 0.0
    for i, v in enumerate(b):
        cur = v + (cur - v) * (aa if v > cur else ar); e[i] = cur
    return np.interp(np.arange(len(x)), np.arange(nb) * block + block / 2, e)


def top_end_db(x, sr) -> float:
    """8-12 kHz against 1-2 kHz, dB (mono). Around -16 = a dull band take; around -4 = a bright one."""
    m = x.mean(1) if x.ndim > 1 else x
    hi = np.mean(sosfiltfilt(_sos("bandpass", [8000, min(12000, sr / 2 - 100)], sr), m) ** 2)
    ref = np.mean(sosfiltfilt(_sos("bandpass", [1000, 2000], sr), m) ** 2)
    return float(10 * np.log10((hi + 1e-20) / (ref + 1e-20)))


def air(x, sr, mix=0.2, lo=2500.0, hi=6000.0, keep_from=9000.0):
    if mix <= 0: return x
    band = sosfiltfilt(_sos("bandpass", [lo, hi], sr), x, axis=0)
    lvl = np.sqrt(np.mean(band ** 2)) + 1e-12
    g = 4.0 / (lvl * 10)                                   # drive scaled to the band's level
    h = sosfiltfilt(_sos("highpass", keep_from, sr, 4), np.tanh(band * g) / g, axis=0)
    return (x + mix * h * (lvl / (np.sqrt(np.mean(h ** 2)) + 1e-12))).astype(np.float32)


def transient(x, sr, db=3.0):
    if db <= 0: return x
    ef, es = _env(x, sr, 0.0005, 0.012), _env(x, sr, 0.008, 0.12)
    k = np.clip((ef - es) / (ef + 1e-9), 0, 1)             # 1 at the very start of a hit, 0 in its ring
    g = 10 ** (db * k / 20)
    return (x * (g[:, None] if x.ndim > 1 else g)).astype(np.float32)


def mono_low(x, sr, hz=120.0):
    if hz <= 0 or x.ndim == 1: return x
    low = sosfiltfilt(_sos("lowpass", hz, sr, 4), x, axis=0)
    return (x - low + low.mean(1, keepdims=True)).astype(np.float32)


def kick_duck(bass, drums, sr, db=2.5, below_hz=150.0):
    if db <= 0: return bass
    k = sosfiltfilt(_sos("bandpass", [40, 110], sr), drums.mean(1) if drums.ndim > 1 else drums)
    e = _env(k, sr, 0.001, 0.08)
    e = np.clip(e / (np.percentile(e, 99) + 1e-9), 0, 1)
    low = sosfiltfilt(_sos("lowpass", below_hz, sr, 4), bass, axis=0)
    g = 10 ** (-db * e / 20) - 1
    return (bass + low * (g[:, None] if bass.ndim > 1 else g)).astype(np.float32)


def apply(X: dict, roles: dict, sr: int, cfg: dict) -> dict:
    """run the rig "clarity" block on the stems in X (name -> array, changed in place); roles: name -> roles.
    cfg keys (all optional; a missing or zero value = off):
      air: {mix, roles, scale: {role: factor}, only_if_top_below_db}
      drum_attack_db, kick_duck_db, kick_duck_below_hz, mono_low_hz
    Returns what was done, for the loudness report."""
    rep = {}
    has = lambda k, r: r in roles.get(k, ())
    A = cfg.get("air") or {}
    if float(A.get("mix", 0)):
        names = [k for k in X if not any(has(k, r) for r in ("atmosphere", "lead_vocal", "harmony_vocal"))]
        top = top_end_db(sum(X[k] for k in names), sr) if names else 0.0
        gate = A.get("only_if_top_below_db")
        rep["air"] = {"band_top_end_db": round(top, 1)}
        if gate is not None and top >= float(gate):
            rep["air"]["skipped"] = f"the band already has a top end ({top:.1f} dB >= {float(gate):.1f})"
        else:
            done = {}
            for k in names:
                hit = [r for r in A.get("roles", AIR_ROLES) if has(k, r)]
                if not hit: continue
                f = min(float((A.get("scale") or {}).get(r, 1.0)) for r in hit)
                X[k] = air(X[k], sr, float(A["mix"]) * f); done[k] = round(float(A["mix"]) * f, 2)
            rep["air"]["stems"] = done
    drums = [k for k in X if has(k, "drums")]
    if float(cfg.get("drum_attack_db", 0)) and drums:
        for k in drums: X[k] = transient(X[k], sr, float(cfg["drum_attack_db"]))
        rep["drum_attack"] = {"stems": drums, "db": float(cfg["drum_attack_db"])}
    bass = [k for k in X if has(k, "bass")]
    if float(cfg.get("kick_duck_db", 0)) and drums and bass:
        kit = sum(X[k] for k in drums)
        for k in bass: X[k] = kick_duck(X[k], kit, sr, float(cfg["kick_duck_db"]), float(cfg.get("kick_duck_below_hz", 150)))
        rep["kick_duck"] = {"stems": bass, "db": float(cfg["kick_duck_db"])}
    if float(cfg.get("mono_low_hz", 0)):
        for k in X: X[k] = mono_low(X[k], sr, float(cfg["mono_low_hz"]))
        rep["mono_low_hz"] = float(cfg["mono_low_hz"])
    return rep
