"""How human, or how synthetic, does a voice measure? Six traits that people hear as "a machine" without being able to
name them. No words are recognised and nothing is judged: compare versions, or compare with the person's own recording.

    python scripts/check/natural.py <work> [FILE ...] [--reference [FILE]] [--from S] [--to S] [--label NAME]

Reads  one or more vocals alone, not mixes (paths, or relative to the work folder). Default: the lead that mix/vocal used
       (vocal_settings.json), else vocal/lead_user.wav, else vocal/lead.wav. --reference: a recording of the same
       person to compare with; without a file, vocal/user_reference.wav
Writes reports/natural_<label>.json (label: the first file's name); prints a short table. "-" = too little to measure

What the numbers mean (WORLD analysis, only where the voice sounds; notes = steady stretches of 0.45 s or more):
  breath     noise between the harmonics in 2-5 kHz, dB (0 = all noise). Higher (nearer 0) = airier. Generated and converted
             voices tend to be too clean there. scripts/vocal/delivery.py raises it.
  jitter     how unevenly the pitch moves from one moment to the next inside a note (faster than any vibrato), cents. A
             person's own recording measured about 7, conversions of an AI take about 4: smoother than people are.
  wobble     how far the pitch swings inside a note (vibrato and drift), cents. Large and regular = "AI vibrato".
  clock      how clock-like that swing is, 0-1 (does the curve repeat itself one swing later?). A machine's vibrato is
             near 1 in every note, a person's changes; "at" = its rate in Hz, +- how much the rate differs between notes.
             convert_voice.py --loose lowers wobble and clock.
  level      how much the loudness moves inside a note, dB, a steady fade taken out. Near 0 = held like an organ key.
  rough      how much the loudness trembles 20-90 times a second inside a note, % (measured in 0.9-4 kHz). Clean singing
             measured 4-8, a person talking up to 10. A lead with a grit layer measured 28, and its listener called it hoarse and
             "not a human voice at all". Measured above 900 Hz because rasp hides under the low mids of a solo vocal and
             comes out when the mix cuts them.
  top        6-12 kHz against 1-4 kHz, dB: the air of consonants and breath. Very low = the dull top of a converter.
Read them together and against a reference: breathy is not better than clear, and speech has few long notes. A voice that
measures natural can still sound wrong. The person's ears decide. Takes about half a minute per minute of song.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vocal"))
import warnings; warnings.filterwarnings("ignore", message="pkg_resources")
import numpy as np
import common as C
import vocal_lib as V

SR, FPS = 24000, 200                      # analysis rate; pitch frames per second
BLOCK = 20 * SR                          # a song is analysed in pieces: the noise analysis of a whole one fills the memory
KEYS = (("breath_db", "breath", "6.1f"), ("jitter_cents", "jitter", "5.1f"), ("wobble_cents", "wobble", "5.1f"), ("vibrato_clock", "clock", "5.2f"),
        ("vibrato_hz", "at", "4.1f"), ("vibrato_hz_spread", "+-", "4.1f"), ("level_move_db", "level", "5.1f"), ("rough_pct", "rough", "5.1f"), ("top_db", "top", "6.1f"), ("notes", "notes", "5d"))


def smooth(z: np.ndarray, k: int) -> np.ndarray:
    return np.convolve(np.pad(z, k // 2, mode="edge"), np.ones(k) / k, "valid")


def frames(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """per 5 ms: pitch (Hz, 0 = none), level (dB), noise share between the harmonics in 2-5 kHz (nan where it cannot be read)"""
    import pyworld as pw
    hz = np.arange(1025) * SR / 2048; band = (hz > 2000) & (hz < 5000); F, E, N = [], [], []; hop = SR // FPS
    for i in range(0, len(x), BLOCK):
        z = np.ascontiguousarray(x[i:i + BLOCK], np.float64); k = len(z) // hop
        if k < 1: continue
        p = np.concatenate([[0.0], np.cumsum(z ** 2)]); c = np.arange(k) * hop; a, b = np.maximum(0, c - 2 * hop), np.minimum(len(z), c + 2 * hop)
        E.append(10 * np.log10((p[b] - p[a]) / (b - a) + 1e-12))
        if k < 20 or np.abs(z).max() < 1e-3: F.append(np.zeros(k)); N.append(np.full(k, np.nan)); continue      # silence: nothing to analyse
        f, t = pw.harvest(z, SR, f0_floor=75, f0_ceil=800, frame_period=1000 / FPS); f = pw.stonemask(z, f, t, SR); f = np.where(np.isfinite(f), f, 0.0)
        ap = pw.d4c(z, f, t, SR, fft_size=2048)[:k, band]; ap = np.where((ap >= 0) & (ap <= 1), ap, np.nan); good = np.isfinite(ap).sum(1)
        F.append(f[:k]); N.append(np.where(good > 0, np.nansum(ap, 1) / np.maximum(1, good), np.nan))
    return tuple(np.concatenate(v) if v else np.zeros(0) for v in (F, E, N))


def measure(x: np.ndarray) -> dict:
    """x = a voice alone, mono at 24 kHz -> the traits above; None where there is too little to measure"""
    x = np.nan_to_num(np.asarray(x, np.float64)); x = x / (np.abs(x).max(initial=0) + 1e-9)
    f, en, noise = frames(x); r = {k: None for k, _, _ in KEYS}; r["notes"] = 0; r["seconds_sung"] = 0.0
    if not (f > 0).any(): return r
    ok = (f > 0) & (en > np.percentile(en[f > 0], 90) - 18); c = np.where(ok, 1200 * np.log2(np.maximum(f, 1) / 55), np.nan)
    r["seconds_sung"] = round(float(ok.sum()) / FPS, 1)
    q = noise[ok]; q = q[np.isfinite(q)]
    if len(q) > 40: r["breath_db"] = 20 * np.log10(q.mean() + 1e-9)
    with np.errstate(invalid="ignore"): cut = np.concatenate([[True], ~(np.abs(np.diff(c)) <= 40), [True]])      # a rest or a new note
    e = np.flatnonzero(cut); jit, wob, clock, rate, lev = [], [], [], [], []
    for a, b in zip(e, e[1:]):
        if b - a <= 0.45 * FPS: continue
        z, l = c[a:b], en[a:b]; n = np.arange(b - a)
        jit.append(np.std((z - smooth(z, 7))[3:-3])); lev.append(np.std(l - np.polyval(np.polyfit(n, l, 1), n)))
        d = (z - smooth(z, 61))[5:-5]; wob.append(d.std())
        lags = range(28, min(50, len(d) // 2))                     # one swing at 4-7 Hz, and at least two swings long
        if d.std() > 5 and len(lags) > 8:                          # less is not a vibrato
            s = [float(np.dot(d[:-k], d[k:]) / np.sqrt(np.dot(d[:-k], d[:-k]) * np.dot(d[k:], d[k:]) + 1e-9)) for k in lags]
            clock.append(max(0.0, max(s))); rate.append(FPS / lags[int(np.argmax(s))])
    r["rough_pct"] = roughness(x, [(a, b) for a, b in zip(e, e[1:]) if b - a > 0.2 * FPS])
    r["notes"] = len(jit); med = lambda v: float(np.median(v)) if v else None
    r.update(jitter_cents=med(jit), wobble_cents=med(wob), vibrato_clock=med(clock), vibrato_hz=med(rate),
             vibrato_hz_spread=float(np.std(rate)) if len(rate) > 1 else None, level_move_db=med(lev))
    if len(x) >= 4096:
        P = (np.abs(np.fft.rfft(x[:len(x) // 4096 * 4096].reshape(-1, 4096) * np.hanning(4096), axis=1)) ** 2).sum(0); hz = np.fft.rfftfreq(4096, 1 / SR)
        r["top_db"] = 10 * np.log10((P[hz > 6000].sum() + 1e-20) / (P[(hz > 1000) & (hz < 4000)].sum() + 1e-20))
    return {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) and np.isfinite(v) else v if isinstance(v, int) else None) for k, v in r.items()}


def roughness(x: np.ndarray, runs: list[tuple[int, int]]) -> float | None:
    """trembling of the loudness, 20-90 Hz, inside held notes, % of the level; runs = notes in pitch frames"""
    from scipy.signal import butter, hilbert, sosfiltfilt
    if len(x) < SR: return None
    y = sosfiltfilt(butter(3, [900, 4000], "bandpass", fs=SR, output="sos"), x); e = np.abs(hilbert(y))
    e = sosfiltfilt(butter(4, 95, "lowpass", fs=SR, output="sos"), e); m = sosfiltfilt(butter(2, [20, 90], "bandpass", fs=SR, output="sos"), e); hop = SR // FPS; v, w = [], []
    for a, b in runs:
        i, j = (a + 8) * hop, (b - 8) * hop
        if j - i > SR // 10 and e[i:j].mean() > 1e-6: v.append(np.sqrt(np.mean(m[i:j] ** 2)) / e[i:j].mean() * 100); w.append(j - i)
    return float(np.average(v, weights=w)) if v else None


def default_vocal(work: Path) -> Path | None:
    s = work / "mix" / "vocal" / "vocal_settings.json"; p = Path(C.read_json(s).get("lead") or "") if s.exists() else None
    return next((q for q in (p, work / "vocal" / "lead_user.wav", work / "vocal" / "lead.wav") if q and q.is_file()), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work"); ap.add_argument("files", nargs="*", metavar="FILE", help="vocals alone (default: the lead of mix/vocal)")
    ap.add_argument("--reference", nargs="?", const="vocal/user_reference.wav", help="the person's own recording, to compare with")
    ap.add_argument("--from", dest="t0", type=float, default=0.0, help="only from this song time, s (not applied to the reference)")
    ap.add_argument("--to", dest="t1", type=float, help="only up to this song time, s"); ap.add_argument("--label")
    a = ap.parse_args()
    work = C.work_dir(a.work); files = [C.in_work(work, f) for f in a.files] or [p for p in [default_vocal(work)] if p]
    if not files: sys.exit("no vocal: give a file, or make vocal/lead.wav")
    ref = C.in_work(work, a.reference) if a.reference else None
    for p in files + ([ref] if ref else []):
        if not p.exists(): sys.exit(f"no {p}")
    rows = {}
    head = "  ".join(f"{t:>{max(len(t), len(format(0, s)))}s}" for _, t, s in KEYS)
    print(f"{'':28s}{head}\n{'':28s}" + "dB, cents, cents, 0-1, Hz, Hz, dB, dB")
    show = lambda name, r: print(f"{name[:27]:28s}" + "  ".join(f"{'-' if r[k] is None else format(r[k], s):>{max(len(t), len(format(0, s)))}s}" for k, t, s in KEYS))
    for p in files:
        name = p.stem if p.stem not in rows else str(p); rows[name] = measure(V.load_mono(p, SR, a.t0, a.t1)); show(name, rows[name])
    rep = {"from_s": a.t0, "to_s": a.t1, "vocals": rows}
    if ref:
        rep["reference"] = {"file": ref.name, **measure(V.load_mono(ref, SR))}; show(f"reference: {ref.stem}", rep["reference"])
        if rep["reference"]["notes"] < 10: print("  the reference has few long notes: compare breath and top, not the note traits")
    out = work / "reports" / f"natural_{a.label or files[0].stem}.json"; C.write_json(out, rep)
    print("->", out.relative_to(work))


if __name__ == "__main__":
    main()
