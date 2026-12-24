"""Gives a converted lead its chest back: a tone curve per kind of section, then single hollow notes. Optional, between the
converted lead and tune.py / delivery.py.

    python scripts/vocal/body.py <work> [--lead vocal/lead_user.wav] [--source FILE] [--reference FILE]
                                        [--out vocal/lead_body.wav] [--stem FILE] [--amount 1.0] [--measure]

Reads  the converted lead, the sung take it was made from (--source, default: the one named in vocal/voice_report.json),
       the person's recording (--reference, default: the same report), score/
Writes the corrected lead (song length, 48 kHz), reports/body_<lead>.json (curves, and every note that was filled)
       --measure prints the curves and the hollow notes, and changes nothing

Why: a voice conversion learns a timbre mostly from SPEECH, and then sings far above it. Speech at 120 Hz says little
about how strong the fundamental of a 330 Hz note should be, and the converter gets it wrong in one direction: low and
middle notes come out with a weak fundamental under a strong second partial, plus a hump at 450-750 Hz. It sounds
hollow, like a pipe, sometimes an octave too high, and it is a good part of what people call "robotic". On one full song
nearly a third of the notes between D4 and F#4 had their odd partials more than 14 dB under the even ones; in the sung
take before the conversion, not one had. The usual cut against a boxy voice (-8 dB around 450 Hz) then makes it worse,
because it takes the same fundamentals away.

How:
1. The tone of a voice is read off its harmonics (their level against the mean of 1-3 kHz, in quarter octaves), so the
   melody doesn't disturb it. Target = the middle between the sung take (right for the pitch) and the person's own
   recording (right for the person). One smooth curve per section role moves the lead there: only below 1.2 kHz, at most
   +9 / -8 dB. Where the section has no notes that low, the curve fades to nothing instead of lifting rumble.
2. A few notes stay hollow, because the conversion lost their odd partials altogether, and no equaliser can bring back
   what isn't there. Partials 1, 3 and 5 are added, locked to the phase and loudness of the voice's own 2nd partial
   (halved phase: the period of the real note), so they swell and wobble with it.

The mix has its own equaliser. After a first mix, `--stem "<work>/mix/vocal/stems/NN Lead Vocal.wav"` measures the lead as it
sits THERE and corrects for the mix chain too; the correction is still made on --lead. Run it again on the next mix: the
printed curve should be within 1-2 dB of zero.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mix"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings; warnings.filterwarnings("ignore", message="pkg_resources")
import numpy as np
import common as C
import mixlib as M
import vocal_lib as V

SR, WR = 48000, 24000
HZ = 90 * 2 ** (np.arange(0, 26) / 4)            # quarter-octave centres of the tone curve, 90 Hz - 6.9 kHz
TOP = int(np.searchsorted(HZ, 1050))             # corrected up to about 1 kHz; the curve is back at 0 above it
UP, DOWN = 9.0, -8.0
HOLLOW = -9.0                                    # dB, odd minus even partials: below this a note gets its odd ones back
FILL = ((1, -5.0), (3, -8.0), (5, -11.0))        # (partial, level against the 2nd, dB)


def frames(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """every 20 ms of singing -> (time s, f0 Hz, {quarter octave: [levels of the harmonics in it, dB against 1-3 kHz]})"""
    import pyworld as pw, soxr
    m = soxr.resample(np.asarray(x, np.float64), SR, WR); W = 1920; w = np.hanning(W)
    f, t = pw.dio(m, WR, f0_floor=70, f0_ceil=900, frame_period=20.0); f = pw.stonemask(m, f, t, WR)
    e = np.array([np.mean(m[max(0, int(q * WR) - W // 2):int(q * WR) + W // 2] ** 2) for q in t])
    ok = f > 0
    if ok.sum() < 5: return np.zeros(0), np.zeros(0), []
    ok &= e > np.percentile(e[ok], 35); T, F, H = [], [], []
    for j in np.nonzero(ok)[0]:
        c = int(t[j] * WR); s = m[max(0, c - W // 2):c + W // 2]
        if len(s) < W: continue
        P = 20 * np.log10(np.abs(np.fft.rfft(s * w, 9600)) + 1e-9); k = np.arange(1, int(7500 / f[j])); hz = k * f[j]
        a = np.array([P[int(q * .97 / 2.5):int(q * 1.03 / 2.5) + 1].max() for q in hz]); ref = a[(hz > 1000) & (hz < 3000)]
        if len(ref) < 2: continue
        a = a - 10 * np.log10(np.mean(10 ** (ref / 10))); d = {}
        for i, v in zip(np.round(np.log2(hz / 90) * 4).astype(int), a): d.setdefault(int(i), []).append(v)
        T.append(t[j]); F.append(f[j]); H.append(d)
    return np.array(T), np.array(F), H


def curve(fr, keep=None) -> np.ndarray:
    """the mean tone curve (dB per quarter octave) of the kept frames; nan where fewer than 15 harmonics fell"""
    H = fr[2] if keep is None else [h for h, k in zip(fr[2], keep) if k]
    v = [[q for h in H if i in h for q in h[i]] for i in range(len(HZ))]
    return np.array([np.mean(q) if len(q) >= 15 else np.nan for q in v])


def correction(now: np.ndarray, target: np.ndarray, amount: float) -> np.ndarray | None:
    d = (target - now)[:TOP + 1]; i = np.nonzero(np.isfinite(d))[0]
    if len(i) < 3: return None
    d = np.interp(np.arange(TOP + 1), i, d[i]); d[:i[0]] = d[i[0]] * .5 ** np.arange(i[0], 0, -1)      # nothing sung that low: no boost there
    d = np.convolve(np.pad(d, 1, mode="edge"), [.25, .5, .25], "valid") * amount; d[-1] *= .5
    return np.clip(d, DOWN, UP)


def apply_curve(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    from scipy.signal import fftconvolve
    n = 8192; f = np.fft.rfftfreq(n, 1 / SR); hz = np.concatenate([[HZ[0] / 1.2], HZ[:TOP + 1], [HZ[TOP] * 1.25]])
    h = np.interp(np.log2(np.maximum(f, 1)), np.log2(hz), np.concatenate([[0], c, [0]]))
    return fftconvolve(x, np.fft.fftshift(np.fft.irfft(10 ** (h / 20), n)) * np.hanning(n), "same")


def note_state(x: np.ndarray, n: dict) -> tuple[float, float] | None:
    """(Hz the note is really sung at, odd minus even partials in dB), None if it isn't held near its written pitch"""
    import pyworld as pw, soxr
    a, b = n["t"] + .2 * min(n["d"], .8), n["t"] + .9 * n["d"]; z = x[max(0, int((a - .1) * SR)):int((b + .1) * SR)]
    if b - a < .08 or len(z) < SR // 8 or np.abs(z).max() < 1e-4: return None
    m = soxr.resample(z.astype(np.float64), SR, WR); f, t = pw.dio(m, WR, f0_floor=70, f0_ceil=900, frame_period=5.0); f = pw.stonemask(m, f, t, WR)
    c = 69 + 12 * np.log2(np.maximum(f, 1) / 440); ok = (f > 0) & (np.abs(c - n["midi"]) < 1)
    if ok.mean() < .4: return None
    f0 = float(np.median(f[ok])); s = z[int(.1 * SR):-int(.1 * SR)]; W = np.abs(np.fft.rfft(s * np.hanning(len(s)), max(len(s), SR))); r = SR / max(len(s), SR)
    pk = lambda h: 20 * np.log10(W[int(f0 * h * .975 / r):int(f0 * h * 1.025 / r) + 2].max() + 1e-9)
    return f0, float(max(pk(1), pk(3)) - max(pk(2), pk(4)))


def fill(x: np.ndarray, n: dict, f0: float) -> bool:
    """add the missing odd partials of one note in place, driven by its 2nd partial"""
    from scipy.signal import butter, hilbert, sosfiltfilt
    i, j = max(0, int((n["t"] - .2) * SR)), min(len(x), int((n["t"] + n["d"] + .27) * SR)); z = x[i:j]
    band = lambda h, w: hilbert(sosfiltfilt(butter(3, [h * f0 * 2 ** -w, h * f0 * 2 ** w], "bandpass", fs=SR, output="sos"), z))
    h2 = band(2, .2); k = np.hanning(int(.015 * SR)); a = np.convolve(np.abs(h2), k / k.sum(), "same")
    ph = np.convolve(np.pad(np.unwrap(np.angle(h2)), 480, mode="edge"), np.ones(961) / 961, "valid")[:len(z)]
    hz = np.gradient(ph) * SR / 2 / np.pi; w = ((np.abs(12 * np.log2(np.maximum(hz, 1) / (2 * f0))) < 1.6) & (a > a.max() * .05)).astype(float)
    e = int(.09 * SR); w[:e] = 0; w[-e:] = 0; k = np.hanning(int(.05 * SR)); w = np.convolve(w, k / k.sum(), "same") ** 2; m = w > .5
    if m.sum() < .1 * SR: return False
    ref = np.sqrt(np.mean(a[m] ** 2)); add = np.zeros(len(z))
    for h, db in FILL:
        q = band(h, .15 if h < 4 else .1)[m]; need = np.sqrt(max(0.0, 10 ** (db / 10) - np.mean(np.abs(q) ** 2) / ref ** 2))
        add += need * a * np.cos(ph * h / 2 + np.angle(np.mean(q * np.exp(-1j * ph[m] * h / 2))))      # in the phase of what is left of it
    x[i:j] += add * w; return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work"); ap.add_argument("--lead", default="vocal/lead_user.wav"); ap.add_argument("--out", default="vocal/lead_body.wav")
    ap.add_argument("--source", help="the sung take before the conversion"); ap.add_argument("--reference", help="the person's own recording")
    ap.add_argument("--stem", help="the lead stem of a finished mix: correct for the mix's equaliser too")
    ap.add_argument("--amount", type=float, default=1.0, help="0-1.2, how much of the tone correction (default 1)")
    ap.add_argument("--measure", action="store_true", help="print only")
    a = ap.parse_args(); work = C.work_dir(a.work); lead, out = C.in_work(work, a.lead), C.in_work(work, a.out)
    R = C.read_json(work / "vocal/voice_report.json") if (work / "vocal/voice_report.json").exists() else {}
    src = C.in_work(work, a.source or R.get("source") or "vocal/lead_comp.wav"); ref = a.reference or R.get("reference")
    for p, w in ((lead, "--lead"), (src, "--source")):
        if not p.exists(): sys.exit(f"{w}: {p} does not exist")
    if lead.resolve() == out.resolve(): sys.exit("--lead and --out are the same file: the curve would add up run after run")
    rd = lambda p: C.read_audio(p, SR)[0].mean(1).astype(np.float64)
    x = rd(lead); secs = M.sections(C.load_form(work), end_s=len(x) / SR); spans = V.sung_spans(work, secs)
    L, Q = frames(rd(C.in_work(work, a.stem)) if a.stem else x), frames(rd(src)); P = None
    rp = next((p for p in (C.in_work(work, ref), work / "vocal" / ref) if p.exists()), None) if ref else None      # the report names it inside vocal/
    if rp: P = curve(frames(rd(rp)))
    else: print("no recording of the person found: the sung take alone is the target")
    roles = {}
    for t0, t1, s in spans: roles.setdefault(s["role"] or s["name"], []).append((t0, t1))
    inside = lambda t, S: np.any([(t >= u) & (t < v) for u, v in S], axis=0) if len(t) else np.zeros(0, bool)
    y, tot, rep = np.zeros(len(x)), np.zeros(len(x)), {}; show = [i for i in range(4, TOP + 1)]
    print("tone against 1-3 kHz, dB      Hz " + " ".join(f"{HZ[i]:5.0f}" for i in show)); line = lambda n, c: print(f"  {n:32s} " + " ".join("    ." if not np.isfinite(c[i]) else f"{c[i]:5.1f}" for i in show))
    for role, S in roles.items():
        now, sung = curve(L, inside(L[0], S)), curve(Q, inside(Q[0], S)); both = np.array([sung, P if P is not None else sung])
        n = np.isfinite(both).sum(0); target = np.where(n > 0, np.nansum(both, 0) / np.maximum(n, 1), np.nan); c = correction(now, target, a.amount)
        line(f"{role}: now", now); line("  target", target)
        if c is None: print("  too little singing to measure: left alone"); continue
        line("  correction", np.concatenate([c, np.full(len(HZ), np.nan)])); rep[role] = {f"{HZ[i]:.0f}": round(float(v), 1) for i, v in enumerate(c)}
        if a.measure: continue
        m = np.zeros(len(x))
        for u, v in S: m[max(0, int(u * SR)):int(v * SR)] = 1
        k = np.hanning(int(.06 * SR)); from scipy.signal import fftconvolve
        m = np.minimum(fftconvolve(m, k / k.sum(), "same").clip(0, 1), 1 - tot); tot += m; y += apply_curve(x, c) * m
    y = x.copy() if a.measure else y + x * (1 - tot); done = []
    for n in V.lead_notes(work):
        s = note_state(y, n)
        if s and s[1] < HOLLOW and (a.measure or fill(y, n, s[0])): done.append({"t": round(n["t"], 2), "syl": n["syl"], "odd_minus_even_db": round(s[1], 1)})
    print(f"hollow notes {'found' if a.measure else 'filled'}: {len(done)}" + (": " + ", ".join(f"{d['t']} s ({d['odd_minus_even_db']:.0f} dB)" for d in done[:12]) + (" ..." if len(done) > 12 else "") if done else ""))
    if a.measure: return
    y *= min(1.0, .98 / (np.abs(y).max() + 1e-9)); clicks = V.write_vocal(out, y, SR)
    C.write_json(work / "reports" / f"body_{lead.stem}.json", {"lead": str(lead), "source": str(src), "reference": ref, "stem": a.stem, "amount": a.amount, "curves_db": rep, "filled": done, "clicks_repaired_s": clicks})
    C.log(work, f"body.py {lead.name} -> {out.name}: {len(done)} hollow notes filled"); print("wrote", out)


if __name__ == "__main__":
    main()
