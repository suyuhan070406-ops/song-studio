"""Are verse and chorus sung in two manners, and do the notes change where a person changes them?

    python scripts/check/manner.py <work> lead.wav [other.wav ..]        (voices alone, song-aligned; files relative to <work> or absolute)

Listeners say "verse and chorus are sung the same way" or "the way it moves between notes is odd". Both can be read from the voice alone.
Per section, on the clearly sung frames only:
  bright   1-5 kHz against 0.2-1 kHz, dB. A voice that opens up gets brighter; a volume or EQ change alone does not make a second manner
  ring     2.4-3.6 kHz against 0.2-1 kHz, dB: the part of brightness that comes from singing out, less from the vowel
  full     the fundamental against the second partial, dB: a loose throat has a strong one, a pressed or squeezed one a weak one. It depends on the notes
           and vowels, so compare two takes of the SAME section, never two sections
  edge     the strongest partial between 2 and 4 kHz against the fundamental, dB; compare in the same way. "Squeezed" = full lower and edge higher than in a take that is liked
  vib      swing of 4-7 Hz on notes over 0.9 s, +- cents
  held     share of the written length that is sung
  die      level at the end of long notes against their start, dB
  slid     share of note changes whose new vowel starts on the wrong pitch (over 50 cents off for 30 ms or more in its first 160 ms), %
  reached  when a new pitch is reached, ms after the beat;  took  how long the change took;  spread  how much those lengths differ, %
Reading it: words and note lengths alone make a chorus a little brighter and fuller. Two manners show in at least two of: ring +2.5 dB, bright +4 dB,
full +6 dB, vibrato +5 cents, sung share +12 %, long notes ending 2.5 dB stronger. A chorus sung loosely scores lower on bright and ring than a pushed one
(its strong fundamental lies in the 0.2-1 kHz they are measured against) and higher on full: that is wanted. A lead that a listener called "the same way" had none of them (ring +1.5, bright +2.9, vibrato 0, share +8, ends +1.8). When more than a third of the notes are slid into,
in every section alike, listeners call the note changes odd: a change of 1-2 semitones that takes 150 ms is a slide to the ear (threshold about 0.16 / T^2 semitones per second).
Writes reports/manner_<file>.json"""
from __future__ import annotations
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vocal"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import common as C
import vocal_lib as V

R = 16000


def sung(m):
    """m: 16 kHz mono. (t, midi, level dB) every 5 ms; midi is nan where nothing is clearly sung (periodicity and level gates: consonants drop out)"""
    import pyworld as pw
    m = np.ascontiguousarray(m, dtype=np.float64); f, t = pw.harvest(m, R, f0_floor=65, f0_ceil=1100, frame_period=5.); f = pw.stonemask(m, f, t, R); per = np.zeros(len(f)); lv = np.full(len(f), -120.); g = np.arange(len(m))
    for k in range(len(f)):
        c = int(t[k] * R); q = m[max(0, c - 200):c + 200]; lv[k] = 10 * np.log10(np.mean(q ** 2) + 1e-12) if len(q) else -120
        if f[k] > 0:
            T = R / f[k]; w = int(max(160, 1.5 * T)); u = c - w // 2 - int(T / 2)
            if u > 0 and u + w + T + 2 < len(m): p, q = m[u:u + w], np.interp(np.arange(w) + u + T, g, m); per[k] = np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q) + 1e-9)
    ref = np.percentile(lv, 88); ok = (f > 0) & (per > .8) & (lv > max(ref - 26, -70)); return t, np.where(ok, 69 + 12 * np.log2(np.maximum(f, 1) / 440), np.nan), lv - ref


def track(path, a, b):
    """sung() between two song times of a file, with the samples"""
    import soundfile as sf, soxr
    i = sf.info(path); s0 = max(0, int(a * i.samplerate)); x, sr = sf.read(path, start=s0, frames=int((b - a) * i.samplerate), always_2d=True)
    if len(x) < sr // 5: return None
    m = np.ascontiguousarray(soxr.resample(x.mean(1), sr, R)); t, md, lv = sung(m); return t + s0 / i.samplerate, md, lv, m


def line(job):
    """what one lyric line shows. job = (path, [(t, d, midi), ..])"""
    from scipy.signal import butter, sosfiltfilt
    path, ns = job; a = max(0, ns[0][0] - .3); r = track(path, a, ns[-1][0] + ns[-1][1] + .3); o = dict(bright=[], ring=[], full=[], edge=[], vib=[], held=[], die=[], mv=[], slid=[])
    if r is None or np.isfinite(r[1]).sum() < 20: return o
    t, md, lv, m = r; F = np.fft.rfftfreq(1024, 1 / R)
    for k in range(3, len(t) - 4, 3):
        c = int((t[k] - t[0]) * R)
        if not (np.isfinite(md[k - 3:k + 4]).all() and lv[k] > -14 and 512 <= c < len(m) - 512): continue
        P = np.abs(np.fft.rfft(m[c - 512:c + 512] * np.hanning(1024))) ** 2; low = P[(F >= 200) & (F < 1000)].sum() + 1e-15; o["bright"].append(10 * np.log10((P[(F >= 1000) & (F < 5000)].sum() + 1e-15) / low)); o["ring"].append(10 * np.log10((P[(F >= 2400) & (F < 3600)].sum() + 1e-15) / low))
        q = [P[max(0, int((h - .25) * f0 / F[1])):int((h + .25) * f0 / F[1]) + 1].sum() + 1e-15 for h in range(1, int(4200 / f0) + 1)] if (f0 := 440 * 2 ** ((md[k] - 69) / 12)) else []
        hi = [x for h, x in enumerate(q, 1) if 1900 < h * f0 < 4100]
        if len(q) > 1 and hi: o["full"].append(10 * np.log10(q[0] / q[1])); o["edge"].append(10 * np.log10(max(hi) / q[0]))
    for n, (u, d, p) in enumerate(ns):
        v = u + d; w = (t >= u) & (t < v); o["held"].append((d, min(1., float(np.isfinite(md[w]).sum() * .005 / d))))
        if d > .9:
            q = md[(t > u + .12) & (t < v - .05)]; g = np.isfinite(q)
            if g.sum() > 120: q = np.interp(np.arange(len(q)), np.flatnonzero(g), q[g]); y = sosfiltfilt(butter(2, [4, 7.2], "bandpass", fs=200, output="sos"), q - np.median(q))[len(q) // 3:]; o["vib"].append(float(np.percentile(np.abs(y), 88) * 100))
            q = lv[(t > u + .08) & (t < v - .02) & np.isfinite(md)]; h = len(q) // 5
            if h > 11: o["die"].append(float(q[-h:].mean() - q[h // 2:h // 2 + h].mean()))
        if n and p != ns[n - 1][2]:
            w = (t >= u) & (t < u + min(.16, .6 * d)) & np.isfinite(md) & (lv > -20)
            if w.sum() >= 8: o["slid"].append(bool((np.abs(md[w] - p) > .5).sum() >= 6))
            p0 = ns[n - 1][2]; w = (t > u - .18) & (t < min(u + .26, v)); q = (md[w] - p0) / (p - p0); tt = (t[w] - u) * 1000; g = np.isfinite(q)
            if g.sum() < 30 or q[g][-8:].mean() < .6: continue
            ok = np.where(g, np.abs(q - 1) * abs(p - p0) < .3, False); at = next((tt[k] for k in range(len(ok) - 8) if ok[k:k + 8].all()), None)
            low = [x for x, y in zip(tt, q) if np.isfinite(y) and y < .15 and (at is None or x < at)]
            if at is not None and low: o["mv"].append((float(at), float(at - low[-1])))
    return o


def summary(rows):
    j = lambda k: sum((r[k] for r in rows), []); md = lambda z: round(float(np.median(z)), 1) if len(z) else None; mv = np.array(j("mv")); he = j("held")
    return dict(bright=md(j("bright")), ring=md(j("ring")), full=md(j("full")), edge=md(j("edge")), vib=md(j("vib")), held=round(100 * float(np.average([h for _, h in he], weights=[d for d, _ in he]))) if he else None, die=md(j("die")), slid=round(100 * float(np.mean(j("slid")))) if j("slid") else None,
                reached=md(mv[:, 0]) if len(mv) else None, took=md(mv[:, 1]) if len(mv) else None, spread=round(float(100 * mv[:, 1].std() / mv[:, 1].mean())) if len(mv) > 5 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("work"); ap.add_argument("voices", nargs="+"); a = ap.parse_args(); work = C.work_dir(a.work); form = C.load_form(work); notes = V.lead_notes(work); lines = []
    if not notes: sys.exit("no lead_vocal notes in score/tracks.json")
    for x in notes: lines.append([x]) if x["first"] or not lines else lines[-1].append(x)
    sec = lambda t: next((s for s in reversed(form.sections) if t >= s["start_s"] - .3), form.sections[0]); names = [sec(l[0]["t"]) for l in lines]; jobs = [[(x["t"], max(x["d"], x["wd"] * .94), x["midi"]) for x in l] for l in lines]
    show = lambda n, o: print(f"  {n:16.16s}" + "".join(f"{'-' if o[k] is None else o[k]:>9}" for k in ("bright", "ring", "full", "edge", "vib", "held", "die", "slid", "reached", "took", "spread")))
    for v in a.voices:
        p = Path(v) if Path(v).is_absolute() else work / v
        with ProcessPoolExecutor(5) as ex: R_ = list(ex.map(line, [(str(p), j) for j in jobs]))
        out = {}; print(f"{p.name}\n  {'':16s}" + "".join(f"{k:>9}" for k in ("bright", "ring", "full", "edge", "vib +-c", "held %", "die dB", "slid %", "reached", "took ms", "spread %")))
        for n in dict.fromkeys(s["name"] for s in names): out[n] = summary([r for r, s in zip(R_, names) if s["name"] == n]); show(n, out[n])
        kind = lambda w: [r for r, s in zip(R_, names) if w in (s.get("role") or s["name"]).lower() and "pre" not in (s.get("role") or s["name"]).lower()]; vs, ch = summary(kind("verse")), summary(kind("chorus"))
        if None not in (vs["bright"], ch["bright"]):
            show("verses", vs); show("choruses", ch); d = {k: (ch[k] or 0) - (vs[k] or 0) for k in ("ring", "bright", "full", "vib", "held", "die")}; far = [f"{k} {v:+.1f}" for k, v in d.items() if v >= dict(ring=2.5, bright=4, full=6, vib=5, held=12, die=2.5)[k]]
            print("  -> verse against chorus: " + (f"two manners ({', '.join(far)})" if len(far) > 1 else f"only a little apart ({far[0]})" if far else "SUNG THE SAME WAY: give them their own guide manner (guide.py --manner)")); out["verdict"] = dict(difference={k: round(v, 1) for k, v in d.items()}, clear=far)
        al = summary(R_)
        if al["slid"] is not None: print(f"  -> {al['slid']} % of the note changes are slid into: " + ("fine" if al["slid"] <= 35 else "TOO MANY: every change sounds bent; the changes belong inside the consonants (guide.py)")); out["all"] = al
        (work / "reports").mkdir(exist_ok=True); (work / "reports" / f"manner_{p.stem}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
