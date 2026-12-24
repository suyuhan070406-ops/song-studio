"""Score-informed pitch correction for a sung lead: pull each note's centre onto the written pitch, keep the
singer's movement (scoops, vibrato, falls), and do it with a formant-preserving pitch shifter so the voice
does not turn robotic.

    python scripts/vocal/tune.py <work> [--lead vocal/lead_user.wav] [--out vocal/lead_tuned.wav]
                                        [--strength 0.9] [--keep-cents 6] [--max-cents 300]
    python scripts/vocal/tune.py <work> --report-only [--lead FILE]       # measure, change nothing

Reads  the lead (default vocal/lead_user.wav, else vocal/lead.wav), score/tracks.json (the lead_vocal notes),
       score/form.json
Writes the tuned lead (default: the input name + "_tuned"), reports/tune_<name>.json (every note: written pitch,
       sung centre before and after, correction), and a short table on screen

How it works
- f0 with WORLD's harvest (robust on converted voices); the vocal's overall timing offset against the score
  is found first, so every written note is matched with what was actually sung.
- Each note's centre = median pitch of the middle of its voiced part (the scoop in and the fall out are left
  out). Octaves are folded: a pitch tracker can read a thin voice an octave off, and a note sung an octave
  off is a choice, not a tuning error.
- Correction per note:
    |off| <= keep-cents        nothing (a few cents off is what a real singer sounds like)
    |off| <= 100 c             strength x off (default 90%: in tune, still human)
    100 c < |off| <= max-cents the whole way (a wrong note), only if the note is held steadily
    beyond, or unsteady        left alone and listed under "check by ear"
- Every corrected note is shifted by one constant amount (Rubber Band, formants preserved) and spliced into
  the original where the two waves line up; everything else is left as recorded. A single pass with a time-varying curve was used
  before and left dozens of small clicks, one near most changes of the curve.
- Vibrato is left alone on purpose. Narrowing it through the shifter was tried and made the pitch worse. If the
  vibrato is too deep, re-sing with a calmer guide (scripts/vocal/guide.py) instead.
- Folding octaves hides two real faults, so they are listed separately in the report: notes sung a whole octave
  off ("octave_off") and written notes with no sound at all ("silent"). Fix those by taking the word from another
  take, not with a pitch shifter.
Why: an AI-sung or voice-converted lead lands most notes but leaves some 20-60 cents flat or sharp; those are
what people hear as "out of tune", much more than vibrato.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C

FP = 5.0             # f0 frame period, ms


def lead_notes(work: Path) -> list[tuple[float, float, int, str]]:
    """(start_s, end_s, midi, syllable) of the lead vocal notes"""
    form = C.read_json(work / "score" / "form.json")
    beat_s = 60.0 / float(form["bpm"])
    tr = next((t for t in C.load_tracks(work)["tracks"] if t.get("role") == "lead_vocal"), None)
    if tr is None: sys.exit("score/tracks.json has no lead_vocal part")
    return [(e[0] * beat_s, (e[0] + e[1]) * beat_s, int(e[2]), e[4] if len(e) > 4 else "") for e in tr["events"]]


def f0_track(y: np.ndarray, sr: int) -> np.ndarray:
    """f0 in Hz per FP ms (0 = unvoiced), WORLD harvest on a 16 kHz mono copy"""
    import pyworld as pw, soxr
    x = y.mean(1) if y.ndim > 1 else y
    x16 = soxr.resample(x.astype(np.float64), sr, 16000)
    f0, _ = pw.harvest(x16, 16000, f0_floor=70.0, f0_ceil=1100.0, frame_period=FP)
    return f0


def cents(f):
    return 1200 * np.log2(np.maximum(f, 1e-6) / 440.0) + 6900      # MIDI note x 100


def global_lag(f0: np.ndarray, notes) -> float:
    """seconds to add to the score times so they line up with what was sung"""
    n = len(f0); act = np.zeros(n)
    for t0, t1, m, _ in notes:
        act[int(t0 * 1000 / FP):min(n, int(t1 * 1000 / FP))] = 1
    v = (f0 > 0).astype(float)
    best, lag = -1, 0
    for k in range(-40, 41):                          # +-200 ms
        s = np.dot(np.roll(act, k), v)
        if s > best: best, lag = s, k
    return lag * FP / 1000


def analyse(f0: np.ndarray, notes, lag: float) -> list[dict]:
    out = []
    c = cents(f0)
    for i, (t0, t1, m, syl) in enumerate(notes):
        a, b = int((t0 + lag - 0.04) * 1000 / FP), int((t1 + lag) * 1000 / FP)
        a, b = max(0, a), min(len(f0), b)
        idx = np.nonzero(f0[a:b] > 0)[0] + a
        rec = {"i": i, "syl": syl, "t0": round(t0 + lag, 3), "t1": round(t1 + lag, 3), "midi": m, "voiced_ms": len(idx) * FP}
        if len(idx) < 6:
            out.append({**rec, "status": "too short / unvoiced"}); continue
        lo, hi = idx[int(len(idx) * .25)], idx[max(int(len(idx) * .85) - 1, int(len(idx) * .25))]
        mid = c[lo:hi + 1][f0[lo:hi + 1] > 0]
        if len(mid) < 4: mid = c[idx]
        off = float(np.median(mid) - 100 * m)
        raw = off
        off = ((off + 600) % 1200) - 600                               # fold octaves
        iqr = float(np.subtract(*np.percentile(mid, [75, 25])))
        # vibrato depth: only the held middle of the note (transitions from the previous note would read as "wobble")
        vib = float(np.percentile(np.abs(mid - np.convolve(np.pad(mid, 18, mode="edge"), np.ones(37) / 37, "valid")), 90)) if len(mid) > 30 else 0.0
        out.append({**rec, "v0": int(idx[0]), "v1": int(idx[-1]), "m0": int(lo), "m1": int(hi), "off_cents": round(off, 1), "octave_off": bool(abs(raw - off) > 600), "iqr_cents": round(iqr, 1),
                    "vibrato_cents": round(vib, 1), "status": "ok"})
    return out


def plan(rows, strength: float, keep: float, max_c: float) -> None:
    for r in rows:
        if r["status"] != "ok": r["shift_cents"] = 0.0; continue
        o = r["off_cents"]
        if abs(o) <= keep: s = 0.0
        elif abs(o) <= 100: s = -strength * o
        elif abs(o) <= max_c and r["iqr_cents"] < 80: s = -o; r["status"] = "wrong note, corrected"
        else: s = 0.0; r["status"] = "check by ear (far off or unsteady)"
        r["shift_cents"] = round(s, 1)


def apply(y: np.ndarray, sr: int, rows, fade_ms=24.0, slide_ms=5.0, context_s=0.35) -> np.ndarray:
    """Shift every corrected note by ONE constant amount and splice it into the untouched recording.
    Feeding Rubber Band one time-varying pitch curve instead leaves a small click at almost every change of the
    curve. At each splice the incoming side slides by up to slide_ms to where its wave lines up best with the
    outgoing side: a plain crossfade of two out-of-phase copies dips the level by 3-6 dB at many note edges."""
    from pedalboard import time_stretch
    x = (y if y.ndim > 1 else y[:, None]).astype(np.float32)
    n = len(x); hop = FP * sr / 1000; F = int(fade_ms * sr / 2000); lag = int(slide_ms * sr / 1000); pad = int(context_s * sr)
    segs, pos = [], 0
    for row in sorted((r for r in rows if r.get("shift_cents") and "v0" in r), key=lambda r: r["v0"]):
        a, b = max(int(row["v0"] * hop), pos), min(n, int((row["v1"] + 1) * hop))
        if b - a < 4 * F: continue                                  # too short to splice cleanly
        if 0 < a - pos < 4 * F: a = pos                             # no room for a splice in the gap: join the notes
        if a > pos: segs.append((pos, a, None))
        segs.append((a, b, float(row["shift_cents"]))); pos = b
    if n - pos < 4 * F and segs: segs[-1] = (segs[-1][0], n, segs[-1][2])
    elif pos < n: segs.append((pos, n, None))

    def source(a, b, cents_):
        if cents_ is None: return x, 0
        c0, c1 = max(0, a - pad), min(n, b + pad)
        z = time_stretch(x[c0:c1].T.copy(), float(sr), stretch_factor=1.0, pitch_shift_in_semitones=cents_ / 100.0, high_quality=True,
                         transient_mode="smooth", preserve_formants=True).T
        z = z[:c1 - c0] if len(z) >= c1 - c0 else np.pad(z, ((0, c1 - c0 - len(z)), (0, 0)))
        g = np.sqrt(np.mean(x[a:b].astype(np.float64) ** 2) / (np.mean(z[a - c0:b - c0].astype(np.float64) ** 2) + 1e-20))
        return z * np.float32(min(g, 2.0)), c0

    out = np.zeros_like(x); tail = None
    w = ((1 - np.cos(np.linspace(0, np.pi, 2 * F))) / 2).astype(np.float32)[:, None]
    for a, b, cents_ in segs:
        z, c0 = source(a, b, cents_)
        get = lambda i, k, l: z[np.clip(np.arange(i, k) - c0 + l, 0, len(z) - 1)]
        best_l, st = 0, a
        if tail is not None:
            t = tail.mean(1); best = -9.0
            for l in range(-lag, lag + 1, 2):
                u = get(a - F, a + F, l).mean(1)
                v = float(np.dot(u, t) / np.sqrt(np.dot(u, u) * np.dot(t, t) + 1e-9)) - abs(l) * 1e-5
                if v > best: best, best_l = v, l
            out[a - F:a + F] = tail * (1 - w) + get(a - F, a + F, best_l) * w; st = a + F
        end = b - F if b < n else n
        out[st:end] = get(st, end, best_l)
        tail = get(b - F, b + F, best_l) if b < n else None
    return out if y.ndim > 1 else out[:, 0]


def click_count(y: np.ndarray) -> int:
    """sudden jumps that stand far above their surroundings (a digital click, not a consonant)"""
    m = y.mean(1) if y.ndim > 1 else y
    d = np.abs(np.diff(m, 2)); k = 192; n = len(d) // k
    if n < 20: return 0
    mx = d[:n * k].reshape(n, k).max(1); med = np.array([np.median(mx[max(0, i - 10):i + 10]) for i in range(n)])
    return int(((mx > 8 * med) & (mx > 2e-3)).sum())


def summary(rows) -> dict:
    ok = [r for r in rows if "off_cents" in r]
    offs = np.abs([r["off_cents"] for r in ok]) if ok else np.array([0.0])
    return {"notes": len(rows), "measured": len(ok), "median_abs_cents": round(float(np.median(offs)), 1),
            "within_10c": round(float(np.mean(offs <= 10)), 3), "within_20c": round(float(np.mean(offs <= 20)), 3),
            "within_35c": round(float(np.mean(offs <= 35)), 3), "worst_cents": round(float(offs.max()), 1),
            "vibrato_p90_cents_median": round(float(np.median([r["vibrato_cents"] for r in ok])) if ok else 0.0, 1)}


def tune_file(work: Path, lead: Path, out: Path | None, strength=0.9, keep=6.0, max_c=300.0,
              report_only=False, notes=None) -> dict:
    y, sr = C.read_audio(lead)
    notes = notes or lead_notes(work)
    f0 = f0_track(y, sr)
    lag = global_lag(f0, notes)
    rows = analyse(f0, notes, lag)
    plan(rows, strength, keep, max_c)
    rep = {"lead": str(lead), "lag_ms": round(lag * 1000, 1), "settings": {"strength": strength, "keep_cents": keep,
           "max_cents": max_c}, "before": summary(rows), "clicks_before": click_count(y)}
    if not report_only:
        z = apply(y, sr, rows)
        C.write_audio(out, z, sr)
        rows2 = analyse(f0_track(z, sr), notes, lag)
        for r, r2 in zip(rows, rows2):
            if "off_cents" in r2: r["after_cents"] = r2["off_cents"]
        rep["after"] = summary([{**r2} for r2 in rows2])
        rep["out"] = str(out); rep["clicks_after"] = click_count(z)
        rep["corrected_notes"] = sum(1 for r in rows if r.get("shift_cents"))
    rep["check_by_ear"] = [f"{r['t0']:.2f}s \"{r['syl']}\" {r.get('off_cents')} c" for r in rows if r["status"].startswith("check")]
    rep["octave_off"] = [f"{r['t0']:.2f}s \"{r['syl']}\"" for r in rows if r.get("octave_off")]
    rep["silent"] = [f"{r['t0']:.2f}s \"{r['syl']}\"" for r in rows if r["status"].startswith("too short")]
    rep["notes"] = rows
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work"); ap.add_argument("--lead"); ap.add_argument("--out")
    ap.add_argument("--strength", type=float, default=0.9); ap.add_argument("--keep-cents", type=float, default=6.0)
    ap.add_argument("--max-cents", type=float, default=300.0)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    work = C.work_dir(a.work)
    lead = C.in_work(work, a.lead) if a.lead else next((p for p in (work / "vocal" / "lead_user.wav", work / "vocal" / "lead.wav") if p.exists()), None)
    if not lead or not lead.exists(): sys.exit("no lead vocal: give --lead or make vocal/lead.wav")
    out = C.in_work(work, a.out) if a.out else lead.with_name(lead.stem + "_tuned.wav")
    rep = tune_file(work, lead, out, a.strength, a.keep_cents, a.max_cents, a.report_only)
    C.write_json(work / "reports" / f"tune_{lead.stem}.json", rep)
    b = rep["before"]
    print(f"{lead.name}: {b['measured']}/{b['notes']} notes measured, timing offset {rep['lag_ms']:+.0f} ms")
    print(f"  before: median {b['median_abs_cents']} c off, within 10/20/35 c: {b['within_10c']:.0%} / {b['within_20c']:.0%} / {b['within_35c']:.0%}, worst {b['worst_cents']} c, vibrato ~{b['vibrato_p90_cents_median']} c")
    if "after" in rep:
        f = rep["after"]
        print(f"  after:  median {f['median_abs_cents']} c off, within 10/20/35 c: {f['within_10c']:.0%} / {f['within_20c']:.0%} / {f['within_35c']:.0%}, worst {f['worst_cents']} c, vibrato ~{f['vibrato_p90_cents_median']} c")
        print(f"  {rep['corrected_notes']} notes corrected -> {out}   (clicks: {rep['clicks_before']} before, {rep['clicks_after']} after)")
    for x in rep["check_by_ear"][:12]: print("  check by ear:", x)
    if rep["octave_off"]: print("  read an octave off (listen; take the word from another take if it is real):", ", ".join(rep["octave_off"][:12]))
    if rep["silent"]: print("  written but not heard:", ", ".join(rep["silent"][:12]))
    C.log(work, f"tune.py {lead.name}: median off {b['median_abs_cents']} c" + (f" -> {rep['after']['median_abs_cents']} c ({rep['corrected_notes']} notes)" if "after" in rep else " (report only)"))


if __name__ == "__main__":
    main()
