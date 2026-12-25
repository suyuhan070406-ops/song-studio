"""The pitch curve a voice conversion should sing: the take's own pitch movement, checked note by note against the
score BEFORE the voice is made (scripts/vocal/convert_voice.py feeds it to scripts/vocal/vc_engine.py).

    python scripts/vocal/pitch_plan.py <work> [--source vocal/lead.wav] [--track TRACK.npz] [--strength 0.9]
                                              [--loose 0] [--seed 1] [--out vocal/vc/pitch_plan_<source>.npz]

Reads  the take (song-aligned), score/tracks.json (lead_vocal and harmony_vocal notes), score/lyrics.json,
       score/form.json (tempo), and the engine's pitch track of the take (--track; convert_voice.py makes it).
       Without --track, WORLD's harvest alone: a quick CPU preview of the report.
Writes the plan (.npz: t = song time every 10 ms, lead = Hz, 0 = unvoiced, harm = the harmony, own = index of the
       note that owns the frame), the same name .json (every note), reports/pitch_plan_<source>.md (readable);
       with --loose also <plan>_loose_s<seed>.npz, the curve that is sung

Why before and not after: the conversion model sings whatever pitch it is given. A detector that slips an octave
for one note makes the new voice drop an octave there, and repairing finished audio leaves clicks. A curve can be
corrected without a trace.

How:
- The take's timing offset is found first (singers are late), then where the singer really moves from note to
  note: every 10 ms frame belongs to one written note.
- Octave slips are folded back to the written octave, note by note (stray frames one by one). A glide from or to a neighbour more than
  half an octave away is left as sung.
- Each note's centre (median of its middle) is moved by ONE constant shift, --strength of the way to the written
  pitch (default 90%: in tune, still human), so scoops, vibrato and falls stay. Within 6 cents: left alone. More
  than 3 semitones off: set on the written pitch. Neighbouring shifts are joined by a 40 ms ramp.
- At a change of note, readings that lie on neither side (a detector caught in the middle of a jump) are dropped.
- Holes up to 120 ms where the voice sounds are bridged. A note that sounds but has no readable
  pitch gets the written one. A note with no sound is only reported: no pitch curve can bring a word back, take
  it from another take (scripts/vocal/comp.py).
- The harmony is the same curve moved by the written interval, so it moves like the same singer.

--loose (0-1, off by default): the take was sung after a guide, and a converter copies its pitch movement exactly, so a
vibrato that swings like a clock stays one in the new voice. Loosening changes only the movement, after the check above:
- the vibrato inside held notes is scaled down (at 1.0 to 35%); the first and last tenths of a second of a note keep their
  scoop and fall
- a slow drift (7 cents), a small offset per note (6 cents) and a fine unevenness (5 cents) are added, all standard
  deviations at 1.0: no person holds a pitch as still as a curve does
On one full song at 1.0: the wobble inside held notes went from 17 to 7 cents and the whole curve moved by 15 cents
(std), so notes stay in tune. Another --seed is another reading. About 1.0 is the value to try when a vocal sounds
mechanical; tuning it afterwards takes part of it back (run.py keeps tune.py off anything under 20 cents then).
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings; warnings.filterwarnings("ignore", message="pkg_resources")
import numpy as np
import common as C
import vocal_lib as V
from harmony import pair_notes

S, FP = 16000, 0.01                      # analysis rate; frame period, s (the engine's pitch frames)
EDGE_S = 0.12                            # a glide between two notes lives this close to the change
JUMP_S = 0.05                            # a detector's half-way readings of a jump live this close
RAMP = np.hanning(7) / np.hanning(7).sum()                       # joins neighbouring shifts over about 40 ms
VIBRATO, DRIFT, OFFSET, UNEVEN = 0.35, 7.0, 6.0, 5.0             # at --loose 1: share of the vibrato that stays; cents (std)


def to_midi(f): return np.where(f > 0, 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440), np.nan)
def fold(m, p): return m + 12 * np.round((p - m) / 12)           # the octave of m nearest to p


def track_ranges(windows: list[dict], pad: float = 0.3) -> list[tuple[float, float]]:
    """the stretches to track the pitch of: the windows with some air, on the 10 ms grid, overlaps merged"""
    out = []
    for a, b in sorted((max(0.0, round(w["t0"] - pad, 2)), round(w["t1"] + pad, 2)) for w in windows):
        if out and a <= out[-1][1]: out[-1] = (out[-1][0], max(b, out[-1][1]))
        else: out.append((a, b))
    return out


def analyse(y16: np.ndarray, ranges, notes, track: Path | None):
    """per 10 ms frame: pitch in MIDI notes (nan = none) and the level of the voice below 1 kHz in dB (vowels sound
    there, "s" and "t" hardly do, so a hole made by a consonant is not mistaken for a missed pitch)"""
    import pyworld as pw
    from scipy.signal import butter, sosfiltfilt
    n = len(y16) // int(S * FP) + 1
    f_lo = float(np.clip(440 * 2 ** ((min(x["midi"] for x in notes) - 83) / 12), 50, 300))
    f_hi = float(np.clip(440 * 2 ** ((max(x["midi"] for x in notes) - 55) / 12), 400, 1600))
    hv, eng = np.zeros(n), np.zeros(n)
    for a, b in ranges:
        z = y16[int(a * S):int(b * S)].astype(np.float64); i = int(round(a / FP))
        if len(z) < S // 10: continue
        f, _ = pw.harvest(z, S, f0_floor=f_lo, f0_ceil=f_hi, frame_period=1000 * FP); f = f[:n - i]; hv[i:i + len(f)] = f
    if track:
        with np.load(track) as T:
            for k in T.files:
                i = int(round(float(k) / FP)); f = T[k][:n - i]; eng[i:i + len(f)] = f
    lf = sosfiltfilt(butter(4, 1000, "lowpass", fs=S, output="sos"), y16.astype(np.float64))
    p2 = np.concatenate([[0.0], np.cumsum(lf ** 2)]); c = np.arange(n) * int(S * FP)
    lo, hi = np.clip(c - 160, 0, len(lf)), np.clip(c + 160, 0, len(lf))
    en = 10 * np.log10((p2[hi] - p2[lo]) / np.maximum(1, hi - lo) + 1e-12)
    return to_midi(eng), to_midi(hv), en


def find_lag(m: np.ndarray, notes) -> int:
    """frames the singer is late (-100 to +200 ms): where most of the sung pitch sits on the written notes"""
    w = np.full(len(m) + 400, np.nan)
    for x in notes: w[int(round(x["t"] / FP)):int(round((x["t"] + x["d"]) / FP))] = x["midi"]
    best, lag = -1.0, 0
    for k in range(-10, 21):
        p = np.roll(w, k)[:len(m)]
        with np.errstate(invalid="ignore"): s = float((np.abs(fold(m, p) - p) < 1).sum()) * (1 - abs(k) * 1e-4)
        if s > best: best, lag = s, k
    return lag


def starts(m: np.ndarray, notes, lag: float) -> list[float]:
    """when each note really starts: where the pitch crosses from the previous note to this one, else the written
    onset + lag; after a rest, 0.2 s earlier (the scoop and the consonant belong to the note)"""
    out = []
    for i, x in enumerate(notes):
        on = x["t"] + lag; prev = notes[i - 1] if i else None
        if prev is None or x["t"] - prev["t"] - prev["d"] >= 0.25:
            out.append(on - 0.2 if prev is None else max(on - 0.2, prev["t"] + prev["d"] + lag + 0.05)); continue
        p, q = x["midi"], prev["midi"]
        if p != q:
            a, b = max(on - 0.18, prev["t"] + lag + prev["d"] / 2), on + min(0.18, x["d"] / 2)
            w = np.arange(max(0, int(a / FP)), min(len(m), int(b / FP) + 3)); z = m[w]
            with np.errstate(invalid="ignore"): z = np.where((z > min(p, q) - 2) & (z < max(p, q) + 2), z, fold(z, (p + q) / 2))      # between the two notes: as sung
            with np.errstate(invalid="ignore"): new = np.abs(z - p) < np.abs(z - q)
            old = np.isfinite(z) & ~new
            hit = next((w[k] * FP for k in range(1, len(w) - 2) if new[k:k + 3].all() and old[:k].any()), None)
            on = hit if hit is not None else on
        out.append(max(on, out[-1] + 0.03))
    return out


def make_plan(work: Path, src: Path, ranges, track: Path | None = None, strength: float = 0.9, keep: float = 0.06):
    """-> (plan {"t", "lead", "own", "harm" (only with harmony notes)}, one row per note, facts about the take)"""
    L = V.lead_notes(work)
    if not L: sys.exit("score/tracks.json has no lead_vocal notes")
    y = V.load_mono(src, S); eng, hv, en = analyse(y, ranges, L, track)
    n = len(en); t = np.arange(n) * FP
    raw = np.where(np.isfinite(eng), eng, hv) if track else hv
    lag = find_lag(raw, L) * FP; on = starts(raw, L, lag)
    own = np.full(n, -1); fr = lambda s: max(0, int(np.ceil(s / FP - 1e-6)))
    for i, x in enumerate(L):
        own[fr(on[i]):fr(min(on[i + 1] if i + 1 < len(L) else 1e9, x["t"] + x["d"] + lag + 0.4))] = i
    snd = en[(own >= 0) & (en > -90)]; song = float(np.percentile(snd, 85)) if len(snd) else -60.0
    ref = np.full(len(L), song)                                    # "loud" = loud for this line: a verse may be hushed
    for ph in V.phrases(L):
        w = np.isin(own, [x["i"] for x in ph["notes"]])
        if w.any(): ref[[x["i"] for x in ph["notes"]]] = max(float(np.percentile(en[w], 85)), song - 35)
    here = np.where(own >= 0, ref[own], song)                      # how loud "loud" is at each frame
    raw = np.where(en < here - 40, np.nan, raw)                    # detectors read pitches into near-silence
    if track: raw = np.where(~np.isfinite(eng) & (en < here - 25), np.nan, raw)      # harvest fills in only where the voice clearly sounds
    cur, shift, step, rows, mids = raw.copy(), np.zeros(n), np.zeros(n), [], {}
    joined = lambda i, j: 0 <= i and j < len(L) and L[j]["t"] - L[i]["t"] - L[i]["d"] < 0.25        # sung without a rest between them
    for i, x in enumerate(L):
        w = np.where(own == i)[0]; p, d = x["midi"], x["d"]
        row = {"i": i, "line": None, "syl": x["syl"], "t": round(x["t"], 2), "midi": p, "octave": 0, "off_cents": None, "what": "ok"}
        rows.append(row)
        if not len(w): row["what"] = "no room"; continue
        r = raw[w]; c = fold(r, p)
        q = r[(t[w] >= on[i] + 0.06 + 0.15 * d) & (t[w] <= x["t"] + lag + 0.85 * d) & np.isfinite(r)]
        if len(q) >= 4:                                            # one octave per note: a note sung about a tritone off would otherwise
            med = float(np.median(q)); k8 = 12 * np.round((p - med) / 12)      # flip between two octaves from frame to frame, and the converter sings that
            with np.errstate(invalid="ignore"): c = np.where(np.abs(r - med) <= 7, r + k8, c)
        for j, near in ((i - 1, t[w] - on[i] < EDGE_S), (i + 1, on[min(i + 1, len(L) - 1)] - t[w] < EDGE_S)):
            if joined(min(i, j), max(i, j)) and abs(L[j]["midi"] - p) > 6:
                with np.errstate(invalid="ignore"):
                    g = near & (r > min(p, L[j]["midi"]) - 1.5) & (r < max(p, L[j]["midi"]) + 1.5)
                c[g] = r[g]                                        # a real glide from or to a far neighbour
        core = (t[w] >= on[i] + 0.06 + 0.15 * d) & (t[w] <= x["t"] + lag + 0.85 * d)
        if core.sum() < 4: core = (t[w] >= x["t"] + lag) & (t[w] <= x["t"] + lag + d)
        ok = np.isfinite(c); full = en[w][core] if core.any() else en[w]
        if np.median(full) < ref[i] - 30:
            row["what"] = "no sound"; cur[w] = c; continue
        if (ok & core).sum() < 4 and ok.sum() < 6:                 # it sounds, but no detector could read it
            row["what"] = "filled"; cur[w] = np.where(en[w] > ref[i] - 18, float(p), np.nan); continue
        use = ok & core if (ok & core).sum() >= 4 else ok
        off = float(np.median(c[use]) - p); slip = (c - r)[use]
        if np.mean(np.abs(slip) > 6) >= 0.2: row["octave"] = -int(np.sign(np.median(slip[np.abs(slip) > 6])))
        if abs(off) > 3: row["what"] = "set"; step[w] = -off        # no ramp: such a note starts with a jump anyway
        elif abs(off) > keep: shift[w] = -strength * off
        row["off_cents"] = round(100 * off); cur[w] = c; mids[i] = w[use]
    line = {x["i"]: ph["k"] for ph in V.phrases(L) for x in ph["notes"]}
    for r in rows: r["line"] = line[r["i"]]
    k = np.where(own >= 0)[0]                                      # frames between notes hold the nearest note's shift
    held = shift[k[np.clip(np.searchsorted(k, np.arange(n)), 0, len(k) - 1)]] if len(k) else shift
    cur = cur + step + np.convolve(np.pad(np.where(own >= 0, shift, held), 3, mode="edge"), RAMP, "valid")
    for i in range(1, len(L)):
        if joined(i - 1, i):
            w = slice(fr(on[i] - JUMP_S), fr(on[i] + JUMP_S)); p, q = sorted((L[i - 1]["midi"], L[i]["midi"]))
            with np.errstate(invalid="ignore"): cur[w] = np.where((cur[w] < p - 3) | (cur[w] > q + 3), np.nan, cur[w])
            if step[w].any() or rows[i - 1]["octave"] or rows[i]["octave"]: cur[fr(on[i] - 0.03):fr(on[i] + 0.03)] = np.nan      # a repaired note: glide into it
    g = np.where(np.isfinite(cur))[0]
    for u, v in zip(g, g[1:]):                                     # short holes with voice in them
        if 1 < v - u <= 12 and np.median(en[u + 1:v]) > here[u] - 22: cur[u:v] = np.linspace(cur[u], cur[v], v - u + 1)[:-1]
    for i, w in mids.items():                                      # a reading or two of a note may have been dropped at its edge
        v = cur[w][np.isfinite(cur[w])]; rows[i]["after_cents"] = round(100 * (float(np.median(v)) - rows[i]["midi"])) if len(v) else None
    f = np.where(np.isfinite(cur), 440 * 2 ** ((np.nan_to_num(cur) - 69) / 12), 0.0)
    plan = {"t": t, "lead": f.astype(np.float32), "own": own}
    info = {"lag_ms": round(1000 * lag), "detectors": "the engine's (RMVPE) + WORLD harvest" if track else "WORLD harvest only (preview)"}
    H = V.lead_notes(work, "harmony_vocal")
    if H:
        pairs, skipped = pair_notes(H, L); iv = np.full(n, np.nan)
        mid = np.array([x["midi"] for x in L], float)
        for q, (h, l) in enumerate(pairs):                         # the interval changes where the singer changes note
            a = on[l["i"]] if abs(h["t"] - l["t"]) < 1e-3 else h["t"] + lag
            b = h["t"] + h["d"] + lag + 0.4
            if q + 1 < len(pairs):
                h2, l2 = pairs[q + 1]; b = min(b, on[l2["i"]] if abs(h2["t"] - l2["t"]) < 1e-3 else h2["t"] + lag)
            w = np.zeros(n, bool); w[fr(a):fr(b)] = True; w &= own >= 0
            iv[w] = h["midi"] - mid[own[w]]
        has = np.isfinite(iv); k = np.where(has)[0]
        if len(k):
            held = np.where(has, iv, iv[k[np.clip(np.searchsorted(k, np.arange(n)), 0, len(k) - 1)]])
            iv = np.convolve(np.pad(held, 3, mode="edge"), RAMP, "valid")
        plan["harm"] = np.where(has, f * 2 ** (np.nan_to_num(iv) / 12), 0.0).astype(np.float32)
        info["harmony_notes"] = len(H); info["harmony_without_lead"] = [round(h["t"], 2) for h in skipped]
    return plan, rows, info


def loosen(plan: dict, amount: float, seed: int) -> tuple[dict, dict]:
    """the plan with freer movement (see --loose above) -> (new plan, facts). The harmony is moved by the same cents as the
    lead. The random part depends only on the seed, the song's length and the note's number, so correcting one note does not change
    the others."""
    rng = np.random.default_rng(seed); f, own = plan["lead"].astype(np.float64), plan["own"]; n = len(f)
    c = 100 * to_midi(f); win = lambda k: np.hanning(k) / np.hanning(k).sum()
    offs = rng.normal(0, 1, max(0, int(own.max(initial=-1)) + 1)) * OFFSET * amount

    def wander(slower_than_hz, cents):                              # smooth random movement of this size
        q = win(2 * int(0.5 / FP / slower_than_hz) + 3); y = np.convolve(rng.normal(0, 1, n + 2 * len(q)), q, "same")[len(q):-len(q)]
        return y / (y.std() + 1e-12) * cents
    move = np.convolve(np.where(own >= 0, offs[own] if len(offs) else 0.0, 0.0), win(9), "same") + wander(1.6, DRIFT * amount) + wander(14, UNEVEN * amount)
    slow, was, now = win(37), [], []
    for i in range(len(offs)):
        w = np.where((own == i) & np.isfinite(c))[0]
        if len(w) < 40 or w[-1] - w[0] > len(w) + 12: continue       # under 0.4 s, or full of holes: no vibrato to speak of
        z = np.interp(np.arange(w[0], w[-1] + 1), w, c[w]); m = len(z); k = np.arange(m)
        r = z - np.convolve(np.pad(z, 18, mode="reflect", reflect_type="odd"), slow, "valid")      # what moves faster than about 3 Hz
        inside = np.minimum(np.clip((k - 10) / 8, 0, 1), np.clip((m - 9 - k) / 8, 0, 1))
        cut = -(1 - VIBRATO) * amount * inside * r; move[w[0]:w[-1] + 1] += cut
        was.append(r[15:-12].std()); now.append((r + cut)[15:-12].std())
    new = {**plan, **{k: np.where(plan[k] > 0, plan[k] * 2 ** (move / 1200), 0).astype(np.float32) for k in ("lead", "harm") if k in plan}}
    med = lambda v: round(float(np.median(v)), 1) if v else None
    return new, {"amount": amount, "seed": seed, "held_notes": len(was), "wobble_cents": [med(was), med(now)],
                 "moved_cents_std": round(float(move[f > 0].std()), 1) if (f > 0).any() else 0.0}


def report(src_name: str, rows: list[dict], info: dict, strength: float) -> tuple[str, str]:
    """(one-line summary, the readable report)"""
    from librosa import midi_to_note
    at = lambda r: f"line {r['line']}, {r['t']:.2f} s, \"{r['syl']}\" ({midi_to_note(r['midi'], unicode=False)})"
    meas = [r for r in rows if r["off_cents"] is not None]
    med = lambda k: round(float(np.median([abs(r[k]) for r in meas if r[k] is not None] or [0])))
    octv = [r for r in rows if r["octave"]]; put = [r for r in rows if r["what"] in ("set", "filled")]
    gone = [r for r in rows if r["what"] == "no sound"]
    line = (f"{len(rows)} notes, singer {info['lag_ms']:+d} ms, median {med('off_cents')} -> {med('after_cents')} cents off; octave slips "
            f"fixed {len(octv)}, set to the score {len(put)}, no sound {len(gone)}")
    md = [f"# Pitch plan for {src_name}", "", line + ".", "", f"Pitch read by: {info['detectors']}. Correction strength {strength:.0%}.", ""]
    sec = lambda title, rs, f: md.extend([f"## {title} ({len(rs)})", "", *([f"- {f(r)}" for r in rs] or ["none"]), ""])
    sec("Octave slips fixed", octv, lambda r: f"{at(r)}: read an octave {'high' if r['octave'] > 0 else 'low'}")
    sec("Notes set to the score", put, lambda r: at(r) + (": no readable pitch, sings the written one" if r["what"] == "filled" else
                                                         f": was {r['off_cents'] / 100:+.1f} semitones off (check the word: it may be a wrong note)"))
    sec("Notes with no sound", gone, lambda r: at(r) + ": written, but the take is silent here; needs another take (comp.py)")
    if info.get("harmony_notes"):
        sec("Harmony notes with no lead under them (not sung)", info["harmony_without_lead"], lambda s: f"{s:.2f} s")
    return line, "\n".join(md)


def write_plan(work: Path, src: Path, out: Path, ranges, track=None, strength=0.9, loose=0.0, seeds=(1,)) -> tuple[dict, list[dict]]:
    """-> ({seed: (file, plan)}, one row per note). Without loosening every seed sings the same curve."""
    plan, rows, info = make_plan(work, src, ranges, track, strength)
    out.parent.mkdir(parents=True, exist_ok=True); np.savez(out, **plan)
    curves, facts = {s: (out, plan) for s in seeds}, []
    if loose:
        for s in seeds:
            p, r = loosen(plan, loose, s); curves[s] = (out.with_name(f"{out.stem}_loose_s{s}.npz"), p); np.savez(curves[s][0], **p); facts.append(r)
    C.write_json(out.with_suffix(".json"), {"source": src.name, **info, "strength": strength, "loosened": facts, "notes": rows})
    line, md = report(src.name, rows, info, strength)
    say = [f"loosened {r['amount']:g} (seed {r['seed']}): {r['held_notes']} held notes, wobble {r['wobble_cents'][0]} -> {r['wobble_cents'][1]} cents, "
           f"the curve moved by {r['moved_cents_std']} cents (std)" for r in facts]
    rep = C.sub(work, "reports") / f"pitch_plan_{src.stem}.md"; rep.write_text(md + ("\n## Loosened\n\n" + "\n".join(f"- {x}" for x in say) + "\n" if say else ""))
    print("\n  ".join([f"pitch plan: {line}", *say, f"-> {rep.relative_to(work)}"]))
    return curves, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--source", default="vocal/lead.wav", help="the take, song-aligned")
    ap.add_argument("--track", help="the engine's pitch track (.npz) of this take (default: WORLD only)")
    ap.add_argument("--strength", type=float, default=0.9, help="how far each note's centre moves to the written pitch (0-1)")
    ap.add_argument("--loose", type=float, default=0.0, help="0-1: freer, less mechanical pitch movement (try 1.0)")
    ap.add_argument("--seed", type=int, default=1, help="with --loose: another seed = another reading")
    ap.add_argument("--out", help="default vocal/vc/pitch_plan_<source>.npz")
    a = ap.parse_args()
    if not 0 <= a.loose <= 1: ap.error("--loose goes from 0 to 1")
    work = C.work_dir(a.work); src = C.in_work(work, a.source)
    if not src.exists(): sys.exit(f"no {a.source}: run scripts/vocal/sing.py first")
    out = C.in_work(work, a.out) if a.out else work / "vocal" / "vc" / f"pitch_plan_{src.stem}.npz"
    wins = V.line_windows(V.phrases(V.lead_notes(work)), V.load_mono(src, V.SR), V.SR)
    write_plan(work, src, out, track_ranges(wins), C.in_work(work, a.track) if a.track else None, a.strength, a.loose, (a.seed,))


if __name__ == "__main__":
    main()
