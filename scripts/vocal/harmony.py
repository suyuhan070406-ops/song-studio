"""Harmony vocal made from the lead vocal itself: the same voice, singing the written harmony line.

    python scripts/vocal/harmony.py <work> [--lead vocal/lead.wav]

Reads  the lead (default vocal/lead_user.wav if it exists, else vocal/lead.wav; song-aligned, any sample rate),
       <work>/score/tracks.json (the lead_vocal and harmony_vocal tracks), score/form.json
Writes <work>/vocal/harmony.wav (song length, stereo, 48 kHz) and reports/harmony.json (per-note pitch check)

How: WORLD (pyworld harvest / cheaptrick / d4c) analyses the lead wherever the harmony sings. Each note's pitch
is moved by (harmony note - lead note) semitones and resynthesised with the SAME spectral envelope, so the
formants stay where they are (not a chipmunk) and it is the same voice; in a converted lead that means the
user's own timbre. The take's natural pitch movement (scoops, vibrato, drift) is kept, only shifted.

Why the interval changes where the singer really changes note, not on the written beat: a singer moves early or
late and glides. Near each written onset where the lead changes pitch, the f0 track is searched for the move
from the previous to the new lead pitch; where the lead repeats a pitch (no move to find), the written onset
plus the take's median offset is used. Shifting on the written beat instead puts a wrong interval on the end
of one note or the start of the next, which is heard as a sour harmony.

A harmony note under which the lead rests cannot be made from the lead; it is skipped and listed. The
harmony is level-matched to the lead where it sings; the mix sets its final level.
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

SR = 48000
FP = 5.0                    # WORLD frame period, ms
SEARCH_S = 0.18             # look this far either side of a written onset for the real note change
RAMP_MS = 30.0              # the interval moves over this long at a note change


def pair_notes(H: list[dict], L: list[dict]) -> tuple[list[tuple[dict, dict]], list[dict]]:
    """each harmony note with the lead note it harmonises: the lead note with the same onset, else the one
    sounding longest under it. -> (pairs, harmony notes with no lead under them)"""
    pairs, skipped = [], []
    for h in H:
        same = [l for l in L if abs(l["t"] - h["t"]) < 1e-3]
        if same:
            pairs.append((h, same[0])); continue
        ov = [(min(h["t"] + h["d"], l["t"] + l["d"]) - max(h["t"], l["t"]), l) for l in L]
        ov = [(o, l) for o, l in ov if o > 0.05]
        if ov:
            pairs.append((h, max(ov, key=lambda x: x[0])[1]))
        else:
            skipped.append(h)
    return pairs, skipped


def segments(pairs, gap_s: float = 2.5):
    """split the pairs where the harmony rests for gap_s or more: each segment is analysed on its own"""
    out, cur = [], []
    for pr in pairs:
        if cur and pr[0]["t"] - (cur[-1][0]["t"] + cur[-1][0]["d"]) >= gap_s:
            out.append(cur); cur = []
        cur.append(pr)
    if cur: out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--lead", help="lead vocal, relative to the work folder (default vocal/lead_user.wav, else vocal/lead.wav)")
    a = ap.parse_args()
    import pyworld as pw
    work = C.work_dir(a.work)
    lead_p = work / a.lead if a.lead else next((work / "vocal" / f for f in ("lead_user.wav", "lead.wav")
                                                  if (work / "vocal" / f).exists()), None)
    if lead_p is None or not lead_p.exists():
        sys.exit("no lead vocal: run scripts/vocal/sing.py (or give --lead)")
    H = V.lead_notes(work, "harmony_vocal")
    if not H:
        sys.exit("no harmony_vocal notes in score/tracks.json (set \"harmony\": true on a section in song.json)")
    L = V.lead_notes(work)
    pairs, skipped = pair_notes(H, L)
    x, _ = C.read_audio(lead_p, SR); x = x.mean(1).astype(np.float64)
    full = np.zeros(len(x))
    lo = min(n["midi"] for n in L) - 12; hi = max(n["midi"] for n in L) + 12
    f_lo = float(np.clip(440 * 2 ** ((lo - 69) / 12), 50, 300)); f_hi = float(np.clip(440 * 2 ** ((hi - 69) / 12), 400, 1200))
    errs, found_all, offsets, seg_rep = [], 0, [], []
    for seg in segments(pairs):
        t0 = max(0.0, seg[0][0]["t"] - 0.6); t1 = min(len(x) / SR, seg[-1][0]["t"] + seg[-1][0]["d"] + 1.2)
        s = x[int(t0 * SR):int(t1 * SR)]
        if len(s) < SR * 0.2 or np.abs(s).max() < 1e-4:
            seg_rep.append({"t0": round(t0, 2), "t1": round(t1, 2), "notes": len(seg), "error": "lead is silent here"})
            continue
        f0, tt = pw.harvest(s, SR, f0_floor=f_lo, f0_ceil=f_hi, frame_period=FP)
        sp = pw.cheaptrick(s, f0, tt, SR); apr = pw.d4c(s, f0, tt, SR)
        ft = tt + t0
        midi = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440), np.nan)
        # where does the singer actually change note?
        bound, found = [], []
        for i, (h, l) in enumerate(seg):
            ts, p = h["t"], l["midi"]
            prev = seg[i - 1][1]["midi"] if i else None
            hit = None
            if prev is not None and prev != p:
                w = np.where((ft > ts - SEARCH_S) & (ft < ts + SEARCH_S) & np.isfinite(midi))[0]
                for k in range(len(w) - 3):
                    if all(abs(midi[w[k + j]] - p) < abs(midi[w[k + j]] - prev) for j in range(3)):
                        hit = ft[w[k]]; break
                if hit is not None: found.append(hit - ts)
            bound.append(hit)
        med = float(np.median(found)) if found else 0.0
        bound = [b if b is not None else seg[i][0]["t"] + med for i, b in enumerate(bound)]
        # shift curve (semitones per frame), ramped at each change
        shift = np.zeros(len(ft))
        for i, (h, l) in enumerate(seg):
            lo_t = bound[i] if i else -1e9; hi_t = bound[i + 1] if i + 1 < len(seg) else 1e9
            shift[(ft >= lo_t) & (ft < hi_t)] = h["midi"] - l["midi"]
        r = max(1, int(RAMP_MS / FP)); k = np.ones(r) / r
        shift = np.convolve(np.pad(shift, (r, r), mode="edge"), k, "same")[r:-r]
        y = pw.synthesize(np.where(f0 > 0, f0 * 2 ** (shift / 12), 0.0), sp, apr, SR, FP)[:len(s)]
        y = np.pad(y, (0, len(s) - len(y)))
        # sing only where the harmony is written (shifted by the take's own timing)
        hn = [{**h, "t": h["t"] + med} for h, _ in seg]
        gate = V.note_gate(len(y), t0, SR, hn, pre=0.12, post=0.35, floor_db=-90.0, fade=0.03).astype(np.float64)
        y *= gate
        act = gate > 0.5
        if act.any():
            y *= np.sqrt(np.mean(s[act] ** 2)) / (np.sqrt(np.mean(y[act] ** 2)) + 1e-12)    # lead's level here
        f = int(0.05 * SR); y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
        full[int(t0 * SR):int(t0 * SR) + len(y)] += y
        # check: pitch of the result against the written harmony (middle 60% of each note)
        f0c, ttc = pw.harvest(y, SR, f0_floor=f_lo, f0_ceil=min(1600.0, f_hi * 1.6), frame_period=FP); ttc = ttc + t0
        seg_errs = []
        for h in hn:
            w = (ttc > h["t"] + 0.2 * h["d"]) & (ttc < h["t"] + 0.8 * h["d"]) & (f0c > 0)
            if w.sum() > 3:
                seg_errs.append(100 * (np.median(69 + 12 * np.log2(f0c[w] / 440)) - h["midi"]))
        errs += seg_errs; found_all += len(found); offsets.append(med)
        seg_rep.append({"t0": round(t0, 2), "t1": round(t1, 2), "notes": len(seg), "note_changes_found_in_f0": len(found),
                        "onset_offset_ms_median": round(1000 * med, 1),
                        "within_50_cents": round(float(np.mean(np.abs(seg_errs) < 50)), 3) if seg_errs else None})
    out = work / "vocal" / "harmony.wav"
    C.write_audio(out, np.stack([full, full], 1).astype(np.float32), SR)
    e = np.array(errs)
    rep = {"lead": str(lead_p.relative_to(work)) if lead_p.is_relative_to(work) else str(lead_p),
           "harmony_notes": len(H), "made": len(pairs), "skipped_no_lead_under": [round(h["t"], 2) for h in skipped],
           "measured": len(e), "note_changes_found_in_f0": found_all,
           "within_50_cents": round(float(np.mean(np.abs(e) < 50)), 3) if len(e) else None,
           "median_abs_cents": round(float(np.median(np.abs(e))), 1) if len(e) else None, "segments": seg_rep}
    C.write_json(work / "reports" / "harmony.json", rep)
    print(f"harmony from {rep['lead']}: {len(pairs)} of {len(H)} notes in {len(seg_rep)} segment(s) -> vocal/harmony.wav")
    if len(e):
        print(f"  pitch vs written harmony: {rep['within_50_cents']:.0%} within 50 cents of {len(e)} measured, "
              f"median |error| {rep['median_abs_cents']} c; note changes found in the f0: {found_all}")
    if skipped:
        print(f"  skipped {len(skipped)} note(s) with no lead under them")


if __name__ == "__main__":
    main()
