"""Muddiness by section: where in the song a mix thickens, which stems fight for the same space, and whether
the drums still cut through. Per section and subsection of score/form.json, on a master and its
"stems (as mixed)" folder.

    python scripts/check/mud.py <work> [--mix NAME | --master FILE.wav [--stems DIR]] [--ref OTHER.wav]
                                       [--ref-section NAME] [--label NAME]

Reads  the master and stems (same rules as scripts/check/clarity.py: default = the newest mix folder, else the
       demo), score/form.json, score/tracks.json + song.json (to find the drum stem); --ref = another mix of
       the same song (e.g. a version you liked) on the same timeline.
Writes <work>/reports/mud_<label>.json; prints the tables.

A) octave balance at equal loudness, dB against a reference section of the same master (default: the section
   with the highest energy in the form, usually the main chorus). + = more of that octave than the reference
   once both are equally loud. A quiet section that gains +3 dB at 125-500 Hz has turned to mud.
B) (with --ref) the same, against the reference mix, section by section.
C) crowding: among the loud 250 Hz - 4 kHz time-frequency cells, the share where no single stem has half the
   energy (several stems fight for the same place), and each stem's share of 250 Hz - 4 kHz. In a clear mix
   most cells belong to one part.
D) transient clarity: crest of the 1-5 kHz envelope of the master (95th / 50th percentile of 10 ms RMS, dB;
   low = transients smeared by compression or masking), and drums against everything else on the drum hits
   (dB, 1-5 kHz; negative = the kit is buried in the busy band).
Why: "muddy" is rarely the whole mix. It is usually one or two sections where too many parts sit in the low
mids, and per-section numbers point at the place and at the parts to thin out.
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
from clarity import BANDS, resolve_inputs, spans, stereo, load_stems, power


def drum_stem(names: list[str], work: Path) -> str | None:
    try:
        spec = C.load_spec(work); groups = C.stem_groups(spec)
        want = {g["name"] for g in groups if "drums" in g.get("roles", [])}
        for n in names:
            if n in want: return n
    except Exception:
        pass
    return next((n for n in names if re.search(r"drum|kit|perc", n, re.I)), None)


def main():
    ap = argparse.ArgumentParser(description="per-section muddiness: balance, crowding, transient clarity")
    ap.add_argument("work"); ap.add_argument("--mix"); ap.add_argument("--master"); ap.add_argument("--stems")
    ap.add_argument("--ref", help="another mix of the same song to compare with")
    ap.add_argument("--ref-section", help="section to compare the others with (default: highest energy)")
    ap.add_argument("--label")
    a = ap.parse_args()
    work = C.work_dir(a.work); form = C.load_form(work)
    mpath, sdir, label = resolve_inputs(work, a.mix, a.master, a.stems); label = a.label or label
    x, sr = C.read_audio(mpath); x = stereo(x); n = len(x)
    S = spans(form, n / sr)
    import pyloudnorm as pyln
    from scipy.signal import butter, sosfiltfilt
    meter = pyln.Meter(sr)

    f, tt, P = power(x.mean(1), sr)
    def bandvec(P, m, seg):
        L = meter.integrated_loudness(seg) if len(seg) > 0.5 * sr else -70.0
        L = L if np.isfinite(L) else -70.0
        return np.array([10 * np.log10(P[(f >= lo) & (f < hi)][:, m].sum(0).mean() + 1e-20) for lo, hi in BANDS]) - L, L
    secs = [s for s in S if not s["parent"]]
    ref_name = a.ref_section or max(form.sections, key=lambda s: (s.get("energy", 0), s["bars"]))["name"]
    rs = next((s for s in S if s["name"] == ref_name), secs[0])
    rv, _ = bandvec(P, (tt >= rs["t0"]) & (tt < rs["t1"]), x[int(rs["t0"] * sr):int(rs["t1"] * sr)])
    R = None
    if a.ref:
        r, _ = C.read_audio(Path(a.ref).expanduser(), sr); r = stereo(r)
        _, tr, PR = power(r.mean(1), sr); R = (r, PR, tr)

    stems = load_stems(sdir, sr, n); names = list(stems)
    dk = drum_stem(names, work)
    band = (f >= 250) & (f < 4000)
    Q = {}
    for k, y in stems.items():
        _, _, Pk = power(y.mean(1), sr); Q[k] = Pk[band]
    sos = butter(2, [1000, 5000], "bandpass", fs=sr, output="sos"); B = int(0.01 * sr)
    xb = sosfiltfilt(sos, x.mean(1))
    db = sosfiltfilt(sos, stems[dk].mean(1)) if dk else None
    stems = None

    rows = []
    for sp in S:
        m = (tt >= sp["t0"]) & (tt < sp["t1"]); i0, i1 = int(sp["t0"] * sr), int(sp["t1"] * sr)
        if not m.any(): continue
        seg = x[i0:i1]; v, L = bandvec(P, m, seg)
        row = {**sp, "lufs": round(L, 1), "vs_ref_section_db": [round(float(d), 1) for d in v - rv]}
        if R is not None:
            r, PR, tr = R; mr = (tr >= sp["t0"]) & (tr < sp["t1"])
            vr = np.array([10 * np.log10(PR[(f >= lo) & (f < hi)][:, mr].sum(0).mean() + 1e-20) for lo, hi in BANDS])
            Lr = meter.integrated_loudness(r[i0:i1]) if i1 - i0 > 0.5 * sr else -70.0
            row["vs_ref_mix_db"] = [round(float(d), 1) for d in v - (vr - Lr)]
        if Q:
            Qs = np.array([q[:, m] for q in Q.values()]); tot = Qs.sum(0) + 1e-20
            loud = Qs.sum(0) > np.percentile(Qs.sum(0), 30)
            row["crowding"] = round(float(np.mean((Qs.max(0) / tot)[loud] < 0.5)), 3)
            row["share_250_4k_pct"] = {k: round(float(100 * s), 1) for k, s in zip(Q, Qs.sum((1, 2)) / tot.sum())}
        seg_b = xb[i0:i1]; kk = len(seg_b) // B
        if kk > 10:
            rr = np.sqrt((seg_b[:kk * B].reshape(kk, B) ** 2).mean(1) + 1e-12)
            row["crest_db"] = round(float(20 * np.log10(np.percentile(rr, 95) / np.percentile(rr, 50))), 1)
            if db is not None:
                d = db[i0:i1]; rest = seg_b - d
                rd = np.sqrt((d[:kk * B].reshape(kk, B) ** 2).mean(1) + 1e-12)
                rre = np.sqrt((rest[:kk * B].reshape(kk, B) ** 2).mean(1) + 1e-12)
                if rd.max() > 1e-5:
                    hits = rd > np.percentile(rd, 90)
                    row["drums_vs_rest_db"] = round(float(20 * np.log10(np.mean(rd[hits]) / np.mean(rre[hits]))), 1)
        rows.append(row)

    rel_p = lambda p: str(p.relative_to(work)) if p and p.is_relative_to(work) else (str(p) if p else None)
    out = C.sub(work, "reports") / f"mud_{label}.json"
    C.write_json(out, {"master": rel_p(mpath), "stems": rel_p(sdir), "ref_mix": a.ref, "ref_section": rs["name"],
                       "drum_stem": dk, "bands_hz": BANDS, "spans": rows})
    hdr = "".join(f"{lo:>6}" for lo, _ in BANDS)
    nm = lambda r: (("  " if r["parent"] else "") + r["name"])[:20]
    print(f"== mud: {label} ({rel_p(mpath)})")
    print(f"A) octave balance at equal loudness, dB vs {rs['name']} (+ = more than there)")
    print(f"{'':20s}{hdr}   LUFS")
    for r in rows:
        print(f"{nm(r):20s}" + "".join(f"{d:+6.1f}" for d in r["vs_ref_section_db"]) + f"  {r['lufs']:6.1f}")
    if R is not None:
        print(f"\nB) vs {Path(a.ref).name}, same section, equal loudness (+ = more than the reference mix)")
        for r in rows:
            print(f"{nm(r):20s}" + "".join(f"{d:+6.1f}" for d in r["vs_ref_mix_db"]))
    if Q:
        print("\nC) crowding (share of loud 250 Hz-4 kHz cells with no stem above 50%) and stem shares of 250 Hz-4 kHz (%)")
        print(f"{'':20s}crowd " + " ".join(f"{k[:8]:>8}" for k in Q))
        for r in rows:
            print(f"{nm(r):20s}{r['crowding']:5.2f} " + " ".join(f"{r['share_250_4k_pct'][k]:8.0f}" for k in Q))
    print(f"\nD) 1-5 kHz crest of the master (dB) and drums vs rest on drum hits (dB){'' if dk else ' (no drum stem)'}")
    for r in rows:
        dv = r.get("drums_vs_rest_db")
        print(f"{nm(r):20s}crest {r.get('crest_db', float('nan')):5.1f}" + (f"   drums vs rest {dv:+5.1f}" if dv is not None else ""))
    print(f"wrote {out.relative_to(work)}")


if __name__ == "__main__":
    main()
