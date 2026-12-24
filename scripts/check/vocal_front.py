"""Is the voice in front of the band, or blended into it? Measured on a mix's "stems (as mixed)", where the
voice sings, per section and overall.

    python scripts/check/vocal_front.py <work> --mix vocal [--label NAME]
    python scripts/check/vocal_front.py <work> --stems DIR      # any folder with the same stem names

Reads  <stems>/09 Lead Vocal.wav, 10 Vocal Reverb + Echo.wav, 11 Vocal Harmony.wav, 12 Vocal Doubles.wav (if present) and every
       other stem as the band; score/form.json for the sections
Writes reports/vocal_front_<label>.json

What the numbers mean (singing frames only: 50 ms frames where the lead is within 35 dB of its peak)
- vocal_minus_band_lu: loudness of the voice (lead + harmony + doubles) minus the band. Rock mixes that sound
  "blended" sit around +1 to +2; a voice clearly in front sits about +3 to +5.
- unmasked_share: share of singing frames in which the voice is louder than the band inside 1-4 kHz, where
  consonants and the sense of "presence" live. Under ~50% the band covers the words much of the time;
  70%+ reads as a voice in front.
- presence_margin_db: median of (voice minus band) in 1-4 kHz, in dB.
- band_mid_share_1_4k: how much of the band's 1-4 kHz energy is in the centre (mid) channel, where the
  voice also is. A high share means the band and the voice compete for the same place.
- fx_minus_dry_db: reverb/echo return minus the dry lead. More than about -12 dB pushes the voice back
  (a big, close-to-the-dry reverb is "distance").
- vocal_range_db: spread (90th - 10th percentile) of the lead's 400 ms loudness while singing. A voice that
  jumps around by 10+ dB disappears in its quiet words.
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C

SR = 48000
HOP = 0.05


def frames_db(x, sr, hop=HOP):
    n = int(hop * sr); k = len(x) // n
    return 10 * np.log10(np.mean(x[:k * n].reshape(k, n) ** 2, axis=1) + 1e-12)


def band(x, lo, hi, sr):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=sr, output="sos"), x, axis=0)


def lufs_frames(x, sr, mask, hop=HOP):
    """integrated loudness of the frames in mask (K-weighted, ungated)"""
    import pyloudnorm as pyln
    n = int(hop * sr)
    idx = np.nonzero(mask)[0]
    if len(idx) == 0: return float("-inf")
    seg = np.concatenate([x[i * n:(i + 1) * n] for i in idx])
    m = pyln.Meter(sr, block_size=0.4)
    try: return float(m.integrated_loudness(seg))
    except Exception: return float("-inf")


def measure(stems_dir: Path, form: C.Form | None) -> dict:
    files = {re.sub(r"^\d+ ", "", p.stem): p for p in sorted(stems_dir.glob("*.wav"))}
    lead_k = next((k for k in files if "lead vocal" in k.lower()), None)
    if not lead_k: sys.exit(f"no 'Lead Vocal' stem in {stems_dir}")
    fx_k = next((k for k in files if "reverb" in k.lower() or "echo" in k.lower()), None)
    harm_k = next((k for k in files if "harmony" in k.lower()), None)
    dbl_k = next((k for k in files if "doubles" in k.lower()), None)
    band_k = [k for k in files if k not in (lead_k, fx_k, harm_k, dbl_k)]
    lead, sr = C.read_audio(files[lead_k], SR)
    n = len(lead)
    def load(k):
        y, _ = C.read_audio(files[k], SR)
        return y[:n] if len(y) >= n else np.pad(y, ((0, n - len(y)), (0, 0)))
    harm = load(harm_k) if harm_k else np.zeros_like(lead)
    fx = load(fx_k) if fx_k else np.zeros_like(lead)
    bnd = sum(load(k) for k in band_k)
    voice = lead + harm + (load(dbl_k) if dbl_k else 0)
    lm = lead.mean(1)
    ldb = frames_db(lm, sr)
    sing = ldb > ldb.max() - 35
    v14 = frames_db(band(voice.mean(1), 1000, 4000, sr), sr)
    b14 = frames_db(band(bnd.mean(1), 1000, 4000, sr), sr)
    mid = band(bnd.mean(1), 1000, 4000, sr); side = band((bnd[:, 0] - bnd[:, 1]) / 2, 1000, 4000, sr)
    mdb, sdb = frames_db(mid, sr), frames_db(side, sr)
    st = int(.4 * sr); hop = int(.1 * sr)
    l400 = np.array([10 * np.log10(np.mean(lm[i:i + st] ** 2) + 1e-12) for i in range(0, n - st, hop)])
    def stats(mask_frames, t0=None, t1=None):
        m = mask_frames.copy()
        if t0 is not None:
            tt = np.arange(len(m)) * HOP; m &= (tt >= t0) & (tt < t1)
        if m.sum() < 10: return None
        d = (v14 - b14)[m]
        pm = 10 ** (mdb[m] / 10); ps = 10 ** (sdb[m] / 10)
        sel = l400[[min(len(l400) - 1, int(i * HOP / .1)) for i in np.nonzero(m)[0]]]
        sel = sel[sel > sel.max() - 30]
        return {"seconds_sung": round(float(m.sum() * HOP), 1),
                "vocal_minus_band_lu": round(lufs_frames(voice, sr, m) - lufs_frames(bnd, sr, m), 1),
                "unmasked_share": round(float(np.mean(d > 0)), 3),
                "presence_margin_db": round(float(np.median(d)), 1),
                "band_mid_share_1_4k": round(float(np.sum(pm) / (np.sum(pm) + np.sum(ps) + 1e-20)), 3),
                "vocal_range_db": round(float(np.percentile(sel, 90) - np.percentile(sel, 10)), 1) if len(sel) > 5 else None}
    rep = {"stems": str(stems_dir), "lead": lead_k, "harmony": harm_k, "doubles": dbl_k, "fx": fx_k, "band": band_k,
           "overall": stats(sing)}
    if fx_k:
        rep["fx_minus_dry_db"] = round(float(10 * np.log10(np.mean(fx ** 2) + 1e-20) - 10 * np.log10(np.mean(lead ** 2) + 1e-20)), 1)
    if form:
        rep["sections"] = {}
        for name, t0, t1 in form.bounds(True):
            s = stats(sing, t0, t1)
            if s: rep["sections"][name] = s
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work"); ap.add_argument("--mix"); ap.add_argument("--stems"); ap.add_argument("--label")
    a = ap.parse_args()
    work = C.work_dir(a.work)
    if a.stems: sd = C.in_work(work, a.stems)
    elif a.mix: sd = work / "mix" / a.mix / "stems (as mixed)"
    else: sys.exit("give --mix NAME or --stems DIR")
    form = C.load_form(work) if (work / "score" / "form.json").exists() else None
    rep = measure(sd, form)
    label = a.label or a.mix or sd.parent.name
    C.write_json(work / "reports" / f"vocal_front_{label}.json", rep)
    o = rep["overall"]
    print(f"{label}: voice minus band {o['vocal_minus_band_lu']:+.1f} LU, unmasked in 1-4 kHz {o['unmasked_share']:.0%}, "
          f"presence margin {o['presence_margin_db']:+.1f} dB, band centre share {o['band_mid_share_1_4k']:.0%}, "
          f"voice range {o['vocal_range_db']} dB" + (f", fx {rep['fx_minus_dry_db']:+.1f} dB" if "fx_minus_dry_db" in rep else ""))
    for k, s in (rep.get("sections") or {}).items():
        print(f"  {k:24s} {s['vocal_minus_band_lu']:+5.1f} LU  unmasked {s['unmasked_share']:4.0%}  margin {s['presence_margin_db']:+5.1f} dB  range {s['vocal_range_db']}")


if __name__ == "__main__":
    main()
