"""Why does a mix sound "blurred together"? Objective proxies per section and subsection of score/form.json, on a
master and its "stems (as mixed)" folder.

    python scripts/check/clarity.py <work> [--mix NAME | --master FILE.wav [--stems DIR]] [--label NAME]

Reads  the master and stems: --mix NAME = <work>/mix/NAME/ (the newest *.wav there that is not the pre-master
       mix, and its "stems (as mixed)/"); default = the newest mix folder, else demo/demo_mix.wav + demo/stems/.
       <work>/score/form.json for the sections.
Writes <work>/reports/clarity_<label>.json; prints a short table.

Per span (section, and each subsection when a section has them):
  octave balance: energy per octave band in dB relative to the 1-2 kHz band. Pink noise (equal energy per
                  octave) reads flat, so a bump at 125-500 Hz is low-mid build-up, the classic "mud".
  width: side vs mid energy per band, dB. Below about -15 dB a band is effectively mono: every part in the
         middle, nothing has its own place.
  stem shares: each stem's share (%) of each band. Shows WHO causes a build-up (fix that part, not the master).
Why per section: a mix can be clear in a sparse verse and blur in a full chorus; one number for the whole song
hides exactly the places where it goes wrong.
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C

BANDS = [(31, 63), (63, 125), (125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
NPS, NOV = 4096, 2048


# ------------------------------------------------------------------ shared with mud.py
def resolve_inputs(work: Path, mix: str | None, master: str | None, stems: str | None):
    """-> (master path, stems dir or None, label)"""
    if master:
        m = Path(master).expanduser().resolve()
        s = Path(stems).expanduser().resolve() if stems else (m.parent / "stems (as mixed)" if (m.parent / "stems (as mixed)").is_dir() else None)
        return m, s, re.sub(r"[^A-Za-z0-9]+", "_", m.stem).strip("_")
    mixes = sorted((p for p in (work / "mix").glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime) if (work / "mix").is_dir() else []
    if mix: mixes = [work / "mix" / mix]
    for d in reversed(mixes):
        cands = sorted((p for p in d.glob("*.wav") if "pre-master" not in p.name), key=lambda p: p.stat().st_mtime)
        if cands:
            s = d / "stems (as mixed)"
            return cands[-1], (s if s.is_dir() else None), re.sub(r"[^A-Za-z0-9]+", "_", d.name).strip("_")
    if mix: sys.exit(f"no master in {work / 'mix' / mix}")
    m = work / "demo" / "demo_mix.wav"
    if not m.exists(): sys.exit("no mix and no demo: give --master")
    return m, work / "demo" / "stems", "demo"


def spans(form: C.Form, end_s: float) -> list[dict]:
    """every section, then (indented by "parent") its subsections; the last span runs to end_s"""
    out = []
    for i, s in enumerate(form.sections):
        t1 = max(s["end_s"], end_s) if i == len(form.sections) - 1 else s["end_s"]
        out.append({"name": s["name"], "t0": s["start_s"], "t1": min(t1, end_s), "parent": None})
        kids = [c for c in form.subsections if c.get("parent") == s["name"]]
        for j, c in enumerate(kids):
            c1 = max(c["end_s"], end_s) if (i == len(form.sections) - 1 and j == len(kids) - 1) else c["end_s"]
            out.append({"name": c["name"], "t0": c["start_s"], "t1": min(c1, end_s), "parent": s["name"]})
    return [s for s in out if s["t1"] - s["t0"] > 0.5]


def stereo(x):
    return np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]


def load_stems(d: Path | None, sr: int, n: int) -> dict[str, np.ndarray]:
    if d is None: return {}
    out = {}
    for p in sorted(d.glob("*.wav")):
        y, _ = C.read_audio(p, sr); y = stereo(y)[:n]
        out[p.stem] = np.pad(y, ((0, n - len(y)), (0, 0)))
    return out


def power(mono: np.ndarray, sr: int):
    from scipy.signal import stft
    f, t, Z = stft(mono, sr, nperseg=NPS, noverlap=NOV)
    return f, t, (np.abs(Z) ** 2).astype(np.float32)


# ------------------------------------------------------------------ clarity
def main():
    ap = argparse.ArgumentParser(description="per-section clarity proxies: octave balance, width, who fills each band")
    ap.add_argument("work"); ap.add_argument("--mix"); ap.add_argument("--master"); ap.add_argument("--stems")
    ap.add_argument("--label")
    a = ap.parse_args()
    work = C.work_dir(a.work); form = C.load_form(work)
    mpath, sdir, label = resolve_inputs(work, a.mix, a.master, a.stems); label = a.label or label
    x, sr = C.read_audio(mpath); x = stereo(x); n = len(x)
    S = spans(form, n / sr)
    def bandsum(P, f):
        return np.stack([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in BANDS])     # (bands, frames)
    f, tt, Pm = power((x[:, 0] + x[:, 1]) / 2, sr); Bm = bandsum(Pm, f)
    _, _, Ps = power((x[:, 0] - x[:, 1]) / 2, sr); Bs = bandsum(Ps, f)
    del Pm, Ps
    stems = load_stems(sdir, sr, n)
    Bst = {}
    for k, y in stems.items():
        _, _, P = power(y.mean(1), sr); Bst[k] = bandsum(P, f)
    stems = None
    rows = []
    for sp in S:
        m = (tt >= sp["t0"]) & (tt < sp["t1"])
        if not m.any(): continue
        e = Bm[:, m].mean(1); rel = 10 * np.log10(e + 1e-20) - 10 * np.log10(e[5] + 1e-20)
        width = 10 * np.log10(Bs[:, m].sum(1) / (Bm[:, m].sum(1) + 1e-20) + 1e-12)
        shares = {}
        if Bst:
            tot = sum(B[:, m].sum(1) for B in Bst.values()) + 1e-20
            shares = {k: [round(float(100 * v), 1) for v in B[:, m].sum(1) / tot] for k, B in Bst.items()}
        seg = x[int(sp["t0"] * sr):int(sp["t1"] * sr)]
        rows.append({**sp, "lufs": round(C.lufs(seg, sr), 1),
                     "octave_db_vs_1k": [round(float(v), 1) for v in rel],
                     "width_db": [round(float(v), 1) for v in width],
                     "low_mid_excess_db": round(float(np.mean(rel[2:4]) - np.mean(rel[4:6])), 1),
                     "stem_share_pct": shares})
    rel_p = lambda p: str(p.relative_to(work)) if p and p.is_relative_to(work) else (str(p) if p else None)
    out = C.sub(work, "reports") / f"clarity_{label}.json"
    C.write_json(out, {"master": rel_p(mpath), "stems": rel_p(sdir), "bands_hz": BANDS, "spans": rows,
                       "notes": "octave_db_vs_1k: pink = flat; width_db < -15 = mono; low_mid_excess_db = "
                                "mean(125-500 Hz) - mean(500-2k Hz) on the octave balance"})
    hdr = "  ".join(f"{lo:>5}" for lo, _ in BANDS)
    print(f"== clarity: {label} ({rel_p(mpath)})")
    print(f"{'span':20s}{hdr}   LUFS  (octave energy, dB vs 1-2 kHz)")
    for r in rows:
        nm = ("  " if r["parent"] else "") + r["name"]
        print(f"{nm[:20]:20s}" + "  ".join(f"{v:+5.1f}" for v in r["octave_db_vs_1k"]) + f"  {r['lufs']:5.1f}")
    print(f"\n{'width S/M (dB)':20s}{hdr}")
    for r in rows:
        nm = ("  " if r["parent"] else "") + r["name"]
        print(f"{nm[:20]:20s}" + "  ".join(f"{v:+5.1f}" for v in r["width_db"]))
    if Bst and rows:
        top = max((r for r in rows if not r["parent"]), key=lambda r: r["lufs"])
        print(f"\nloudest section ({top['name']}): share of each band per stem (%)")
        print(f"{'':28s}" + hdr)
        for k, v in top["stem_share_pct"].items():
            print(f"{k[:28]:28s}" + "  ".join(f"{e:5.0f}" for e in v))
    print(f"wrote {out.relative_to(work)}")


if __name__ == "__main__":
    main()
