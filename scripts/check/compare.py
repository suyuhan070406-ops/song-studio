"""Compare two mixes of the same song (an old one A and a new one B): loudness per section, the soft->loud
contrasts, vocal minus band per octave in the loudest sung sections, words heard, and an A/B excerpt.

    python scripts/check/compare.py <work> <mix A> <mix B> [--sections NAME NAME] [--max-seconds 30]

<mix A>, <mix B>: folder names under <work>/mix (e.g. "vocal" and "vocal_v2") or paths to mix folders.
Reads  each mix folder's master WAV, "stems (as mixed)/" ("09 Lead Vocal" against the band stems), its
       loudness_report.json if any, words heard from reports/intelligibility_<mix>.json or
       <mix folder>/intelligibility.json if present; score/form.json for sections, roles and energy
Writes <work>/reports/compare_<a>_vs_<b>.json
       <work>/reports/AB_<a>_vs_<b>.wav: the two key sections, each played A then B, 1.5 s of silence between

Why these numbers: a change that sounds "clearer" can quietly flatten the arrangement (a smaller verse ->
chorus jump), or make the voice louder without making the words clearer (more low-mid, not more 2-4 kHz).
The contrasts are picked from the written energy (the biggest rises), not by section name, so the same
check fits any song. The A/B excerpt plays the same passage back to back: level-matched by the master,
judged by ear.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mix"))
import numpy as np
import common as C
import mixlib as M

SR = M.SR
def words_heard(work: Path, mix_dir: Path):
    """words heard in a mix, from scripts/check/intelligibility.py if it was run on it
    (reports/intelligibility_<mix folder>.json or _<master file name>.json): the share of the written words
    recognised in the full mix ("recall"), overall and per section, and in the voice alone"""
    master = M.find_master(mix_dir)
    cands = [work / "reports" / f"intelligibility_{mix_dir.name}.json", mix_dir / "intelligibility.json"]
    if master: cands.insert(1, work / "reports" / f"intelligibility_{master.stem}.json")
    for p in cands:
        if not p.exists(): continue
        d = C.read_json(p)
        if not isinstance(d, dict): continue
        tot = d.get("total") or {}
        def share(x):
            if isinstance(x, (int, float)): return x
            if isinstance(x, dict): return x.get("recall", x.get("share"))
            return None
        return {"file": str(p.relative_to(work)) if str(p).startswith(str(work)) else str(p),
                "overall": share(tot.get("mix")), "voice_alone": share(tot.get("vocal")), "words": tot.get("words"),
                "by_section": {u.get("name", str(i)): share(u.get("mix")) for i, u in enumerate(d.get("units") or []) if isinstance(u, dict)}}
    return None


def resolve(work: Path, m: str) -> Path:
    p = Path(m).expanduser()
    p = p if p.is_dir() else work / "mix" / m
    if not p.is_dir(): sys.exit(f"mix folder not found: {m}")
    return p


def analyse(work, d: Path, secs):
    master = M.find_master(d)
    if not master: sys.exit(f"no master WAV in {d}")
    x = C.read_audio(master, SR)[0]
    L = M.section_lufs(x, SR, secs)
    st = M.read_stems(d / "stems (as mixed)") if (d / "stems (as mixed)").is_dir() else {}
    lead = st.get("09 Lead Vocal")
    band = sum(v for k, v in st.items() if k not in M.VOCAL_STEMS) if st else None
    return {"master": master, "x": x, "L": L, "lead": lead, "band": band}


def sung(sec, lead, thr_share=0.15):
    if lead is None: return False
    a, b = int(sec["t0"] * SR), min(len(lead), int(sec["t1"] * SR))
    if b - a < SR: return False
    act = M.env_follow(lead[a:b].mean(1), SR, .01, .3) > 10 ** (-45 / 20) * (np.abs(lead).max() + 1e-9)
    return act.mean() >= thr_share


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work"); ap.add_argument("a", help="old mix (folder name under mix/ or a path)"); ap.add_argument("b", help="new mix")
    ap.add_argument("--sections", nargs="+", help="sections for the A/B excerpt (default: the two highest-energy sections)")
    ap.add_argument("--max-seconds", type=float, default=30.0, help="longest excerpt per section (default 30)")
    args = ap.parse_args()
    work = C.work_dir(args.work); form = C.load_form(work)
    da, db = resolve(work, args.a), resolve(work, args.b)
    import soundfile as sf
    ma = M.find_master(da)
    if not ma: sys.exit(f"no master WAV in {da}")
    info = sf.info(str(ma)); n = int(info.frames * SR / info.samplerate)
    secs = M.sections(form, end_s=n / SR)
    A = analyse(work, da, secs); B = analyse(work, db, secs); n = min(n, len(A["x"]))

    # vocal minus band per octave, in the loudest sung sections (by written energy)
    sung_secs = [s for s in secs if sung(s, A["lead"]) or sung(s, B["lead"])]
    loud_sung = sorted(sorted(sung_secs, key=lambda s: -s["energy"])[:2], key=lambda s: s["t0"])
    vmb = {}
    for s in loud_sung:
        row = {}
        for tag, R_ in (("a", A), ("b", B)):
            if R_["lead"] is None or R_["band"] is None: continue
            a_, b_ = int(s["t0"] * SR), min(len(R_["lead"]), int(s["t1"] * SR))
            d = M.octave_db(R_["lead"][a_:b_], SR) - M.octave_db(R_["band"][a_:b_], SR)
            row[tag] = {f"{lo}-{hi}": round(float(v), 1) for (lo, hi), v in zip(M.OCTAVES, d)}
        if "a" in row and "b" in row: row["b_minus_a"] = {k: round(row["b"][k] - row["a"][k], 1) for k in row["a"]}
        vmb[s["name"]] = row

    ca, cb = M.contrasts(secs, A["L"]), M.contrasts(secs, B["L"])
    rep = {"a": str(da.relative_to(work)) if str(da).startswith(str(work)) else str(da),
           "b": str(db.relative_to(work)) if str(db).startswith(str(work)) else str(db),
           "masters": {"a": A["master"].name, "b": B["master"].name},
           "integrated_lufs": {"a": round(M.lufs(A["x"]), 2), "b": round(M.lufs(B["x"]), 2)},
           "true_peak_dbtp": {"a": round(C.true_peak_db(A["x"], SR), 2), "b": round(C.true_peak_db(B["x"], SR), 2)},
           "sections_lufs": {s["name"]: {"energy": s["energy"], "a": A["L"].get(s["name"]), "b": B["L"].get(s["name"]),
                                         "b_minus_a": round(B["L"][s["name"]] - A["L"][s["name"]], 1) if s["name"] in A["L"] and s["name"] in B["L"] else None}
                             for s in secs},
           "contrasts": {"a": ca, "b": cb},
           "vocal_minus_band_octaves_db": vmb,
           "words_heard": {"a": words_heard(work, da), "b": words_heard(work, db)}}
    for tag, d in (("a", da), ("b", db)):
        lr = d / "loudness_report.json"
        if lr.exists():
            r = C.read_json(lr)
            rep.setdefault("settings", {})[tag] = (r.get("settings") or {}).get("overrides", r.get("rig"))
            rep.setdefault("vocal_minus_band_db", {})[tag] = r.get("vocal_minus_band_db")

    # A/B excerpt: the two key sections, A then B each
    if args.sections:
        ab = [s for s in secs if s["name"] in args.sections]
    else:
        ab = sorted(sorted(secs, key=lambda s: (-s["energy"], -A["L"].get(s["name"], -70)))[:2], key=lambda s: s["t0"])
    gap = np.zeros((int(1.5 * SR), 2), np.float32); parts = []
    for s in ab:
        a_ = max(0, int((s["t0"] - 1.0) * SR)); b_ = min(n, int(min(s["t1"], s["t0"] + args.max_seconds) * SR))
        for R_ in (A, B):
            y = M.fit(R_["x"][a_:b_].copy(), b_ - a_); f = min(int(.3 * SR), len(y) // 4)
            if f > 1: y[:f] *= np.linspace(0, 1, f)[:, None]; y[-f:] *= np.linspace(1, 0, f)[:, None]
            parts += [y, gap]
    tag = f"{da.name}_vs_{db.name}"
    out = C.sub(work, "reports")
    if parts: C.write_audio(out / f"AB_{tag}.wav", np.concatenate(parts[:-1]), SR)
    rep["ab_excerpt"] = {"file": f"reports/AB_{tag}.wav", "order": [f"{s['name']}: A then B" for s in ab]}
    C.write_json(out / f"compare_{tag}.json", rep)

    print(f"A = {rep['a']}   B = {rep['b']}")
    print(f"  integrated {rep['integrated_lufs']}  true peak {rep['true_peak_dbtp']}")
    for k, v in rep["sections_lufs"].items():
        if v["a"] is not None: print(f"  {k:24s} energy {v['energy']:.2f}  A {v['a']:6.1f}  B {v['b']:6.1f}  B-A {v['b_minus_a']:+.1f}")
    print(f"  contrasts A {ca['jumps_lu']} {ca['quietest_to_loudest_lu']}")
    print(f"  contrasts B {cb['jumps_lu']} {cb['quietest_to_loudest_lu']}")
    for k, v in vmb.items():
        if "b_minus_a" in v: print(f"  vocal-band per octave, {k}, B-A: {v['b_minus_a']}")
    print(f"  words heard: A {rep['words_heard']['a'] and rep['words_heard']['a'].get('overall')}  B {rep['words_heard']['b'] and rep['words_heard']['b'].get('overall')}")
    print(f"-> {out / f'compare_{tag}.json'}, {rep['ab_excerpt']['file']} ({', '.join(rep['ab_excerpt']['order'])})")


if __name__ == "__main__":
    main()
