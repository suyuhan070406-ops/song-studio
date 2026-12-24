"""Assemble the release: one versioned folder with copies of everything the person needs, and a README
written from the measurements.

    python scripts/release/package.py <work> [--version v2] [--mixes vocal instrumental] [--no-project] [--force]

Reads  <work>/mix/<mix>/ for each mix (default: every mix folder that has a master), vocal/, score/, reports/,
       <work>/rig.json, <work>/release/<Title>.dawproject (built with dawproject.py when missing, unless --no-project)
Writes <work>/release/<Title> <version>/   (version default: the next free v1, v2, ...)
         the masters (WAV + MP3 of each mix), <Title>.dawproject, README.md
         1 Vocal parts/        lead, harmony and guide vocals; melody sheet, timed lyrics, score MIDI
         2 Reports/            reports/*.json|md, each mix's loudness report renamed per mix, A/B excerpts
         3 Rig/                rig.json (the desk used), rig.md (every knob), each vocal mix's settings
         4.. Stems - <mix>/    the stems as mixed, one folder per mix (they sum to that mix's pre-master)
         N Pre-master mixes/   "<mix> - mix (pre-master).wav"
Files are COPIED, never linked, so the folder can be moved, zipped or uploaded as it is. Files that share a
name (every mix has a loudness_report.json) are renamed per mix, so none overwrites another. The person's own
voice reference recording is left out unless --include-voice-reference (it is theirs, not part of the song).
"""
from __future__ import annotations
import argparse, re, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mix"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import mixlib as M


def next_version(rel: Path, title: str) -> str:
    n = [int(m.group(1)) for p in rel.glob(f"{title} v*") if (m := re.fullmatch(re.escape(title) + r" v(\d+)", p.name))]
    return f"v{max(n, default=0) + 1}"


def summary(d, keep=6) -> str:
    """a one-line summary of a report: its top-level numbers and short strings"""
    if not isinstance(d, dict): return ""
    items = [f"{k} {v}" for k, v in d.items() if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) < 40)]
    return ", ".join(items[:keep])


def fmt(v, nd=1):
    return "" if v is None else (f"{v:+.{nd}f}" if isinstance(v, (int, float)) else str(v))


def readme(work, title, version, mixes, reps, copied, form, spec, proj) -> str:
    secs = M.sections(form)
    L = [f"# {title} ({version})", "", f"Packaged {time.strftime('%Y-%m-%d')}. "
         f"{form.beats_per_bar}/{form.beat_unit}, {form.bpm:g} BPM" + (f", {spec['key']}" if spec.get("key") else "") +
         f", {form.bars} bars, {form.seconds:.0f} s.", "", "## The masters", "",
         "| mix | files | loudness (LUFS) | true peak (dBTP) | length |", "|---|---|---|---|---|"]
    for m in mixes:
        r = reps.get(m) or {}; ms = r.get("master", {})
        L.append(f"| {m} | {' + '.join(copied['masters'].get(m, []))} | {ms.get('lufs', '')} | {ms.get('true_peak_dbtp', '')} | {ms.get('seconds', '')} s |")
    L += ["", "WAV: 24-bit / 48 kHz, for streaming upload and archiving. MP3: 320 kbps, for listening and sharing.", "",
          "## Loudness by section", "", "The arrangement's soft-loud shape, measured on each master (LUFS). "
          "Energy is what the song was written with (0-1).", "",
          "| section | role | energy | " + " | ".join(mixes) + " |", "|---|---|---|" + "---|" * len(mixes)]
    for s in secs:
        L.append(f"| {s['name']} | {s['role']} | {s['energy']:.2f} | " +
                 " | ".join(str((reps.get(m) or {}).get("sections_lufs", {}).get(s["name"], "")) for m in mixes) + " |")
    L += ["", "Soft -> loud contrasts (LU; the biggest rises in the written energy):", ""]
    for m in mixes:
        c = (reps.get(m) or {}).get("contrasts") or {}
        if c: L.append(f"- {m}: {c.get('jumps_lu')}; quietest -> loudest {c.get('quietest_to_loudest_lu')}; "
                       f"loudest measured: {c.get('loudest_measured')} (written: {c.get('loudest_written')})")
    vm = [m for m in mixes if (reps.get(m) or {}).get("vocal_minus_band_db")]
    if vm:
        L += ["", "## The voice against the band", "", "Vocal loudness minus band loudness where the voice sings (dB). "
              "About +1.5 to +3 keeps the words clear without the voice sitting on top of the song.", ""]
        for m in vm:
            r = reps[m]
            L.append(f"- {m}: " + ", ".join(f"{k} {fmt(v)}" for k, v in r["vocal_minus_band_db"].items()))
            cl = r.get("climax_rule") or {}
            if cl.get("lift_db"): L.append(f"  - climax rule lifted {', '.join(cl['lifted_sections'])} by {cl['lift_db']} dB to keep {cl['loudest_section']} the loudest")
    cmp = sorted((work / "reports").glob("compare_*.json"))
    if cmp:
        L += ["", "## Comparisons", ""]
        for p in cmp:
            d = C.read_json(p)
            ca, cb = (d.get("contrasts") or {}).get("a") or {}, (d.get("contrasts") or {}).get("b") or {}
            wa, wb = (d.get("words_heard") or {}).get("a"), (d.get("words_heard") or {}).get("b")
            L.append(f"- {p.stem}: A = {d.get('a')}, B = {d.get('b')}. Contrasts A {ca.get('jumps_lu')}, B {cb.get('jumps_lu')}." +
                     (f" Words heard A {wa.get('overall')}, B {wb.get('overall')}." if wa and wb else "") +
                     (f" Listen: {d['ab_excerpt']['file'].split('/')[-1]} ({'; '.join(d['ab_excerpt']['order'])})." if d.get("ab_excerpt") else ""))
    other = [p for p in sorted((work / "reports").glob("*.json")) if not p.name.startswith("compare_")]
    if other:
        L += ["", "## Other measurements (2 Reports/)", ""]
        for p in other:
            try: L.append(f"- {p.name}: {summary(C.read_json(p)) or 'see file'}")
            except Exception: L.append(f"- {p.name}")
    L += ["", "## What is in this folder", ""]
    for folder, files in copied["folders"].items():
        L.append(f"- **{folder}/** ({len(files)} files)")
    if proj: L.append(f"- **{Path(proj).name}**: open in Studio One 6.5+, Bitwig or Cubase 14: the stems as audio tracks, the score "
                      "as MIDI (each part's comment says why it is in the song), section markers, the masters as muted references.")
    L += ["", "## Changing the sound", "",
          "Every mixing and mastering knob is in `3 Rig/rig.json` (explained knob by knob in `3 Rig/rig.md`). "
          "Edit the song's `rig.json` in its work folder and re-run the mix scripts; the band performance, chords and "
          "timing stay as they are. Change one thing at a time and compare the old and new mix with compare.py.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--version", help="version label (default: the next free v1, v2, ...)")
    ap.add_argument("--mixes", nargs="+", help="mix folders to include (default: every mix with a master)")
    ap.add_argument("--no-project", action="store_true", help="do not include (or build) the .dawproject")
    ap.add_argument("--force", action="store_true", help="replace an existing release folder of the same version")
    ap.add_argument("--include-voice-reference", action="store_true",
                    help="also copy the person's own voice reference recording (left out by default: it is private)")
    a = ap.parse_args()
    work = C.work_dir(a.work); title = C.title_of(work); form = C.load_form(work); spec = C.load_spec(work)
    rel = C.sub(work, "release")
    have = [p.name for p in sorted((work / "mix").glob("*")) if p.is_dir() and M.find_master(p)] if (work / "mix").is_dir() else []
    mixes = a.mixes or sorted(have, key=lambda m: (m != "vocal", m != "instrumental", m))
    miss = [m for m in mixes if m not in have]
    if miss: sys.exit(f"no master in mix/{miss[0]}")
    if not mixes: sys.exit("nothing to package: run master_band.py (and mix_vocal.py) first")
    version = a.version or next_version(rel, title)
    out = rel / f"{title} {version}"
    if out.exists():
        if not a.force: sys.exit(f"{out} exists: give another --version, or --force to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    copied = {"masters": {}, "folders": {}}
    seen, seen_src = set(), {}

    def put(src: Path, folder: str | None, name: str | None = None):
        if not src or not Path(src).is_file(): return None
        d = out / folder if folder else out; d.mkdir(parents=True, exist_ok=True)
        dst = d / (name or Path(src).name)
        key = (folder, str(Path(src).resolve()))
        if dst in seen or key in seen_src: return None          # one copy per source file and folder
        shutil.copy2(src, dst, follow_symlinks=True); seen.add(dst); seen_src[key] = dst
        if folder: copied["folders"].setdefault(folder, []).append(dst.name)
        return dst.name

    reps = {}
    for m in mixes:                                   # masters at the top
        d = work / "mix" / m; mp = M.find_master(d)
        copied["masters"][m] = [x for x in (put(mp, None), put(mp.with_suffix(".mp3"), None)) if x]
        if (d / "loudness_report.json").exists(): reps[m] = C.read_json(d / "loudness_report.json")
    proj = None
    if not a.no_project:
        pp = rel / f"{title}.dawproject"
        if not pp.exists():
            import dawproject
            dawproject.build(work, mix="vocal" if "vocal" in mixes else mixes[0], refs=mixes)
        proj = put(pp, None)

    vf = "1 Vocal parts"
    # the person's own voice recording (the reference for their timbre) stays private unless asked for
    ref = ((spec.get("vocal") or {}).get("user_voice") or {}).get("reference")
    private = {str(Path(ref).expanduser().resolve())} if ref else set()
    for p in sorted((work / "vocal").glob("*.wav")) if (work / "vocal").is_dir() else []:
        if not a.include_voice_reference and ("reference" in p.name.lower() or str(p.resolve()) in private): continue
        put(p, vf)
    for m in mixes:                                   # the lead/harmony/doubles a vocal mix actually used (may live elsewhere)
        st = (reps.get(m) or {}).get("settings") or {}
        for k, f in [("lead", st.get("lead")), ("harmony", st.get("harmony")), *(("double", f) for f in st.get("doubles") or [])]:
            if f and Path(f).is_file() and not str(Path(f).resolve()).startswith(str((work / "vocal").resolve())):
                put(Path(f), vf, f"{m} - {k} ({Path(f).stem}).wav")
    for f in ("melody_sheet.md", "lyrics.lrc", "score.mid"): put(work / "score" / f, vf)

    rf = "2 Reports"
    for p in sorted((work / "reports").glob("*")) if (work / "reports").is_dir() else []:
        if p.suffix in (".json", ".md", ".wav", ".txt"): put(p, rf)
    for m in mixes: put(work / "mix" / m / "loudness_report.json", rf, f"loudness_report_{m}.json")

    gf = "3 Rig"
    put(work / "rig.json", gf) or put(M.DEFAULT_RIG, gf, "rig.json")
    put(C.SKILL / "references" / "rig.md", gf)
    for m in mixes: put(work / "mix" / m / "vocal_settings.json", gf, f"vocal_settings_{m}.json")

    k = 4
    for m in mixes:
        for p in sorted((work / "mix" / m / "stems (as mixed)").glob("*.wav")): put(p, f"{k} Stems - {m}")
        k += 1
    for m in mixes: put(work / "mix" / m / "mix (pre-master).wav", f"{k} Pre-master mixes", f"{m} - mix (pre-master).wav")

    (out / "README.md").write_text(readme(work, title, version, mixes, reps, copied, form, spec, proj))
    n = sum(1 for p in out.rglob("*") if p.is_file())
    links = [p for p in out.rglob("*") if p.is_symlink()]
    mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"{out}: {n} files, {mb:.0f} MB, {len(links)} links")
    for m in mixes: print(f"  {m}: {', '.join(copied['masters'][m])}")
    for f, files in copied["folders"].items(): print(f"  {f}/: {len(files)} files")
    C.log(work, f"package.py -> release/{out.name}: {n} files ({', '.join(mixes)})")


if __name__ == "__main__":
    main()
