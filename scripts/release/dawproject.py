"""Build a DAWproject of the song (the open project format read by Studio One 6.5+, Bitwig, Cubase 14 and others),
so the person can open the finished song in their own DAW and keep working.

    python scripts/release/dawproject.py <work> [--mix NAME] [--refs NAME ...] [--demo] [--xsd Project.xsd] [--out FILE]

Reads  <work>/mix/<mix>/stems (as mixed)/*.wav (default mix: "vocal" if it exists, else "instrumental"),
       the master of every mix folder (or of --refs), score/tracks.json (the written parts as MIDI),
       score/form.json (tempo, meter, section markers), score/lyrics.json, song.json, stems/source.json,
       demo/stems/*.wav with --demo
Writes <work>/release/<Title>.dawproject (a zip: project.xml, metadata.xml, audio/<folder>/<file>.flac)

Inside the project, as folder tracks:
  1 STEMS        the mixed stems, unity gain: together they are the pre-master mix (master them, or replace
                 any stem with a real player)
  2 SCORE (MIDI) one muted note track per written part; each track's comment says why the part is in the
                 song; the lead vocal's comment carries the lyrics
  3 DEMO         the soundfont sketch of the arrangement (muted; --demo)
  REFERENCE      every finished master, muted, for A/B
Tempo and positions are written in quarter notes (what DAWs expect): a 6/8 song counted at 180 eighths per
minute becomes 90 quarter notes per minute. --xsd validates project.xml against the DAWproject schema
(Project.xsd from the format's repository) with xmllint.
"""
from __future__ import annotations
import argparse, re, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
from xml.sax.saxutils import quoteattr as q, escape
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mix"))
import numpy as np
import common as C
import mixlib as M

VOCAL_TEXT = {
    "09 Lead Vocal": "The lead vocal after its chain (EQ, exciter, de-esser, two compressors, phrase leveller), at its mix level. "
                     "Mute it for the instrumental, or replace it with a real singer (melody and words: the Lead Vocal MIDI track).",
    "10 Vocal Reverb + Echo": "Return of the vocal plate reverb and tempo-synced echo (lead, harmony, doubles, echo throws). Mute together with the vocals.",
    "11 Vocal Harmony": "The harmony vocal, same chain and level moves as the lead, under it and panned off centre.",
    "12 Vocal Doubles": "Two other takes of the lead, far left and far right, dark and well under it, in the sections the rig names (the choruses).",
}


class Builder:
    def __init__(self, qpm: float):
        self.n = 0; self.files = []; self.qpm = qpm

    def nid(self):
        self.n += 1; return f"id{self.n}"

    def channel(self, vol=1.0, pan=0.0, mute=False, master=False):
        role = "master" if master else "regular"
        dest = "" if master else ' destination="master_ch"'
        cid = "master_ch" if master else self.nid()
        return (f'<Channel audioChannels="2"{dest} role="{role}" solo="false" id="{cid}">'
                f'<Mute value="{str(mute).lower()}" id="{self.nid()}" name="Mute"/>'
                f'<Pan max="1.0" min="0.0" unit="normalized" value="{0.5 + pan / 2:.3f}" id="{self.nid()}" name="Pan"/>'
                f'<Volume max="2.0" min="0.0" unit="linear" value="{vol:.3f}" id="{self.nid()}" name="Volume"/></Channel>')

    def audio(self, name, wav: Path, arc: str, color, comment, tmp: Path, mute=False):
        import soundfile as sf
        info = sf.info(str(wav))
        x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        if np.abs(x).max() > 0.999:          # over full scale (a pre-master stem): keep it float, never clip it
            arc = arc[:-5] + ".wav"; flac = tmp / arc; flac.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(flac), x, sr, subtype="FLOAT")
        else:                                # lossless and about half the size
            flac = tmp / arc; flac.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(flac), x, sr, subtype="PCM_24", format="FLAC")
        self.files.append((flac, arc))
        beats = info.duration * self.qpm / 60.0; tid = self.nid()
        xml = (f'<Track contentType="audio" loaded="true" id="{tid}" name={q(name)} color="{color}" comment={q(comment)}>'
               f'{self.channel(1.0, 0.0, mute)}</Track>')
        lane = (f'<Lanes track="{tid}" id="{self.nid()}"><Clips id="{self.nid()}">'
                f'<Clip time="0.0" duration="{beats:.4f}" playStart="0.0" name={q(name)}>'
                f'<Warps contentTimeUnit="seconds" timeUnit="beats" id="{self.nid()}">'
                f'<Audio algorithm="raw" channels="{info.channels}" duration="{info.duration:.6f}" sampleRate="{info.samplerate}" id="{self.nid()}">'
                f'<File path={q(arc)}/></Audio>'
                f'<Warp time="0.0" contentTime="0.0"/><Warp time="{beats:.4f}" contentTime="{info.duration:.6f}"/>'
                f'</Warps></Clip></Clips></Lanes>')
        return xml, lane

    def notes(self, tr, to_q: float, comment: str):
        tid = self.nid(); ch = 9 if tr.get("drums") else 0
        notes = "".join(f'<Note time="{e[0] * to_q:.4f}" duration="{e[1] * to_q:.4f}" channel="{ch}" key="{int(e[2])}" '
                        f'vel="{e[3] / 127:.3f}" rel="0.5"/>' for e in tr["events"])
        end = max(e[0] + e[1] for e in tr["events"]) * to_q + 4
        xml = (f'<Track contentType="notes" loaded="true" id="{tid}" name={q(tr["name"] + " (MIDI)")} color="{tr.get("color", "#888888")}" '
               f'comment={q(comment)}>{self.channel(0.8, float(tr.get("pan", 0.0)), mute=True)}</Track>')
        lane = (f'<Lanes track="{tid}" id="{self.nid()}"><Clips id="{self.nid()}"><Clip time="0.0" duration="{end:.4f}" playStart="0.0" '
                f'name={q(tr["name"])}><Notes id="{self.nid()}">{notes}</Notes></Clip></Clips></Lanes>')
        return xml, lane

    def folder(self, name, color, comment, children):
        tid = self.nid()
        return (f'<Track contentType="tracks" loaded="true" id="{tid}" name={q(name)} color="{color}" comment={q(comment)}>'
                f'{self.channel(1.0)}{"".join(x for x, _ in children)}</Track>'), [l for _, l in children]


def safe(t: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9._-]", "_", t)).strip("_")


def build(work: Path, mix: str | None = None, refs: list[str] | None = None, demo: bool = False,
          xsd: str | None = None, out: Path | None = None) -> dict:
    form = C.load_form(work); spec = C.load_spec(work); title = C.title_of(work)
    tracks = C.load_tracks(work)["tracks"]
    mixes = sorted(p for p in (work / "mix").glob("*") if p.is_dir() and M.find_master(p)) if (work / "mix").is_dir() else []
    mix = mix or ("vocal" if (work / "mix" / "vocal").is_dir() else "instrumental")
    sdir = work / "mix" / mix / "stems (as mixed)"
    if not sdir.is_dir(): sys.exit(f"no mixed stems in {sdir}: run master_band.py / mix_vocal.py first")
    to_q = 4.0 / form.beat_unit                         # meter beats -> quarter notes
    qpm = form.bpm * to_q
    B = Builder(qpm)
    groups = C.stem_groups(spec, tracks); col = {t["name"]: t.get("color", "#888888") for t in tracks}
    why = {t["name"]: t.get("why", "") for t in tracks}
    src = C.read_json(work / "stems" / "source.json").get("source") if (work / "stems" / "source.json").exists() else None
    how = {"demo": "Made from the soundfont render of the score, grouped into this stem.",
           None: "Played by the AI band (ACE-Step render of the written score), separated into this stem group with Demucs."}.get(src, f"Source: {src}.")
    lead = next((t for t in tracks if t["role"] == "lead_vocal"), None)
    tmp = Path(tempfile.mkdtemp(prefix="dawproject_"))
    try:
        folders = []
        ch = []
        for w in sorted(sdir.glob("*.wav")):
            k = w.stem
            if k in VOCAL_TEXT:
                c = col.get(lead["name"], "#e8c547") if lead else "#e8c547"; text = VOCAL_TEXT[k]
            else:
                g = next((g for g in groups if g["name"] == k or M.bare(g["name"]) == M.bare(k)), None)
                mem = g.get("members", []) if g else []
                c = col.get(mem[0], "#888888") if mem else "#888888"
                text = " ".join(f"{m}: {why[m]}" for m in mem if why.get(m)) or "Stem of the finished song."
                text += " " + how
            ch.append(B.audio(M.bare(k), w, f"audio/stems/{safe(k)}.flac", c, text, tmp))
        folders.append(B.folder("1 STEMS", "#2ecc71", f"The mixed stems of mix/{mix}, unity gain: together they are the pre-master mix.", ch))
        lyr = ""
        if (work / "score" / "lyrics.json").exists():
            L = C.read_json(work / "score" / "lyrics.json")
            lyr = " / ".join(l["text"] for s in L.get("sections", []) for l in s.get("lines", []))
        nt = []
        for t in tracks:
            if not t.get("events"): continue
            cm = (t.get("why") or "") + f"  [GM program {t.get('program', 0)}{' (drum kit, channel 10)' if t.get('drums') else ''}]"
            if t["role"] == "lead_vocal" and lyr: cm += "  Lyrics: " + lyr
            nt.append(B.notes(t, to_q, cm))
        folders.append(B.folder("2 SCORE (MIDI)", "#3498db", "The written arrangement, one muted note track per part. Assign any instrument to hear it.", nt))
        if demo and (work / "demo" / "stems").is_dir():
            dm = [B.audio(f"demo - {M.bare(w.stem)}", w, f"audio/demo/{safe(w.stem)}.flac", col.get(M.bare(w.stem), "#95a5a6"),
                          why.get(M.bare(w.stem), "Soundfont sketch."), tmp, mute=True) for w in sorted((work / "demo" / "stems").glob("*.wav"))]
            if dm: folders.append(B.folder("3 DEMO (sketch)", "#95a5a6", "Soundfont render of the score that the band was made from. Muted.", dm))
        rf = []
        for m in (refs or [p.name for p in mixes]):
            mp = M.find_master(work / "mix" / m) if (work / "mix" / m).is_dir() else None
            if mp: rf.append(B.audio(f"REFERENCE - {mp.stem}", mp, f"audio/reference/{safe(mp.stem)}.flac", "#f1c40f",
                                     f"The mastered mix/{m}, for A/B. Muted.", tmp, mute=True))
        if rf: folders.append(B.folder("REFERENCE (muted)", "#f1c40f", "Finished masters, for A/B.", rf))

        marks = [(s["name"], s["start_s"]) for s in form.sections] + [(s["name"], s["start_s"]) for s in form.subsections]
        markers = "".join(f'<Marker time="{t * qpm / 60:.4f}" name={q(nm)}/>' for nm, t in sorted(marks, key=lambda m: m[1]))
        struct = "".join(f[0] for f in folders); lanes = "".join("".join(f[1]) for f in folders)
        project = (f'<?xml version="1.0" encoding="UTF-8"?>\n<Project version="1.0">\n'
                   f'<Application name="song-studio dawproject.py" version="1.0"/>\n'
                   f'<Transport>\n<Tempo max="666.0" min="20.0" unit="bpm" value="{qpm:.3f}" id="{B.nid()}" name="Tempo"/>\n'
                   f'<TimeSignature denominator="{form.beat_unit}" numerator="{form.beats_per_bar}" id="{B.nid()}"/>\n</Transport>\n'
                   f'<Structure>\n{struct}\n<Track contentType="audio notes" loaded="true" id="{B.nid()}" name="Master">'
                   f'{B.channel(1.0, master=True)}</Track>\n</Structure>\n'
                   f'<Arrangement id="{B.nid()}">\n<Lanes timeUnit="beats" id="{B.nid()}">{lanes}</Lanes>\n'
                   f'<Markers id="{B.nid()}">{markers}</Markers>\n</Arrangement>\n<Scenes/>\n</Project>\n')
        meta = (f'<?xml version="1.0" encoding="UTF-8"?>\n<MetaData><Title>{escape(title)}</Title>'
                + (f'<Artist>{escape(spec["artist"])}</Artist>' if spec.get("artist") else "")
                + f'<Year>{time.strftime("%Y")}</Year>' + (f'<Genre>{escape(spec["genre"])}</Genre>' if spec.get("genre") else "")
                + f'<Comment>{escape(f"{form.beats_per_bar}/{form.beat_unit}, {form.bpm:g} BPM" + (", " + spec["key"] if spec.get("key") else "") + f". Stems of mix/{mix}, score as MIDI, masters as muted references.")}</Comment></MetaData>\n')
        import xml.etree.ElementTree as ET
        ET.fromstring(project.encode()); ET.fromstring(meta.encode())      # well-formed or raise
        (tmp / "project.xml").write_text(project, encoding="utf-8")
        valid = None
        if xsd:
            r = subprocess.run(["xmllint", "--noout", "--schema", str(Path(xsd).expanduser()), str(tmp / "project.xml")],
                               capture_output=True, text=True)
            valid = r.returncode == 0
            print(("  schema: valid" if valid else "  schema: INVALID\n" + r.stderr.strip()[:2000]))
        out = out or C.sub(work, "release") / f"{title}.dawproject"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.xml", project); z.writestr("metadata.xml", meta)
            for f, arc in B.files: z.write(f, arc)
        res = {"file": str(out), "mix": mix, "audio_files": len(B.files), "midi_tracks": len(nt), "markers": len(marks),
               "tempo_qpm": round(qpm, 3), "schema_valid": valid, "mb": round(Path(out).stat().st_size / 1e6, 1)}
        print(f"{out}: {res['mb']} MB, {len(B.files)} audio files, {len(nt)} MIDI tracks, {len(marks)} markers, {qpm:g} BPM (quarters)")
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--mix", help="whose stems go in (default: vocal if present, else instrumental)")
    ap.add_argument("--refs", nargs="+", help="mix folders whose masters go in as muted references (default: all)")
    ap.add_argument("--demo", action="store_true", help="also add the demo stems (muted)")
    ap.add_argument("--xsd", help="Project.xsd of the DAWproject format: validate project.xml with xmllint")
    ap.add_argument("--out", help="output file (default <work>/release/<Title>.dawproject)")
    a = ap.parse_args()
    work = C.work_dir(a.work)
    r = build(work, a.mix, a.refs, a.demo, a.xsd, Path(a.out).expanduser() if a.out else None)
    if r["schema_valid"] is False: sys.exit(1)


if __name__ == "__main__":
    main()
