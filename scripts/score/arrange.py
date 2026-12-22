"""song.json -> the written song: every note of every part, the form, MIDI, a melody sheet, timed lyrics,
and a prosody check of the melody.

    python scripts/score/arrange.py <work>

Reads  <work>/song.json (format: references/song-spec.md)
Writes <work>/score/{form.json, tracks.json, lyrics.json, score.mid, melody_sheet.md, lyrics.lrc}
       <work>/reports/prosody.json + prosody.md
Exit code 0 even with prosody warnings (they are advice); 2 when the spec itself is broken.
"""
from __future__ import annotations
import math, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import theory as T
import patterns as P

COLORS = {"lead_vocal": "#e8c547", "harmony_vocal": "#d9b43a", "clean_guitar": "#4fb3d9", "acoustic_guitar": "#7fc8a9",
          "dist_guitar": "#c0392b", "bass": "#16a085", "drums": "#34495e", "keys": "#9b59b6", "pad": "#8e7cc3",
          "strings": "#e84393", "lead": "#f39c12", "atmosphere": "#7f8c8d"}
PROGRAMS = {"lead_vocal": 53, "harmony_vocal": 53, "clean_guitar": 27, "acoustic_guitar": 25, "dist_guitar": 30,
            "bass": 34, "drums": 0, "keys": 0, "pad": 89, "strings": 48, "lead": 64, "atmosphere": 0}
PANS = {"clean_guitar": -0.4, "acoustic_guitar": -0.3, "keys": -0.2, "pad": 0.15, "strings": 0.25, "lead": 0.2,
        "harmony_vocal": 0.25}
ROLE_VEL = {"drums": 10, "dist_guitar": 5, "keys": -14, "pad": -16, "strings": -10, "clean_guitar": -6,
            "acoustic_guitar": -6, "bass": 0, "lead": 4}


class SpecError(Exception):
    pass


def meter_of(ts: str) -> P.Meter:
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", ts or "4/4")
    if not m: raise SpecError(f"time_signature {ts!r}: use e.g. 4/4, 3/4, 6/8")
    return P.Meter(int(m.group(1)), int(m.group(2)))


def parse_chords(s: str | list, bars: int, where: str) -> list[str]:
    toks = s if isinstance(s, list) else [t.strip() for t in s.split("|")]
    toks = [t for t in toks if t != ""]
    out = []
    for t in toks:
        if t == "%":
            if not out: raise SpecError(f"{where}: '%' (repeat) needs a chord before it")
            out.append(out[-1])
        else:
            T.parse_chord(t)           # validates
            out.append(t)
    if not out: raise SpecError(f"{where}: no chords")
    if len(out) > bars: raise SpecError(f"{where}: {len(out)} chords for {bars} bars (one chord per bar)")
    return [out[i % len(out)] for i in range(bars)]


def parse_melody_line(line: str, where: str):
    """'@-0.5 i:A3:0.5 FOLD:D4:1.5 -:1 ...' -> (offset or None, [(syllable or None, midi or None, beats)])"""
    toks = line.split()
    off = None
    if toks and toks[0].startswith("@"):
        off = float(toks.pop(0)[1:])
    notes = []
    for tok in toks:
        parts = tok.split(":")
        if len(parts) == 2 and parts[0] in ("-", "r"):
            notes.append((None, None, float(parts[1]))); continue
        if len(parts) != 3: raise SpecError(f"{where}: token {tok!r} is not syllable:PITCH:beats")
        syl, pitch, d = parts
        try: notes.append((syl, T.note_to_midi(pitch), float(d)))
        except ValueError as e: raise SpecError(f"{where}: {e}")
    return off, notes


def parse_notes(s: str, where: str):
    """lead lines: 'A4:2 B4:1 r:1 ...' (optionally starting with @offset) -> (offset, [(midi or None, beats)])"""
    toks = s.split(); off = 0.0
    if toks and toks[0].startswith("@"): off = float(toks.pop(0)[1:])
    out = []
    for tok in toks:
        p, d = tok.split(":")
        out.append((None if p in ("r", "-") else T.note_to_midi(p), float(d)))
    return off, out


def words_of(sylls: list[str]) -> str:
    """['i', 'FOLD', 'MORN-', 'ing'] -> 'i fold morning' (a trailing '-' joins the next syllable)"""
    out, cur = [], ""
    for s in sylls:
        if s.endswith("-"): cur += s[:-1]
        else: out.append(cur + s); cur = ""
    if cur: out.append(cur)
    return " ".join(w.lower() for w in out)


def stressed(s: str) -> bool:
    """a syllable written in capitals is stressed (write an unstressed pronoun I as 'i')"""
    core = re.sub(r"[^A-Za-z]", "", s)
    return len(core) > 0 and core.isupper()


def main(work: Path):
    spec = C.load_spec(work)
    meter = meter_of(spec.get("time_signature", "4/4"))
    bpm = float(spec["bpm"]); beat_s = 60.0 / bpm; bpb = meter.bpb; bar_s = beat_s * bpb
    parts = spec.get("parts") or []
    names = [p["name"] for p in parts]
    if len(set(names)) != len(names): raise SpecError("two parts share a name")
    for p in parts:
        if p.get("role") not in C.ROLES: raise SpecError(f"part {p['name']!r}: role must be one of {C.ROLES}")
    lead = next((p for p in parts if p["role"] == "lead_vocal"), None)

    # ---------------------------------------------------------------- form
    sections, subsections, chords, bar = [], [], [], 1
    blocks = []                                  # (section dict, block name, start_bar, bars, chords, play)
    for s in spec["sections"]:
        nb = int(s["bars"])
        ch = parse_chords(s.get("chords", "N.C."), nb, s["name"]) if s.get("chords", "N.C.") not in ("N.C.", "-") else ["N.C."] * nb
        sec = {"name": s["name"], "start_bar": bar, "bars": nb, "start_s": round((bar - 1) * bar_s, 4),
               "end_s": round((bar - 1 + nb) * bar_s, 4), "role": s.get("role", ""), "energy": float(s.get("energy", 0.5))}
        sections.append(sec)
        subs = s.get("subsections") or []
        if subs:
            if sum(int(x["bars"]) for x in subs) != nb: raise SpecError(f"{s['name']}: subsection bars don't add up to {nb}")
            b2, i0 = bar, 0
            for x in subs:
                xb = int(x["bars"])
                subsections.append({"name": x["name"], "parent": s["name"], "start_bar": b2, "bars": xb,
                                    "start_s": round((b2 - 1) * bar_s, 4), "end_s": round((b2 - 1 + xb) * bar_s, 4),
                                    "role": x.get("role", sec["role"]), "energy": float(x.get("energy", sec["energy"]))})
                blocks.append((s, x["name"], b2, xb, ch[i0:i0 + xb], {**s.get("play", {}), **x.get("play", {})},
                               float(x.get("energy", sec["energy"]))))
                b2 += xb; i0 += xb
        else:
            blocks.append((s, s["name"], bar, nb, ch, s.get("play", {}), sec["energy"]))
        chords += ch; bar += nb
    total_bars = bar - 1
    seconds = round(total_bars * bar_s, 4)

    # ---------------------------------------------------------------- tracks
    tracks, ev = [], {}
    def track(name, role, extra=None):
        p = next((x for x in parts if x["name"] == name), {}) if extra is None else extra
        t = {"name": name, "role": role, "program": int(p.get("program", PROGRAMS[role])), "pan": float(p.get("pan", PANS.get(role, 0.0))),
             "color": p.get("color", COLORS[role]), "why": p.get("why", ""), "drums": role == "drums",
             "vocal": role in C.VOCAL_ROLES, "events": []}
        tracks.append(t); ev[name] = t["events"]; return t
    def add(name, t, d, p, v, syl=None):
        e = [round(t, 4), round(max(0.05, d), 4), int(p), int(max(1, min(127, v)))]
        if syl is not None: e.append(syl)
        ev[name].append(e)

    for p in parts:
        if p["role"] == "dist_guitar" and p.get("double"):
            track(p["name"] + " L", "dist_guitar", {**p, "pan": -0.8}); track(p["name"] + " R", "dist_guitar", {**p, "pan": 0.8})
        else:
            track(p["name"], p["role"])
    want_harmony = any(s.get("harmony") for s in spec["sections"])
    if want_harmony and lead:
        track("Vocal Harmony", "harmony_vocal", {"why": "A chord tone a third-ish above the lead, only where the spec asks for it, so it lands."})

    # ---------------------------------------------------------------- melody
    lyric_secs, warnings = [], []
    vocal_lo, vocal_hi = (T.note_to_midi(x) for x in (spec.get("style", {}).get("vocal", {}).get("range") or ["C3", "C6"]))
    for s, sec in zip(spec["sections"], sections):
        mel = s.get("melody") or []
        if mel and not lead: raise SpecError(f"{s['name']} has a melody but no part has role lead_vocal")
        sec_beat = (sec["start_bar"] - 1) * bpb
        lines, cur = [], sec_beat
        vel = int(70 + 40 * sec["energy"])
        for k, ln in enumerate(mel):
            off, notes = parse_melody_line(ln, f"{s['name']} line {k + 1}")
            t = sec_beat + off if off is not None else cur
            if lines and t < lines[-1]["end_beat"] - 1e-6:
                raise SpecError(f"{s['name']} line {k + 1} starts at beat {t - sec_beat:g} of the section, before the previous line ends ({lines[-1]['end_beat'] - sec_beat:g})")
            sylls, start = [], t
            for syl, pitch, d in notes:
                if syl is not None:
                    add(lead["name"], t, d * 0.97, pitch, vel + (6 if stressed(syl) else 0), syl)
                    sylls.append({"syl": syl, "beat": round(t, 4), "dur": d, "midi": pitch, "stressed": stressed(syl)})
                    if not vocal_lo <= pitch <= vocal_hi:
                        warnings.append(f"{s['name']} line {k + 1}: {syl} {T.midi_to_name(pitch)} is outside the vocal range")
                t += d
            if not sylls: continue
            first = sylls[0]["beat"]; last_end = sylls[-1]["beat"] + sylls[-1]["dur"]
            lines.append({"text": words_of([x["syl"] for x in sylls]), "start_beat": first, "end_beat": round(last_end, 4),
                          "start_s": round(first * beat_s, 4), "end_s": round(last_end * beat_s, 4), "syllables": sylls})
            cur = math.ceil(round(t / bpb, 6)) * bpb if off is None else t
        if s.get("lyrics") and lines:
            given = " ".join(s["lyrics"]).lower().split(); got = " ".join(l["text"] for l in lines).split()
            if [re.sub(r"[^a-z']", "", w) for w in given] != [re.sub(r"[^a-z']", "", w) for w in got]:
                warnings.append(f"{s['name']}: the melody's syllables spell \"{' '.join(got)}\", not the section's lyrics")
        lyric_secs.append({"name": s["name"], "lines": lines,
                           "tag": s.get("tag") or f"{s['name']}" + (f" - {s['cue']}" if s.get("cue") else "")})
        # harmony
        if s.get("harmony") and lead:
            steps = tuple(range(*(lambda a: (a[0], a[1] + 1))(spec.get("harmony_vocal", {}).get("above_semitones", [3, 5]))))
            for ln in lines:
                for x in ln["syllables"]:
                    chs = chords[min(len(chords) - 1, int(x["beat"] // bpb))]
                    add("Vocal Harmony", x["beat"], x["dur"] * 0.97, T.chord_tone_above(x["midi"], T.parse_chord(chs), steps), vel - 14, x["syl"])

    # ---------------------------------------------------------------- band parts
    for s, bname, b0, nb, chs, play, energy in blocks:
        base_vel = 40 + 70 * energy
        for part_name, how in play.items():
            p = next((x for x in parts if x["name"] == part_name), None)
            if p is None: raise SpecError(f"{bname}: play names {part_name!r}, which is not in parts")
            o = {"style": how} if isinstance(how, str) else dict(how)
            role = p["role"]
            if role in C.VOCAL_ROLES: raise SpecError(f"{bname}: vocals are written in \"melody\", not \"play\"")
            if role == "lead":
                continue
            fn = P.pattern(role, o.get("style", "none"))
            v0 = o.get("vel", base_vel + ROLE_VEL.get(role, 0)); v1 = o.get("vel_to", v0)
            sides = ["L", "R"] if role == "dist_guitar" and p.get("double") else [""]
            for side in sides:
                tname = p["name"] + (f" {side}" if side else "")
                mem = {}
                for i in range(nb):
                    ch = T.parse_chord(chs[i]) if chs[i] != "N.C." else None
                    vel = int(round(v0 + (v1 - v0) * i / max(1, nb - 1)))
                    bar_obj = P.Bar(meter, ch, vel, i, nb, mem)
                    t0 = (b0 - 1 + i) * bpb
                    for (dt, d, pitch, vv) in fn(bar_obj, {**o, "side": side}):
                        add(tname, t0 + dt, d, pitch, vv)
    for s, sec in zip(spec["sections"], sections):
        for part_name, line in (s.get("lines") or {}).items():
            p = next((x for x in parts if x["name"] == part_name), None)
            if p is None: raise SpecError(f"{s['name']}: lines names {part_name!r}, which is not in parts")
            off, notes = parse_notes(line, f"{s['name']} {part_name}")
            t = (sec["start_bar"] - 1) * bpb + off
            v = int(60 + 50 * sec["energy"])
            for pitch, d in notes:
                if pitch is not None: add(part_name, t, d * 0.95, pitch, v)
                t += d

    # atmosphere (generated noise, written as an empty marker track so stems line up)
    atm = spec.get("atmosphere")
    if atm:
        t = track("Atmosphere", "atmosphere", {"why": "Tape hiss and room tone under the quiet sections.", "program": 0})
        t["sections"] = atm.get("sections", []); t["level_db"] = atm.get("level_db", -40)

    for t in tracks:
        t["events"].sort(key=lambda e: (e[0], e[2]))
    # drop parts that never play (keeps stems and DAW tidy), except the lead vocal and atmosphere
    silent = [t["name"] for t in tracks if not t["events"] and t["role"] not in ("atmosphere",)]
    for n in silent: warnings.append(f"part {n!r} plays nothing (no \"play\"/\"lines\" for it in any section): left out")
    tracks = [t for t in tracks if t["events"] or t["role"] == "atmosphere"]

    # ---------------------------------------------------------------- prosody check
    pro = prosody(lyric_secs, chords, meter, bpb)
    for r in pro["lines"]:
        if not (r["peak_on_stressed"] and r["longest_on_stressed"]):
            warnings.append(f"{r['section']} line {r['line']}: " + ", ".join(
                x for x, ok in (("the highest note is on a weak syllable", r["peak_on_stressed"]),
                                ("the longest note is on a weak syllable", r["longest_on_stressed"])) if not ok)
                + f" ({r['shape']})")

    # ---------------------------------------------------------------- write
    sd = C.sub(work, "score"); C.sub(work, "reports")
    form = {"title": spec.get("title", work.name), "bpm": bpm, "time_signature": f"{meter.bpb}/{meter.unit}",
            "beats_per_bar": bpb, "beat_unit": meter.unit, "bar_seconds": round(bar_s, 6), "bars": total_bars,
            "seconds": seconds, "key": spec.get("key", ""), "sections": sections, "subsections": subsections,
            "chords": chords, "markers": [[s["name"], s["start_s"]] for s in sections],
            "pulses": meter.pulses, "strong": meter.strong}
    C.write_json(sd / "form.json", form)
    C.write_json(sd / "tracks.json", {"tracks": tracks})
    C.write_json(sd / "lyrics.json", {"sections": lyric_secs})
    write_midi(sd / "score.mid", form, tracks, subsections)
    (sd / "melody_sheet.md").write_text(melody_sheet(form, lyric_secs, pro))
    (sd / "lyrics.lrc").write_text("".join(f"[{int(l['start_s'] // 60):02d}:{l['start_s'] % 60:05.2f}]{l['text']}\n"
                                           for s in lyric_secs for l in s["lines"]))
    C.write_json(work / "reports" / "prosody.json", {**pro, "warnings": warnings})
    (work / "reports" / "prosody.md").write_text(pro["md"] + ("\n## warnings\n" + "".join(f"- {w}\n" for w in warnings) if warnings else ""))

    print(f"{form['title']}: {total_bars} bars of {form['time_signature']} at {bpm:g} BPM = {seconds:.1f} s")
    for s in sections: print(f"  {s['start_s']:7.1f}s  bar {s['start_bar']:3d}  {s['name']}")
    for t in tracks: print(f"  {t['name']:22s} {t['role']:15s} {len(t['events']):5d} notes")
    ok = sum(1 for r in pro["lines"] if r["peak_on_stressed"] and r["longest_on_stressed"])
    print(f"prosody: {ok}/{len(pro['lines'])} sung lines have their highest and longest notes on stressed syllables")
    for w in warnings: print("  warning:", w)


def prosody(lyric_secs, chords, meter, bpb):
    """per line: are stressed syllables on strong pulses, is the highest / longest note on a stressed syllable,
    which long notes are not chord tones (for the ear)"""
    rows, md = [], ["# Prosody check\n", "| section | line | bar | syllables (STRESSED in caps) | stressed on a pulse | peak on stressed | longest on stressed |",
                    "|---|---|---|---|---|---|---|"]
    notes_for_ear = []
    for s in lyric_secs:
        for k, ln in enumerate(s["lines"]):
            sy = ln["syllables"]
            st = [x for x in sy if x["stressed"]]
            on_pulse = sum(1 for x in st if round(x["beat"] % bpb, 3) in [round(p, 3) for p in meter.pulses])
            top = max(x["midi"] for x in sy); longest = max(x["dur"] for x in sy)
            peak_ok = all(x["stressed"] for x in sy if x["midi"] == top) if st else True
            long_ok = any(x["stressed"] for x in sy if x["dur"] == longest) and all(x["stressed"] or x["dur"] < longest for x in sy) if st else True
            bar = int(sy[0]["beat"] // bpb) + 1
            shape = " ".join(f"{x['syl']}({T.midi_to_name(x['midi'])})" for x in sy)
            rows.append({"section": s["name"], "line": k + 1, "bar": bar, "text": ln["text"], "stressed": len(st),
                         "stressed_on_pulse": on_pulse, "peak_on_stressed": peak_ok, "longest_on_stressed": long_ok, "shape": shape})
            md.append(f"| {s['name']} | {k + 1} | {bar} | {shape} | {on_pulse}/{len(st)} | {'yes' if peak_ok else 'NO'} | {'yes' if long_ok else 'NO'} |")
            for x in sy:
                if x["dur"] >= bpb / 2:
                    chs = chords[min(len(chords) - 1, int(x["beat"] // bpb))]
                    if chs != "N.C." and not T.is_chord_tone(x["midi"], T.parse_chord(chs)):
                        notes_for_ear.append(f"- {s['name']} line {k + 1}: \"{x['syl']}\" {T.midi_to_name(x['midi'])} ({x['dur']:g} beats) is not a chord tone of {chs}")
    if notes_for_ear: md += ["", "## long notes that are not chord tones (fine as colour; check by ear)"] + notes_for_ear
    return {"lines": rows, "md": "\n".join(md) + "\n"}


def melody_sheet(form, lyric_secs, pro) -> str:
    bpb = form["beats_per_bar"]
    out = [f"# {form['title']} - melody sheet\n", f"{form['time_signature']}, {form['bpm']:g} BPM, key {form.get('key') or '?'}. "
           "Each syllable: pitch, then length in beats; STRESSED syllables in capitals; `bar.beat` = where the line starts.\n"]
    for s in lyric_secs:
        if not s["lines"]: continue
        out.append(f"\n## {s['name']}\n")
        for ln in s["lines"]:
            b = ln["start_beat"]; pos = f"{int(b // bpb) + 1}.{b % bpb + 1:g}"
            chs = sorted({form["chords"][min(len(form['chords']) - 1, int(x['beat'] // bpb))] for x in ln["syllables"]}, key=lambda c: 0)
            out.append(f"- `{pos}` **{ln['text']}**  \n  " + " ".join(f"{x['syl']} {T.midi_to_name(x['midi'])}/{x['dur']:g}" for x in ln["syllables"]))
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ MIDI (type 1)
def _vlq(n):
    out = [n & 0x7F]; n >>= 7
    while n: out.append((n & 0x7F) | 0x80); n >>= 7
    return bytes(reversed(out))
def _chunk(data): return b"MTrk" + len(data).to_bytes(4, "big") + data
def _meta(t, typ, payload): return (t, b"\xff" + bytes([typ]) + _vlq(len(payload)) + payload)


def write_midi(path: Path, form, tracks, subsections):
    TPQ = 480
    tpb = TPQ * 4 // form["beat_unit"]            # ticks per beat of the meter
    def enc(msgs):
        msgs.sort(key=lambda x: (x[0], 0 if x[1][0] == 0xFF else (1 if x[1][0] & 0xF0 == 0x80 else 2)))
        data, last = b"", 0
        for t, msg in msgs: data += _vlq(t - last) + msg; last = t
        return _chunk(data + b"\x00\xff\x2f\x00")
    bpb = form["beats_per_bar"]; den = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}[form["beat_unit"]]
    qpm = form["bpm"] * 4 / form["beat_unit"]
    cond = [_meta(0, 0x03, form["title"].encode()), _meta(0, 0x51, int(60_000_000 / qpm).to_bytes(3, "big")),
            _meta(0, 0x58, bytes([bpb, den, 24, 8]))]
    for s in form["sections"] + subsections:
        cond.append(_meta((s["start_bar"] - 1) * bpb * tpb, 0x06, s["name"].encode()))
    prev = None
    for i, ch in enumerate(form["chords"]):
        if ch != prev: cond.append(_meta(i * bpb * tpb, 0x01, ch.encode())); prev = ch
    chunks = [enc(cond)]
    chans = iter([c for c in range(16) if c != 9] * 4)
    for t in tracks:
        if t["role"] == "atmosphere": continue
        ch = 9 if t["drums"] else next(chans)
        msgs = [_meta(0, 0x03, t["name"].encode()), (0, bytes([0xC0 | ch, t["program"] & 0x7F])),
                (0, bytes([0xB0 | ch, 10, int(64 + max(-1, min(1, t["pan"])) * 63)]))]
        for e in t["events"]:
            on = int(e[0] * tpb); off = max(on + 1, int((e[0] + e[1]) * tpb) - 8)
            msgs += [(on, bytes([0x90 | ch, e[2], e[3]])), (off, bytes([0x80 | ch, e[2], 0]))]
            if len(e) > 4: msgs.append(_meta(on, 0x05, e[4].encode()))
        chunks.append(enc(msgs))
    path.write_bytes(b"MThd" + (6).to_bytes(4, "big") + (1).to_bytes(2, "big") + len(chunks).to_bytes(2, "big")
                     + TPQ.to_bytes(2, "big") + b"".join(chunks))


if __name__ == "__main__":
    w = C.work_dir(sys.argv[1] if len(sys.argv) > 1 else None)
    try:
        main(w)
    except (SpecError, ValueError, KeyError) as e:
        print(f"song.json problem: {e}", file=sys.stderr); sys.exit(2)
