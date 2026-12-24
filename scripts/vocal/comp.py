"""Comp the lead line by line: the best take of every lyric line, joined in the quiet between the lines.
Optional, between sing.py and the voice conversion (or the tuning).

    python scripts/vocal/comp.py <work> [--takes FILE ...] [--reuse] [--no-words]     score, choose, build
    python scripts/vocal/comp.py <work>                                               again, after editing vocal/comp.json: build
    python scripts/vocal/comp.py <work> --choose                                      choose again (e.g. after new takes)

Reads  every take of sing.py (vocal/takes/, vocal/pick.json); --takes: more song-aligned vocals, 0 s = bar 1 (an
       earlier lead, or the person's own singing); score/tracks.json, score/lyrics.json, score/form.json
Writes vocal/comp_scores.json (every line of every take; a scored take is not scored again)
       vocal/comp.json        (the choice: change a line's "take" by hand, "keep": true protects it from --choose)
       vocal/lead_comp.wav    (song length, 48 kHz, gated to the notes). vocal/lead.wav is left as it is.
Next   convert_voice.py --source vocal/lead_comp.wav, or tune.py --lead vocal/lead_comp.wav (run.py --comp does it)

Why: sing.py picks one take for a whole chunk, but takes fail by the line: the best one overall still has a line
with a swallowed word that another take sings clearly. Render 4 or more seeds to give it a real choice.

Score of a line = words heard (mean of three Whisper passes with different silence around the line: one pass can miss a
clear word by chance) + 0.35 x share of notes on the written pitch - 0.25 per lost note. A note an octave off does not
count as on pitch. The chunk's best take overall gets +0.02: below that it is noise, and fewer joins sound better.
The chosen lines are the best of several noisy readings, so their own scores flatter the comp: the last line printed
measures the finished file, compare that with sing.py's.

The scoring, choosing and joining here also serve convert_voice.py --passes, which comps several conversions of one take.

Joins: at the quietest point between two lines, for both takes together. Each line is set to the level the takes of
that line usually have (median), so the joins don't jump and a hushed verse stays hushed.

--reuse also lets a line come from another place in the song with the same words AND the same notes and rhythm, when that
is clearly better (0.05). Off by default: the same recording twice can be noticed.
"""
from __future__ import annotations
import argparse, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings; warnings.filterwarnings("ignore", message="pkg_resources")
import numpy as np
import common as C
import vocal_lib as V
import metrics as M
import sing

SR, HOME, REUSE = 48000, 0.02, 0.05
PADS = (0.4, 0.7, 1.0)                   # s of silence around a line for the three Whisper passes


def find_takes(work: Path, plan, extra) -> dict:
    """{name: {"path", "offset" (song time of its first sample), "chunk" (None = the whole song), "best"}}"""
    out = {}
    for ch in plan:
        for i, r in enumerate(sing.takes_for(work, ch)):           # best first
            out[r["take"]] = {"path": work / "vocal" / "takes" / "sep" / f"{r['take']}_vocals.wav", "offset": ch["t0"], "chunk": ch["name"], "best": i == 0}
    for f in extra or []:
        p = C.in_work(work, f)
        if not p.exists(): sys.exit(f"no take {f}")
        out[p.stem] = {"path": p, "offset": 0.0, "chunk": None, "best": False}
    return {k: t for k, t in out.items() if t["path"].exists()}


def level_db(y: np.ndarray, sr: int) -> float:
    """level of the louder half of a line (10 ms frames), so rests and breaths don't count"""
    h = sr // 100; e = np.sort(np.mean(np.square(y[:len(y) // h * h].reshape(-1, h), dtype=np.float64), 1))
    return round(10 * float(np.log10(np.mean(e[len(e) // 2:]) + 1e-12)), 2) if len(e) else -120.0


def score_line(y16: np.ndarray, t0: float, line: dict, words: bool) -> dict:
    """one line in one take; y16 = the line with some air, starting at song time t0"""
    r = M.note_check(y16, line["notes"], t0)
    a, b = int((line["t0"] - t0) * M.S), int((line["t1"] - t0) * M.S)
    r["level_db"] = level_db(y16[max(0, a):b], M.S)
    if words:
        want = line["text"].split(); hits = []; z = y16 * (0.7 / (np.abs(y16).max() + 1e-9))
        for pad in PADS:                                           # temperature 0: no random retries
            text, _ = V.whisper(np.pad(z, int(pad * M.S)), word_timestamps=False, temperature=0.0)
            hits.append(V.bag_recall(want, re.findall(r"[a-z']+", text.lower())))
            if pad == PADS[1]: r["heard"] = text[:100]
        r["words"] = round(float(np.mean(hits)), 3)
    return r


def total(r: dict, words: float = 1.0) -> float:
    """one line's score; words = the weight of the words heard"""
    return words * r.get("words", 0.0) + 0.35 * r["on"] / r["notes"] - 0.25 * r["lost"]


def score_takes(work: Path, takes: dict, lines, plan, words: bool, store: str = "vocal/comp_scores.json") -> dict:
    """{take: {line number: scores}}, kept in `store` and written after every take. A take may name the "lines" it
    has (default: its chunk's, or all) and an "id" that changes with its audio (default: the file's date)"""
    f = work / store; db = C.read_json(f) if f.exists() else {}
    for name, t in takes.items():
        mine = [ln for ln in lines if t["chunk"] in (None, V.chunk_of(plan, ln["t0"])["name"]) and ln["k"] in t.get("lines", [ln["k"]])]
        want = {"file": t.get("id") or f"{t['path'].stat().st_mtime_ns}", "words": words, "melody": [[x["midi"], round(x["t"], 3)] for ln in mine for x in ln["notes"]]}
        if db.get(name, {}).get("made_from") == want: continue
        print(f"  scoring {name}: {len(mine)} lines", flush=True)
        rows = {}
        for ln in mine:
            a = max(t["offset"], ln["t0"] - 0.35)
            y = V.load_mono(t["path"], M.S, a - t["offset"], ln["t1"] + 0.5 - t["offset"])
            rows[str(ln["k"])] = score_line(y, a, ln, words)
        db[name] = {"made_from": want, "lines": rows}; C.write_json(f, db)
    return {n: db[n]["lines"] for n in takes}


def twins(lines) -> dict:
    """{line number: [lines with the same words, notes and rhythm]}"""
    sig = lambda ln: (ln["text"], tuple((x["midi"], round(x["beat"] - ln["notes"][0]["beat"], 3), round(x["dur"], 3)) for x in ln["notes"]))
    return {ln["k"]: [o["k"] for o in lines if o is not ln and sig(o) == sig(ln)] for ln in lines}


def choose(lines, takes, scores, reuse: bool, old: dict, words: float = 1.0) -> dict:
    same, pick = twins(lines) if reuse else {}, {}
    for ln in lines:
        k = str(ln["k"]); rows = []
        for src in [ln["k"], *same.get(ln["k"], [])]:
            for n, q in scores.items():
                if str(src) in q:
                    rows.append((total(q[str(src)], words) + HOME * takes[n]["best"] - REUSE * (src != ln["k"]), n, src))
        rows.sort(key=lambda r: (-r[0], r[1], r[2]))
        if old.get(k, {}).get("keep"): pick[k] = old[k]; continue
        if not rows: continue
        s, n, src = rows[0]; q = scores[n][str(src)]
        pick[k] = {"text": ln["text"], "take": n, "from_line": src, "keep": False, "score": round(s, 3),
                   **{f: q[f] for f in ("words", "on", "octave", "lost", "notes", "heard") if f in q},
                   "next": [f"{b}{'' if l == ln['k'] else f' (line {l})'}: {z:.2f}" for z, b, l in rows[1:4]]}
    return pick


def table(pick: dict):
    """print the choice, a line each"""
    for k, p in pick.items():
        print(f"L{k:>3s} {p['text'][:38]:38s} <- {p['take']}{'' if str(p['from_line']) == k else ' line ' + str(p['from_line'])}"
              f"{'  (kept)' if p.get('keep') else ''}" + (f"  words {p['words']:.0%}" if "words" in p else "") + f"  on {p.get('on')}/{p.get('notes')}"
              + (f"  octave {p['octave']}" if p.get("octave") else "") + (f"  LOST {p['lost']}" if p.get("lost") else ""))


def join(work: Path, lines, takes, scores, pick, base: list[str] | None = None, choice: str = "vocal/comp.json") -> np.ndarray:
    """the chosen lines as one song-length vocal (mono, 48 kHz, gated to the notes). base: the takes whose level a line
    is set to (default: sing.py's); choice: the file a wrong "take" was written in, for the message"""
    N = int(V.song_length_s(work) * SR); out = np.zeros(N, np.float32); audio = {}
    by = {ln["k"]: ln for ln in lines}; seq = [ln for ln in lines if str(ln["k"]) in pick]
    base = base or [n for n, t in takes.items() if t["chunk"]] or list(takes)[:1]           # sing.py's takes set the level of a line
    lev = {}
    for ln in lines:
        v = [scores[n][str(ln["k"])]["level_db"] for n in base if str(ln["k"]) in scores[n] and scores[n][str(ln["k"])]["lost"] < len(ln["notes"])]
        if v: lev[ln["k"]] = float(np.median(v))
    clips = []
    for ln in seq:
        p = pick[str(ln["k"])]; n, src = p["take"], by.get(int(p.get("from_line", ln["k"])))
        if n not in takes or src is None or str(src["k"]) not in scores[n]:
            sys.exit(f"{choice} line {ln['k']}: take \"{n}\" does not sing line {p.get('from_line', ln['k'])}. Takes: {', '.join(takes)}")
        if n not in audio: audio[n] = V.load_mono(takes[n]["path"], SR)
        have = scores[n][str(src["k"])]["level_db"]
        g = float(np.clip(lev.get(ln["k"], np.median(list(lev.values()) or [have])) - have, -12, 12))
        off = takes[n]["offset"] + ln["t0"] - src["t0"]                             # song time of the take's first sample, for this line
        a, b = ln["t0"] - 0.35, ln["t1"] + 0.6
        # a reused line brings its own neighbours: stop before their words
        i = src["k"] - 1; mv = ln["t0"] - src["t0"]
        if mv and i and src["t0"] - lines[i - 1]["t1"] < 0.95:
            a = V.quietest(*V.cut_range(lines[i - 1]["t1"] + mv, ln["t0"]), SR, (audio[n], off, 1.0))[0]
        if mv and i + 1 < len(lines) and lines[i + 1]["t0"] - src["t1"] < 0.95:
            b = V.quietest(*V.cut_range(ln["t1"], lines[i + 1]["t0"] + mv), SR, (audio[n], off, 1.0))[0]
        clips.append({"y": audio[n], "off": off, "gain": 10 ** (g / 20), "a": max(0.0, a), "b": b, "ln": ln})
    for p, q in zip(clips, clips[1:]):
        if q["ln"]["t0"] - p["ln"]["t1"] < 0.95:                                   # one shared cut
            t, _ = V.quietest(*V.cut_range(p["ln"]["t1"], q["ln"]["t0"]), SR, (p["y"], p["off"], p["gain"]), (q["y"], q["off"], q["gain"]))
            p["b"], q["a"] = min(p["b"], t), max(q["a"], t) if q["off"] != p["off"] else t
    f = int(.006 * SR)                                                             # 12 ms crossfade, centred on the cut
    for c in clips:
        i, j = int(round(c["a"] * SR)) - f, int(round(c["b"] * SR)) + f; i = max(0, i); j = min(N, j)
        o = int(round(c["off"] * SR)); z = np.zeros(j - i, np.float32)
        u, v = max(i, o), min(j, o + len(c["y"]))
        if v > u: z[u - i:v - i] = c["y"][u - o:v - o] * c["gain"]
        z[:2 * f] *= np.linspace(0, 1, 2 * f); z[-2 * f:] *= np.linspace(1, 0, 2 * f)
        out[i:j] += z
    out *= V.note_gate(N, 0.0, SR, V.lead_notes(work))
    pk = float(np.abs(out).max())
    if pk > 0.98: out *= 0.98 / pk
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--takes", nargs="+", help="more song-aligned vocals to choose from")
    ap.add_argument("--choose", action="store_true", help="choose again (lines with \"keep\": true stay)")
    ap.add_argument("--reuse", action="store_true", help="a line may come from a line with the same words and notes elsewhere")
    ap.add_argument("--no-words", action="store_true", help="skip Whisper: notes only")
    a = ap.parse_args()
    work = C.work_dir(a.work); plan = V.plan_of(work)
    if not plan: sys.exit("nothing is sung: score/lyrics.json has no lines")
    lines = V.phrases(V.lead_notes(work)); f = work / "vocal" / "comp.json"
    old = C.read_json(f) if f.exists() else {}
    takes = find_takes(work, plan, [*old.get("extra_takes", []), *(a.takes or [])])
    if not takes: sys.exit("no scored takes: run scripts/vocal/sing.py (--seeds 4 or more gives a real choice), or give --takes")
    V.keep_awake()
    scores = score_takes(work, takes, lines, plan, not a.no_words)
    if a.choose or not old:
        if old: C.write_json(work / "vocal" / f"comp_{time.strftime('%Y%m%d-%H%M%S')}.json", old)      # never lose a hand-made choice
        pick = choose(lines, takes, scores, a.reuse, old.get("lines", {}))
        C.write_json(f, {"how": "change a line's \"take\" (names in \"takes\") and run comp.py again; \"keep\": true protects it from --choose",
                         "takes": list(takes), "extra_takes": sorted({*old.get("extra_takes", []), *(a.takes or [])}), "lines": pick})
        table(pick)
    else:
        pick = old["lines"]; new = [n for n in takes if n not in old.get("takes", [])]
        print("using vocal/comp.json as it is" + (f"; not considered yet: {', '.join(new)} (--choose picks again)" if new else ""))
    miss = [str(ln["k"]) for ln in lines if str(ln["k"]) not in pick]
    if miss: print(f"no take sings line(s) {', '.join(miss)}: left silent")
    dst = work / "vocal" / "lead_comp.wav"
    V.write_vocal(dst, join(work, lines, takes, scores, pick), SR)
    r = M.score(work, dst, 0.0, words=not a.no_words); n = M.note_check(V.load_mono(dst, M.S), V.lead_notes(work))
    used = len({p["take"] for p in pick.values()})
    print(f"wrote vocal/lead_comp.wav: {len(pick)} lines from {used} take(s)")
    print(f"  measured on the finished file: {M.summary_line(r)}\n  notes on pitch {n['on']}/{n['notes']}, an octave off {n['octave']}, lost {n['lost']}")
    C.log(work, f"comp.py: {len(pick)} lines from {used} take(s) of {len(takes)}. {M.summary_line(r)}; notes on {n['on']}/{n['notes']}, lost {n['lost']}")


if __name__ == "__main__":
    main()
