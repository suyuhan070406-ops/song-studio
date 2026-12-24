"""Give the AI lead vocal the user's OWN timbre with Seed-VC (zero-shot singing voice conversion).

ONLY FOR THE USER'S OWN VOICE. The script refuses to run unless song.json vocal.user_voice.consent says, in
words, that the reference is the user's own voice. Never use it on anyone else's voice.

    python scripts/vocal/convert_voice.py <work> [--chunks A,B] [--reference vocal/user_reference.wav]
                                                 [--source vocal/lead.wav] [--steps 40] [--cfg 0.7] [--harmony]
                                                 [--prompt-s 9] [--max-window-s 20] [--strength 0.9] [--plan]
                                                 [--loose 0] [--passes 1] [--choose] [--doubles] [--no-words]
                                                 [--out vocal/lead_user.wav] [--engine phrases|inference]

Reads  <work>/vocal/lead.wav (the AI lead, gated; scripts/vocal/sing.py), vocal/user_reference.wav
       (scripts/vocal/prepare_reference.py), vocal/pick.json (the chunk plan; else it is recomputed),
       vocal/guide.wav, score/*, song.json (vocal.user_voice.consent)
Writes <work>/vocal/lead_user.wav (song length, 48 kHz), vocal/voice_report.json, with --harmony also
       vocal/harmony_user.wav, reports/pitch_plan_<source>.md (what was corrected, which notes are silent),
       vocal/vc/ (the pitch track and plan, windows/: one file per converted window; engine.log);
       with --passes 2 or more: vocal/voice_passes.json (which pass sings every line: edit it by hand), with --doubles
       vocal/double_L.wav and double_R.wav. With --out NAME.wav the report and the choice are ..._NAME.json
Runs   scripts/vocal/vc_engine.py with Seed-VC's own python (common.SEEDVC_DIR/.venv) in common.SEEDVC_DIR.
Resumable: a window whose audio, pitch curve, reference and settings have not changed is not converted again.
       Windows of earlier settings stay in vocal/vc/windows/ (they are slow to make); delete them when done.

Why: the user wants to hear their own timbre, not their own pronunciation or pitch. Voice conversion does
exactly that split: the words, the accent, the pitch and the timing come from the source singer (the AI lead,
sung from a standard-accent TTS guide) and only the timbre comes from the reference. Expect the speaker
similarity to the user (resemblyzer cosine, in voice_report.json) to rise clearly after conversion while the
pitch on the written notes stays the same. For scale: two different recordings of one person usually score
higher than a converted vocal does, because singing and speech differ; the rise is what to look for.

How (--engine phrases, the default):
- The take's pitch is read, checked against the score and corrected BEFORE the voice is made
  (scripts/vocal/pitch_plan.py), so an octave slip of the detector never reaches the new voice.
- The model works on 30 s at a time, prompt included. The prompt is --prompt-s seconds of the reference (cut at a
  pause); the voice print still comes from all of it. The rest is for the song: windows of whole lyric lines, at
  most --max-window-s, cut where the take is quietest (vocal_lib.line_windows).
- --harmony converts the same take a second time with the curve moved by the written interval: the harmony in
  the user's timbre, straight from the model. scripts/vocal/harmony.py makes one from the finished lead instead.
- --plan stops before anything runs in Seed-VC and prints the windows.

Natural, not mechanical:
- --loose 1.0 frees the pitch movement before the voice is made (pitch_plan.py: less of the guide's clock-like
  vibrato, some drift). Off by default; the first thing to try when a vocal sounds like a machine.
- --passes N converts the take N times (seeds --seed, --seed + 1, ...) and keeps the best pass of every line. The model
  starts from noise, and the seed matters a lot: on one hard passage 53% of the words were heard in one pass and 89% in
  another. A line's score = 0.35 x share of notes on pitch - 0.25 per lost note + 0.4 x words heard (comp.py's score with
  the words counting less: in a conversion a lost note is a hole in the voice, a blurred word is not).
  Each pass costs a full conversion; finished ones are kept, so --passes 3 after --passes 1 only makes two more.
- The choice is in vocal/voice_passes.json and works like comp.json: change a line's "pass", run the same command again,
  and it is only joined again. --choose picks again ("keep": true protects a line). A new take or new settings pick again
  by themselves; the old choice is kept with its date.
- --doubles (needs --passes 3 or more) also joins each line's second and third best pass as two more voices, for
  mix_vocal.py --doubles. They are other readings of the line, never the lead again. With --loose they also move apart in
  pitch, as two takes of a person do; their timing is the same.
--engine inference is the older way, Seed-VC's own inference.py per chunk. It fills up to 25 s of the 30 with the
reference, so the song is converted in pieces of about 5 s with seams inside words (lost words) and with the
detector's raw pitch (octave drops). It stays for comparison. It is never used on its own when the default fails.

Settings: the singing model (f0-conditioned: it follows the given pitch), 40 diffusion steps, cfg 0.7, no
automatic pitch shift, fp32. After conversion: back to 48 kHz, each piece's loudness matched to the source, the
same note gate as sing.py, short fades.

Memory: Seed-VC and the ACE-Step server together can overload a 24 GB Mac (a short test then takes several
times longer). If the server is up and nothing else needs it, stop it first (python
scripts/band/ace_server.py --stop stops only a server that script started). This script never stops it.
"""
from __future__ import annotations
import argparse, hashlib, json, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import vocal_lib as V
import metrics as M
import pitch_plan as P
import comp as K

SR = 48000
ENGINE = Path(__file__).resolve().parent / "vc_engine.py"
MODEL_S = 29.5                          # the model's window is 30 s, prompt included
WORDS = 0.4                             # weight of the words heard when choosing between passes (comp.py: 1)

SIMILARITY = r"""
import json, sys, librosa
from resemblyzer import VoiceEncoder, preprocess_wav
enc = VoiceEncoder("cpu")
def emb(p, o=0.0, d=None):
    return enc.embed_utterance(preprocess_wav(librosa.load(p, sr=16000, offset=o, duration=d)[0]))
a = json.loads(sys.argv[1]); ref = emb(a["reference"]); out = {}
for k, (p, o, d) in a["files"].items():
    out[k] = round(float(emb(p, o, d) @ ref), 3)
print(json.dumps(out))
"""


def seedvc_python() -> str:
    return str(Path(C.SEEDVC_DIR) / ".venv" / "bin" / "python")


def similarity(reference: Path, files: dict) -> dict:
    """resemblyzer cosine similarity of each file (path, offset s, duration s) to the reference, run with
    Seed-VC's python (resemblyzer is installed there)"""
    r = subprocess.run([seedvc_python(), "-c", SIMILARITY,
                        json.dumps({"reference": str(reference), "files": {k: [str(p), o, d] for k, (p, o, d) in files.items()}})],
                       capture_output=True, text=True)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": (r.stderr or r.stdout)[-500:]}


def convert_chunk(work: Path, ch: dict, seg: np.ndarray, ref: Path, steps: int, cfg: float, src_id: str) -> np.ndarray:
    """Seed-VC on one chunk -> converted audio at 48 kHz, same length as seg"""
    import soxr
    vc = C.sub(work, "vocal", "vc")
    inp = vc / f"in_{ch['name']}.wav"
    res = vc / f"vc_in_{ch['name']}_{ref.stem}_1.0_{steps}_{cfg}.wav"
    side = vc / f"{ch['name']}.json"
    want = {"source": src_id, "t0": ch["t0"], "t1": ch["t1"], "reference": str(ref), "steps": steps, "cfg": cfg}
    if not (res.exists() and side.exists() and C.read_json(side) == want):
        C.write_audio(inp, seg, SR, "PCM_16")
        print(f"  {ch['name']}: Seed-VC on {len(seg) / SR:.1f} s ...", flush=True)
        r = subprocess.run([seedvc_python(), "inference.py", "--source", str(inp), "--target", str(ref),
                            "--output", str(vc), "--diffusion-steps", str(steps), "--length-adjust", "1.0",
                            "--inference-cfg-rate", str(cfg), "--f0-condition", "True", "--auto-f0-adjust", "False",
                            "--semi-tone-shift", "0", "--fp16", "False"], cwd=C.SEEDVC_DIR, capture_output=True, text=True)
        if r.returncode != 0 or not res.exists():
            sys.exit(f"Seed-VC failed on chunk {ch['name']}:\n{(r.stderr or r.stdout)[-1500:]}")
        C.write_json(side, want)
    y, ysr = C.read_audio(res)
    y = y.mean(1)
    if ysr != SR:
        y = soxr.resample(y, ysr, SR).astype(np.float32)
    return np.pad(y, (0, max(0, len(seg) - len(y))))[:len(seg)]


def run_engine(vc: Path, *args):
    """vc_engine.py in Seed-VC's folder; progress on screen, everything else in vocal/vc/engine.log. If it stops, say
    why and stop: another engine is the user's decision, not a silent fallback."""
    log = vc / "engine.log"
    with open(log, "w") as f:
        p = subprocess.Popen([seedvc_python(), str(ENGINE), *map(str, args)], cwd=C.SEEDVC_DIR, stdout=subprocess.PIPE, stderr=f, text=True)
        for line in p.stdout:
            f.write(line); f.flush()
            if line.startswith("  "): print(line.rstrip(), flush=True)
    if p.wait() != 0:
        tail = [x for x in re.split(r"[\r\n]+", log.read_text(errors="replace")) if x.strip() and not re.search(r"it/s|s/it", x)][-8:]
        sys.exit(f"the voice engine stopped during \"{args[0]}\" (exit {p.returncode}):\n   " + "\n   ".join(tail) +
                 f"\nfull log: {log}\nFinished windows are kept: fix the cause and run the same command again. "
                 "(--engine inference is the older converter, with seams inside words.)")


def windows_for(plan: list[dict], lines: list[dict], y: np.ndarray, max_s: float, H=None) -> list[dict]:
    """windows of whole lines; each stays inside one chunk, so that --chunks and the report stay per chunk. With H
    (harmony notes): only the lines that have a harmony, cut off cleanly from the lines that don't"""
    under = lambda ln: H is None or any(h["t"] < ln["t1"] and h["t"] + h["d"] > ln["t0"] for h in H)
    g = [{**ln, "group": (V.chunk_of(plan, ln["t0"])["name"], under(ln))} for ln in lines]
    return [{**w, "chunk": w["group"][0]} for w in V.line_windows(g, y, SR, max_s) if w["group"][1]]


def prompt_length(ref: Path, prompt_s: float) -> float:
    """the prompt ends in a pause of the reference near prompt_s, not inside a word (the model carries on from it)"""
    y, sr = C.read_audio(ref); y = y.mean(1); d = len(y) / sr
    if d <= prompt_s + 0.5: return round(d, 2)
    return V.quietest(max(1.0, prompt_s - 1.5), prompt_s + 0.5, sr, (y, 0.0, 1.0))[0]


def convert_phrases(work: Path, a, plan, want, ref: Path, src: Path, x: np.ndarray, consent: str):
    """the default way -> ({"lead", "harm", "double_L", "double_R": audio, as asked for}, chunks converted, facts for the report)"""
    import soxr
    vc = C.sub(work, "vocal", "vc"); wd = C.sub(vc, "windows")
    y = x.mean(1); lines = V.phrases(V.lead_notes(work)); H = V.lead_notes(work, "harmony_vocal")
    wins = {"lead": windows_for(plan, lines, y, a.max_window_s)}
    if a.harmony:
        if not H: sys.exit("--harmony: no harmony_vocal notes in score/tracks.json (set \"harmony\": true on a section in song.json)")
        wins["harm"] = windows_for(plan, lines, y, a.max_window_s, H)
    prompt = prompt_length(ref, a.prompt_s); longest = max(w["t1"] - w["t0"] for ws in wins.values() for w in ws)
    seeds = [a.seed + p for p in range(a.passes)]
    print(f"prompt {prompt:.1f} s of the reference; {sum(map(len, wins.values()))} windows of whole lines, longest {longest:.1f} s"
          + (f"; the lead {a.passes} times" if a.passes > 1 else ""))
    for key, ws in wins.items():
        for w in ws: print(f"  {key} {w['chunk']}: {w['t0']:7.2f}-{w['t1']:7.2f} s  lines {', '.join(map(str, w['lines']))}")
    if prompt + longest > MODEL_S:
        sys.exit(f"prompt + longest window = {prompt + longest:.1f} s, but the model sees 30 s: lower --prompt-s or --max-window-s")
    if a.plan: return None
    ranges = P.track_ranges(wins["lead"])
    fid = hashlib.sha1(np.round(y * 32767).astype(np.int16).tobytes() + repr(ranges).encode()).hexdigest()[:12]
    track = vc / f"pitch_track_{src.stem}_{fid}.npz"
    if not track.exists():
        print("reading the pitch of the take ...", flush=True)
        run_engine(vc, "pitch", src, track, *[v for r in ranges for v in r])
    pf = vc / f"pitch_plan_{src.stem}.npz"
    curves, rows = P.write_plan(work, src, pf, ranges, track, a.strength, a.loose, seeds)
    rid = hashlib.sha1(ref.read_bytes()).hexdigest()
    loud = lambda w: np.abs(y[int(w["t0"] * SR):int(w["t1"] * SR)]).max(initial=0) > 1e-4
    for key, ws in wins.items():
        for w in ws:
            if not loud(w): print(f"  {key} {w['chunk']}: {w['t0']:.2f}-{w['t1']:.2f} s is silent in the source, skipped")
        ws[:] = [w for w in ws if loud(w)]

    def job(key, seed, curve_file, curve):
        """one conversion of the whole take: its windows, each with its file. The name says what the window was made from:
        anything changed = a new file"""
        ws = []
        for w in wins[key]:
            i, j = int(round(w["t0"] * 100)), int(round(w["t1"] * 100)) + 2
            made_of = (w["t0"], w["t1"], rid, prompt, a.steps, a.cfg, seed) + ((a.loose,) if a.loose else ())
            h = hashlib.sha1(np.round(y[int(w["t0"] * SR):int(w["t1"] * SR)] * 32767).astype(np.int16).tobytes()
                             + np.round(curve[key][i:j], 2).tobytes() + repr(made_of).encode()).hexdigest()[:12]
            ws.append({**w, "out": str(wd / f"{key}_{w['chunk']}_{w['t0']:07.2f}_{h}.wav")})
        return {"src": str(src), "ref": str(ref), "prompt_s": prompt, "steps": a.steps, "cfg": a.cfg, "seed": seed + (500 if key == "harm" else 0),
                "f0": str(curve_file), "key": key, "all": ws, "windows": [{k: w[k] for k in ("t0", "t1", "out")} for w in ws if w["chunk"] in want]}

    def convert(jobs):
        if any(not Path(w["out"]).exists() for j in jobs for w in j["windows"]):
            jf = vc / "jobs.json"; C.write_json(jf, {"consent": consent, "jobs": [{k: v for k, v in j.items() if k != "all"} for j in jobs]})
            run_engine(vc, "convert", jf)

    def audio(j):
        """(the converted windows as one song-length vocal, gated to the notes; the chunks that are complete)"""
        key, ws = j["key"], j["all"]
        have = [c["name"] for c in plan if any(w["chunk"] == c["name"] for w in ws)
                and all(Path(w["out"]).exists() for w in ws if w["chunk"] == c["name"])]
        z = np.zeros(len(x), np.float32); f = int(.02 * SR); gate_notes = V.lead_notes(work) if key == "lead" else H
        for w in ws:
            if w["chunk"] not in have: continue
            i = int(round(w["t0"] * SR)); m = min(len(x) - i, int(round((w["t1"] - w["t0"]) * SR))); seg = y[i:i + m]
            v, r = C.read_audio(w["out"]); v = soxr.resample(v.mean(1), r, SR) if r != SR else v.mean(1)
            v = np.pad(v, (0, max(0, m - len(v))))[:m]
            l0, l1 = C.lufs(np.stack([seg, seg], 1), SR), C.lufs(np.stack([v, v], 1), SR)
            if np.isfinite(l0) and np.isfinite(l1): v = v * 10 ** ((l0 - l1) / 20)
            v = v * V.note_gate(m, w["t0"], SR, gate_notes, floor_db=-40.0 if key == "lead" else -90.0)
            v[:f] *= np.linspace(0, 1, f); v[-f:] *= np.linspace(1, 0, f)              # neighbours overlap by exactly this fade
            z[i:i + m] += v.astype(np.float32)
        return z, have

    leads = {f"s{s}": job("lead", s, *curves[s]) for s in seeds}
    harm = job("harm", seeds[0], *curves[seeds[0]]) if a.harmony and not (a.loose and a.passes > 1) else None
    convert([*leads.values(), *([harm] if harm else [])])
    facts = {"windows": len(wins["lead"]), "longest_window_s": round(longest, 1), "prompt_s": prompt, "seed": a.seed, "passes": a.passes,
             "loose": a.loose, "pitch_strength": a.strength,
             "octave_slips_fixed": sum(1 for r in rows if r["octave"]), "notes_set_to_the_score": sum(r["what"] in ("set", "filled") for r in rows),
             "notes_with_no_sound": [f"{r['syl']}@{r['t']:.2f}" for r in rows if r["what"] == "no sound"]}
    if a.passes == 1:
        lead, have = audio(leads[f"s{a.seed}"]); out = {"lead": lead}
        if (work / "vocal" / f"voice_passes{a.tag}.json").exists(): print(f"  note: vocal/voice_passes{a.tag}.json is only used with --passes 2 or more")
    else:
        made_from = hashlib.sha1((fid + rid + repr((prompt, a.steps, a.cfg, a.seed, a.strength, a.loose, a.max_window_s))).encode()).hexdigest()[:12]
        out, have, pick = best_of(work, a, plan, lines, {n: (j, *audio(j)) for n, j in leads.items()}, made_from)
        facts["lines"] = pick
        if a.harmony and not harm:      # every line's harmony moves with the pass that sings the line
            c = curves[seeds[0]][1]["harm"].copy(); sung = [ln for ln in lines if str(ln["k"]) in pick]
            for n, ln in enumerate(sung):
                i = int(50 * (sung[n - 1]["t1"] + ln["t0"])) if n else 0; j = int(50 * (ln["t1"] + sung[n + 1]["t0"])) if n + 1 < len(sung) else len(c)
                c[i:j] = curves[int(pick[str(ln["k"])]["pass"][1:])][1]["harm"][i:j]
            hf = pf.with_name(f"{pf.stem}_harmony.npz"); np.savez(hf, harm=c); harm = job("harm", seeds[0], hf, {"harm": c}); convert([harm])
    if harm: out["harm"] = audio(harm)[0]
    return out, [c for c in plan if c["name"] in have], facts


def best_of(work: Path, a, plan, lines, passes: dict, made_from: str):
    """--passes: the best pass of every line, with comp.py's scoring (words count less) and joining.
    passes = {name: (job, audio, complete chunks)} -> ({"lead", with --doubles also "double_L", "double_R"}, chunks, the choice)"""
    vc = work / "vocal" / "vc"; takes = {}; name = f"voice_passes{a.tag}.json"; f = work / "vocal" / name
    for n, (j, z, have) in passes.items():
        p = vc / f"pass{a.tag}_{n}.wav"; C.write_audio(p, z, SR, "FLOAT")
        takes[n] = {"path": p, "offset": 0.0, "chunk": None, "best": False, "id": hashlib.sha1(repr([w["out"] for w in j["all"]] + have).encode()).hexdigest()[:12],
                    "lines": [ln["k"] for ln in lines if V.chunk_of(plan, ln["t0"])["name"] in have]}
    takes = {n: t for n, t in takes.items() if t["lines"]}
    if not takes: return {"lead": np.zeros(0, np.float32)}, [], {}
    scores = K.score_takes(work, takes, lines, plan, not a.no_words, f"vocal/vc/pass_scores{a.tag}.json")
    mean = {n: np.mean([K.total(r, WORDS) for r in q.values()]) for n, q in scores.items()}
    takes[max(mean, key=mean.get)]["best"] = True                  # on a near tie the best pass overall: fewer joins
    old = C.read_json(f) if f.exists() else {}; hand = {k: {**p, "take": p["pass"], "from_line": int(k)} for k, p in old.get("lines", {}).items()}
    again = a.choose or old.get("made_from") != made_from
    if again:
        lost = [k for k, p in hand.items() if p.get("keep") and p["take"] not in takes]; hand = {k: p for k, p in hand.items() if p["take"] in takes}
        if lost: print(f"  line(s) {', '.join(lost)}: the pass kept there is not in this run, chosen again")
    pick = K.choose(lines, takes, scores, False, hand, WORDS)
    if old and again:                                              # never lose a hand-made choice
        C.write_json(f.with_name(f"{f.stem}_{time.strftime('%Y%m%d-%H%M%S')}.json"), old)
        print(f"choosing the passes again{'' if a.choose else ': the take or the settings changed'} (the old choice is kept with its date)")
    elif old:
        new = [n for n in takes if n not in old.get("passes", [])]; pick = {**pick, **{k: p for k, p in hand.items() if k in pick}}
        print(f"using vocal/{name} as it is" + (f"; not considered yet: {', '.join(new)} (--choose picks again)" if new else ""))
        gone = sorted({p["take"] for p in pick.values()} - set(takes))
        if gone: sys.exit(f"vocal/{name} uses pass {', '.join(gone)}, this run has {', '.join(takes)}: give the same --passes and --seed as before, or --choose")
        for k, p in pick.items():                                  # the scores of the pass that is really used
            r = scores[p["take"]].get(k, {}); p.update({q: r[q] for q in ("words", "on", "octave", "lost", "notes", "heard") if q in r})
            if r: p["score"] = round(K.total(r, WORDS), 3)
    K.table(pick)
    lead = K.join(work, lines, takes, scores, pick, list(takes), f"vocal/{name}")
    show = {k: {"text": p["text"], "pass": p["take"], **{q: v for q, v in p.items() if q not in ("text", "take", "from_line")}} for k, p in pick.items()}
    C.write_json(f, {"how": "change a line's \"pass\" (names in \"passes\") and run convert_voice.py again with the same options; "
                            "\"keep\": true protects it from --choose", "made_from": made_from,
                     "passes": list(takes) if again else sorted({*old["passes"]}), "lines": show})
    out = {"lead": lead}
    if a.doubles:
        rest = {k: sorted((n for n in takes if n != p["take"] and k in scores[n] and scores[n][k]["lost"] < scores[n][k]["notes"] / 2),
                          key=lambda n: -K.total(scores[n][k], WORDS)) for k, p in pick.items()}
        for i, side in enumerate("LR"):
            out[f"double_{side}"] = K.join(work, lines, takes, scores, {k: {"take": r[i], "from_line": int(k)} for k, r in rest.items() if len(r) > i}, list(takes))
            for k, r in rest.items():
                if len(r) > i: show[k][f"double_{side}"] = r[i]
        if not a.loose: print("  note: without --loose the doubles sing exactly the lead's pitch curve; --loose 1 makes them sound like more than one take")
    return out, [c["name"] for c in plan if any(c["name"] in h for _, _, h in passes.values())], show


def convert_chunks(work: Path, a, plan, want, ref: Path, src: Path, x: np.ndarray):
    """the older way (--engine inference): Seed-VC's inference.py on each chunk"""
    notes = V.lead_notes(work)
    src_id = f"{src.name}:{src.stat().st_mtime_ns}"
    out, done = np.zeros(len(x), np.float32), []
    vc = work / "vocal" / "vc"
    for ch in plan:
        a0, b0 = int(ch["t0"] * SR), min(len(x), int(ch["t1"] * SR))
        seg = x[a0:b0].mean(1)
        side = vc / f"{ch['name']}.json"
        cached = side.exists() and C.read_json(side).get("source") == src_id
        if ch["name"] not in want and not cached:
            continue
        if np.abs(seg).max() < 1e-4:
            print(f"  {ch['name']}: silent in the source, skipped"); continue
        y = convert_chunk(work, ch, seg, ref, a.steps, a.cfg, src_id)
        l0 = C.lufs(np.stack([seg, seg], 1), SR); l1 = C.lufs(np.stack([y, y], 1), SR)
        if np.isfinite(l0) and np.isfinite(l1):
            y = y * 10 ** ((l0 - l1) / 20)
        y = y * V.note_gate(len(y), ch["t0"], SR, notes)
        f = int(.03 * SR); r = min(len(y), int(.3 * SR))
        y[:f] *= np.linspace(0, 1, f); y[len(y) - r:] *= np.linspace(1, 0, r)
        out[a0:b0] += y
        done.append(ch)
        print(f"  {ch['name']}: {ch['t0']:.2f}-{ch['t1']:.2f} s converted", flush=True)
    return {"lead": out}, done, {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--chunks", help="only convert these chunks now, e.g. A (chunks converted earlier are reused)")
    ap.add_argument("--reference", help="timbre reference (default vocal/user_reference.wav)")
    ap.add_argument("--source", default="vocal/lead.wav", help="the vocal to convert, relative to the work folder")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=0.7)
    ap.add_argument("--engine", choices=["phrases", "inference"], default="phrases",
                    help="phrases: whole lines, pitch checked against the score (default); inference: Seed-VC's own inference.py per chunk")
    ap.add_argument("--prompt-s", type=float, default=9.0, help="seconds of the reference used as the prompt")
    ap.add_argument("--max-window-s", type=float, default=20.0, help="longest window of lyric lines")
    ap.add_argument("--strength", type=float, default=0.9, help="how far each note's centre moves to the written pitch (0-1)")
    ap.add_argument("--seed", type=int, default=1, help="another seed = another reading of the same take")
    ap.add_argument("--loose", type=float, default=0.0, help="0-1: free the pitch movement before converting (try 1.0 when the vocal sounds mechanical)")
    ap.add_argument("--passes", type=int, default=1, help="convert N times (seeds --seed, --seed + 1, ...) and keep the best pass of every line")
    ap.add_argument("--choose", action="store_true", help="with --passes: choose again (lines with \"keep\": true stay)")
    ap.add_argument("--doubles", action="store_true", help="with --passes 3 or more: also vocal/double_L.wav and double_R.wav from the passes the lead does not use")
    ap.add_argument("--no-words", action="store_true", help="skip Whisper: choose and report by notes only")
    ap.add_argument("--out", default="vocal/lead_user.wav", help="where the converted vocal goes, e.g. another take of the same lines for a double")
    ap.add_argument("--harmony", action="store_true", help="also convert a harmony from the same take -> vocal/harmony_user.wav")
    ap.add_argument("--plan", action="store_true", help="print the windows and stop (nothing runs in Seed-VC)")
    a = ap.parse_args()
    if a.engine == "inference" and (a.harmony or a.plan or a.loose or a.passes > 1):
        ap.error("--harmony, --plan, --loose and --passes need the default engine (phrases)")
    if not 0 <= a.loose <= 1: ap.error("--loose goes from 0 to 1")
    if a.passes < 1: ap.error("--passes: 1 or more")
    if a.doubles and a.passes < 3: ap.error("--doubles needs --passes 3 or more: the lead and two other readings of every line")
    work = C.work_dir(a.work); dst = C.in_work(work, a.out)
    a.tag = "" if dst == work / "vocal" / "lead_user.wav" else f"_{dst.stem}"
    uv = V.user_voice(work)                                   # exits unless consent is given in words
    ref = C.in_work(work, a.reference) if a.reference else work / "vocal" / "user_reference.wav"
    ref = (work / ref if not ref.is_absolute() else ref).resolve()   # absolute: Seed-VC runs in its own folder
    if not ref.exists():
        sys.exit(f"no reference {ref.name}: run scripts/vocal/prepare_reference.py first")
    src = work / a.source
    if not src.exists():
        sys.exit(f"no {a.source}: run scripts/vocal/sing.py first")
    if not a.plan and (not (Path(C.SEEDVC_DIR) / "inference.py").exists() or not Path(seedvc_python()).exists()):
        sys.exit(f"Seed-VC not found at {C.SEEDVC_DIR} (config \"seedvc_dir\"; it needs its own .venv)")
    plan = V.plan_of(work)
    want = set(a.chunks.split(",")) if a.chunks else {c["name"] for c in plan}
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "band")); import ace_client as A
        if A.health():
            print("note: the ACE-Step server is running; with both models loaded, conversion can be several times "
                  "slower on a 24 GB Mac (this script does not stop it)")
    except Exception:
        pass
    x, _ = C.read_audio(src, SR)
    if not a.plan: V.keep_awake()
    r = (convert_phrases(work, a, plan, want, ref, src, x, uv["consent"]) if a.engine == "phrases" else
         convert_chunks(work, a, plan, want, ref, src, x))
    if r is None: return
    out, done, facts = r
    vc = work / "vocal" / "vc"
    if not done:
        sys.exit("nothing converted")
    shown = str(dst.relative_to(work)) if dst.is_relative_to(work) else str(dst)
    clicks = {dst.name: V.write_vocal(dst, out["lead"], SR)}
    if "harm" in out:
        clicks["harmony_user.wav"] = V.write_vocal(work / "vocal" / "harmony_user.wav", out["harm"], SR)
        print("wrote vocal/harmony_user.wav (mix it with mix_vocal.py --harmony vocal/harmony_user.wav)")
    if "double_L" in out:
        for k in ("double_L", "double_R"): clicks[f"{k}.wav"] = V.write_vocal(work / "vocal" / f"{k}.wav", out[k], SR)
        print("wrote vocal/double_L.wav and double_R.wav (mix_vocal.py --doubles vocal/double_L.wav vocal/double_R.wav)")
    missing = [c["name"] for c in plan if c not in done]
    print(f"wrote {shown} ({len(done)} chunk(s){'; not yet converted: ' + ','.join(missing) if missing else ''})")

    # report: is it the user's timbre, and is the singing intact?
    rep = {"reference": ref.name, "source": a.source, "out": shown, "consent": uv.get("consent"), "chunks": {},
           **({"lines": facts.pop("lines")} if "lines" in facts else {}), "clicks_repaired_s": clicks,
           "settings": {"engine": a.engine, "steps": a.steps, "cfg": a.cfg, "f0_condition": True, **facts}}
    notes = V.lead_notes(work)
    files = {}
    for ch in done:
        d = ch["t1"] - ch["t0"]
        files[f"{ch['name']}_ai"] = (src, ch["t0"], d); files[f"{ch['name']}_user"] = (dst, ch["t0"], d)
    sim = similarity(ref, files)
    for ch in done:
        row = {"speaker_similarity": {"ai_lead": sim.get(f"{ch['name']}_ai"), "converted": sim.get(f"{ch['name']}_user")}}
        for tag, path in (("ai_lead", src), ("converted", dst)):
            seg = C.read_audio(path, SR)[0][int(ch["t0"] * SR):int(ch["t1"] * SR)]
            tmp = vc / f"check_{ch['name']}_{tag}.wav"; C.write_audio(tmp, seg, SR, "PCM_16")
            r = M.score(work, tmp, offset=ch["t0"], words=not a.no_words)
            row[tag] = {k: r.get(k) for k in ("pitch_within_50c", "pitch_within_50c_oct", "note_coverage", "word_recall", "words_on_time",
                                              "vibrato_share", "guide_copy", "vocal_lufs")}
            mine = [n for n in notes if V.chunk_of(plan, n["t"])["name"] == ch["name"]]        # note by note: lost words, octave drops
            row[tag]["notes_check"] = M.note_check(V.load_mono(path, M.S, ch["t0"], ch["t1"]), mine, ch["t0"])
        rep["chunks"][ch["name"]] = row
        print(f"  {ch['name']}: similarity to the reference {row['speaker_similarity']['ai_lead']} (AI) -> "
              f"{row['speaker_similarity']['converted']} (converted); pitch {row['ai_lead']['pitch_within_50c']} -> "
              f"{row['converted']['pitch_within_50c']} (octave-tolerant {row['ai_lead']['pitch_within_50c_oct']} -> "
              f"{row['converted']['pitch_within_50c_oct']}); words {row['ai_lead']['word_recall']} -> {row['converted']['word_recall']}")
        n0, n1 = row["ai_lead"]["notes_check"], row["converted"]["notes_check"]
        print(f"     of {n1['notes']} notes: on pitch {n0['on']} -> {n1['on']}, an octave off {n0['octave']} -> {n1['octave']}, "
              f"lost {n0['lost']} -> {n1['lost']}" + (f"  ({', '.join(n1['bad'][:6])})" if n1["bad"] else ""))
    if "error" in sim:
        rep["speaker_similarity_error"] = sim["error"]
    C.write_json(work / "vocal" / f"voice_report{a.tag}.json", rep)
    print(f"wrote vocal/voice_report{a.tag}.json")


if __name__ == "__main__":
    main()
