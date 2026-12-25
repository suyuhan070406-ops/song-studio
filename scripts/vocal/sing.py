"""The AI singer: ACE-Step re-sings the sung guide over the band, chunk by chunk; the best take of each chunk is
kept, its vocal pulled out with Demucs, and the takes are joined into one lead vocal gated to the written notes.

    python scripts/vocal/sing.py <work> [--chunks A,B] [--seeds 2 | --seeds 11,12] [--guide-db 3] [--noise 0.25]
                                        [--strength 1.0] [--over FILE] [--solo] [--max-chunk-s 90] [--steps 32] [--plan] [--build]

Reads  <work>/vocal/guide.wav (scripts/vocal/guide.py), band/band_take.wav (else demo/demo_instrumental.wav),
       score/lyrics.json, score/tracks.json, score/form.json, song.json (style.caption, key)
Writes <work>/vocal/takes/  <chunk>_src_g+3.wav (what the model covers), <chunk>_lyrics.txt,
                            <chunk>_n25_g+3_s<seed>.wav (+ .json: the exact request), sep/<take>_vocals.wav,
                            score_<take>.json (scripts/vocal/metrics.py)
       <work>/vocal/pick.json (the chunk plan, every take's numbers, the pick per chunk, the joined lead's numbers)
       <work>/vocal/lead.wav (gated to the written notes) and vocal/lead_ungated.wav, both song length, 48 kHz
Needs the ACE-Step server (python scripts/band/ace_server.py starts it; a running one is reused).
Resumable: every file that exists is reused, so a stopped run continues where it stopped.

--plan   print the chunk plan and stop.      --build   no rendering: pick from the scored takes and join.

How and why:
- Chunks. The sung sections are grouped into chunks (vocal_lib.chunk_plan): a new chunk after a long
  instrumental gap or when a chunk would get too long for the model. Each chunk starts one bar before its first
  section, so a pickup into the first line is inside it and the model hears a bar of the band first.
- The source of each cover = the band + the guide, the guide about 3 dB above the band (--guide-db) where it
  sings, so it is clearly the lead and its words and notes are what the model follows.
- Cover noise 0.25 (--noise): the cover starts from the source's own latents plus a little noise, so it keeps
  the guide's notes and timing but re-sings them in a human voice. With the cover starting from pure noise (or on
  a code path that ignores the noise setting), the model only gets a rough outline of the guide: the words came
  in seconds late and many were unclear. scripts/band/ace_server.py runs the path that honours it.
- A second, freer round (optional): --over vocal/lead_comp.wav --strength 0.6 --noise 0.15. The source is then the
  best SUNG take instead of the synthetic guide, and the model may leave it: on one song the fine pitch movement
  that was still the guide's fell from a correlation of 0.45 to 0.3-0.35, with the notes as good as before. Then choose the best
  line of all rounds with comp.py. Notes: --noise is how CLOSE the cover starts to its source (1 = a copy);
  --strength below 1 lets the last steps run without it.
- --solo: a cappella. The source is the guide alone, the caption asks for one singer alone in a dry room, and nothing has
  to be separated from a band afterwards. On one full song the words heard in a take rose from about 78 % (best lines of
  many takes over the band) to 81-96 % in the very first solo takes, without the watery sound a separated vocal has. Use
  --noise 0.1 for most seeds (freer, clearer, now and then a wrong note) and 0.25 for one or two (every note right), then
  comp.py. Chunks are cut shorter (45 s). The caption is song.json vocal.caption, else a plain one is made: ask for a clean,
  relaxed, clearly pronounced voice. Words like "raspy", "cracked" or "slurred" are obeyed, and they cost the lyrics.
- Lyrics carry the section tags from lyrics.json. A chunk's lyrics never start with an [Instrumental] tag:
  chunks whose lyrics opened with one still sang the right notes but lost most of the words, while the same
  song's chunks without it stayed clear.
- Pick per chunk = pitch_within_50c + words_on_time + 0.5 * word_recall - 0.5 * max(0, guide_copy - 0.6):
  a usable vocal must first be ON the written notes and times, then clear, then not a copy of the TTS voice.
- The note gate (0.12 s before each written note to 0.35 s after it, -40 dB elsewhere) removes what the model
  sings where nothing is written (humming and ad-libs, a large share of an outro's singing) and the
  band bleed Demucs leaves between phrases. lead_ungated.wav keeps everything, for comparison.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import vocal_lib as V
import metrics as M

SR = 48000


def pick_score(r: dict) -> float:
    gc = r.get("guide_copy") or 0.0
    return round(r.get("pitch_within_50c", 0) + r.get("words_on_time", 0) + 0.5 * r.get("word_recall", 0)
                 - 0.5 * max(0.0, gc - 0.6), 3)


def make_src(work: Path, ch: dict, guide: Path, backing: Path, guide_db: float, gtag: str) -> Path:
    """band + guide for one chunk, the guide's loudness set to the band's + guide_db (both measured over the
    chunk, gated loudness, so the guide's rests do not count)"""
    tk = C.sub(work, "vocal", "takes")
    p = tk / f"{ch['name']}_src{gtag}.wav"; side = p.with_suffix(".json")
    want = {"t0": ch["t0"], "t1": ch["t1"], "guide_db": guide_db, "backing": backing.name,
            "backing_mtime": int(backing.stat().st_mtime), "guide_mtime": int(guide.stat().st_mtime)}
    if p.exists() and side.exists() and C.read_json(side) == want:
        return p
    if side.exists():                       # the chunk, the guide or the band changed: older takes no longer fit
        import shutil, time
        old = [f for f in list(tk.glob(f"{ch['name']}_*")) + list(tk.glob(f"score_{ch['name']}_*"))
               + list((tk / "sep").glob(f"{ch['name']}_*")) if f.is_file()]
        if old:
            dst = C.sub(tk, "superseded", time.strftime("%Y%m%d-%H%M%S"))
            for f in old: shutil.move(str(f), dst / f.name)
            print(f"  chunk {ch['name']}: source changed; {len(old)} older file(s) moved to {dst.relative_to(work)}")
    band, _ = C.read_audio(backing, SR); g, _ = C.read_audio(guide, SR)
    a, b = int(ch["t0"] * SR), min(len(band), int(ch["t1"] * SR))
    band = band[a:b]
    g = np.pad(g, ((0, max(0, b - len(g))), (0, 0)))[a:b]
    if band.shape[1] != g.shape[1]:
        g = np.repeat(g.mean(1, keepdims=True), band.shape[1], 1)
    lb, lg = C.lufs(band, SR), C.lufs(g, SR)
    if np.isfinite(lb) and np.isfinite(lg):
        g = g * 10 ** ((lb + guide_db - lg) / 20)
    x = band + g; pk = np.abs(x).max()
    if pk > 0.98: x = x * (0.98 / pk)
    C.write_audio(p, x.astype(np.float32), SR, "PCM_16")
    C.write_json(side, want)
    (tk / f"{ch['name']}_lyrics.txt").write_text(ch["lyrics"])
    return p


def solo_caption(spec: dict) -> str:
    v, st = spec.get("vocal") or {}, (spec.get("style") or {}).get("vocal") or {}
    if v.get("caption"): return v["caption"]
    return (f"Isolated lead vocal track, one {st.get('gender', '')} singer alone, a cappella, dry studio recording, close microphone. Warm natural voice, "
            f"relaxed, clean healthy tone, sincere, every word pronounced clearly in {st.get('accent', 'standard American')} English, natural breaths between "
            "phrases, long notes held plain and steady.").replace("one  singer", "one singer")


def make_solo_src(work: Path, ch: dict, guide: Path, gtag: str) -> Path:
    """the guide alone for one chunk"""
    p = C.sub(work, "vocal", "takes") / f"{ch['name']}_src{gtag}.wav"
    g, _ = C.read_audio(guide, SR); a, b = int(ch["t0"] * SR), int(ch["t1"] * SR); g = np.pad(g, ((0, max(0, b - len(g))), (0, 0)))[a:b].mean(1)
    if np.abs(g).max() > 1e-4: g = V.bright_consonants(g.astype(np.float64))      # the system voice has no "s" above 6 kHz, and the singer copies it
    f = int(.03 * SR); g[:f] *= np.linspace(0, 1, f); g[-f:] *= np.linspace(1, 0, f); g = g * (0.5 / (np.abs(g).max() + 1e-9))
    C.write_audio(p, np.stack([g, g], 1).astype(np.float32), SR, "PCM_16"); (p.parent / f"{ch['name']}_lyrics.txt").write_text(ch["lyrics"])
    return p


def solo_vocal(take: Path, out: Path) -> Path:
    """a take sung alone needs no separation: only the generator's steady 500 Hz whistles are taken out"""
    from band.detone import detone
    x, _ = C.read_audio(take, SR); C.write_audio(out, np.asarray(detone(x, SR)[0], np.float32), SR); return out


def takes_for(work: Path, ch: dict) -> list[dict]:
    """every scored take of this chunk that was made for the current chunk start"""
    out = []
    for f in sorted((work / "vocal" / "takes").glob(f"score_{ch['name']}_*.json")):
        r = C.read_json(f)
        if abs(r.get("offset_s", -1) - ch["t0"]) < 1e-3 and "pitch_within_50c" in r:
            out.append({**{k: v for k, v in r.items() if k not in ("heard", "take")},
                        "take": f.stem[len("score_"):], "pick_score": pick_score(r)})
    return sorted(out, key=lambda r: -r["pick_score"])


def build(work: Path, plan: list[dict], picks: dict) -> tuple[Path, Path]:
    notes = V.lead_notes(work)
    N = int(V.song_length_s(work) * SR)
    voc = np.zeros((N, 2), np.float32); raw = np.zeros((N, 2), np.float32)
    tk = work / "vocal" / "takes"
    for ch in plan:
        if ch["name"] not in picks:
            print(f"  {ch['name']}: no take yet, left silent"); continue
        v, _ = C.read_audio(tk / "sep" / f"{picks[ch['name']]['take']}_vocals.wav", SR)
        if v.shape[1] == 1: v = np.repeat(v, 2, 1)
        v = v[:max(0, min(len(v), int((ch["t1"] - ch["t0"]) * SR)))]
        f = int(.03 * SR); r = min(len(v), int(.5 * SR))
        v[:f] *= np.linspace(0, 1, f)[:, None]; v[len(v) - r:] *= np.linspace(1, 0, r)[:, None]
        i = int(ch["t0"] * SR); j = min(N, i + len(v))
        raw[i:j] += v[:j - i]
        voc[i:j] += (v * V.note_gate(len(v), ch["t0"], SR, notes)[:, None])[:j - i]
    lead, ung = work / "vocal" / "lead.wav", work / "vocal" / "lead_ungated.wav"
    C.write_audio(ung, raw, SR); V.write_vocal(lead, voc, SR)
    return lead, ung


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--chunks", help="only render these chunks, e.g. A,C (default: all)")
    ap.add_argument("--seeds", default="2", help="how many seeds per chunk (a count up to 20), or a list (e.g. 11,12)")
    ap.add_argument("--seed-base", type=int, default=1001, help="first seed when --seeds is a count")
    ap.add_argument("--guide-db", type=float, default=3.0, help="guide loudness relative to the band, dB")
    ap.add_argument("--noise", type=float, default=0.25, help="ACE-Step cover noise (0 = from noise, 1 = copy)")
    ap.add_argument("--strength", type=float, default=1.0, help="share of the steps that follow the source (below 1: a freer performance)")
    ap.add_argument("--over", metavar="FILE", help="sing over this vocal (song length, e.g. vocal/lead_comp.wav) instead of the synthetic guide")
    ap.add_argument("--solo", action="store_true", help="a cappella: the guide alone is the source, no band, no separation (clearer words)")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--max-chunk-s", type=float, help="longest chunk (default 90, with --solo 45)")
    ap.add_argument("--device", default="cpu", help="Demucs device (cpu or mps)")
    ap.add_argument("--plan", action="store_true", help="print the chunk plan and stop")
    ap.add_argument("--build", action="store_true", help="no rendering: pick and join the takes already scored")
    a = ap.parse_args()
    work = C.work_dir(a.work)
    spec, form = C.load_spec(work), C.load_form(work)
    plan = V.chunk_plan(work, a.max_chunk_s or (45.0 if a.solo else 90.0))
    if not plan:
        sys.exit("nothing is sung: score/lyrics.json has no lines")
    for ch in plan:
        print(f"chunk {ch['name']}: {ch['t0']:6.2f}-{ch['t1']:6.2f} s  ({ch['t1'] - ch['t0']:.1f} s)  "
              f"{' + '.join(ch['sections'])}")
    if a.plan:
        return
    guide = work / "vocal" / "guide.wav"
    if not guide.exists():
        sys.exit("no vocal/guide.wav: run scripts/vocal/guide.py first")
    want = set(a.chunks.split(",")) if a.chunks else {c["name"] for c in plan}
    unknown = want - {c["name"] for c in plan}
    if unknown:
        sys.exit(f"unknown chunk(s) {sorted(unknown)}; the plan has {[c['name'] for c in plan]}")
    seeds = ([int(s) for s in a.seeds.split(",")] if "," in a.seeds or int(a.seeds) > 20
             else [a.seed_base + k for k in range(int(a.seeds))])
    if not 0 < a.strength <= 1 or not 0 <= a.noise <= 1: sys.exit("--strength is above 0 and up to 1, --noise is 0 to 1")
    sung = C.in_work(work, a.over) if a.over else guide
    if not sung.exists(): sys.exit(f"--over: {sung} does not exist")
    gtag = ("_solo" if a.solo else f"_g{a.guide_db:+.0f}") + (f"_over-{sung.stem}" if a.over else "")
    free = f"_st{round(a.strength * 100)}" if a.strength < 1 else ""
    tk = C.sub(work, "vocal", "takes")
    V.keep_awake()

    if not a.build:
        from band import ace_client as A
        if not A.health():
            sys.exit(f"the ACE-Step server does not answer at {C.ACE_URL}: start it with python scripts/band/ace_server.py")
        backing = None if a.solo else V.backing_track(work)
        print((f"a cappella over {sung.name}" if a.solo else f"backing: {backing.relative_to(work)}; guide {a.guide_db:+.1f} dB over it") + f"; noise {a.noise}; seeds {seeds}")
        caption = solo_caption(spec) if a.solo else spec.get("style", {}).get("caption", "")
        for ch in plan:
            if ch["name"] not in want:
                continue
            src = make_solo_src(work, ch, sung, gtag) if a.solo else make_src(work, ch, sung, backing, a.guide_db, gtag)
            dur = (len(C.read_audio(src)[0]) / SR)
            for seed in seeds:
                name = f"{ch['name']}_n{round(a.noise * 100)}{free}{gtag}_s{seed}"
                take = tk / f"{name}.wav"
                if not take.exists():
                    A.cover(src, take, caption, ch["lyrics"], dur, form.bpm, spec.get("key", ""),
                            spec.get("time_signature", "4/4"), seed, noise=a.noise, strength=a.strength, steps=a.steps,
                            guidance=a.guidance)
                sc = tk / f"score_{name}.json"
                if sc.exists() and abs(C.read_json(sc).get("offset_s", -1) - ch["t0"]) < 1e-3:
                    continue
                print(f"  separating and scoring {name}", flush=True)
                sep = tk / "sep" / f"{name}_vocals.wav"; sep.parent.mkdir(exist_ok=True)
                sep = solo_vocal(take, sep) if a.solo else V.separate_vocals(take, sep, a.device)
                r = M.score(work, sep, offset=ch["t0"], guide=guide)
                C.write_json(sc, r)
                print(f"  {name}: {M.summary_line(r)}", flush=True)

    picks = {}
    for ch in plan:
        rows = takes_for(work, ch)
        if not rows:
            continue
        best = rows[0]
        picks[ch["name"]] = {"take": best["take"], "pick_score": best["pick_score"],
                             **{k: best.get(k) for k in ("pitch_within_50c", "words_on_time", "word_recall", "guide_copy")}}
        print(f"pick {ch['name']}: {best['take']}  score {best['pick_score']}  pitch {best['pitch_within_50c']:.0%}  "
              f"on time {best.get('words_on_time', 0):.0%}  words {best.get('word_recall', 0):.0%}  "
              f"guide-copy {best.get('guide_copy')}  ({len(rows)} take(s))")
    if not picks:
        sys.exit("no scored takes yet")
    lead, ung = build(work, plan, picks)
    lm = M.score(work, lead, 0.0, guide=guide)
    C.write_json(work / "vocal" / "pick.json",
                 {"plan": plan, "picks": picks, "takes": {ch["name"]: takes_for(work, ch) for ch in plan},
                  "settings": {"solo": a.solo, "guide_db": a.guide_db, "noise": a.noise, "strength": a.strength, "over": a.over, "steps": a.steps, "guidance": a.guidance},
                  "lead_metrics": {k: v for k, v in lm.items() if k != "heard"}})
    print(f"wrote vocal/lead.wav (gated to the notes) and vocal/lead_ungated.wav")
    print(f"  lead: {M.summary_line(lm)}")
    C.log(work, f"sing.py: picks {', '.join(k + '=' + v['take'] for k, v in picks.items())}. "
                f"Lead: {M.summary_line(lm)}")


if __name__ == "__main__":
    main()
