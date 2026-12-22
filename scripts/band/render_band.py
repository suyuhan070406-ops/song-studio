"""The AI band: ACE-Step covers of the instrumental demo, rendered in chunks of whole sections, every take scored
against the score, the best take per chunk kept, and the chunks stitched on bar lines into one band take.

    python scripts/band/render_band.py <work> [--seeds 2] [--noise 0.25] [--sections "Verse 1,Chorus"]
                                              [--target 30 --min 20 --max 60] [--model base] [--no-render] [--plan]

Reads  <work>/demo/demo_instrumental.wav, score/form.json, song.json (style caption, key, section cues)
Writes <work>/band/chunks/Kxx_bAAA-BBB_src.wav, _lyrics.txt, _seed<S>_n<NN>[b].wav (b = from a bright demo; + .json log)
       <work>/band/chunks/scores.json (every take's scores, cached), <work>/band/pick.json (plan, all scores, pick)
       <work>/band/band_take.wav (the stitched band, same length and rate as the demo), a note in <work>/log.md

Needs the ACE-Step server (scripts/band/ace_server.py). Resumable: takes that exist are not rendered again, so
an interrupted run just continues; --no-render only rescores, picks and stitches what exists. Every take of
the current demo tone (demo/levels.json "tone") competes in the pick, including other seeds or --noise values
from earlier runs; takes of the other tone are kept but left out. --model only checks that the server runs
that model (it is chosen when the server starts: ace_server.py --model base).

What the lessons behind each choice are:
- Chunks, not one long cover. A single cover of a whole long song kept the arrangement's shape but drifted
  off the chords; short covers (about 20-60 s) follow the demo's harmony and dynamics much better. Chunks are
  whole sections, chosen automatically from score/form.json so that each is close to --target seconds; a
  section longer than --max is split at its subsections, or else at bar lines.
- Cover strength 1.0 with cover_noise_strength ("--noise") on the PyTorch server: the cover starts from the
  demo's own latents plus noise, which keeps the written chords. Higher noise strength = closer to the demo
  (more MIDI-like), lower = freer (more like a band, more chord drift).
- Each chunk is rendered with one extra bar of the demo before and after it (the overlap), and the seams are
  cut ON the section downbeat with a short equal-power crossfade (about 10 ms before to 30 ms after the bar
  line): the new section's first hit masks the seam, and the two takes never play the same bar for long, so
  there is no flamming. Long crossfades between two different performances smear the beat.
- Chunks keep their own level. Matching levels on the overlap misjudged a quiet intro by several dB; the
  section-to-section loudness arc is set later, in the mix. (If the stitched take peaks over 0 dBFS, the whole
  take is lowered to -1 dBFS: one gain for everything.)
- Section tags as lyrics. The first tag must be the section that actually plays at the chunk's first downbeat:
  a generic leading "[Instrumental]" tag made the model treat the opening as an instrumental lead-in and enter
  many seconds late (every event shifted by the same amount). So every section gets its own tag, marked
  instrumental ("[Verse 1 - instrumental]"), and a one-bar overlap is not tagged at all.
- Vocal words are removed from the caption (the band is rendered without a singer; vocal words invite humming).
- Every take is scored: chords heard (scripts/check/chords.py: share of bars whose written chord is heard),
  timing against the demo (onset envelopes, local lag per 2 bars; on time = within 60 ms), and how close it is
  to the demo itself ("copy", log-mel correlation, 1.0 = the demo). The pick is the best chords + 0.5 x on-time;
  among takes within 0.02 of the best (a near tie), the one least like the demo (more like a real band) wins.
"""
from __future__ import annotations
import argparse, math, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "check"))
import numpy as np
import common as C
import ace_client as A
import chords as CH

PAD_BARS = 1                    # demo bars rendered before and after each chunk (the overlap)
XF_PRE, XF_POST = 0.010, 0.030  # crossfade around each seam's downbeat (seconds before / after)
ON_TIME_S = 0.060               # a 2-bar window is "on time" when its lag to the demo is within this
VOCAL_WORDS = re.compile(r"vocal|voice|singer|singing|sung|choir|rap\b|lyric|falsetto|croon|harmon(y|ies) vocal", re.I)


# ------------------------------------------------------------------ plan
def units(form: C.Form, max_s: float) -> list[dict]:
    """sections in order as (name, first bar, bars); a section longer than max_s is split at its subsections,
    or else into equal parts on bar lines (in whole multiples of 2 bars where possible)"""
    out = []
    for s in form.sections:
        L = s["bars"] * form.bar_s
        kids = [c for c in form.subsections if c.get("parent") == s["name"]]
        if L <= max_s:
            out.append({"names": [s["name"]], "bar": s["start_bar"], "bars": s["bars"]})
        elif kids:
            out += [{"names": [c["name"]], "bar": c["start_bar"], "bars": c["bars"], "parent": s["name"]} for c in kids]
        else:
            k = math.ceil(L / max_s); step = max(1, round(s["bars"] / k / 2) * 2) if s["bars"] >= 2 * k else 1
            b = 0
            while b < s["bars"]:
                n = min(step, s["bars"] - b) if b + step < s["bars"] - step // 2 else s["bars"] - b
                out.append({"names": [s["name"]], "bar": s["start_bar"] + b, "bars": n, "part": True}); b += n
    return out


def plan(form: C.Form, target: float, lo: float, hi: float) -> list[dict]:
    """group consecutive units into chunks close to `target` seconds, inside [lo, hi] when possible (DP)"""
    U = units(form, hi); n = len(U)
    def cost(i, j):                                   # units i..j-1 as one chunk
        L = sum(u["bars"] for u in U[i:j]) * form.bar_s
        c = (L - target) ** 2
        if L > hi and j - i > 1: c += 1e6
        if L < lo: c += 100 * (lo - L) ** 2
        return c
    best = [0.0] + [math.inf] * n; prev = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j):
            v = best[i] + cost(i, j)
            if v < best[j]: best[j], prev[j] = v, i
    cuts, j = [], n
    while j > 0: cuts.append((prev[j], j)); j = prev[j]
    chunks = []
    for k, (i, j) in enumerate(reversed(cuts)):
        b0 = U[i]["bar"]; b1 = U[j - 1]["bar"] + U[j - 1]["bars"]          # [b0, b1) 1-based bars
        names = list(dict.fromkeys(nm for u in U[i:j] for nm in u["names"]))
        chunks.append({"name": f"K{k + 1:02d}_b{b0:03d}-{b1 - 1:03d}", "sections": names, "bar0": b0, "bar1": b1})
    return chunks


def src_span(form: C.Form, ch: dict, n_audio: int, sr: int, last: bool) -> tuple[int, int, int]:
    """(first sample, end sample, first bar) of a chunk's source audio: one bar of overlap each side; the
    last chunk runs to the end of the demo (its tail rings out)"""
    pb0 = max(1, ch["bar0"] - PAD_BARS)
    i0 = int(round(form.bar_to_s(pb0) * sr))
    i1 = n_audio if last else min(n_audio, int(round(form.bar_to_s(ch["bar1"] + PAD_BARS) * sr)))
    return i0, i1, pb0


# ------------------------------------------------------------------ text for the model
def caption(spec: dict, form: C.Form) -> str:
    style = spec.get("style", {})
    items = [t.strip() for t in str(style.get("caption", "")).split(",") if t.strip()]
    items = [t for t in items if not VOCAL_WORDS.search(t)]
    ts = spec.get("time_signature", form.d.get("time_signature", "4/4"))
    words = ["instrumental", f"{A.ace_bpm(form.bpm, ts)} bpm"]
    if spec.get("key"): words.append(str(spec["key"]))
    words.append(f"{ts} time")
    return ", ".join(items + words)


def lyrics(spec: dict, form: C.Form, pb0: int, pb1: int, bar0: int) -> str:
    """one tag per section (or subsection) that plays at least 2 bars inside the source span [pb0, pb1)
    (1-based bars), in order, always including the one at the chunk's first downbeat bar0; each marked
    instrumental. Cues from song.json."""
    cue = {s["name"]: s.get("cue") for s in spec.get("sections", [])}
    lines = []
    for s in form.sections:
        kids = [c for c in form.subsections if c.get("parent") == s["name"]]
        for x in kids or [s]:
            a, b = x["start_bar"], x["start_bar"] + x["bars"]
            if min(b, pb1) - max(a, pb0) < 2 and not a <= bar0 < b: continue
            nm = s["name"] if not kids else x["name"]
            c = cue.get(x["name"]) or cue.get(s["name"])
            lines.append(f"[{nm} - instrumental{', ' + c if c else ''}]")
    return "\n".join(lines) or "[Instrumental]"


# ------------------------------------------------------------------ scores
def _mono22(x, sr):
    import librosa
    y = x.mean(1) if x.ndim > 1 else x
    return librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y


def timing(take: np.ndarray, src: np.ndarray, form: C.Form, off_s: float, dur_s: float) -> dict:
    """local lag of the take against the demo it covers, per 2-bar window (onset envelopes, +-1 beat search,
    ties broken towards zero lag). Both mono at 22050 Hz."""
    import librosa
    hop = 512; fps = 22050 / hop
    ot = librosa.onset.onset_strength(y=take, sr=22050, hop_length=hop)
    os_ = librosa.onset.onset_strength(y=src, sr=22050, hop_length=hop)
    maxlag = max(1, int(round(form.beat_s * fps))); win = max(8, int(round(2 * form.bar_s * fps)))
    a0 = int(off_s * fps); a1 = min(int((off_s + dur_s) * fps), len(os_), len(ot))
    lags = []
    for w0 in range(a0, a1 - win + 1, max(1, win // 2)):
        s = os_[w0:w0 + win]
        if s.std() < 1e-3 or s.max() < 0.5: continue
        s = (s - s.mean()) / (s.std() + 1e-9); best, bl = -9.0, 0
        for lag in range(-maxlag, maxlag + 1):
            if w0 + lag < 0 or w0 + lag + win > len(ot): continue
            t = ot[w0 + lag:w0 + lag + win]
            r = float(np.mean(s * (t - t.mean()) / (t.std() + 1e-9))) - 0.05 * abs(lag) / maxlag
            if r > best: best, bl = r, lag
        lags.append(bl / fps)
    if not lags: return {"on_time": None, "lag_ms": None, "windows": 0}
    lags = np.array(lags)
    return {"on_time": round(float(np.mean(np.abs(lags) <= ON_TIME_S)), 3),
            "lag_ms": round(float(np.median(lags)) * 1000), "windows": len(lags)}


def copy_of_demo(take: np.ndarray, src: np.ndarray) -> float:
    """log-mel correlation with the demo it covers: 1.0 = the demo itself, lower = more re-performed"""
    import librosa
    n = min(len(take), len(src))
    A_ = np.log(librosa.feature.melspectrogram(y=take[:n], sr=22050, n_mels=64) + 1e-6)
    B_ = np.log(librosa.feature.melspectrogram(y=src[:n], sr=22050, n_mels=64) + 1e-6)
    return round(float(np.corrcoef(A_.ravel(), B_.ravel())[0, 1]), 3)


def score_take(wav: Path, src_wav: Path, form: C.Form, ch: dict, pb0: int) -> dict:
    x, sr = C.read_audio(wav); s, ssr = C.read_audio(src_wav)
    lu = C.lufs(x, sr)
    t, sm = _mono22(x, sr), _mono22(s, ssr)
    off_s = form.bar_to_s(ch["bar0"]) - form.bar_to_s(pb0); dur_s = (ch["bar1"] - ch["bar0"]) * form.bar_s
    i0 = int(off_s * 22050)
    cs = CH.score(t[i0:], 22050, form, ch["bar0"] - 1, ch["bar1"] - ch["bar0"])
    tm = timing(t, sm, form, off_s, dur_s)
    cp = copy_of_demo(t[i0:i0 + int(dur_s * 22050)], sm[i0:i0 + int(dur_s * 22050)])
    ont = tm["on_time"] if tm["on_time"] is not None else 0.0
    heard = cs["heard"] if cs["heard"] is not None else 0.0
    return {"heard": cs["heard"], "root": cs["root"], "fit": cs["fit"], "got": cs["got"], **tm, "copy": cp,
            "lufs": round(lu, 1), "score": round(heard + 0.5 * ont, 3)}


def choose(takes: list[dict]) -> dict:
    best = max(t["score"] for t in takes)
    near = [t for t in takes if t["score"] >= best - 0.02]
    return min(near, key=lambda t: t["copy"])


# ------------------------------------------------------------------ stitch
def stitch(chunks: list[dict], files: list[Path], spans: list[tuple], form: C.Form, n: int, sr: int) -> np.ndarray:
    """place each chosen take at its source position; inside its own bars it has weight 1, and at each seam
    (the next chunk's first downbeat) an equal-power crossfade from XF_PRE before to XF_POST after"""
    out = np.zeros((n, 2), np.float64)
    pre, post = int(XF_PRE * sr), int(XF_POST * sr); m = pre + post
    th = np.linspace(0, np.pi / 2, m)
    for k, (ch, f, (i0, i1, _)) in enumerate(zip(chunks, files, spans)):
        x, _ = C.read_audio(f, sr)
        if x.shape[1] == 1: x = np.repeat(x, 2, 1)
        T0 = int(round(form.bar_to_s(ch["bar0"]) * sr)) if k else 0
        T1 = int(round(form.bar_to_s(ch["bar1"]) * sr)) if k < len(chunks) - 1 else n
        w = np.zeros(n); w[T0:T1] = 1.0
        if k:                     w[T0 - pre:T0 + post] = np.sin(th)
        if k < len(chunks) - 1:   w[T1 - pre:T1 + post] = np.cos(th)
        seg = np.zeros((n, 2)); e = min(n, i0 + len(x)); seg[i0:e] = x[:e - i0, :2]
        out += seg * w[:, None]
    return out.astype(np.float32)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="AI band take: ACE-Step covers of the demo, in section chunks")
    ap.add_argument("work")
    ap.add_argument("--seeds", type=int, default=2, help="takes per chunk (default 2)")
    ap.add_argument("--seed-base", type=int, default=1, help="seeds are seed-base, seed-base+1, ...")
    ap.add_argument("--noise", type=float, default=0.25, help="cover_noise_strength: 0 = from noise, 1 = the demo")
    ap.add_argument("--sections", help="comma list: only render chunks that contain these sections")
    ap.add_argument("--target", type=float, default=30.0, help="target chunk length (s)")
    ap.add_argument("--min", type=float, default=20.0); ap.add_argument("--max", type=float, default=60.0)
    ap.add_argument("--steps", type=int, default=32); ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--model", help="require the server to run this DiT: turbo or base (the model is chosen when the "
                                    "server starts: ace_server.py --model base); default: whatever it runs")
    ap.add_argument("--no-render", action="store_true", help="only score, pick and stitch existing takes")
    ap.add_argument("--plan", action="store_true", help="only print the chunk plan")
    a = ap.parse_args()

    work = C.work_dir(a.work); spec = C.load_spec(work); form = C.load_form(work)
    demo = work / "demo" / "demo_instrumental.wav"
    if not demo.exists(): sys.exit("no demo/demo_instrumental.wav: run scripts/score/render_demo.py first")
    x, sr = C.read_audio(demo)
    chunks = plan(form, a.target, a.min, a.max)
    spans = [src_span(form, ch, len(x), sr, k == len(chunks) - 1) for k, ch in enumerate(chunks)]
    cap = caption(spec, form)
    print(f"{len(chunks)} chunks (target {a.target:.0f}s), caption: {cap}")
    for ch, (i0, i1, _) in zip(chunks, spans):
        print(f"  {ch['name']}  {', '.join(ch['sections'])}  core {form.bar_to_s(ch['bar0']):.1f}-"
              f"{form.bar_to_s(ch['bar1']):.1f}s  rendered {i0 / sr:.1f}-{i1 / sr:.1f}s")
    if a.plan: return

    cdir = C.sub(work, "band", "chunks")
    want = {s.strip() for s in a.sections.split(",")} if a.sections else None
    named = {s["name"]: (s["start_bar"], s["start_bar"] + s["bars"]) for s in form.sections + form.subsections}
    if want:
        unknown = want - set(named)
        if unknown: sys.exit(f"unknown sections: {', '.join(sorted(unknown))} (known: {', '.join(named)})")
    seeds = [a.seed_base + i for i in range(a.seeds)]
    lv = work / "demo" / "levels.json"
    tone = (C.read_json(lv).get("tone") if lv.exists() else None) or "classic"
    bright = tone == "bright"
    tag = f"n{round(a.noise * 100):02d}" + ("b" if bright else "")   # takes of a bright demo never mix with the others
    if a.model and not a.no_render and A.health():
        have, want_m = A.server_model(), A.model_name(a.model)
        if have and have != want_m:
            sys.exit(f"the ACE-Step server runs {have}, not {want_m}: python scripts/band/ace_server.py --model {a.model}")
    ts = spec.get("time_signature", form.d.get("time_signature", "4/4"))

    # render
    for k, (ch, (i0, i1, pb0)) in enumerate(zip(chunks, spans)):
        src = cdir / f"{ch['name']}_src.wav"
        if not src.exists() or src.stat().st_mtime < demo.stat().st_mtime:
            if src.exists(): print(f"  demo is newer than {src.name}: rewritten (older takes of this chunk cover the old demo)")
            C.write_audio(src, x[i0:i1], sr, "PCM_16")
        pb1 = round(form.s_to_bar((i1) / sr))
        lyr = lyrics(spec, form, pb0, pb1, ch["bar0"]); (cdir / f"{ch['name']}_lyrics.txt").write_text(lyr + "\n")
        ch["lyrics"] = lyr
        if a.no_render: continue
        if want and not any(named[n][0] < ch["bar1"] and named[n][1] > ch["bar0"] for n in want): continue
        for seed in seeds:
            out = cdir / f"{ch['name']}_seed{seed}_{tag}.wav"
            if out.exists(): continue
            if not A.health():
                sys.exit(f"ACE-Step not answering at {A.API}: start it with scripts/band/ace_server.py")
            print(f"render {out.name} ({(i1 - i0) / sr:.1f}s)", flush=True)
            try:
                A.cover(src, out, cap, lyr, (i1 - i0) / sr, form.bpm, spec.get("key", ""), ts, seed,
                        noise=a.noise, strength=1.0, steps=a.steps, guidance=a.guidance, model=a.model)
            except Exception as e:      # a server that dies mid-take (e.g. out of memory) loses that take only
                print(f"  take failed: {str(e)[:200]}")
                if not A.health():
                    sys.exit("ACE-Step stopped answering. Restart it (scripts/band/ace_server.py) and run this "
                             "again: finished takes are kept and skipped.")

    # score every take that exists (cached by file name and time)
    cache_p = cdir / "scores.json"; cache = C.read_json(cache_p) if cache_p.exists() else {}
    picks, files, complete = [], [], True
    for ch, (i0, i1, pb0) in zip(chunks, spans):
        src = cdir / f"{ch['name']}_src.wav"; takes = []
        for w in sorted(cdir.glob(f"{ch['name']}_seed*.wav")):   # every take of this chunk and demo tone, any seed or noise
            if ".part" in w.name: continue                         # an unfinished download
            if w.stem.endswith("b") != bright: continue             # a take of the other demo tone
            key = w.name; mt = w.stat().st_mtime
            if key not in cache or cache[key].get("mtime") != mt:
                cache[key] = {**score_take(w, src, form, ch, pb0), "mtime": mt}
                C.write_json(cache_p, cache)
            m = re.search(r"_seed(\d+)_n(\d+)", w.stem)
            takes.append({"file": w.name, "seed": int(m.group(1)) if m else None,
                          "noise": int(m.group(2)) / 100 if m else None,
                          **{k: v for k, v in cache[key].items() if k != "mtime"}})
        for t in takes:
            print(f"  {t['file']:34s} chords {t['heard'] if t['heard'] is not None else float('nan'):5.0%}  "
                  f"root {t['root'] if t['root'] is not None else float('nan'):5.0%}  on time "
                  f"{t['on_time'] if t['on_time'] is not None else float('nan'):5.0%} (lag {t['lag_ms']} ms)  "
                  f"copy {t['copy']:.2f}  {t['lufs']:.1f} LUFS")
        best = choose(takes) if takes else None
        if best is None: complete = False
        picks.append({**{k: v for k, v in ch.items()}, "core_s": [form.bar_to_s(ch["bar0"]), form.bar_to_s(ch["bar1"])],
                      "src_s": [i0 / sr, i1 / sr], "takes": takes, "pick": best["file"] if best else None})
        files.append(cdir / best["file"] if best else None)
        if best: print(f"{ch['name']}: pick {best['file']}")
        else: print(f"{ch['name']}: no take yet")

    used = sorted({(C.read_json(cdir / t["file"].replace(".wav", ".json")).get("server_model") or "unknown")
                   for c in picks for t in c["takes"] if t["file"] == c["pick"] and (cdir / t["file"].replace(".wav", ".json")).exists()})
    pk = {"settings": {"noise": a.noise, "strength": 1.0, "steps": a.steps, "guidance": a.guidance, "model": used or a.model,
                       "demo_tone": tone,
                       "target_s": a.target, "pad_bars": PAD_BARS, "crossfade_s": [XF_PRE, XF_POST],
                       "caption": cap, "pick_rule": "max chords + 0.5 x on_time; within 0.02 of best -> least copy"},
          "chunks": picks}
    if not complete:
        C.write_json(work / "band" / "pick.json", pk)
        print("band_take.wav not written: some chunks have no take (render them, or run without --sections)")
        return
    take_p = work / "band" / "band_take.wav"
    old_pk = C.read_json(work / "band" / "pick.json") if (work / "band" / "pick.json").exists() else {}
    same = [c.get("pick") for c in old_pk.get("chunks", [])] == [p["pick"] for p in picks]
    if same and take_p.exists() and take_p.stat().st_mtime > max(f.stat().st_mtime for f in files) \
            and take_p.stat().st_mtime > demo.stat().st_mtime and "band_take" in old_pk:
        pk["band_take"] = old_pk["band_take"]; C.write_json(work / "band" / "pick.json", pk)
        print(f"band/band_take.wav is up to date (same picks); chords heard {pk['band_take']['heard']:.0%} of bars")
        return
    y = stitch(chunks, files, spans, form, len(x), sr)
    pk_lin = float(np.abs(y).max())
    if pk_lin > 0.999:                         # one overall gain only: the chunks keep their relative levels
        y *= 0.891 / pk_lin; print(f"  peak {20 * np.log10(pk_lin):+.1f} dBFS: whole take lowered to -1 dBFS")
    C.write_audio(take_p, y, sr)
    tot = CH.score(_mono22(y, sr), 22050, form)
    pk["band_take"] = {k: tot[k] for k in ("heard", "root", "fit")}
    C.write_json(work / "band" / "pick.json", pk)
    print(f"wrote band/band_take.wav ({len(y) / sr:.1f}s, {C.lufs(y, sr):.1f} LUFS, peak "
          f"{20 * np.log10(np.abs(y).max() + 1e-12):.1f} dBFS); chords heard {tot['heard']:.0%} of bars")
    C.log(work, "render_band: " + "; ".join(f"{p['name']} <- {p['pick']}" for p in picks)
          + f". Noise {a.noise}, {a.seeds} seeds. Band take chords heard {tot['heard']:.0%}.")


if __name__ == "__main__":
    main()
