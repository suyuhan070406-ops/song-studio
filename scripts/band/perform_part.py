"""One written part, played alone by the AI: render it with the soundfont, let ACE-Step perform it as a solo, check every
note against the score, and put the best takes on the song's timeline as a clean stem of its own.

    python scripts/band/perform_part.py <work> --track "Piano" [--bars 5-24,45-56] --sounds "solo acoustic piano, ..."
    python scripts/band/perform_part.py <work> --part part.json                  # a new part that is not in the score
    ... [--seeds 3] [--noise 0.2,0.35] [--low-hz 170] [--source-only] [--check]

Reads  score/form.json, score/tracks.json (--track), or a part file:
       {"name": "Tenor Sax", "program": 66, "sounds": "solo tenor saxophone, slow ballad melody, close microphone",
        "notes": [[bar, beat, length in beats, MIDI note, velocity?], ...]}      (bar and beat count from 1)
Writes band/parts/<name>/src_<k>.wav (the sampled part), take_<k>_s<seed>.wav (the performances), notes.json,
       performance.wav (song length, best take of every window) and reports/perform_<name>.json
Needs  the ACE-Step server (scripts/band/ace_server.py), except with --source-only or --check
Next   level, equaliser and room are yours: compare performance.wav with the part it replaces, then save it as
       stems/<NN> <Name>.wav (master_band.py mixes every file in stems/) and set it in rig.json by its name.

Why: a sampled part gives itself away next to an AI band, and a stem separated from a mix carries the rest of the band
in it. Asked for ONE instrument alone, with the written part as the source, the model gives a real performance of
exactly those notes. The caption has to say that nothing else plays, or it adds a band: this script writes
"Solo ..., isolated track, no drums, no bass, no vocals" around --sounds.

What to know before you trust a take:
- "The note is there" is not enough. The check compares the LEVEL of every note with the sampled source; the model
  sometimes plays a low root 20-30 dB too quietly. --low-hz keeps the sampler below that frequency (170-200 Hz for a
  piano; leave it off for a bass or a solo wind).
- A take is more correct and less free than a band performance. Replace the bars that fail, not a part that lives.
- Short cues need company: the model wants 10 s or more, so rests under 3 bars stay inside one window.
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "score"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C

SR = 48000


def windows(notes: list[list], form, gap_bars: float = 3, max_s: float = 70.0) -> list[dict]:
    """notes [[start s, length s, midi, velocity], ...] grouped at long rests; each window starts a bar before its first note"""
    G = [[notes[0]]]
    for q in notes[1:]:
        end = max(a + d for a, d, *_ in G[-1])
        if q[0] - end >= gap_bars * form.bar_s - .01 or q[0] + q[1] - G[-1][0][0] > max_s: G.append([])
        G[-1].append(q)
    return [{"k": k, "t0": max(0.0, (int(g[0][0] / form.bar_s + 1e-6) - 1) * form.bar_s),
             "t1": max(max(a + d for a, d, *_ in g) + 1.6, g[0][0] + 9.0), "notes": g} for k, g in enumerate(G)]


def render_source(w: dict, program: int, seed: int) -> np.ndarray:
    """the window with the soundfont, a little uneven in time and touch: a stiff source gives a stiff performance"""
    import render_demo as RD
    r = np.random.default_rng(seed); at = {}; ev = []
    for a, d, m, v in w["notes"]:
        late = at.setdefault(round(a, 3), .012 + r.normal(0, .007)); ev.append([max(0.0, a - w["t0"] + late + r.uniform(0, .004)), d * .97, int(m), int(np.clip(v + r.normal(0, 4), 25, 122))])
    y = RD.render_track({"drums": False, "program": program, "events": sorted(ev)}, int((w["t1"] - w["t0"]) * SR), 1.0, C.SOUNDFONT)
    return y * (.5 / (np.abs(y).max() + 1e-9))


def note_levels(x: np.ndarray, w: dict) -> np.ndarray:
    """for every note: its 1st and 2nd partial against the loudest sound of that moment, dB"""
    import soxr
    m = soxr.resample(np.asarray(x, np.float64).mean(1), SR, 16000); N = 1 << 16; F = np.fft.rfftfreq(N, 1 / 16000); out = []
    for a, d, p, _ in w["notes"]:
        i = int((a - w["t0"] + .03) * 16000); z = m[i:i + int(np.clip(d * .9, .12, 1.6) * 16000)]
        if len(z) < 1000: out.append((-99.0, -99.0)); continue
        P = np.abs(np.fft.rfft(z * np.hanning(len(z)), N)); f0 = 440 * 2 ** ((p - 69) / 12); b = max(1.7 * 16000 / len(z), f0 * .02); top = P[(F > 35) & (F < 5000)].max() + 1e-12
        out.append(tuple(20 * np.log10(P[(F > h * f0 - b) & (F < h * f0 + b)].max() / top + 1e-6) for h in (1, 2)))
    return np.array(out)


def check(take: np.ndarray, src: np.ndarray, w: dict) -> dict:
    """notes as strong as the sampler has them (within 12 dB), and how much sounds that is not written"""
    import librosa, soxr
    L, T = note_levels(src, w), note_levels(take, w); ok = (T[:, 0] > L[:, 0] - 12) | ((T[:, 1] > L[:, 1] - 9) & (T[:, 0] > L[:, 0] - 20))
    q = lambda x: np.abs(librosa.cqt(soxr.resample(np.asarray(x, np.float64).mean(1), SR, 16000).astype(np.float32), sr=16000, hop_length=512, fmin=librosa.midi_to_hz(33), n_bins=144, bins_per_octave=24))
    c, d = q(src), q(take); n = min(c.shape[1], d.shape[1]); c, d = c[:, :n] / np.percentile(c, 99.5), d[:, :n] / np.percentile(d, 99.5); c = np.maximum(c, np.maximum(np.roll(c, 1, 0), np.roll(c, -1, 0)))
    weak = [{"t": round(float(a), 2), "midi": int(p), "db": round(float(T[i, 0] - L[i, 0]), 1)} for i, (a, _, p, _) in enumerate(w["notes"]) if not ok[i]]
    return {"notes": len(ok), "heard": round(float(ok.mean()), 3), "unwritten_db": round(float(10 * np.log10((d ** 2 * (c < .03)).sum() / (d ** 2).sum() + 1e-9)), 1), "weak": weak}


def split_low(take: np.ndarray, src: np.ndarray, hz: float) -> np.ndarray:
    """the sampler below hz, the performance above it, in the balance that the sampler has"""
    from scipy.signal import butter, sosfiltfilt
    n = min(len(take), len(src)); a, b = take[:n].astype(np.float64), src[:n].astype(np.float64); s = butter(4, hz, "lowpass", fs=SR, output="sos"); la, lb = sosfiltfilt(s, a, axis=0), sosfiltfilt(s, b, axis=0)
    on = np.abs(b).max(1) > 1e-3; r = lambda z: np.sqrt(np.mean(z[on] ** 2) + 1e-15)
    return a - la + lb * r(a - la) / r(b - lb)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work"); ap.add_argument("--track", help="a part of the score, by name"); ap.add_argument("--part", help="JSON file with a new part")
    ap.add_argument("--bars", help="only these bars, e.g. 5-24,45-56"); ap.add_argument("--sounds", help="the instrument, the player, the room: words for the caption")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--noise", default="0.2,0.35", help="cover noise, used in turn (0.2 freer, 0.35 closer to the source)")
    ap.add_argument("--low-hz", type=float, default=0, help="keep the sampler below this frequency"); ap.add_argument("--source-only", action="store_true"); ap.add_argument("--check", action="store_true", help="no rendering: judge and join the takes that exist")
    a = ap.parse_args(); work = C.work_dir(a.work); form, spec = C.load_form(work), C.load_spec(work)
    if bool(a.track) == bool(a.part): ap.error("give --track or --part")
    if a.part:
        P = C.read_json(C.in_work(work, a.part)); name, prog, sounds = P["name"], int(P["program"]), a.sounds or P.get("sounds")
        beats = form.bar_s / form.beat_s; N = [[form.bar_to_s(q[0]) + (q[1] - 1) * form.beat_s, q[2] * form.beat_s, int(q[3]), int(q[4]) if len(q) > 4 else 84] for q in P["notes"]]
        if any(not 1 <= q[1] < beats + 1 for q in P["notes"]): ap.error(f"a beat is outside 1-{beats:g}")
    else:
        t = next((t for t in C.load_tracks(work)["tracks"] if t["name"].lower() == a.track.lower()), None)
        if t is None or t["drums"]: sys.exit(f"no pitched part called {a.track!r}: " + ", ".join(t["name"] for t in C.load_tracks(work)["tracks"] if not t["drums"]))
        name, prog, sounds = t["name"], int(t["program"]), a.sounds; N = [[form.beat_to_s(e[0]), form.beat_to_s(e[1]), int(e[2]), int(e[3])] for e in t["events"]]
    if a.bars:
        R = [tuple(int(v) for v in (q.split("-") * 2)[:2]) for q in a.bars.split(",")]; N = [q for q in N if any(b0 <= form.s_to_bar(q[0] + .01) < b1 + 1 for b0, b1 in R)]
    if not N: sys.exit("no notes in these bars")
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_"); d = C.sub(work, "band", "parts", slug); W = windows(sorted(N), form)
    caption = f"Solo {re.sub(r'^solo ', '', (sounds or name).strip(), flags=re.I)}, isolated track, no drums, no bass, no other instruments, no vocals, one player close to the microphone"
    print(f"{name}: {len(N)} notes in {len(W)} window(s); caption: {caption}")
    for w in W:
        p = d / f"src_{w['k']}.wav"; x = render_source(w, prog, 11 + w["k"]); old = C.read_audio(p, SR)[0] if p.exists() else None
        if old is None or len(old) != len(x) or np.abs(old - x).max() > 2e-3:
            C.write_audio(p, x, SR)
            for f in d.glob(f"take_{w['k']}_s*.wav"): f.unlink()              # takes of an older version of the part
    if a.check and (d / "notes.json").exists(): caption = C.read_json(d / "notes.json")["caption"]
    else: C.write_json(d / "notes.json", {"name": name, "program": prog, "caption": caption, "windows": W})
    if a.source_only: print("sources in", d); return
    if not a.check:
        import ace_client as A
        if not A.health(): sys.exit(f"the ACE-Step server does not answer at {C.ACE_URL}: start it with python scripts/band/ace_server.py")
        ns = [float(v) for v in a.noise.split(",")]
        for s in range(a.seeds):
            for w in W:
                o = d / f"take_{w['k']}_s{s + 1}.wav"
                if not o.exists(): A.cover(d / f"src_{w['k']}.wav", o, caption, "[Instrumental]", w["t1"] - w["t0"], form.bpm, spec.get("key", ""), spec.get("time_signature", "4/4"), s + 1, noise=ns[s % len(ns)], quiet=True); print("  rendered", o.name, flush=True)
    import detone as D
    n = int((max(w["t1"] for w in W) + 1) * SR); n = max(n, int(form.seconds * SR)); out = np.zeros((n, 2)); rep = []
    for w in W:
        src = C.read_audio(d / f"src_{w['k']}.wav", SR)[0]; best = None
        for f in sorted(d.glob(f"take_{w['k']}_s*.wav")):
            x = D.detone(C.read_audio(f, SR)[0], SR)[0]; x = split_low(x, src, a.low_hz) if a.low_hz else x; r = {"take": f.name, **check(x, src, w)}; score = r["heard"] + .01 * min(25, -r["unwritten_db"]); rep.append(r | {"window": w["k"]})
            print(f"  window {w['k']} {f.name}: {r['heard']:.0%} of the notes at strength, unwritten sound {r['unwritten_db']} dB" + (f", weak: {', '.join(str(q['midi']) + '@' + str(q['t']) for q in r['weak'][:6])}" if r["weak"] else ""))
            if best is None or score > best[0]: best = (score, x, f.name)
        if best is None: print(f"  window {w['k']}: no take yet"); continue
        x = np.array(best[1], np.float64); f = int(.02 * SR); g = int(.4 * SR); x[:f] *= np.linspace(0, 1, f)[:, None]; x[-g:] *= np.linspace(1, 0, g)[:, None]; i = int(w["t0"] * SR); out[i:i + len(x)] += x[:n - i]
        for r in rep:
            if r["window"] == w["k"]: r["used"] = r["take"] == best[2]
    if not any(r.get("used") for r in rep): sys.exit("nothing to join")
    C.write_audio(d / "performance.wav", out * min(1.0, .9 / np.abs(out).max()), SR); C.write_json(work / "reports" / f"perform_{slug}.json", {"name": name, "caption": caption, "low_hz": a.low_hz, "takes": rep})
    C.log(work, f"perform_part.py {name}: " + ", ".join(f"window {r['window']} {r['take']} {r['heard']:.0%}" for r in rep if r.get("used"))); print("wrote", d / "performance.wav")


if __name__ == "__main__":
    main()
