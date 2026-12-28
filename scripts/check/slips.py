"""What an AI singer adds that nobody wrote: a syllable after the line has ended, a word sung twice, a growl half-way down.
The scores of comp.py do not see them: every written word is there, every written note is right.

    python scripts/check/slips.py <work> [FILE ...] [--no-words] [--label NAME]

Reads  one or more vocals alone, not mixes, that sing the melody of the work folder (paths, or relative to it): the finished lead, or
       song-aligned takes to choose from. Default: vocal/lead_comp.wav, else vocal/lead.wav. score/tracks.json
Writes reports/slips_<label>.json; prints one row per lyric line that has something, with times

  stray   voice with a pitch, 0.08 s or longer, after the last written note of a line and before the next line begins. Mute it (before the
          reverb), fade the held note over 0.08 s, and keep the breath in front of the next line.
  twice   the same word heard twice in a row where it is written once. A recogniser can repeat itself: listen. The repair is the same words
          and notes from another chorus, or from another take.
  growl   share of the voiced frames where partials at half the pitch (0.5, 1.5, 2.5 times) come within 20 dB of the real ones: the voice has
          split into two. Under 5 % is clean, 10 % and more (or one stretch of 0.2 s: a crack) is worth another take, a line at 64 % was called "a gravelly growl" by a reviewer.
          The trembling of check/height.py and natural.py misses this completely.
          Reads the written pitch: a file that sings the melody in another octave measures nonsense here.
About a minute per song, half of it for the words."""
from __future__ import annotations
import argparse, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vocal"))
import warnings; warnings.filterwarnings("ignore", message="pkg_resources")
import numpy as np
import common as C
import vocal_lib as V
SR = 16000


def one_line(job: tuple) -> tuple[float, list, list]:
    """(growl share, spans of growl, stray syllables) of one lyric line; y starts at song second t0, the next line begins at nx"""
    import pyworld as pw
    y, t0, notes, nx, ref = job; W = 1024; win = np.hanning(W); hz = SR / 8192; rms = lambda z: float(np.sqrt(np.mean(z ** 2) + 1e-14))
    bad, n = [], 0
    for c in range(0, len(y) - W, SR // 100):
        t = t0 + (c + W / 2) / SR; e = next((e for e in notes if e["t"] + .06 <= t < e["t"] + max(e["d"], e["wd"] * .94) - .03), None)
        if e is None or rms(y[c:c + W]) < ref * .12: continue
        w = 440 * 2 ** ((e["midi"] - 69) / 12); P = np.abs(np.fft.rfft(y[c:c + W] * win, 8192)) ** 2; pk = lambda z: P[max(0, int((z - 6) / hz)):int((z + 6) / hz) + 2].max()
        grid = np.arange(w * 2 ** -.1, w * 2 ** .1, max(1., w / 400)); f0 = grid[int(np.argmax([sum(np.sqrt(pk(h * g)) for h in (1, 2, 3)) for g in grid]))]; n += 1
        if sum(pk((h + .5) * f0) for h in range(3)) > .01 * sum(pk(h * f0) for h in (1, 2, 3)): bad.append(t)
    spans = []
    for t in bad:
        if spans and t - spans[-1][1] < .06: spans[-1][1] = t
        else: spans.append([t, t])
    end = notes[-1]["t"] + max(notes[-1]["d"], notes[-1]["wd"]); a = end - .45; i0 = max(0, int((a - t0) * SR)); r = np.array([rms(y[c:c + 320]) for c in range(i0, len(y) - 320, 160)]) / ref; stray = []
    if len(r) > 5:
        f, _ = pw.harvest(np.ascontiguousarray(y[i0:]), SR, f0_floor=70, f0_ceil=1000, frame_period=10.0); on = r > .12; ed = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for u, v in list(zip(ed[::2], ed[1::2]))[1 if on[0] else 0:]:      # the first stretch is the held note itself
            s0, s1 = a + u / 100, a + v / 100
            if v - u >= 8 and s0 < nx - .12 and (f[u:v] > 0).mean() > .5: stray.append((round(s0, 2), round(min(s1, nx), 2), round(20 * np.log10(r[u:v].max()))))
    return len(bad) / max(1, n), [(round(a, 2), round(b, 2)) for a, b in spans if b - a > .05], stray


def twice(y: np.ndarray, want: list[str]) -> list[str]:
    """words heard twice in a row, in at least two of three readings, that are not written twice"""
    ok = {a for a, b in zip(want, want[1:]) if a == b}; votes: dict = {}
    for pad in (4000, 9000, 15000):
        w = re.findall(r"[a-z']+", V.whisper(np.pad(y, pad).astype(np.float32), word_timestamps=False)[0].lower())
        for q in {a for a, b in zip(w, w[1:]) if a == b} - ok: votes[q] = votes.get(q, 0) + 1
    return [q for q, k in votes.items() if k >= 2 and q in want]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("work"); ap.add_argument("files", nargs="*"); ap.add_argument("--no-words", action="store_true"); ap.add_argument("--label")
    a = ap.parse_args(); work = C.work_dir(a.work); F = [C.in_work(work, f) for f in a.files] or [p for p in (work / "vocal/lead_comp.wav", work / "vocal/lead.wav") if p.exists()][:1]
    if not F or any(not f.exists() for f in F): sys.exit("no vocal to check: " + (", ".join(str(f) for f in F if not f.exists()) or "run scripts/vocal/sing.py first, or name a file"))
    L = V.lines_of(V.lead_notes(work)); R = {}
    if not L: sys.exit("no lead melody in score/tracks.json")
    for f in F:
        x = V.load_mono(f, SR).astype(np.float64); jobs = []
        for k, ln in enumerate(L):
            t0 = max(0., ln[0]["t"] - .1); end = ln[-1]["t"] + max(ln[-1]["d"], ln[-1]["wd"]); nx = L[k + 1][0]["t"] if k + 1 < len(L) else end + 3; y = x[int(t0 * SR):int(min(end + 1.6, nx) * SR)]
            if len(y) < SR // 4 or np.abs(y).max() < 1e-4: jobs.append(None); continue
            jobs.append((y, t0, ln, nx, float(np.percentile([np.sqrt(np.mean(y[c:c + 1024] ** 2)) for c in range(0, max(1, len(y) - 1024), 160)], 85)) + 1e-9))
        with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex: res = list(ex.map(one_line, [j for j in jobs if j]))
        rows = []; it = iter(res); print(f"\n{f.name}")
        for k, (ln, j) in enumerate(zip(L, jobs), 1):
            text = [w for w, _ in V.words_of(ln)]; row = dict(line=k, text=" ".join(text), start=round(ln[0]["t"], 2))
            if j is None: rows.append(dict(row, silent=True)); continue
            g, spans, stray = next(it); tw = [] if a.no_words else twice(j[0], [V.clean_word(w) for w in text]); rows.append(dict(row, growl=round(100 * g, 1), growl_at=spans, stray=stray, twice=tw)); note = []
            if stray: note.append("STRAY " + ", ".join(f"{u:.2f}-{v:.2f} s ({d:+d} dB)" for u, v, d in stray))
            if tw: note.append("TWICE " + ", ".join(tw))
            if g >= .10 or any(v - u >= .2 for u, v in spans): note.append(f"GROWL {100 * g:.0f}% at " + ", ".join(f"{u:.1f}-{v:.1f}" for u, v in sorted(spans, key=lambda q: q[0] - q[1])[:4]))
            if note: print(f"  {k:3d} {row['start']:7.1f} s  {row['text'][:34]:34s}  " + "; ".join(note))
        s = [r for r in rows if "growl" in r]; print(f"  {len(s)} lines sung; growl, middle of the lines: {np.median([r['growl'] for r in s]) if s else 0:.1f}%; with something to look at: {sum(bool(r['stray'] or r['twice'] or r['growl'] >= 10 or any(v - u >= .2 for u, v in r['growl_at'])) for r in s)}"); R[str(f)] = rows
    p = C.sub(work, "reports") / f"slips_{a.label or F[0].stem}.json"; C.write_json(p, R); print("\nwrote", p)


if __name__ == "__main__":
    main()
