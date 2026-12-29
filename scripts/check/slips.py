"""What an AI singer adds that nobody wrote: a syllable after the line has ended, a word sung twice, a growl half-way down.
The scores of comp.py do not see them: every written word is there, every written note is right.

    python scripts/check/slips.py <work> [FILE ...] [--no-words] [--label NAME]

Reads  one or more vocals alone, not mixes, that sing the melody of the work folder (paths, or relative to it): the finished lead, or
       song-aligned takes to choose from. Default: vocal/lead_comp.wav, else vocal/lead.wav. score/tracks.json
Writes reports/slips_<label>.json; prints one row per lyric line that has something, with times

  stray   voice with a pitch, 0.08 s or longer, after the last written note of a line and before the next line begins. Mute it (before the
          reverb), fade the held note over 0.08 s, and keep the breath in front of the next line.
  slide   the last word of a line leaves its written note by more than 1.5 semitones for 0.07 s or longer while it still sounds: it slid to a
          note nobody wrote. Fade the word out before the slide.
  bend    inside a held note (after its first 0.17 s, before its last 0.07) the pitch leaves the written note by more than half a semitone for
          0.05 s or longer: a hump, a dip where a note repeats, or, with 0.2 s and more at 12, 6 or 5 semitones, a word sung on another note.
          A score that tracks pitch only up to 700 Hz does not see a word that jumped up an octave. Repair: another take, or move the word back.
  click   a burst above 6 kHz that is over within 2 ms, with near silence on both sides (a t or a k lasts longer). Mute those milliseconds.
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
from manner import sung
SR = 16000


def clicks(x: np.ndarray, sr: int) -> list[tuple[float, int]]:
    """(second, dB) of isolated bursts above 6 kHz: 12 times what lies 13 ms before or after, and over -22 dB"""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, sosfiltfilt
    h = np.abs(sosfiltfilt(butter(4, 6000, "highpass", fs=sr, output="sos"), x)); e = np.sqrt(uniform_filter1d(h ** 2, int(.02 * sr)).clip(0)); d = int(.013 * sr); out: list = []
    for i in np.flatnonzero((h > 12 * np.maximum(np.minimum(np.roll(e, d), np.roll(e, -d)), 1e-5)) & (h > .08)):
        if not out or i - out[-1][0] > .02 * sr: out.append([i, h[i]])
        elif h[i] > out[-1][1]: out[-1] = [i, h[i]]
    near = lambda i, ms: float((h[max(0, i - int(ms * sr / 1000)):i + int(ms * sr / 1000)] ** 2).sum())
    return [(round(i / sr, 3), round(20 * np.log10(v))) for i, v in out if near(i, 1) > .8 * near(i, 10)]      # a t or k spreads over 10 ms and more


def one_line(job: tuple) -> tuple[float, list, list, list]:
    """(growl share, spans of growl, stray syllables, slides off the last note, bends inside notes) of one lyric line; y starts at song second t0, the next line begins at nx"""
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
    end = notes[-1]["t"] + max(notes[-1]["d"], notes[-1]["wd"]); a = end - .45; i0 = max(0, int((a - t0) * SR)); r = np.array([rms(y[c:c + 320]) for c in range(i0, len(y) - 320, 160)]) / ref; stray, slide = [], []
    if len(r) > 5:
        f, _ = pw.harvest(np.ascontiguousarray(y[i0:]), SR, f0_floor=70, f0_ceil=1000, frame_period=10.0); on = r > .12; ed = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for u, v in list(zip(ed[::2], ed[1::2]))[1 if on[0] else 0:]:      # the first stretch is the held note itself
            s0, s1 = a + u / 100, a + v / 100
            if v - u >= 8 and s0 < nx - .12 and (f[u:v] > 0).mean() > .5: stray.append((round(s0, 2), round(min(s1, nx), 2), round(20 * np.log10(r[u:v].max()))))
        m = min(len(f), len(r)); off = 12 * np.log2(np.maximum(f[:m], 1) / 440) + 69 - notes[-1]["midi"]; q = on[:m] & (f[:m] > 0) & (np.abs(off) > 1.5); q[:max(0, int((notes[-1]["t"] + .1 - a) * 100))] = False
        ed = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0])); known = [(s[0] - .02, s[1] + .02) for s in stray]
        slide = [(round(a + u / 100, 2), round(a + v / 100, 2), round(float(np.median(off[u:v])), 1)) for u, v in zip(ed[::2], ed[1::2]) if v - u >= 7 and a + u / 100 < nx - .15 and not any(k0 <= a + u / 100 <= k1 for k0, k1 in known)]
    t, md, lv = sung(y); t = t + t0; bend = []
    for k, e in enumerate(notes):
        same = k and notes[k - 1]["midi"] == e["midi"]; w = (t >= e["t"] + (-.1 if same else .17)) & (t < e["t"] + max(e["d"], e["wd"] * .94) - .07) & np.isfinite(md) & (lv > -18); off = np.where(w, md - e["midi"], 0.); ed = np.flatnonzero(np.diff(np.r_[0, (np.abs(off) > .5).astype(int), 0]))
        bend += [(round(float(t[u]), 2), round(float(t[min(v, len(t) - 1)]), 2), round(float(off[u:v][np.argmax(np.abs(off[u:v]))]), 1)) for u, v in zip(ed[::2], ed[1::2]) if v - u >= 10]
    return len(bad) / max(1, n), [(round(a, 2), round(b, 2)) for a, b in spans if b - a > .05], stray, slide, bend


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
            g, spans, stray, slide, bend = next(it); tw = [] if a.no_words else twice(j[0], [V.clean_word(w) for w in text]); rows.append(dict(row, growl=round(100 * g, 1), growl_at=spans, stray=stray, slide=slide, bend=bend, twice=tw)); note = []
            if stray: note.append("STRAY " + ", ".join(f"{u:.2f}-{v:.2f} s ({d:+d} dB)" for u, v, d in stray))
            if slide: note.append("SLIDE " + ", ".join(f"{u:.2f}-{v:.2f} s ({d:+.1f} st)" for u, v, d in slide))
            if bend: note.append("BEND " + ", ".join(f"{u:.2f}-{v:.2f} s ({d:+.1f} st)" for u, v, d in bend))
            if tw: note.append("TWICE " + ", ".join(tw))
            if g >= .10 or any(v - u >= .2 for u, v in spans): note.append(f"GROWL {100 * g:.0f}% at " + ", ".join(f"{u:.1f}-{v:.1f}" for u, v in sorted(spans, key=lambda q: q[0] - q[1])[:4]))
            if note: print(f"  {k:3d} {row['start']:7.1f} s  {row['text'][:34]:34s}  " + "; ".join(note))
        s = [r for r in rows if "growl" in r]; print(f"  {len(s)} lines sung; growl, middle of the lines: {np.median([r['growl'] for r in s]) if s else 0:.1f}%; with something to look at: {sum(bool(r['stray'] or r['slide'] or r['bend'] or r['twice'] or r['growl'] >= 10 or any(v - u >= .2 for u, v in r['growl_at'])) for r in s)}")
        w48, r48 = C.read_audio(f); ck = clicks(w48.mean(1).astype(np.float64), r48); print("  clicks: " + (", ".join(f"{t:.3f} s ({d} dB)" for t, d in ck) or "none")); R[str(f)] = dict(lines=rows, clicks=ck)
    p = C.sub(work, "reports") / f"slips_{a.label or F[0].stem}.json"; C.write_json(p, R); print("\nwrote", p)


if __name__ == "__main__":
    main()
