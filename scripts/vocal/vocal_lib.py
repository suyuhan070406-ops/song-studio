"""Shared helpers for the vocal scripts (scripts/vocal/*.py and scripts/check/intelligibility.py).

Not a command. Import it with scripts/vocal on sys.path: ``import vocal_lib as V``.

What lives here:
- the written lead melody as a list of notes (from score/tracks.json, role "lead_vocal"), each note marked with
  the lyric facts from score/lyrics.json: stressed, first / last note of its lyric line, which line
- grouping of syllables into words ("MORN-" + "ing" -> "morning")
- the vocal chunk plan: which stretches of the song are sung, grouped into pieces the audio model can cover
- the lyric lines as phrases, the quietest place to cut between two of them, and windows of whole lines
- the note gate: silence everything that is not near a written note
- lone clicks: found and bridged; write_vocal() writes every finished vocal file and repairs them on the way
- sung spans: which section each stretch of singing belongs to, for anything that changes per section
- Demucs vocal separation (run with common.DEMUCS_PY) and Whisper words (mlx_whisper)
- keep_awake(): stop the Mac from sleeping during a long job
"""
from __future__ import annotations
import json, math, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C

SR = 48000
WHISPER = C.cfg("whisper_model", "mlx-community/whisper-large-v3-turbo")
DEMUCS_MODEL = C.cfg("demucs_model", "htdemucs_6s")


# ------------------------------------------------------------------ the written melody
def track_by_role(work: Path, role: str) -> dict | None:
    """the first track in score/tracks.json with this role, or None"""
    for t in C.load_tracks(work)["tracks"]:
        if t.get("role") == role:
            return t
    return None


def load_lyrics(work: Path) -> dict:
    p = Path(work) / "score" / "lyrics.json"
    return C.read_json(p) if p.exists() else {"sections": []}


def clean_word(s: str) -> str:
    """lower case letters and apostrophes only ("MORN-" -> "morn")"""
    return re.sub(r"[^a-z']", "", s.lower())


def is_stressed(syl: str) -> bool:
    """stress is spelled in capitals in the spec (see references/song-spec.md)"""
    letters = re.sub(r"[^A-Za-z]", "", syl)
    return len(letters) > 1 and letters.isupper() or (len(letters) == 1 and letters.isupper() and letters != "I")


def lead_notes(work: Path, role: str = "lead_vocal") -> list[dict]:
    """every written note of the lead melody, in time order:
    {"i", "beat", "dur" (beats), "midi", "vel", "syl", "t" (s), "d" (s, written length), "stressed", "first", "last",
     "line" (index of the lyric line, or -1)}.
    first / last = first / last note of a lyric line (from lyrics.json; without it, a gap of 0.4 s or more)."""
    form = C.load_form(work)
    tr = track_by_role(work, role)
    if tr is None:
        return []
    ev = sorted(tr["events"], key=lambda e: (e[0], e[2]))
    lines = [ln for s in load_lyrics(work)["sections"] for ln in s.get("lines", [])]
    by_beat = {}
    for li, ln in enumerate(lines):
        syl = ln.get("syllables", [])
        for k, s in enumerate(syl):
            by_beat[round(float(s["beat"]), 3)] = (li, s.get("stressed"), k == 0, k == len(syl) - 1, s.get("dur"))
    out = []
    for i, e in enumerate(ev):
        b, d, p, v = e[:4]
        syl = e[4] if len(e) > 4 else ""
        info = by_beat.get(round(float(b), 3))
        wd = float(info[4]) if info and info[4] else float(d)      # written length (the track note may be shortened)
        out.append({"i": i, "beat": float(b), "dur": float(d), "midi": int(p), "vel": int(v), "syl": syl,
                    "t": form.beat_to_s(b), "d": form.beat_to_s(d), "wd": form.beat_to_s(wd),
                    "stressed": bool(info[1]) if info and info[1] is not None else is_stressed(syl),
                    "first": info[2] if info else None, "last": info[3] if info else None,
                    "line": info[0] if info else -1})
    for i, n in enumerate(out):                         # no lyric info: phrase = notes without a 0.4 s gap
        if n["first"] is None:
            n["first"] = i == 0 or n["t"] - (out[i - 1]["t"] + out[i - 1]["d"]) >= 0.4
        if n["last"] is None:
            n["last"] = i == len(out) - 1 or out[i + 1]["t"] - (n["t"] + n["d"]) >= 0.4
    return out


def lines_of(notes: list[dict]) -> list[list[dict]]:
    """the notes of lead_notes() as lyric lines (without lyrics.json: phrases between gaps of 0.4 s)"""
    out: list = []
    for n in notes:
        if n["first"] or not out: out.append([])
        out[-1].append(n)
    return out


def words_of(notes: list[dict]) -> list[tuple[str, list[dict]]]:
    """group syllables into words: a syllable ending in "-" continues on the next note.
    [("morning", [note, note]), ...]; the word is clean_word() of the joined syllables."""
    words, cur = [], []
    for n in notes:
        cur.append(n)
        if not n["syl"].rstrip().endswith("-"):
            words.append((clean_word("".join(x["syl"].rstrip("-") for x in cur)), cur)); cur = []
    if cur:
        words.append((clean_word("".join(x["syl"].rstrip("-") for x in cur)), cur))
    return [(w, ns) for w, ns in words if w]


def song_length_s(work: Path) -> float:
    """length for full-song vocal files: the band take or the instrumental demo if present (so every file lines
    up sample for sample), else the form plus 2 s of tail"""
    import soundfile as sf
    best = C.load_form(work).seconds + 2.0
    for rel in ("band/band_take.wav", "demo/demo_instrumental.wav"):
        p = Path(work) / rel
        if p.exists():
            best = max(best, sf.info(str(p)).duration)
    return best


def backing_track(work: Path) -> Path:
    """what the AI singer hears: the chosen band take, else the instrumental demo"""
    for rel in ("band/band_take.wav", "demo/demo_instrumental.wav"):
        p = Path(work) / rel
        if p.exists():
            return p
    sys.exit("no backing track: make band/band_take.wav (scripts/band) or demo/demo_instrumental.wav (render_demo.py)")


# ------------------------------------------------------------------ the sung chunks
def chunk_plan(work: Path, max_s: float = 90.0, gap_bars: float = 2.0) -> list[dict]:
    """The stretches of the song that are sung, as pieces for the audio model.

    Sung sections (sections of lyrics.json with lines) are grouped in order. A new chunk starts when the gap
    since the last sung note is more than gap_bars bars, or when adding the section would make the chunk longer
    than max_s. Each chunk starts one bar before its first section (or earlier, at the bar line before a pickup
    that reaches further back), so the pickup notes are inside the chunk and the model hears a bar of the band
    before the first word. It ends at the end of its last sung section (at least half a bar after the last
    note), and never overlaps the next chunk.

    -> [{"name": "A", "t0", "t1", "sections": [names], "lyrics": "[Verse 1]\\nline\\n...", "first_note_s"}]"""
    form = C.load_form(work)
    secs = [s for s in load_lyrics(work)["sections"] if s.get("lines")]
    chunks, cur = [], None
    for s in secs:
        first = min(ln["start_s"] for ln in s["lines"]); last = max(ln["end_s"] for ln in s["lines"])
        try:
            s0, s1 = form.span(s["name"])
        except KeyError:
            s0, s1 = first, last
        new = (cur is None or first - cur["last_note_s"] > gap_bars * form.bar_s
               or max(s1, last) - cur["t0"] > max_s)
        if new:
            sec_bar = int(round(form.s_to_bar(s0)))
            pick_bar = int(math.floor(form.s_to_bar(first) + 1e-6))
            bar = max(1, min(sec_bar - 1, pick_bar))
            cur = {"name": chr(ord("A") + len(chunks)) if len(chunks) < 26 else f"C{len(chunks) + 1}",
                   "t0": round(form.bar_to_s(bar), 4), "sections": [], "blocks": [], "first_note_s": first}
            chunks.append(cur)
        cur["sections"].append(s["name"])
        cur["blocks"].append(f"[{s.get('tag') or s['name']}]\n" + "\n".join(ln["text"] for ln in s["lines"]))
        cur["last_note_s"] = last
        cur["t1"] = round(min(max(s1, last + 0.5 * form.bar_s), form.seconds), 4)
    for a, b in zip(chunks, chunks[1:]):
        a["t1"] = min(a["t1"], b["t0"])
    for c in chunks:
        c["lyrics"] = "\n\n".join(c.pop("blocks")) + "\n"     # starts with a sung section's tag, never [Instrumental]
        c["t1"] = round(max(c["t1"], c["t0"] + 10.0), 4)     # the audio model wants at least 10 s
    return chunks


def plan_of(work: Path) -> list[dict]:
    """the chunk plan the takes were sung with (vocal/pick.json), else a fresh one"""
    pk = Path(work) / "vocal" / "pick.json"
    return C.read_json(pk)["plan"] if pk.exists() else chunk_plan(work)


def chunk_of(plan: list[dict], t: float) -> dict:
    """the chunk that sings the line starting at t: the last one whose first note is not after t. (Not t0/t1: a
    chunk starts a bar early, so its first bar can still hold the previous chunk's last line.)"""
    return next((c for c in reversed(plan) if c["first_note_s"] <= t + 1e-3), plan[0])


def chunk_words(notes: list[dict], t0: float, t1: float) -> list[tuple[str, float]]:
    """written words whose first note starts inside [t0, t1): [(word, start s), ...]"""
    return [(w, ns[0]["t"]) for w, ns in words_of(notes) if t0 <= ns[0]["t"] < t1]


# ------------------------------------------------------------------ lines, quiet cuts, windows
def phrases(notes: list[dict]) -> list[dict]:
    """the lead notes grouped into lyric lines (without lyrics: into phrases, split at the rests):
    [{"k" (line number from 1), "notes", "t0", "t1" (s: first onset, end of the last note), "text"}]"""
    out = []
    for n in notes:
        if n["first"] or not out:
            out.append({"k": len(out) + 1, "notes": []})
        out[-1]["notes"].append(n)
    for p in out:
        p["t0"] = p["notes"][0]["t"]; p["t1"] = max(n["t"] + n["d"] for n in p["notes"])
        p["text"] = " ".join(w for w, _ in words_of(p["notes"]))
    return out


def sung_spans(work: Path, secs: list[dict]) -> list[tuple[float, float, dict]]:
    """the singing cut up by section: [(t0, t1, section)] in s, with some air around it. secs: mixlib.sections().
    A lyric line belongs to the section where most of it is sung, so a pickup before the bar line already counts as
    the section it leads into. Neighbouring spans meet between two lines, never inside a word."""
    over = lambda ln, s: min(ln["t1"], s["t1"]) - max(ln["t0"], s["t0"])
    lines = phrases(lead_notes(work)) if (Path(work) / "score" / "tracks.json").exists() else []
    if not lines: return [(s["t0"], s["t1"], s) for s in secs]     # nothing written: the sections as they are
    out = []
    for ln in lines:
        s = max(secs, key=lambda s: over(ln, s)); a, b = max(0.0, ln["t0"] - 0.4), ln["t1"] + 0.8
        if out and ln["t0"] - out[-1][3] < 1.2:                    # close to the line before: one shared edge
            cut = sum(cut_range(out[-1][3], ln["t0"])) / 2
            if out[-1][2] is s: out[-1][1:] = [b, s, ln["t1"]]; continue
            out[-1][1] = a = cut
        out.append([a, b, s, ln["t1"]])
    return [(a, b, s) for a, b, s, _ in out]


def cut_range(end: float, start: float) -> tuple[float, float]:
    """where to look for the cut between a line that ends at `end` and the next one starting at `start`. With a
    rest between them: inside it, clear of the last word's release and of the next consonant. Without one: just
    before the next onset, where the consonant is."""
    if start - end >= 0.3:
        return end + 0.1, start - 0.1
    return start - 0.16, start + 0.03


def quietest(lo: float, hi: float, sr: int, *tracks) -> tuple[float, float]:
    """the quietest 20 ms in [lo, hi] s, on a 10 ms grid, over one or more (mono audio, time of its first sample,
    gain) -> (time, level in dBFS). Several equally quiet places (digital silence): the one nearest the middle."""
    best, h = None, int(0.01 * sr)
    for g in range(math.ceil(lo * 100 - 1e-6), math.floor(hi * 100 + 1e-6) + 1):
        e = 1e-12
        for y, off, gain in tracks:
            i = int(round((g / 100 - off) * sr)); z = y[max(0, i - h):max(0, i + h)]
            if len(z): e += gain ** 2 * float(np.mean(np.square(z, dtype=np.float64)))
        db = 10 * math.log10(e); key = (round(db), abs(g / 100 - (lo + hi) / 2))
        if best is None or key < best[0]: best = (key, g / 100, db)
    return (best[1], best[2]) if best else (round((lo + hi) / 2, 2), 0.0)


def split_long(line: dict, max_s: float) -> list[dict]:
    """a line longer than max_s, split at its longest rest (the one nearest the middle) until every piece fits"""
    ns = line["notes"]
    if line["t1"] - line["t0"] <= max_s or len(ns) < 2:
        return [line]
    mid = (line["t0"] + line["t1"]) / 2
    i = max(range(1, len(ns)), key=lambda i: (round(ns[i]["t"] - ns[i - 1]["t"] - ns[i - 1]["d"], 2), -abs(ns[i]["t"] - mid)))
    part = lambda q: {**line, "notes": q, "t0": q[0]["t"], "t1": max(n["t"] + n["d"] for n in q)}
    return split_long(part(ns[:i]), max_s) + split_long(part(ns[i:]), max_s)


def line_windows(lines: list[dict], y: np.ndarray, sr: int, max_s: float = 20.0, rest_s: float = 2.5,
                 pre: float = 0.35, post: float = 0.6, lap: float = 0.02) -> list[dict]:
    """whole lines grouped into windows of at most max_s s, for a model that works on one stretch at a time.
    y = the take (mono, from song time 0). Lines may carry a "group" (any value): a window never mixes two groups.
    -> [{"t0", "t1", "lines": [line numbers], "group"}]

    Why whole lines: every window edge is a seam where the model starts again without context. A seam inside a
    word can swallow the word; a seam in the rest between two lines is not heard. So: as few windows as fit, cut
    where the take is quietest (a loud cut costs as much as two more windows), never across a rest of rest_s or
    more (converting silence is wasted time), and no very short window if a neighbour can take the line (little
    context). Windows that meet at a cut overlap by `lap` s for the crossfade."""
    U = [u for ln in lines for u in split_long(ln, max_s - pre - post)]
    if not U: return []
    s0 = [max(0.0, round(u["t0"] - pre, 2)) for u in U]; s1 = [round(u["t1"] + post, 2) for u in U]
    a = np.abs(y); loud = 20 * math.log10(float(np.percentile(a[a > 1e-4], 90)) + 1e-9) if (a > 1e-4).any() else 0.0
    cost, force = [0.0] * len(U), [True] + [False] * (len(U) - 1)
    for i in range(1, len(U)):
        gap = U[i]["t0"] - U[i - 1]["t1"]; force[i] = gap >= rest_s or U[i].get("group") != U[i - 1].get("group")
        if gap < pre + post:                                       # no room for two free edges: one shared cut
            t, db = quietest(*cut_range(U[i - 1]["t1"], U[i]["t0"]), sr, (y, 0.0, 1.0))
            s1[i - 1], s0[i] = round(t + lap / 2, 3), round(t - lap / 2, 3)
            cost[i] = 2.0 * float(np.clip((db - loud + 45) / 45, 0, 1))
    best = [(0.0, 0)] + [(math.inf, 0)] * len(U)                   # best[j] = (cost of units 0..j-1, start of the last window)
    for j in range(1, len(U) + 1):
        for i in range(j - 1, -1, -1):
            d = s1[j - 1] - s0[i]
            if i < j - 1 and (d > max_s or force[i + 1]): break
            c = best[i][0] + 1 + cost[i] + 0.5 * max(0.0, 1 - d / 5)
            if c < best[j][0]: best[j] = (c, i)
    out, j = [], len(U)
    while j:
        i = best[j][1]; out.append({"t0": s0[i], "t1": s1[j - 1], "lines": sorted({u["k"] for u in U[i:j]}), "group": U[i].get("group")}); j = i
    return out[::-1]


# ------------------------------------------------------------------ the note gate
def note_gate(n: int, t0: float, sr: int, notes: list[dict], pre: float = 0.12, post: float = 0.35,
              floor_db: float = -40.0, fade: float = 0.03) -> np.ndarray:
    """per-sample gain for audio that starts at song time t0: 1 from `pre` s before each written note to `post` s
    after it, floor_db elsewhere, edges smoothed over `fade` s.

    Why: an AI singer adds things where nothing is written (humming and ad-libs, a large share of an outro's
    singing), and Demucs leaves band bleed between phrases. The gate removes both. pre covers a consonant
    or a scoop that starts before the beat; post covers the release and the natural decay of the last vowel."""
    g = np.zeros(n, np.float32)
    for x in notes:
        a = int((x["t"] - t0 - pre) * sr); b = int((x["t"] + x["d"] - t0 + post) * sr)
        if b > 0 and a < n:
            g[max(0, a):min(n, b)] = 1.0
    k = max(1, int(fade * sr))
    g = np.convolve(g, np.ones(k) / k, mode="same").astype(np.float32)
    fl = 10 ** (floor_db / 20)
    return fl + (1 - fl) * g


# ------------------------------------------------------------------ clicks, and writing a finished vocal
def lone_clicks(x: np.ndarray, sr: int, width_ms: float = 0.35) -> list[int]:
    """the samples where a mono signal jumps and nothing else happens around the jump. A splice, a converter's glitch or
    a bad sample is one jump, under width_ms wide; the burst of a "t" or a "k" is many, for several milliseconds.
    A consonant must never be repaired away, so a jump that starts something (more than 4 times the activity in the
    next 4 ms than in the 10 ms before) is left alone too, however sharp its first edge is."""
    from scipy.ndimage import median_filter
    d = np.abs(np.diff(x, 2)); k = int(.004 * sr); n = len(d) // k; r = int(.01 * sr)
    if n < 20: return []
    mx = d[:n * k].reshape(n, k).max(1); med = median_filter(mx, 21, mode="nearest"); out = []
    for i in np.nonzero((mx > 8 * med) & (mx > 2e-3 * np.abs(x).max()))[0]:
        j = i * k + int(np.argmax(d[i * k:(i + 1) * k])); e = int(.0005 * sr); before, after = d[max(0, j - r):max(1, j - e)], d[j + e:j + k]
        if (d[max(0, j - r):j + r] > .25 * d[j]).sum() / sr * 1000 >= width_ms or (out and j - out[-1] < .001 * sr): continue
        if len(after) and np.percentile(after, 90) > 4 * np.percentile(before, 90) + 1e-9: continue
        out.append(j)
    return out


def bridge(x: np.ndarray, a: int, b: int, order: int = 32) -> np.ndarray:
    """samples a..b-1 of a mono signal, made new from the 10 ms on either side: linear prediction (order `order`) is fitted
    to the surroundings, and the gap is the one that this prediction explains best from both sides, so the wave
    runs through it with its own harmonics. (A polynomial through the gap was tried first: about 15 dB further from the
    real wave on test gaps, and it left small new corners at its edges.)"""
    from scipy.linalg import solve_toeplitz
    c = 480; i0 = max(0, a - c); z = x[i0:b + c].astype(np.float64); n0, g = a - i0, b - a; r = np.zeros(order + 1)
    for s in (z[:n0], z[n0 + g:]):
        s = s * np.hanning(len(s)); r += [np.dot(s[:len(s) - k], s[k:]) for k in range(order + 1)]
    if r[0] < 1e-12: return np.linspace(x[a - 1], x[min(b, len(x) - 1)], g + 2)[1:-1]
    r[0] *= 1 + 1e-6; h = np.concatenate([[1.0], -solve_toeplitz(r[:-1], r[1:])])[::-1]
    H = np.zeros((g + order, len(z)))                              # the prediction error of every sample the gap touches
    for q in range(g + order): H[q, n0 + q - order:n0 + q + 1] = h
    gap = np.zeros(len(z), bool); gap[n0:n0 + g] = True
    y = np.linalg.lstsq(H[:, gap], -H[:, ~gap] @ z[~gap], rcond=None)[0]
    near = np.abs(np.concatenate([z[max(0, n0 - 96):n0], z[n0 + g:n0 + g + 96]])).max()
    return y if np.abs(y).max() <= 1.5 * near else np.linspace(z[n0 - 1], z[n0 + g], g + 2)[1:-1]      # never louder than what is around it


def declick(x: np.ndarray, sr: int) -> tuple[np.ndarray, list[float]]:
    """bridge the lone clicks of a vocal (mono, or stereo: found on the middle, repaired in both channels)
    -> (audio, the times in s that were repaired)"""
    y = np.array(x, np.float64); m = y if y.ndim == 1 else y.mean(1); d = np.abs(np.diff(m, 2)); fixed = []
    for j in lone_clicks(m, sr):
        if j < 600 or j > len(m) - 600: continue                   # no surroundings to rebuild it from
        w = np.nonzero(d[j - 20:j + 21] > .1 * d[j])[0]; a, b = j - 20 + int(w[0]) - 2, j - 20 + int(w[-1]) + 5
        for ch in ([y] if y.ndim == 1 else y.T): ch[a:b] = bridge(ch, a, b)
        fixed.append(round(float(j) / sr, 2))
    return y.astype(np.float32), fixed


def band(x: np.ndarray, a: float, b: float, sr: int = SR) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [a, b], "bandpass", fs=sr, output="sos"), x)


def moving_rms(x: np.ndarray, n: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d
    return np.sqrt(np.maximum(uniform_filter1d(x ** 2, n), 0) + 1e-14)


def consonant_mask(x: np.ndarray) -> np.ndarray:
    """0-1 per sample (mono, 48 kHz): 1 where the voice is air and not cords (s, t, k, sh, f): nearly as much sound at 3-5.6 kHz as below 1.5 kHz"""
    from scipy.ndimage import uniform_filter1d
    hi, lo = moving_rms(band(x, 3000, 5600), 480), moving_rms(band(x, 150, 1500), 480); loud = hi > np.percentile(hi, 99) * 10 ** (-26 / 20)
    return uniform_filter1d(np.clip((20 * np.log10(hi / lo) + 7) / 7, 0, 1) * loud, 240)


def bright_consonants(x: np.ndarray, want=(-25., -25., -33.)) -> np.ndarray:
    """system voices stop near 6 kHz, and an AI singer copies the dull "s" it is given. Noise above 5.6 kHz that follows the 3-5.6 kHz level, in the
    consonants (a trace in the vowels). want = 5.6-8, 8-11, 11-15.5 kHz against 200-1000 Hz, dB: what a person's phone recording measured"""
    from scipy.signal import welch
    e = moving_rms(band(x, 3000, 5600), 240); w = np.clip(consonant_mask(x) + .06, 0, 1); n = np.random.default_rng(3).normal(0, 1, len(x)); y = x.copy()
    def power(z, a, b): f, p = welch(z, SR, nperseg=4096); return p[(f >= a) & (f < b)].sum() + 1e-20
    ref = power(x, 200, 1000)
    for (a, b), d in zip(((5600, 8000), (8000, 11000), (11000, 15500)), want):
        have = power(x, a, b); h = band(n, a, b) * e * w; y += h * np.sqrt(max(0., ref * 10 ** (d / 10) - have) / power(h, a, b))
    return y


def write_vocal(p, x: np.ndarray, sr: int = SR) -> list[float]:
    """write a finished vocal (mono or stereo -> stereo, 24 bit). Every vocal file of the pipeline goes through here,
    because every step that cuts, joins or synthesises can leave a click: lone clicks are repaired, printed and
    returned (times in s, for the step's report)."""
    y, fixed = declick(x, sr)
    C.write_audio(p, np.stack([y, y], 1) if y.ndim == 1 else y, sr)
    if fixed: print(f"  {Path(p).name}: {len(fixed)} lone click(s) repaired at {', '.join(f'{t:.2f}' for t in fixed[:12])}{' ...' if len(fixed) > 12 else ''} s")
    return fixed


# ------------------------------------------------------------------ separation, words, loudness
def separate_vocals(wav: Path, out_wav: Path, device: str = "cpu") -> Path:
    """Demucs (common.DEMUCS_PY, model from config "demucs_model", default htdemucs_6s) -> the vocal stem as
    out_wav. Uses scripts/band/demucs_run.py when present (no ffmpeg needed, keeps the input's sample rate),
    else the Demucs command line. Skipped when out_wav exists. CPU by default: slower than MPS, always works."""
    out_wav = Path(out_wav)
    if out_wav.exists():
        return out_wav
    runner = C.SCRIPTS / "band" / "demucs_run.py"         # the band stage's runner: no ffmpeg, keeps the sample rate
    with tempfile.TemporaryDirectory() as td:
        if runner.exists() and DEMUCS_MODEL == "htdemucs_6s":
            cmd = [C.DEMUCS_PY, str(runner), str(wav), td, "--device", device]
        else:
            cmd = [C.DEMUCS_PY, "-m", "demucs.separate", "-n", DEMUCS_MODEL, "--two-stems", "vocals",
                   "-d", device, "-o", td, str(wav)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        hits = list(Path(td).rglob("vocals.wav"))
        if r.returncode != 0 or not hits:
            sys.exit(f"demucs failed on {wav}:\n{r.stderr[-1500:]}")
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(hits[0]), out_wav)
    return out_wav


def whisper(y16: np.ndarray, word_timestamps: bool = True, **kw) -> tuple[str, list[tuple[str, float]]]:
    """mlx_whisper on 16 kHz mono audio -> (text, [(clean word, start s), ...]). English, no conditioning on
    earlier text (that is what makes Whisper loop on long instrumental stretches). kw: other transcribe options."""
    import mlx_whisper
    if len(y16) < 16000 * 0.5 or not np.any(np.abs(y16) > 1e-4):
        return "", []
    r = mlx_whisper.transcribe(np.ascontiguousarray(y16, dtype=np.float32), path_or_hf_repo=WHISPER, language="en",
                               condition_on_previous_text=False, word_timestamps=word_timestamps, **kw)
    heard = [(clean_word(w["word"]), float(w["start"])) for s in r.get("segments", []) for w in s.get("words", [])]
    return r.get("text", "").strip(), [h for h in heard if h[0]]


def bag_recall(target: list[str], heard: list[str]) -> float:
    """share of the target words found among the heard words (each heard word used once, order ignored)"""
    pool = list(heard); hit = 0
    for w in target:
        if w in pool:
            hit += 1; pool.remove(w)
    return hit / max(1, len(target))


def load_mono(p, sr: int, t0: float = 0.0, t1: float | None = None) -> np.ndarray:
    """mono float32 at sr, cut to [t0, t1) seconds (zero-padded if the file is shorter)"""
    x, r = C.read_audio(p, sr)
    a = int(t0 * sr); b = len(x) if t1 is None else int(t1 * sr)
    y = x[a:b].mean(1)
    if t1 is not None and len(y) < b - a:
        y = np.pad(y, (0, b - a - len(y)))
    return y.astype(np.float32)


# ------------------------------------------------------------------ housekeeping
def keep_awake():
    """macOS: keep the machine awake (caffeinate -i -s) until this process exits. Long renders die when the
    Mac sleeps. No-op where caffeinate does not exist."""
    if shutil.which("caffeinate") and not os.environ.get("SONG_NO_CAFFEINATE"):
        subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def user_voice(work: Path, need_consent: bool = True) -> dict:
    """song.json vocal.user_voice, with "reference" resolved against the work folder. Exits unless "consent" is a
    non-empty string: the user's own voice only, and the user must say so in words."""
    uv = (C.load_spec(work).get("vocal") or {}).get("user_voice") or {}
    consent = uv.get("consent")
    if need_consent and not (isinstance(consent, str) and consent.strip()):
        sys.exit("refused: song.json vocal.user_voice.consent must say, in words, that the voice is the user's own "
                 "(e.g. \"my own voice, recorded by me\"). This pipeline is only for the user's own voice.")
    out = dict(uv)
    refs = uv.get("reference")
    if refs:
        refs = refs if isinstance(refs, list) else [refs]
        out["reference"] = [str((Path(work) / Path(r).expanduser()).resolve()) for r in refs]
    return out
