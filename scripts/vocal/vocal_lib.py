"""Shared helpers for the vocal scripts (scripts/vocal/*.py and scripts/check/intelligibility.py).

Not a command. Import it with scripts/vocal on sys.path: ``import vocal_lib as V``.

What lives here:
- the written lead melody as a list of notes (from score/tracks.json, role "lead_vocal"), each note marked with
  the lyric facts from score/lyrics.json: stressed, first / last note of its lyric line, which line
- grouping of syllables into words ("MORN-" + "ing" -> "morning")
- the vocal chunk plan: which stretches of the song are sung, grouped into pieces the audio model can cover
- the note gate: silence everything that is not near a written note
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


def chunk_words(notes: list[dict], t0: float, t1: float) -> list[tuple[str, float]]:
    """written words whose first note starts inside [t0, t1): [(word, start s), ...]"""
    return [(w, ns[0]["t"]) for w, ns in words_of(notes) if t0 <= ns[0]["t"] < t1]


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


def whisper(y16: np.ndarray, word_timestamps: bool = True) -> tuple[str, list[tuple[str, float]]]:
    """mlx_whisper on 16 kHz mono audio -> (text, [(clean word, start s), ...]). English, no conditioning on
    earlier text (that is what makes Whisper loop on long instrumental stretches)."""
    import mlx_whisper
    if len(y16) < 16000 * 0.5 or not np.any(np.abs(y16) > 1e-4):
        return "", []
    r = mlx_whisper.transcribe(np.ascontiguousarray(y16, dtype=np.float32), path_or_hf_repo=WHISPER, language="en",
                               condition_on_previous_text=False, word_timestamps=word_timestamps)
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
