"""song-studio shared contract: where things live, the song's form and timing, section curves.

Every script imports this module (``from common import ...`` with scripts/ on sys.path; scripts in
subfolders do ``sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`` first).
Do not change the meaning of anything here without updating every caller.

ONE WORK FOLDER PER SONG (never inside the skill folder):

    <work>/song.json                  the spec: what the person wants (words, chords, melody, parts, sound)
    <work>/rig.json                   the mixing desk for this song (copied from rig/default_rig.json by the first mix
                                      script that runs; edit the copy)
    <work>/score/tracks.json          every note of every written part (see TRACKS FORMAT)
    <work>/score/form.json            bars, sections, subsections, chords per bar (see FORM FORMAT)
    <work>/score/score.mid            the same notes as a type-1 MIDI file (lyrics as MIDI lyric events)
    <work>/score/melody_sheet.md      syllable-by-syllable melody, for a human singer
    <work>/score/lyrics.lrc           timed lyrics
    <work>/demo/stems/NN <Track>.wav  soundfont render of each written part (all start at 0:00, same length)
    <work>/demo/demo_mix.wav          all parts; demo/demo_instrumental.wav: all parts except vocals
    <work>/band/                      ACE-Step renders (chunks/, takes) + pick.json; band/band_take.wav = chosen full take
    <work>/stems/NN <Stem>.wav        the band take split into the spec's stem groups: the INPUT of mix/master
                                      (stems/source.json says where they came from: "demo" or the AI band;
                                      stems/score_layers/ holds parts re-played from the score, see rig.json)
    <work>/vocal/                     guide.wav, takes/, lead.wav (AI lead, gated to the notes),
                                      lead_user.wav (converted to the user's own timbre), harmony.wav,
                                      lead_styled.wav (delivery: breath, grit), double_L.wav + double_R.wav (optional)
    <work>/mix/<name>/                master: "<Title>.wav/.mp3" for the mix named "vocal", "<Title> (<name>).wav/.mp3"
                                      for any other (e.g. instrumental); stems (as mixed)/, mix (pre-master).wav,
                                      loudness_report.json
    <work>/reports/                   measurements (*.json): chords heard, mud, intelligibility, contrasts
    <work>/release/<folder>/          packaged deliverables (copies, never links)
    <work>/log.md                     running production log: what was tried, the numbers, why

FORM FORMAT (score/form.json, written by arrange.py):
    {"title": str, "bpm": float, "time_signature": "3/4", "beats_per_bar": int, "beat_unit": int,
     "bar_seconds": float, "bars": int, "seconds": float (end of last bar),
     "sections":    [{"name", "start_bar" (1-based), "bars", "start_s", "end_s", "role", "energy" (0-1)}],
     "subsections": [{"name", "parent", "start_bar", "bars", "start_s", "end_s", "role", "energy"}]  (may be []),
     "chords": [one chord symbol per bar],
     "markers": [[section name, start_s], ...]}            (same as sections; kept for DAW export)

TRACKS FORMAT (score/tracks.json, written by arrange.py):
    {"tracks": [{"name", "role" (one of ROLES), "program" (GM, 0-127), "pan" (-1..1), "color" ("#rrggbb"), "why" (str),
                 "drums": bool, "vocal": bool,
                 "events": [[beat, dur_beats, midi, velocity] or [beat, dur_beats, midi, velocity, syllable]]}]}
    beat 0 = start of bar 1; seconds = beat * 60 / bpm (beats are quarter notes for x/4, eighths for x/8:
    "beat" always means the meter's beat unit, so bar b starts at (b-1) * beats_per_bar).

STEM GROUPS: spec["stems"] = [{"name": "01 Clean Guitar", "roles": ["clean_guitar"]}, ...] (a group may list
"tracks": [track names] instead of, or as well as, "roles"); the band is separated into exactly these files in
<work>/stems/. Default: DEFAULT_STEMS below. Vocals are never a band stem: the mix stage adds
"09 Lead Vocal", "10 Vocal Reverb + Echo", "11 Vocal Harmony" and "12 Vocal Doubles" to its "stems (as mixed)".
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np

SKILL = Path(__file__).resolve().parents[1]          # the skill folder
SCRIPTS = SKILL / "scripts"

# ------------------------------------------------------------------ configuration
# ~/.config/song-studio/config.json (written by scripts/setup/install_mac.sh), overridden by env vars.
_CFG_PATH = Path(os.environ.get("SONG_STUDIO_CONFIG", Path.home() / ".config" / "song-studio" / "config.json"))
_CFG = json.loads(_CFG_PATH.read_text()) if _CFG_PATH.exists() else {}

def cfg(key: str, default: str) -> str:
    """config value: env var SONG_<KEY> > config.json > default (paths get ~ expanded)"""
    v = os.environ.get("SONG_" + key.upper(), _CFG.get(key, default))
    return str(Path(v).expanduser()) if isinstance(v, str) and v.startswith("~") else v

PY = cfg("py", sys.executable)                                   # audio tools python (numpy, librosa, pedalboard, pyworld, mlx_whisper ...)
DEMUCS_PY = cfg("demucs_py", "~/.venvs/demucs/bin/python")       # python with demucs installed
ACE_DIR = cfg("ace_dir", "~/ACE-Step-1.5")                       # ACE-Step 1.5 checkout (uv project)
ACE_URL = cfg("ace_url", "http://127.0.0.1:8001")                # ACE-Step API server
SEEDVC_DIR = cfg("seedvc_dir", "~/seed-vc")                      # Seed-VC checkout (its own .venv)
SOUNDFONT = cfg("soundfont", "~/.local/share/song-studio/GeneralUser-GS.sf2")
WORK_ROOT = Path(cfg("work_root", "~/Music/song-studio"))         # default parent of song work folders

# ------------------------------------------------------------------ work folder
def work_dir(arg: str | None = None) -> Path:
    """the song's work folder: CLI arg, else $SONG_WORK. Created if missing."""
    w = arg or os.environ.get("SONG_WORK")
    if not w:
        sys.exit("give the song's work folder (argument or SONG_WORK=...)")
    p = Path(w).expanduser().resolve(); p.mkdir(parents=True, exist_ok=True)
    return p

def sub(work: Path, *parts: str, mkdir: bool = True) -> Path:
    """<work>/<parts...> as a folder (created)"""
    p = Path(work).joinpath(*parts)
    if mkdir: p.mkdir(parents=True, exist_ok=True)
    return p

def in_work(work: Path, p) -> Path:
    """a path given on the command line: absolute or ~ paths as they are; a relative path is taken inside the
    work folder when it exists there (or does not exist from the current folder), so "vocal/lead.wav" works
    from anywhere"""
    q = Path(str(p)).expanduser()
    if q.is_absolute(): return q
    w = Path(work) / q
    return w if w.exists() or not q.exists() else q.resolve()

def read_json(p): return json.loads(Path(p).read_text())
def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_np_default))
def _np_default(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, np.bool_): return bool(o)
    raise TypeError(type(o))

def load_spec(work: Path) -> dict: return read_json(Path(work) / "song.json")
def load_tracks(work: Path) -> dict: return read_json(Path(work) / "score" / "tracks.json")
def load_form(work: Path) -> "Form": return Form(read_json(Path(work) / "score" / "form.json"))
def title_of(work: Path) -> str: return load_spec(work).get("title", Path(work).name)

def log(work: Path, text: str):
    """append a dated paragraph to <work>/log.md (the production log)"""
    import time
    with open(Path(work) / "log.md", "a") as f:
        f.write(f"\n### {time.strftime('%Y-%m-%d %H:%M')}\n{text.strip()}\n")

ROLES = ["lead_vocal", "harmony_vocal", "clean_guitar", "acoustic_guitar", "dist_guitar", "bass", "drums",
         "keys", "pad", "strings", "lead", "atmosphere"]
VOCAL_ROLES = {"lead_vocal", "harmony_vocal"}

DEFAULT_STEMS = [
    {"name": "01 Clean Guitar", "roles": ["clean_guitar", "acoustic_guitar"]},
    {"name": "02 Distorted Guitars", "roles": ["dist_guitar"]},
    {"name": "03 Keys", "roles": ["keys", "pad"]},
    {"name": "04 Bass", "roles": ["bass"]},
    {"name": "05 Drums", "roles": ["drums"]},
    {"name": "06 Lead Instrument", "roles": ["lead"]},
    {"name": "07 Strings", "roles": ["strings"]},
    {"name": "08 Atmosphere", "roles": ["atmosphere"]},
]
def stem_groups(spec: dict, tracks: list[dict] | None = None) -> list[dict]:
    """the spec's stem groups (default DEFAULT_STEMS). With tracks (tracks.json "tracks"), keep only groups that
    have at least one written track, and add "members": the names of the tracks in the group. Atmosphere is
    always kept (it is generated, not written)."""
    g = spec.get("stems") or DEFAULT_STEMS
    if tracks is None: return g
    out = []
    for s in g:
        mem = [t["name"] for t in tracks if t.get("role") in s.get("roles", []) or t["name"] in s.get("tracks", [])]
        if mem or "atmosphere" in s.get("roles", []) or s.get("tracks") == ["Atmosphere"]:
            out.append({**s, "members": mem})
    return out

# ------------------------------------------------------------------ the song's form and time
class Form:
    """bars, sections and chords of one song (from score/form.json)."""
    def __init__(self, d: dict):
        self.d = d
        self.title = d.get("title", "")
        self.bpm = float(d["bpm"]); self.beats_per_bar = int(d["beats_per_bar"]); self.beat_unit = int(d.get("beat_unit", 4))
        self.beat_s = 60.0 / self.bpm; self.bar_s = self.beat_s * self.beats_per_bar
        self.bars = int(d["bars"]); self.seconds = float(d["seconds"])
        self.sections = d["sections"]; self.subsections = d.get("subsections", []); self.chords = d["chords"]

    # time
    def bar_to_s(self, bar: float) -> float:
        """bar is 1-based and may be fractional (117.25 = a quarter of the way through bar 117)"""
        return (bar - 1.0) * self.bar_s
    def beat_to_s(self, beat: float) -> float: return beat * self.beat_s
    def s_to_bar(self, t: float) -> float: return t / self.bar_s + 1.0

    # sections
    def names(self, fine: bool = True) -> list[str]: return [n for n, _, _ in self.bounds(fine)]
    def bounds(self, fine: bool = True, end_s: float | None = None) -> list[tuple[str, float, float]]:
        """[(name, t0, t1)] covering the song in order. fine=True: a section that has subsections is
        replaced by its subsections (e.g. "Outro" -> "Outro 1 quiet", "Outro 2 build", ...).
        end_s extends the last span (e.g. to the end of the audio, past the last bar)."""
        out = []
        for s in self.sections:
            kids = [c for c in self.subsections if c.get("parent") == s["name"]] if fine else []
            out += [(c["name"], c["start_s"], c["end_s"]) for c in kids] or [(s["name"], s["start_s"], s["end_s"])]
        if end_s is not None and out: out[-1] = (out[-1][0], out[-1][1], max(out[-1][2], end_s))
        return out
    def span(self, name: str) -> tuple[float, float]:
        """(t0, t1) of a section or subsection by name"""
        for s in self.sections + self.subsections:
            if s["name"] == name: return s["start_s"], s["end_s"]
        raise KeyError(name)
    def section_at(self, t: float, fine: bool = True) -> str | None:
        for n, a, b in self.bounds(fine):
            if a <= t < b: return n
        return None
    def has(self, name: str) -> bool: return any(s["name"] == name for s in self.sections + self.subsections)

    # per-sample curves (all with raised-cosine ramps centred on section boundaries)
    def section_curve(self, values: dict, n: int, sr: int, ramp_bars: float = 1.0, fine: bool = True, default: float = 0.0) -> np.ndarray:
        """{section name: value} -> per-sample curve of length n. A section that is not named takes
        `default`; a parent name also covers its subsections. Steps are smoothed over ramp_bars."""
        spans = self.bounds(fine, end_s=n / sr)
        parent = {c["name"]: c.get("parent") for c in self.subsections}
        c = np.full(n, float(default))
        for nm, a, b in spans:
            v = values.get(nm, values.get(parent.get(nm), default))
            c[int(a * sr):min(n, int(b * sr))] = v
        r = int(ramp_bars * self.bar_s * sr)
        if r > 1:
            for _, a, _ in spans[1:]:
                i = int(a * sr); lo, hi = max(0, i - r // 2), min(n, i + r // 2)
                if hi - lo < 2: continue
                w = (1 - np.cos(np.linspace(0, np.pi, hi - lo))) / 2
                c[lo:hi] = c[lo - 1 if lo else 0] * (1 - w) + c[hi if hi < n else n - 1] * w
        return c
    def section_weight(self, names, n: int, sr: int, ramp_bars: float = 1.0) -> np.ndarray:
        """1 inside the named sections/subsections (a parent name covers its subsections), 0 elsewhere"""
        return self.section_curve({nm: 1.0 for nm in names}, n, sr, ramp_bars)
    def bar_curve_db(self, points, n: int, sr: int) -> np.ndarray:
        """fader automation: points [[bar, dB], ...] -> per-sample dB curve, linear in dB between points,
        held before the first and after the last point"""
        pts = sorted((float(b), float(d)) for b, d in points)
        t = np.arange(n) / sr
        return np.interp(self.s_to_bar(t), [b for b, _ in pts], [d for _, d in pts])
    def bar_gain(self, points, n: int, sr: int) -> np.ndarray:
        """bar_curve_db as a linear gain, shape (n, 1) for stereo multiplication"""
        return (10 ** (self.bar_curve_db(points, n, sr) / 20)).astype(np.float32)[:, None]

# ------------------------------------------------------------------ audio helpers
def read_audio(p, sr: int | None = None):
    """(x float32 shape (n, ch), sr). Resampled with soxr when sr is given and differs."""
    import soundfile as sf
    x, r = sf.read(str(p), dtype="float32", always_2d=True)
    if sr and r != sr:
        import soxr; x = soxr.resample(x, r, sr).astype(np.float32); r = sr
    return x, r
def write_audio(p, x, sr: int, subtype: str = "PCM_24"):
    import soundfile as sf
    Path(p).parent.mkdir(parents=True, exist_ok=True); sf.write(str(p), x, sr, subtype=subtype)
def lufs(x, sr: int) -> float:
    import pyloudnorm as pyln
    if len(x) < int(0.5 * sr): return float("-inf")
    return float(pyln.Meter(sr).integrated_loudness(x))
def true_peak_db(x, sr: int) -> float:
    import soxr
    return float(20 * np.log10(np.abs(soxr.resample(x, sr, sr * 4)).max() + 1e-12))
