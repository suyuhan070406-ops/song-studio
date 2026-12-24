"""Shared helpers for the mix, comparison and release scripts (scripts/mix, scripts/check/compare.py,
scripts/release). Not a command; imported as `import mixlib as M` with scripts/ and scripts/mix on sys.path.

What lives here:
  - the rig (the mixing desk): load <work>/rig.json over rig/default_rig.json, look up a stem's settings by
    stem name, bare name or role
  - sections with their role and energy (from score/form.json) and the "when" rules that switch a pedal,
    a carve or a ride on by section role / energy instead of by section name
  - DSP shared by the instrumental and the vocal mix: look-ahead limiter, envelope follower, the master
    chain (EQ, glue, loudness, true peak), section loudness, octave balance, MP3 writing
"""
from __future__ import annotations
import copy, json, re, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C

SR = 48000
DEFAULT_RIG = C.SKILL / "rig" / "default_rig.json"
# tables keyed by stem: the song's rig.json replaces these whole (so a default pedal can be removed);
# every other dict ("master", "vocal", "drums", ...) is merged key by key over the defaults
STEM_TABLES = ("gains_db", "pedals", "eq", "width_db", "automation", "score_layers", "section_rides")
VOCAL_STEMS = ("09 Lead Vocal", "10 Vocal Reverb + Echo", "11 Vocal Harmony", "12 Vocal Doubles")


# ------------------------------------------------------------------ the rig
def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if k in STEM_TABLES or not isinstance(v, dict) or not isinstance(out.get(k), dict):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = _merge(out[k], v)
    return out


def load_rig(work: Path, path: str | None = None, init: bool = True) -> tuple[dict, str]:
    """(rig, where it came from). path > <work>/rig.json > rig/default_rig.json. Missing keys are filled from
    the defaults, so an older rig.json keeps working. With init and no <work>/rig.json, the default is copied
    there first (the song's own desk, to be edited)."""
    default = C.read_json(DEFAULT_RIG)
    p = Path(path).expanduser() if path else Path(work) / "rig.json"
    if not p.exists():
        if path: sys.exit(f"rig not found: {p}")
        if init:
            Path(work, "rig.json").write_text(DEFAULT_RIG.read_text())
            print(f"rig: copied the default desk to {Path(work, 'rig.json')} (edit it, then re-run)")
        return default, str(DEFAULT_RIG)
    return _merge(default, C.read_json(p)), str(p)


def set_values(d: dict, assignments: list[str] | None) -> dict:
    """apply command-line overrides "presence_db=4" or "reverb.send_db=-14" (dotted keys, JSON values)"""
    for a in assignments or []:
        k, _, v = a.partition("=")
        try: val = json.loads(v)
        except json.JSONDecodeError: val = v
        node = d; keys = k.strip().split(".")
        for kk in keys[:-1]: node = node.setdefault(kk, {})
        node[keys[-1]] = val
    return d


def clean(obj):
    """drop "_why"/"_note" keys (comments in the rig) before processing"""
    if isinstance(obj, dict): return {k: clean(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list): return [clean(v) for v in obj]
    return obj


def bare(stem: str) -> str:
    """'02 Distorted Guitars' -> 'Distorted Guitars'"""
    return re.sub(r"^\d+\s*", "", stem)


ROLE_WORDS = [("lead_vocal", ("lead vocal",)), ("harmony_vocal", ("harmony",)), ("drums", ("drum", "kit", "perc")),
              ("bass", ("bass",)), ("dist_guitar", ("wall guitar", "dist", "fuzz", "overdrive", "crunch")),
              ("acoustic_guitar", ("acoustic",)), ("clean_guitar", ("guitar",)), ("keys", ("piano", "keys", "organ", "rhodes")),
              ("pad", ("pad", "synth")), ("strings", ("string", "violin", "cello", "viola")),
              ("atmosphere", ("atmos", "room", "noise", "hiss")), ("lead", ("sax", "trumpet", "lead", "solo", "flute"))]


def guess_roles(stem: str) -> list[str]:
    s = bare(stem).lower()
    for role, words in ROLE_WORDS:
        if any(w in s for w in words): return [role]
    return []


def stem_roles(work: Path, stems: list[str]) -> dict[str, list[str]]:
    """{stem file name (no .wav): [roles]} from the spec's stem groups (by group name), else guessed from the name"""
    try:
        spec = C.load_spec(work)
        groups = {g["name"]: g for g in C.stem_groups(spec)}
    except Exception:
        groups = {}
    try:
        tracks = C.load_tracks(work)["tracks"]
    except Exception:
        tracks = []
    out = {}
    for s in stems:
        g = groups.get(s) or next((v for k, v in groups.items() if bare(k) == bare(s)), None)
        roles = list(g.get("roles", [])) if g else []
        if g and g.get("tracks"):
            roles += [t["role"] for t in tracks if t["name"] in g["tracks"] and t["role"] not in roles]
        out[s] = roles or guess_roles(s)
    for s in VOCAL_STEMS:
        if s in out: out[s] = {"09 Lead Vocal": ["lead_vocal"], "11 Vocal Harmony": ["harmony_vocal"], "12 Vocal Doubles": ["harmony_vocal"]}.get(s, ["vocal_fx"])
    return out


def lookup(table: dict | None, stem: str, roles: list[str], default=None):
    """a stem's entry in a rig table: exact stem name, then the name without its number, then "role:<role>"
    for each of the stem's roles, then "*". First match wins."""
    if not table: return default
    for k in [stem, bare(stem)] + [f"role:{r}" for r in roles] + ["*"]:
        if k in table and not str(k).startswith("_"): return table[k]
    return default


def matches_stem(key: str, stem: str, roles: list[str]) -> bool:
    return key in (stem, bare(stem), "*") or (key.startswith("role:") and key[5:] in roles)


# ------------------------------------------------------------------ sections, role and energy
def sections(form: C.Form, end_s: float | None = None) -> list[dict]:
    """fine sections in order (a section with subsections is replaced by them), each with
    name, t0, t1, role, energy, parent, index, frac (start as a fraction of the song)"""
    info = {s["name"]: s for s in form.sections}
    for c in form.subsections: info[c["name"]] = c
    out = []
    for i, (nm, a, b) in enumerate(form.bounds(True, end_s=end_s)):
        d = info.get(nm, {}); par = d.get("parent"); pd = info.get(par, {}) if par else {}
        out.append({"name": nm, "t0": float(a), "t1": float(b), "role": d.get("role") or pd.get("role") or "",
                    "parent_role": pd.get("role") or "",
                    "energy": float(d.get("energy", pd.get("energy", 0.5))), "parent": par, "index": i,
                    "frac": float(a) / max(form.seconds, 1e-9)})
    return out


def match_when(sec: dict, when: dict | None, secs: list[dict]) -> bool:
    """is a section selected by a "when" rule? All given keys must hold:
       roles / not_roles   section role in / not in the list (a subsection also counts as its parent's role)
       energy_min / energy_max   the section's energy (0-1, from song.json)
       loudest: k          among the k highest-energy sections (ties included)
       quietest: k         among the k lowest-energy sections
       from_frac / until_frac   section starts at/after, before this fraction of the song
       last_of_role: true  the last section of its role (e.g. the last chorus)
       names: [...]        explicit section names (only for a song's own rig.json)
    An empty or missing rule selects every section."""
    if not when: return True
    w = when
    if "names" in w and sec["name"] not in w["names"] and sec.get("parent") not in w["names"]: return False
    rs = {sec["role"], sec.get("parent_role", "")} - {""}
    if "roles" in w and not rs & set(w["roles"]): return False
    if "not_roles" in w and rs & set(w["not_roles"]): return False
    if "energy_min" in w and sec["energy"] < float(w["energy_min"]) - 1e-9: return False
    if "energy_max" in w and sec["energy"] > float(w["energy_max"]) + 1e-9: return False
    if "loudest" in w:
        e = sorted({s["energy"] for s in secs}, reverse=True)[:int(w["loudest"])]
        if sec["energy"] < min(e) - 1e-9: return False
    if "quietest" in w:
        e = sorted({s["energy"] for s in secs})[:int(w["quietest"])]
        if sec["energy"] > max(e) + 1e-9: return False
    if "from_frac" in w and sec["frac"] < float(w["from_frac"]) - 1e-9: return False
    if "until_frac" in w and sec["frac"] >= float(w["until_frac"]): return False
    if w.get("last_of_role"):
        if sec["index"] != max(s["index"] for s in secs if s["role"] == sec["role"]): return False
    return True


def first_rule(rules: list[dict] | None, sec: dict, secs: list[dict]) -> dict | None:
    """the first rule of a list ([{"when": {...}, ...}, ...]) that selects this section, or None"""
    return next((r for r in rules or [] if match_when(sec, r.get("when"), secs)), None)


def when_values(form: C.Form, secs: list[dict], rule: dict | None, names: list[str] | None = None) -> dict:
    """{section name: 1.0} for the sections a pedal/carve/ride is on in. "names" (a pedal's legacy
    "sections" list) wins over the rule."""
    if names: return {n: 1.0 for n in names}
    return {s["name"]: 1.0 for s in secs if match_when(s, rule, secs)}


def section_curve(form: C.Form, values: dict, n: int, sr: int, ramp_bars: float = 1.0, default: float = 0.0) -> np.ndarray:
    """{section name: value} -> per-sample curve with raised-cosine ramps (Form.section_curve)"""
    return form.section_curve(values, n, sr, ramp_bars=ramp_bars, fine=True, default=default)


def note_seconds(v, form: C.Form) -> float:
    """note value ("1/4", "1/8.", "1/8t", "1/16", "1/2", "1/1") or seconds -> seconds at the song's tempo.
    A quarter note lasts 60/bpm * beat_unit/4 (bpm counts the meter's beat unit: eighths in 6/8)."""
    if not isinstance(v, str): return float(v)
    m = re.fullmatch(r"1/(\d+)(\.|t)?", v.strip())
    if not m: raise ValueError(f"note value {v!r}: use 1/4, 1/8, 1/8., 1/8t, 1/16 ...")
    q = 4.0 / int(m.group(1))
    if m.group(2) == ".": q *= 1.5
    if m.group(2) == "t": q *= 2 / 3
    return q * form.beat_s * form.beat_unit / 4.0


# ------------------------------------------------------------------ DSP
def true_peak_env(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """per sample: the highest level the wave reaches there or between it and its neighbours (4x oversampled)"""
    import soxr
    n = len(x); y = np.abs(soxr.resample(x, sr, sr * 4)).max(1)
    y = np.pad(y, (0, max(0, 4 * n - len(y))))[:4 * n].reshape(n, 4).max(1)
    side = np.pad(y, 1)
    return np.maximum.reduce([y, side[:-2], side[2:], np.abs(x).max(1)])


def limit(x: np.ndarray, ceil_db: float, sr: int = SR, look_ms: float = 5.0, release_ms: float = 150.0,
          true_peak: bool = False) -> np.ndarray:
    """transparent look-ahead brickwall limiter: |x| never exceeds the ceiling; the attack is a look-ahead
    ramp, the release a one-pole recovery. true_peak=True (the master) also catches the peaks between samples:
    a limiter blind to them has to run with a much lower ceiling to pass a dBTP limit, and presses the loud
    sections by that much more."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    c = 10 ** (ceil_db / 20); L = max(2, int(look_ms * sr / 1000))
    need = np.minimum(1.0, c / ((true_peak_env(x, sr) if true_peak else np.abs(x).max(1)) + 1e-12))
    g1 = minimum_filter1d(need, size=L, origin=-(L // 2))                       # min over [n, n+L)
    g2 = np.minimum(uniform_filter1d(g1, size=L, origin=(L - 1) // 2), need)    # mean over (n-L, n]
    B = 64; nb = len(g2) // B + 1
    blk = np.pad(g2, (0, nb * B - len(g2)), constant_values=1).reshape(nb, B).min(1)
    a = np.exp(-B / (release_ms * sr / 1000)); r = np.empty(nb); cur = 1.0
    for i, v in enumerate(blk):
        cur = v if v < cur else v + (cur - v) * a
        r[i] = cur
    rs = np.interp(np.arange(len(g2)), np.arange(nb) * B + B / 2, r)
    g = np.minimum(rs, g2)
    if true_peak:                                                               # no corners in the gain curve: they make new peaks
        k = max(3, int(.002 * sr) | 1); g = np.minimum(uniform_filter1d(minimum_filter1d(g, size=k), size=k), 1.0)
    return (x * g[:, None]).astype(np.float32)


def env_follow(x: np.ndarray, sr: int, att_s: float, rel_s: float, block: int = 64) -> np.ndarray:
    """peak envelope of a mono signal, one value per sample (one-pole attack/release on block maxima)"""
    nb = len(x) // block + 1; b = np.pad(np.abs(x), (0, nb * block - len(x))).reshape(nb, block).max(1)
    aa, ar = np.exp(-block / (att_s * sr)), np.exp(-block / (rel_s * sr)); e = np.empty(nb); cur = 0.0
    for i, v in enumerate(b):
        cur = v + (cur - v) * (aa if v > cur else ar); e[i] = cur
    return np.interp(np.arange(len(x)), np.arange(nb) * block + block / 2, e)


def rms_match(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (y * (np.sqrt(np.mean(x ** 2)) + 1e-12) / (np.sqrt(np.mean(y ** 2)) + 1e-12)).astype(np.float32)


def lufs(x: np.ndarray, sr: int = SR) -> float:
    v = C.lufs(x, sr)
    return v if np.isfinite(v) else -70.0


def section_lufs(x: np.ndarray, sr: int, secs: list[dict]) -> dict:
    out = {}
    for s in secs:
        a, b = int(s["t0"] * sr), min(len(x), int(s["t1"] * sr))
        if b - a > sr // 2: out[s["name"]] = round(lufs(x[a:b], sr), 1)
    return out


OCTAVES = [(63, 125), (125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]


def octave_db(y: np.ndarray, sr: int, bands=OCTAVES) -> np.ndarray:
    """power per octave band (dB) of a mono signal (Welch)"""
    from scipy.signal import welch
    if y.ndim > 1: y = y.mean(1)
    fr, P = welch(y, sr, nperseg=min(8192, max(256, len(y))))
    return np.array([10 * np.log10(P[(fr >= a) & (fr < b)].sum() + 1e-20) for a, b in bands])


def contrasts(secs: list[dict], sec_lufs: dict, top: int = 3) -> dict:
    """soft -> loud contrasts picked from the written energy: the biggest rises between neighbouring
    sections, and the quietest -> the loudest section. Also: is the section written loudest the
    loudest one measured, and by how much."""
    S = [s for s in secs if s["name"] in sec_lufs]
    out = {"jumps_lu": {}, "quietest_to_loudest_lu": None, "loudest_written": None, "loudest_measured": None,
           "loudest_margin_lu": None}
    if len(S) < 2: return out
    rises = sorted(((b["energy"] - a["energy"], a, b) for a, b in zip(S, S[1:]) if b["energy"] > a["energy"]),
                   key=lambda r: -r[0])[:top]
    for _, a, b in sorted(rises, key=lambda r: r[1]["t0"]):
        out["jumps_lu"][f"{a['name']} -> {b['name']}"] = round(sec_lufs[b["name"]] - sec_lufs[a["name"]], 1)
    q = min(S, key=lambda s: (s["energy"], sec_lufs[s["name"]])); l = max(S, key=lambda s: (s["energy"], sec_lufs[s["name"]]))
    out["quietest_to_loudest_lu"] = {f"{q['name']} -> {l['name']}": round(sec_lufs[l["name"]] - sec_lufs[q["name"]], 1)}
    m = max(S, key=lambda s: sec_lufs[s["name"]])
    out["loudest_written"], out["loudest_measured"] = l["name"], m["name"]
    others = [sec_lufs[s["name"]] for s in S if s["name"] != l["name"]]
    out["loudest_margin_lu"] = round(sec_lufs[l["name"]] - max(others), 1)
    return out


def master_chain(mix: np.ndarray, sr: int, m: dict, secs: list[dict]) -> tuple[np.ndarray, dict]:
    """the master: high-pass, low shelf, presence, air, slow glue compressor, loudness to m["lufs"],
    look-ahead limiter iterated until the integrated loudness is on target and the true peak (4x
    oversampled) is under m["true_peak"]. Returns (master, stats). Stats include how hard the limiter
    worked per section (10 ms blocks): limiting in the loud sections is heard as blur and pumping."""
    from pedalboard import Pedalboard, HighpassFilter, LowShelfFilter, PeakFilter, HighShelfFilter, Compressor
    target, ceil_tp = float(m.get("lufs", -14.0)), float(m.get("true_peak", -1.0))
    chain = Pedalboard([
        HighpassFilter(float(m.get("hpf_hz", 28))),
        LowShelfFilter(120, float(m.get("low_shelf_db", 0.0)), 0.7),
        PeakFilter(3200, float(m.get("presence_db", 0.0)), 0.9),
        HighShelfFilter(9000, float(m.get("air_db", 0.0)), 0.7),
        Compressor(threshold_db=float(m.get("glue_threshold_db", -14)), ratio=float(m.get("glue_ratio", 1.5)),
                   attack_ms=float(m.get("glue_attack_ms", 30)), release_ms=float(m.get("glue_release_ms", 250))),
    ])
    y = chain(mix.T.copy().astype(np.float32), sr).T
    y = y * 10 ** ((target - lufs(y, sr)) / 20)
    ceil = ceil_tp - 0.05
    for _ in range(10):
        z = limit(y, ceil, sr, true_peak=True)
        L, tp = lufs(z, sr), C.true_peak_db(z, sr)
        if abs(L - target) < 0.15 and tp <= ceil_tp: break
        y = y * 10 ** ((target - L) / 20)
        if tp > ceil_tp: ceil -= (tp - ceil_tp) + 0.02
    Bk = int(.01 * sr); kk = len(z) // Bk
    r = lambda a: np.sqrt((a[:kk * Bk].reshape(kk, Bk, -1) ** 2).mean((1, 2)) + 1e-12)
    gr = 20 * np.log10(r(y) / r(z))
    per = {}
    for s in secs:
        a, b = int(s["t0"] * 100), min(kk, int(s["t1"] * 100))
        if b - a > 50:
            per[s["name"]] = {"gr_over_1db_share": round(float(np.mean(gr[a:b] > 1)), 2),
                              "gr_p95_db": round(float(np.percentile(gr[a:b], 95)), 1)}
    fade = float(m.get("end_fade_s", 2.0))
    n = min(len(z), int(fade * sr))
    if n > 1: z[-n:] *= (np.linspace(1, 0, n) ** 2)[:, None]
    stats = {"lufs": round(lufs(z, sr), 2), "true_peak_dbtp": round(C.true_peak_db(z, sr), 2),
             "limiter_peak_reduction_db": round(float(20 * np.log10(np.abs(y).max() / (np.abs(z).max() + 1e-12) + 1e-12)), 1),
             "limiter_by_section": per, "seconds": round(len(z) / sr, 2)}
    return z.astype(np.float32), stats


def write_mp3(path: Path, x: np.ndarray, sr: int, tags: dict):
    """320 kbps MP3 at 44.1 kHz with an ID3v2.3 tag (title/artist/album/year/genre), via lameenc when
    installed, else pedalboard's encoder (no tag)"""
    import soxr
    z = soxr.resample(x, sr, 44100) if sr != 44100 else x
    try:
        import lameenc
    except ImportError:
        from pedalboard.io import AudioFile
        with AudioFile(str(path), "w", 44100, z.shape[1], quality="320k") as f:
            f.write(np.clip(z, -1, 1).T.astype(np.float32))
        return
    enc = lameenc.Encoder(); enc.set_bit_rate(320); enc.set_in_sample_rate(44100)
    enc.set_channels(z.shape[1]); enc.set_quality(2)
    mp3 = enc.encode((np.clip(z, -1, 1) * 32767).astype("<i2").tobytes()) + enc.flush()

    def frame(fid, text):
        b = b"\x01" + str(text).encode("utf-16")
        return fid.encode() + len(b).to_bytes(4, "big") + b"\x00\x00" + b
    body = b"".join(frame(k, v) for k, v in tags.items() if v)
    s = len(body)
    Path(path).write_bytes(b"ID3\x03\x00\x00" + bytes([(s >> 21) & 127, (s >> 14) & 127, (s >> 7) & 127, s & 127]) + body + mp3)


def mp3_tags(spec: dict, title: str) -> dict:
    return {"TIT2": title, "TPE1": spec.get("artist", ""), "TALB": spec.get("album", spec.get("title", "")),
            "TYER": time.strftime("%Y"), "TCON": spec.get("genre", "")}


def master_name(title: str, mix_name: str) -> str:
    """file stem of a mix's master: "<Title> (instrumental)", "<Title>" for the mix called "vocal",
    "<Title> (<name>)" otherwise"""
    return title if mix_name == "vocal" else f"{title} ({mix_name})"


def find_master(mix_dir: Path) -> Path | None:
    """the mastered WAV in a mix folder (the top-level .wav that is not the pre-master mix)"""
    c = [p for p in sorted(Path(mix_dir).glob("*.wav")) if "pre-master" not in p.name]
    return c[0] if c else None


def write_stem(path: Path, y: np.ndarray, sr: int = SR):
    """a mixed stem: 24-bit, or 32-bit float when it peaks over full scale (a stem may, before the master;
    clipping it would break "the stems sum to the pre-master mix")"""
    C.write_audio(path, y, sr, subtype="FLOAT" if float(np.abs(y).max()) > 0.999 else "PCM_24")


def read_stems(folder: Path, sr: int = SR) -> dict[str, np.ndarray]:
    return {p.stem: C.read_audio(p, sr)[0] for p in sorted(Path(folder).glob("*.wav"))}


def fit(x: np.ndarray, n: int) -> np.ndarray:
    """pad with silence or cut to n samples; mono becomes stereo"""
    if x.ndim == 1: x = x[:, None]
    if x.shape[1] == 1: x = np.repeat(x, 2, 1)
    return np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n].astype(np.float32)
