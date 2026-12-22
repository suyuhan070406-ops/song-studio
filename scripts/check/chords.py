"""Are the written chords actually heard? Per bar, the chroma of the audio (harmonic part only, drums removed)
is matched against chord templates built from the chord symbols in score/form.json.

    python scripts/check/chords.py <work> [--audio FILE.wav | --audio STEMS_DIR] [--label NAME]

Reads  <work>/score/form.json, song.json, score/tracks.json; the audio (default: band/band_take.wav, else
       demo/demo_instrumental.wav). A folder of stems is summed without drums, atmosphere and vocals.
Writes <work>/reports/chords_<label>.json: per bar, per section, overall. Prints a per-section table.

Per bar:
  hit   = the best match among the song's OWN chords (closed vocabulary) is the written chord (or a chord with
          the same notes). This is the headline number: "fraction of bars where the written chord is heard".
  root  = the best match among all 12 roots x common qualities (open vocabulary) has the written root.
  fit   = cosine of the bar's chroma with the written chord's template (1 = exactly its notes).
  clarity = how far the best open-vocabulary template beats the average template (low = no clear chord).
Bars written as N.C. and near-silent bars (40 dB under the loudest bar) are listed but not counted.

Why: an AI cover of a long song can keep the arrangement's shape and still play other chords (in one long
song most bars were no longer heard as written). Measuring the demo itself first gives the ceiling: the
demo's number is what a perfect performance of the written chords scores with this detector.
Caveat: with very few distinct chords the closed vocabulary is small and "hit" is easy; read "fit" too.
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "score"))
import numpy as np
import common as C
import theory as T

SR = 22050
HOP = 512
OPEN_QUALITIES = ["", "m", "7", "maj7", "m7", "sus4", "sus2", "dim", "m7b5", "5", "aug"]
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def template(ch: dict | None) -> np.ndarray | None:
    """12-bin chord template from theory.parse_chord: root, third and fifth (the first three intervals) weigh
    1.0, sevenths and extensions 0.6, a slash bass that is not a chord tone 0.6. Unit length."""
    if ch is None: return None
    v = np.zeros(12)
    for i, iv in enumerate(ch["intervals"]):
        pc = (ch["root"] + iv) % 12
        v[pc] = max(v[pc], 1.0 if i < 3 else 0.6)
    if v[ch["bass"]] == 0: v[ch["bass"]] = 0.6
    return v / np.linalg.norm(v)


_OPEN = [(r, q, template(T.parse_chord(NAMES[r] + q))) for r in range(12) for q in OPEN_QUALITIES]


class Detector:
    """chord matcher for one song (its closed vocabulary = the distinct chords of form.json)"""
    def __init__(self, form: C.Form):
        self.form = form
        self.parsed = [T.parse_chord(c) for c in form.chords]
        self.vocab = {}
        for c, p in zip(form.chords, self.parsed):
            if p is not None and c not in self.vocab: self.vocab[c] = template(p)

    def chroma(self, y: np.ndarray, sr: int) -> np.ndarray:
        """mono audio -> (12, frames) CQT chroma of its harmonic part at SR/HOP frames per second"""
        import librosa
        if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        h = librosa.effects.harmonic(y, margin=3)
        return librosa.feature.chroma_cqt(y=h, sr=SR, hop_length=HOP, bins_per_octave=36), h

    def rows(self, y: np.ndarray, sr: int, bar0: int = 0, nbars: int | None = None) -> list[dict]:
        """per-bar rows for mono audio y whose first sample is the downbeat of bar index bar0 (0-based)"""
        Cm, h = self.chroma(y, sr)
        fps = SR / HOP; bar_s = self.form.bar_s
        n_avail = int(Cm.shape[1] / fps / bar_s + 1e-6)
        nb = min(n_avail, nbars if nbars is not None else n_avail, len(self.parsed) - bar0)
        rms = []
        for k in range(nb):
            a, z = int(k * bar_s * SR), int((k + 1) * bar_s * SR)
            rms.append(np.sqrt(np.mean(h[a:z] ** 2)) + 1e-12)
        loud = 20 * np.log10(max(rms)) if rms else 0
        out = []
        for k in range(nb):
            b = bar0 + k; want = self.form.chords[b]; p = self.parsed[b]
            a, z = int(k * bar_s * fps), int((k + 1) * bar_s * fps)
            v = Cm[:, a:z].mean(1); v = v / (np.linalg.norm(v) + 1e-9)
            sc = np.array([v @ t for _, _, t in _OPEN]); j = int(sc.argmax())
            row = {"bar": b + 1, "want": want, "level_db": round(20 * np.log10(rms[k]) - loud, 1),
                   "open_got": NAMES[_OPEN[j][0]] + _OPEN[j][1], "clarity": round(float(sc.max() - sc.mean()), 3)}
            if p is None or row["level_db"] < -40:
                row.update(got=None, hit=None, root=None, fit=None)
            else:
                got = max(self.vocab, key=lambda c: v @ self.vocab[c])
                tw = self.vocab[want]
                row.update(got=got, hit=bool(got == want or np.allclose(self.vocab[got], tw)),
                           root=bool(_OPEN[j][0] == p["root"]), fit=round(float(v @ tw), 3))
            out.append(row)
        return out


def summary(rows: list[dict]) -> dict:
    R = [r for r in rows if r["hit"] is not None]
    if not R: return {"bars": len(rows), "counted": 0, "heard": None, "root": None, "fit": None, "clarity": None}
    return {"bars": len(rows), "counted": len(R), "heard": round(float(np.mean([r["hit"] for r in R])), 3),
            "root": round(float(np.mean([r["root"] for r in R])), 3), "fit": round(float(np.mean([r["fit"] for r in R])), 3),
            "clarity": round(float(np.mean([r["clarity"] for r in R])), 3)}


def score(y: np.ndarray, sr: int, form: C.Form, bar0: int = 0, nbars: int | None = None) -> dict:
    """quick use from other scripts: {"heard", "root", "fit", "clarity", "got": "D A Bm ..."} for mono audio
    starting at bar index bar0"""
    rows = Detector(form).rows(y, sr, bar0, nbars)
    return {**summary(rows), "got": " ".join(r["got"] or "-" for r in rows)}


def load_mono(src: Path, work: Path) -> tuple[np.ndarray, int]:
    """a WAV, or a folder of stems summed without drums / atmosphere / vocals"""
    if src.is_file():
        x, sr = C.read_audio(src); return x.mean(1), sr
    spec = C.load_spec(work)
    skip_roles = {"drums", "atmosphere"} | C.VOCAL_ROLES
    skip = {g["name"] for g in C.stem_groups(spec) if set(g.get("roles", [])) & skip_roles}
    fs = [f for f in sorted(src.glob("*.wav"))
          if f.stem not in skip and not re.search(r"drum|perc|atmos|vocal|voice|reverb", f.stem, re.I)]
    if not fs: sys.exit(f"no harmonic stems in {src}")
    y, sr = None, None
    for f in fs:
        a, sr = C.read_audio(f, sr); a = a.mean(1)
        if y is None: y = a
        else:
            n = max(len(y), len(a)); y = np.pad(y, (0, n - len(y))) + np.pad(a, (0, n - len(a)))
    print("stems used:", ", ".join(f.stem for f in fs))
    return y, sr


def main():
    ap = argparse.ArgumentParser(description="per-bar check: are the written chords heard?")
    ap.add_argument("work")
    ap.add_argument("--audio", help="WAV or stems folder (default band/band_take.wav, else demo/demo_instrumental.wav)")
    ap.add_argument("--label", help="report name (default from the audio file name)")
    ap.add_argument("--offset-bar", type=int, default=1, help="bar number (1-based) at which the audio starts")
    a = ap.parse_args()
    work = C.work_dir(a.work); form = C.load_form(work)
    src = C.in_work(work, a.audio) if a.audio else next(
        (p for p in (work / "band" / "band_take.wav", work / "demo" / "demo_instrumental.wav") if p.exists()), None)
    if src is None or not src.exists(): sys.exit("no audio: give --audio")
    label = a.label or re.sub(r"[^A-Za-z0-9]+", "_", src.stem if src.is_file() else src.name).strip("_")
    y, sr = load_mono(src, work)
    rows = Detector(form).rows(y, sr, a.offset_bar - 1)
    secs = {}
    for r in rows:
        r["section"] = form.section_at(form.bar_to_s(r["bar"]) + 0.01) or "?"
        secs.setdefault(r["section"], []).append(r)
    per = {n: summary(R) for n, R in secs.items()}
    allsum = summary(rows)
    rep = {"audio": str(src.relative_to(work)) if src.is_relative_to(work) else src.name, "label": label,
           "overall": allsum, "sections": per, "bars": rows}
    out = C.sub(work, "reports") / f"chords_{label}.json"
    C.write_json(out, rep)
    pct = lambda v: "  -  " if v is None else f"{v:5.0%}"
    print(f"== chords heard: {label}")
    print(f"{'section':16s} bars  heard  root   fit  clarity")
    for n, s in list(per.items()) + [("ALL", allsum)]:
        fit = "  -  " if s["fit"] is None else f"{s['fit']:.2f}"
        cl = "  -  " if s["clarity"] is None else f"{s['clarity']:.2f}"
        print(f"{n[:16]:16s} {s['counted']:4d}  {pct(s['heard'])} {pct(s['root'])}  {fit}  {cl}")
    print(f"heard: {' '.join(r['got'] or '-' for r in rows)}")
    print(f"wrote {out.relative_to(work)}")


if __name__ == "__main__":
    main()
