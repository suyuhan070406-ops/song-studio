"""Score one vocal take against what was written. No listening needed for these numbers.

    python scripts/vocal/metrics.py <work> TAKE.wav [--offset S] [--separate] [--guide vocal/guide.wav]
                                    [--no-words] [--out reports/vocal_metrics_<take>.json]

    import metrics; metrics.score(work, take_wav, offset=..., separate=False)  -> dict

Reads  TAKE.wav (a bare vocal, or a full mix with --separate: Demucs pulls the vocal out first),
       <work>/score/tracks.json (lead_vocal notes), score/lyrics.json, score/form.json, vocal/guide.wav
Writes the JSON report (default <work>/reports/vocal_metrics_<take>.json) and prints a one-line summary.

--offset: the song time (s) at which the take starts (a chunk of the song); 0 for a full-length file.

pitch (pYIN f0 inside every written note that falls inside the take):
  pitch_within_50c       share of voiced frames, in the middle 60% of each note, within 50 cents of the written note
  pitch_within_50c_oct   the same with octave errors forgiven. An AI singer sometimes picks the other octave, and
                         pYIN sometimes locks onto the second harmonic of a thin or converted voice (heard as
                         +1200 cents on notes that are in fact on pitch). When the two numbers differ a lot,
                         check by ear or with a second estimator before blaming the singer.
  median_abs_cents       median distance from the written note (octave-folded)
  note_coverage          share of written notes that are actually sung (40% or more of the note's middle voiced)
  extra_singing          share of voiced frames where no note is written (wrong times, ad-libs, humming)
  vibrato_share          share of long notes (0.6 s or more) with a 4.5-8 Hz pitch wobble (a sung trait)
words (Whisper word timestamps on the vocal):
  word_recall            share of the written words heard (bag of words)
  words_on_time          share of matched words starting within 0.5 s of their written note, scaled down when
                         fewer than half of the written words could be matched at all
  median_dt              median (heard - written) word start, seconds
note by note (note_check, used by comp.py and convert_voice.py; WORLD harvest, octaves NOT folded):
  on, octave, lost       notes on the written pitch (within 50 cents), a whole octave off, and lost (written, but
                         silent or without a pitch). Averages hide these: one vanished word barely moves the shares above.
voice:
  guide_copy             correlation of the log-mel spectrogram with the guide at the same times, where the guide
                         sings. High (above about 0.6) = the AI copied the TTS guide's voice instead of singing.
  vocal_lufs             integrated loudness of the vocal
"""
from __future__ import annotations
import argparse, difflib, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import vocal_lib as V

S = 16000; HOP = 160


def _pitch(y16: np.ndarray, notes: list[dict], offset: float) -> dict:
    import librosa
    lo = min(x["midi"] for x in notes) - 14; hi = max(x["midi"] for x in notes) + 14
    fmin = float(np.clip(librosa.midi_to_hz(lo), 50, 400)); fmax = float(np.clip(librosa.midi_to_hz(hi), 300, 1600))
    f0, vflag, _ = librosa.pyin(y16, fmin=fmin, fmax=fmax, sr=S, frame_length=1024, hop_length=HOP)
    tt = np.arange(len(f0)) * HOP / S
    voiced = vflag & np.isfinite(f0)
    cents_all, cov, vib, n_long = [], 0, 0, 0
    in_note = np.zeros(len(f0), bool)
    for x in notes:
        t0, d = x["t"] - offset, x["d"]
        a, b = np.searchsorted(tt, t0 - 0.15), np.searchsorted(tt, t0 + d + 0.15); in_note[a:b] = True
        a, b = np.searchsorted(tt, t0 + 0.2 * d), np.searchsorted(tt, t0 + 0.8 * d)
        if b <= a:
            continue
        m = voiced[a:b]
        if m.mean() >= 0.4:
            cov += 1
        c = 1200 * np.log2(f0[a:b][m] / librosa.midi_to_hz(x["midi"])) if m.any() else np.array([])
        cents_all += list(c)
        if d >= 0.6 and m.mean() > 0.7 and len(c) > 30:   # vibrato: 4.5-8 Hz energy in the detrended pitch contour
            z = c - np.polyval(np.polyfit(np.arange(len(c)), c, 2), np.arange(len(c)))
            P = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2; fr = np.fft.rfftfreq(len(z), HOP / S)
            n_long += 1
            vib += int(P[(fr >= 4.5) & (fr <= 8)].sum() > 0.35 * P[fr >= 1].sum() and np.std(z) > 12)
    ca = np.array(cents_all) if cents_all else np.array([1e4])
    fold = (ca + 600) % 1200 - 600
    return {"pitch_within_50c": round(float(np.mean(np.abs(ca) < 50)), 3),
            "pitch_within_50c_oct": round(float(np.mean(np.abs(fold) < 50)), 3),
            "median_abs_cents": round(float(np.median(np.abs(fold))), 1),
            "note_coverage": round(cov / max(1, len(notes)), 3),
            "extra_singing": round(float(voiced[~in_note].sum() / max(1, voiced.sum())), 3),
            "vibrato_share": round(vib / max(1, n_long), 3), "long_notes": n_long}


def note_check(y16: np.ndarray, notes: list[dict], offset: float = 0.0) -> dict:
    """every written note on its own: {"notes", "on", "octave", "lost", "bad": ["syl@time what", ...]}. A note is
    judged on its middle, slightly late, because singers are."""
    import pyworld as pw
    f_lo = float(np.clip(440 * 2 ** ((min(x["midi"] for x in notes) - 83) / 12), 50, 300))
    f_hi = float(np.clip(440 * 2 ** ((max(x["midi"] for x in notes) - 55) / 12), 400, 1600))
    f0, t = pw.harvest(y16.astype(np.float64), S, f0_floor=f_lo, f0_ceil=f_hi, frame_period=5.0)
    m = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440), np.nan)
    p2 = np.concatenate([[0.0], np.cumsum(np.square(y16, dtype=np.float64))]); c = (t * S).astype(int)
    a, b = np.clip(c - 160, 0, len(y16)), np.clip(c + 160, 0, len(y16))
    en = 10 * np.log10((p2[b] - p2[a]) / np.maximum(1, b - a) + 1e-12)
    ref = max(float(np.percentile(en, 85)), -60.0)
    r = {"notes": len(notes), "on": 0, "octave": 0, "lost": 0, "bad": []}
    for x in notes:
        t0, d = x["t"] - offset, x["d"]
        w = (t > t0 + 0.08 + 0.1 * d) & (t < t0 + 0.9 * d + 0.05)
        if not w.any() or np.median(en[w]) < ref - 32 or np.isfinite(m[w]).mean() < 0.25:
            r["lost"] += 1; r["bad"].append(f"{x['syl']}@{x['t']:.2f} lost"); continue
        off = float(np.nanmedian(m[w])) - x["midi"]
        if abs(off) < 0.5: r["on"] += 1; continue
        r["octave"] += int(abs(abs(off) - 12) < 1)
        r["bad"].append(f"{x['syl']}@{x['t']:.2f} {off:+.1f} st")
    return r


def _words(y16: np.ndarray, written: list[tuple[str, float]], offset: float) -> dict:
    text, heard = V.whisper(y16)
    heard = [(w, t + offset) for w, t in heard]
    recall = V.bag_recall([w for w, _ in written], [w for w, _ in heard])
    sm = difflib.SequenceMatcher(a=[w for w, _ in heard], b=[w for w, _ in written], autojunk=False)
    dts = [heard[i + k][1] - written[j + k][1] for i, j, n in sm.get_matching_blocks() for k in range(n)
           if len(heard[i + k][0]) > 2]                    # short words ("a", "to") match by chance too often
    on_time = float(np.mean(np.abs(dts) < 0.5)) * min(1.0, len(dts) / max(1, 0.5 * len(written))) if dts else 0.0
    return {"word_recall": round(recall, 3), "words_written": len(written), "words_matched": len(dts),
            "words_on_time": round(on_time, 3), "median_dt": round(float(np.median(dts)), 2) if dts else None,
            "heard": text[:600]}


def guide_copy(v: np.ndarray, sr: int, guide: Path, offset: float) -> float | None:
    """log-mel correlation with the guide over the frames where the guide sings"""
    import librosa
    if not Path(guide).exists():
        return None
    g = V.load_mono(guide, sr, offset, offset + len(v) / sr)

    def lm(x):
        M = librosa.power_to_db(librosa.feature.melspectrogram(y=librosa.resample(x, orig_sr=sr, target_sr=S), sr=S,
                                                               n_mels=64, hop_length=HOP * 2) + 1e-10)
        return M - M.mean(1, keepdims=True)
    A, B = lm(v), lm(g); n = min(A.shape[1], B.shape[1]); A, B = A[:, :n], B[:, :n]
    act = B.max(0) > B.max() - 40
    if act.sum() < 10:
        return None
    return round(float(np.corrcoef(A[:, act].ravel(), B[:, act].ravel())[0, 1]), 3)


def score(work: Path, take: Path, offset: float = 0.0, separate: bool = False, guide: Path | None = None,
          words: bool = True, sep_wav: Path | None = None) -> dict:
    """the metrics above for one take; with separate=True the vocal is first pulled out of the take (Demucs),
    cached as sep_wav (default: <take folder>/sep/<take>_vocals.wav)"""
    import librosa
    work, take = Path(work), Path(take)
    if separate:
        take = V.separate_vocals(take, sep_wav or take.parent / "sep" / f"{take.stem}_vocals.wav")
    x, sr = C.read_audio(take)
    v = x.mean(1)
    dur = len(v) / sr
    notes = [n for n in V.lead_notes(work) if offset <= n["t"] < offset + dur - 0.2]
    res = {"take": str(take.name), "offset_s": round(offset, 3), "seconds": round(dur, 2), "notes": len(notes)}
    if not notes:
        return {**res, "error": "no written lead notes inside this take"}
    y16 = librosa.resample(v, orig_sr=sr, target_sr=S)
    res.update(_pitch(y16, notes, offset))
    if words:
        res.update(_words(y16, V.chunk_words(notes, offset, offset + dur), offset))
    res["guide_copy"] = guide_copy(v, sr, Path(guide) if guide else work / "vocal" / "guide.wav", offset)
    res["vocal_lufs"] = round(C.lufs(x, sr), 1)
    return res


def summary_line(r: dict) -> str:
    f = lambda k: "-" if r.get(k) is None else (f"{r[k]:.0%}" if isinstance(r[k], float) and abs(r[k]) <= 1 else str(r[k]))
    return (f"pitch {f('pitch_within_50c')} (oct-ok {f('pitch_within_50c_oct')}, median {r.get('median_abs_cents')} c)  "
            f"coverage {f('note_coverage')}  extra {f('extra_singing')}  vibrato {f('vibrato_share')}  "
            f"words {f('word_recall')}  on time {f('words_on_time')}  guide-copy {r.get('guide_copy')}  "
            f"{r.get('vocal_lufs')} LUFS")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work"); ap.add_argument("take")
    ap.add_argument("--offset", type=float, default=0.0, help="song time (s) where the take starts")
    ap.add_argument("--separate", action="store_true", help="the take is a full mix: separate the vocal first")
    ap.add_argument("--guide", help="guide the take was made from (default vocal/guide.wav)")
    ap.add_argument("--no-words", action="store_true", help="skip Whisper")
    ap.add_argument("--out", help="report path (default reports/vocal_metrics_<take>.json)")
    a = ap.parse_args()
    work = C.work_dir(a.work)
    take = Path(a.take) if Path(a.take).is_absolute() else (work / a.take if (work / a.take).exists() else Path(a.take))
    r = score(work, take.resolve(), a.offset, a.separate, Path(a.guide) if a.guide else None, not a.no_words)
    out = Path(a.out) if a.out else work / "reports" / f"vocal_metrics_{take.stem}.json"
    C.write_json(out, r)
    print(take.name, "->", out.relative_to(work) if out.is_relative_to(work) else out)
    print(" ", summary_line(r))
    if r.get("heard"):
        print("  heard:", r["heard"][:200])


if __name__ == "__main__":
    main()
