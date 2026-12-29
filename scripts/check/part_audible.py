"""Can one part still be heard in the mix, under the voice and beside the rest of the band? ("Why can I not hear the guitars any more?")

    python scripts/check/part_audible.py <work> --part "Fuzz" [--mix vocal] [--label NAME]
    python scripts/check/part_audible.py <work> --part "Fuzz" --stems DIR      # any folder with the same stem names

Reads  the "stems (as mixed)" of a mix; every stem whose name contains --part (any case) is the part; score/form.json for the sections
Writes reports/audible_<part>_<label>.json; prints a table, one row per section where the part plays

  voice     loudness of the voice (lead, harmony, doubles, effects) over the part, LU, in stereo and on ONE speaker (left + right added).
            A part that lives at the sides cancels itself there: compare the two. A wall of guitars that a listener missed sat 7.5 LU under
            the voice, and 11 on one speaker. Brought to 3.4 and 6 it was back.
  wins      share of the ear's bands (24, 100 Hz - 8 kHz, moment by moment) in which the part is louder than voice and band together
  covered   share in which the voice alone is 3 dB over the part: this is where a new, higher or louder singer hides an instrument whose own
            fader nobody touched
A level says how loud a part is. This says whether anything of it is left to hear."""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C
SR = 48000; EDGE = np.geomspace(100, 8000, 25); VOICE = ("vocal",)


def bands(x: np.ndarray) -> np.ndarray:
    """power per ear band and 43 ms, both channels added"""
    from scipy.signal import stft
    f = np.fft.rfftfreq(4096, 1 / SR); P = sum(np.abs(stft(x[:, c], SR, nperseg=4096, noverlap=2048)[2]) ** 2 for c in range(x.shape[1])); return np.array([P[(f >= a) & (f < b)].sum(0) + 1e-14 for a, b in zip(EDGE, EDGE[1:])])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("work"); ap.add_argument("--part", required=True); ap.add_argument("--mix", default="vocal"); ap.add_argument("--stems"); ap.add_argument("--label")
    a = ap.parse_args(); work = C.work_dir(a.work); d = Path(a.stems).expanduser() if a.stems else work / "mix" / a.mix / "stems (as mixed)"
    files = sorted(d.glob("*.wav")); part = [f for f in files if a.part.lower() in f.stem.lower()]
    if not part: sys.exit(f'no stem with "{a.part}" in its name in {d}: ' + (", ".join(f.stem for f in files) or "no stems there"))
    voice = [f for f in files if f not in part and any(v in f.stem.lower() for v in VOICE)]; rest = [f for f in files if f not in part and f not in voice]
    total = lambda q: (lambda L: sum(np.pad(x, ((0, max(map(len, L)) - len(x)), (0, 0))) for x in L))([C.read_audio(f, SR)[0] for f in q]) if q else None
    P, V, R = total(part), total(voice), total(rest); n = len(P); fit = lambda x: np.zeros_like(P) if x is None else np.pad(x[:n], ((0, max(0, n - len(x))), (0, 0))); V, R = fit(V), fit(R); rows = []
    lu = lambda x: C.lufs(x, SR) if np.abs(x).max(initial=0) > 1e-5 else float("nan"); mono = lambda x: np.repeat(x.mean(1, keepdims=True), 2, 1); quiet = lu(P) - 20
    print(f"{' + '.join(f.stem for f in part)} in {d.parent.name}\n  section               part LUFS   voice over it   on one speaker   wins   covered by the voice")
    for s in C.load_form(work).sections:
        i, j = int(s["start_s"] * SR), int(s["end_s"] * SR); p, v, r = P[i:j], V[i:j], R[i:j]
        if len(p) < SR or not lu(p) > quiet: continue
        l = lu(p); bp, bv, br = bands(p), bands(v), bands(r); on = bp.sum(0) > np.percentile(bp.sum(0), 95) * 1e-3; row = dict(section=s["name"], part_lufs=round(l, 1), voice_over=round(lu(v) - l, 1), voice_over_mono=round(lu(mono(v)) - lu(mono(p)), 1), wins=round(100 * float((bp > bv + br)[:, on].mean())), covered=round(100 * float((bv > 2 * bp)[:, on].mean()))); rows.append(row)
        sung = np.isfinite(row["voice_over"]) and row["voice_over"] > -8; print(f"  {s['name'][:20]:20s} {l:9.1f}   " + (f"{row['voice_over']:+13.1f}   {row['voice_over_mono']:+14.1f}" if sung else f"{'no voice':>13s}   {'-':>14s}") + f"   {row['wins']:3d}%   {row['covered']:3d}%")
    if not rows: sys.exit("the part does not play in any section")
    f = C.sub(work, "reports") / f"audible_{re.sub(r'[^a-z0-9]+', '-', a.part.lower()).strip('-')}_{a.label or a.mix}.json"; C.write_json(f, dict(stems=str(d), part=[q.stem for q in part], sections=rows)); print("\nwrote", f)


if __name__ == "__main__":
    main()
