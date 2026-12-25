"""Give a converted voice back what the conversion lost: the consonants and the loudness of the syllables, from the take it was converted from.

    python scripts/vocal/consonants.py <work> [--lead vocal/lead_user.wav] [--source vocal/lead_comp.wav] [--out FILE] [--db -3] [--syllables 0.8]

Reads  a converted lead and the sung take it was made from (same song, same timing). Default source: vocal/lead_comp.wav, else vocal/lead.wav
Writes <lead>_cons.wav, reports/consonants_<lead>.json

Why: a voice converter rebuilds the vowels and swallows the air. s, t, k, sh and f came back 10-25 dB weaker than the singer sang them, and with them
goes much of what makes a word a word. They are noise from the mouth, not from the vocal cords, so they carry next to no timbre: the take's own ones
can go back in at the moments it sang them. Only above 3.2 kHz, only where the take is unvoiced, only as much as is missing, 3 dB under the
take. Nothing is synthesised. In a test the words heard in a converted chorus went from 72 % back to 78 %, the take's own score.

Syllables: the converter also scrambles how loud the syllables are (on a full song about one in fourteen was more than 6 dB off the take; held words swelled in late,
small words vanished under the band). The take's own loudness curve is given back first: 90 ms, 80 % of the way, at most 9 dB, relative to each
line, so the balance between the lines stays. After it no syllable was more than 6 dB off. Do this before setting fader rides: rides
drawn against the scrambled version make the same words jump out.
Do it right after the conversion, before tuning and joining lines, while both files still have the same timing. Too sharp: --db -6.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import vocal_lib as V

SR = 48000


def vowel_level(x: np.ndarray) -> np.ndarray:
    """loudness of the vowels around every moment (3 s); consonants and rests left out"""
    from scipy.ndimage import uniform_filter1d as avg
    p = V.band(x, 200, 1000) ** 2; e = avg(p, 960); on = (e > np.percentile(e[e > 1e-12], 80) * .05).astype(float); k = 3 * SR
    return np.sqrt(np.maximum(avg(p * on, k), 0) / (np.maximum(avg(on, k), 0) + 1e-3) + 1e-10)


def syllables(conv: np.ndarray, take: np.ndarray, lines: list[tuple[float, float]], share: float = .8, most: float = 9.0) -> np.ndarray:
    """the converted voice with the take's loudness from syllable to syllable; lines = (start, end) of every sung line, s"""
    from scipy.ndimage import uniform_filter1d as avg
    k = int(.09 * SR); env = lambda z: np.sqrt(np.maximum(avg(avg(V.band(z, 120, 3000) ** 2, k), k // 2), 0) + 1e-12); et, ec = env(take), env(conv); g = np.zeros(len(conv))
    for t0, t1 in lines:
        i, j = max(0, int((t0 - .05) * SR)), min(len(conv), int((t1 + .05) * SR))
        if j - i < SR // 5 or np.abs(conv[i:j]).max() < 1e-4 or np.abs(take[i:j]).max() < 1e-4: continue
        rt, rc = (np.sqrt(np.mean(np.sort(e[i:j] ** 2)[(j - i) // 3:])) for e in (et, ec)); on = (et[i:j] > rt * .1) & (ec[i:j] > rc * .05)
        g[i:j] = np.where(on, np.clip(share * 20 * np.log10((et[i:j] / rt) / (ec[i:j] / rc)), -most, most), 0)
    return conv * 10 ** (avg(g, int(.03 * SR)) / 20)


def give(conv: np.ndarray, take: np.ndarray, db: float = -3.0) -> tuple[np.ndarray, np.ndarray]:
    """-> (the converted voice with the take's consonants, where they are (0-1))"""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from scipy.signal import butter, sosfiltfilt
    w = uniform_filter1d(np.clip(maximum_filter1d(V.consonant_mask(take), 480) * 2, 0, 1), 240); hp = lambda z: sosfiltfilt(butter(4, 3200, "highpass", fs=SR, output="sos"), z)
    src = hp(take) * np.minimum(vowel_level(conv) / vowel_level(take), 10) * 10 ** (db / 20); es, ec = V.moving_rms(src, 480) ** 2, V.moving_rms(hp(conv), 480) ** 2
    return conv + src * np.sqrt(np.clip(es - ec, 0, None) / (es + 1e-14)) * w, w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("work"); ap.add_argument("--lead", default="vocal/lead_user.wav")
    ap.add_argument("--source", help="the sung take the lead was converted from"); ap.add_argument("--out"); ap.add_argument("--db", type=float, default=-3.0, help="consonants against the take, dB")
    ap.add_argument("--syllables", type=float, default=.8, help="how far syllable loudness goes back to the take's, 0-1 (0 = leave it)")
    a = ap.parse_args(); work = C.work_dir(a.work); lead = C.in_work(work, a.lead)
    take = C.in_work(work, a.source) if a.source else next((p for n in ("lead_comp", "lead") if (p := work / "vocal" / f"{n}.wav").exists()), None)
    if not lead.exists() or take is None or not take.exists(): sys.exit(f"need the converted lead ({lead}) and the take it came from ({take})")
    c, s = (C.read_audio(p, SR)[0].mean(1).astype(np.float64) for p in (lead, take)); n = max(len(c), len(s)); c, s = np.pad(c, (0, n - len(c))), np.pad(s, (0, n - len(s)))
    if np.abs(c).max() < 1e-4 or np.abs(s).max() < 1e-4: sys.exit("one of the files is silent")
    ph = [(p["t0"], p["t1"]) for p in V.phrases(V.lead_notes(work))]
    if a.syllables > 0 and ph: c = syllables(c, s, ph, min(1., a.syllables))
    y, w = give(c, s, a.db); on = w > .5
    if not on.any(): sys.exit("no consonants found in the take")
    def rel(x): v = V.moving_rms(V.band(x, 200, 1000), 960); return round(float(20 * np.log10(np.sqrt(np.mean(V.band(x, 3200, 12000)[on] ** 2)) / np.sqrt(np.mean(v[v > np.percentile(v, 99) * .1] ** 2)))), 1)
    out = C.in_work(work, a.out) if a.out else lead.with_name(lead.stem + "_cons.wav"); y *= min(1., .98 / np.abs(y).max()); V.write_vocal(out, y, SR); r = {"take_db": rel(s), "before_db": rel(c), "after_db": rel(y), "share_of_time": round(float(on.mean()), 3)}
    C.write_json(work / "reports" / f"consonants_{lead.stem}.json", r); print(f"consonants above 3.2 kHz against the vowels: take {r['take_db']} dB, converted {r['before_db']} -> {r['after_db']} dB; {out.name}")
    C.log(work, f"consonants.py {lead.name}: {r['before_db']} -> {r['after_db']} dB (take {r['take_db']})")


if __name__ == "__main__":
    main()
