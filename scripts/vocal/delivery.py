"""How the finished lead is delivered: close and breathy in the quiet sections. Optional and seldom needed, between the
finished lead (converted, tuned) and the vocal mix.

GRIT IS OFF unless --grit is given, for a reason: on a finished song the person heard this layer as "too hoarse, not a human
voice at all". The trembling of the loudness above 900 Hz went from 6 % to 28 % (check/natural.py, "rough"), and the words
heard in the solo vocal fell from 72 % to 58 %. If a voice sounds like a machine, first check that the melody sits in
the person's range (check/range.py) and that the take itself is well sung. A texture painted on afterwards is not a performance.

    python scripts/vocal/delivery.py <work> [--lead vocal/lead_user_tuned.wav] [--out vocal/lead_styled.wav]
                                            [--breath DB] [--grit X] [--rig FILE]

Reads  the lead (default: the first that exists of vocal/lead_user_tuned, lead_user, lead_comp_tuned, lead_comp,
       lead_tuned, lead .wav), score/ (which section every line belongs to), rig.json "vocal" -> "delivery"
Writes the styled lead (song length, 48 kHz), reports/delivery_<lead>.json (what each section got)
Next   mix_vocal.py --lead vocal/lead_styled.wav (run.py --delivery does it). Make the harmony from the lead before
       this step: breath and grit belong to one voice, not to its harmony.

Why: an AI or converted lead sings a whole song with one tone. A person comes close to the microphone and lets air
through in a verse, and presses in a chorus. Two layers are added UNDER the voice; the voice itself is not touched, so
the words, the pitch and the timbre stay:
- breath  a whisper made from the voice's own mouth shapes: its spectral envelope (WORLD), with noise in place of the
          vocal cords, only above 1.8 kHz (lower down it sounds like a second, hoarse person). "s" sounds are left
          out, they are noise already. Level: the whisper against the voice's own sound above 1.8 kHz, in sung notes.
          "pulse" (0-1) lets the noise beat with the vocal cords, as it does in a pressed voice: then it melts into the
          tone. Without it, loud sections get a hiss beside the voice.
- grit    a parallel soft saturation: only what the saturation adds, below 3.5 kHz, at a share of the voice's level, as
          loud as the note it sits on, and shaken at random 15-90 times a second. 0.15 is felt more than heard, 0.3 is rough.

Three mistakes made on the way, all of them measured (check/natural.py, and the level of every note):
- Saturation alone makes a voice buzzier, not rougher: it adds clean harmonics. A real voice's rasp is noise. The gaps
  between the harmonics at 4-7.5 kHz were 24 dB deep with plain saturation up to 9 kHz, 13 dB with this version, and
  about 6 dB in a person's own recording.
- Taking the voice out of the saturated signal with ONE factor for a whole section turns loud notes down: the spread
  between the notes of a line halved. Here the factor follows the voice (50 ms).
- Hard corners in the pulse or the level curves are clicks.
This is a texture, not another singer: describe the wish in such words ("close, breathy, a little rough in the chorus").

Settings (rig.json "vocal" -> "delivery"): two lists of rules, the first rule that fits a section counts ("when": as
everywhere in the rig, references/rig.md); a section with no rule gets nothing of that layer. --breath adds dB to every
section, --grit X turns the grit on at X times the rig's values. Level and position in the mix are mix_vocal.py's work.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mix"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings; warnings.filterwarnings("ignore", message="pkg_resources")
import numpy as np
import common as C
import mixlib as M
import vocal_lib as V

SR, WR = 48000, 24000                    # file rate; WORLD's rate (its envelope is only needed up to 12 kHz)
FADE = 0.06                              # s; neighbouring sections change over this long, between two lines
LEADS = ("lead_user_tuned", "lead_user", "lead_comp_tuned", "lead_comp", "lead_tuned", "lead")


def filt(x, hz, kind):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(3, hz, kind, fs=SR, output="sos"), x)


def loud_rms(x) -> float:
    """level of the louder half, so rests don't count"""
    e = np.sort(np.square(x)); return float(np.sqrt(np.mean(e[len(e) // 2:]) + 1e-15))


def smooth(z: np.ndarray, s: float = 0.05) -> np.ndarray:
    from scipy.signal import fftconvolve
    w = np.hanning(int(s * SR)); return fftconvolve(z, w / w.sum(), "same")


def pulse_of(x: np.ndarray) -> np.ndarray:
    """the beat of the vocal cords as a gain around 1 (from the voice below 900 Hz), 1 where nothing sounds, no hard corners"""
    lo = filt(x, 900, "lowpass"); e = np.sqrt(smooth(lo ** 2).clip(0) + 1e-12); th = np.percentile(e, 60) * .05 + 1e-9
    g = 0.95 + 1.1 * lo / (e * 1.414); g = .05 + np.logaddexp(0, 6 * g) / 6
    return 1 + np.clip((e / th - 1) / 3, 0, 1) * (np.minimum(g, 3) - 1)


def breath(x: np.ndarray, above_hz: float, pulse: float = 0.0) -> np.ndarray:
    """the voice's own whisper above above_hz, as loud there as the voice is while it sings a note (0 where it does not)"""
    import pyworld as pw, soxr
    m = soxr.resample(x, SR, WR); hop = int(.005 * SR)
    f, t = pw.dio(m, WR, f0_floor=75, f0_ceil=800, frame_period=5.0); f = pw.stonemask(m, f, t, WR)
    sp = pw.cheaptrick(m, f, t, WR, f0_floor=75, fft_size=1024); hz = np.arange(sp.shape[1]) * WR / 1024
    lo, hi = sp[:, hz < 2000].sum(1), sp[:, hz > 4000].sum(1)
    env = np.ascontiguousarray(sp * ((lo / (lo + hi + 1e-20)) ** 2)[:, None] + 1e-16)      # vowels: 1, an "s": 0
    w = soxr.resample(pw.synthesize(np.zeros_like(f), env, np.ones_like(env), WR, frame_period=5.0), WR, SR)
    w = filt(np.pad(w, (0, max(0, len(x) - len(w))))[:len(x)], above_hz, "highpass")
    if pulse: w = w * (1 - pulse + pulse * pulse_of(x))
    h = filt(x, above_hz, "highpass")
    k = min(len(x) // hop, len(f)); power = lambda z: np.mean(z[:k * hop].reshape(k, hop) ** 2, 1)
    e = power(x); ok = (f[:k] > 0) & (e > np.percentile(e, 90) / 63)                 # sung notes, within 18 dB of the loud ones
    return w * np.sqrt(power(h)[ok].mean() / (power(w)[ok].mean() + 1e-15)) if ok.sum() > 20 else np.zeros_like(x)


def grit(x: np.ndarray, below_hz: float, shake: float = 0.75, drive: float = 3.5) -> np.ndarray:
    """what a soft, slightly lopsided saturation adds to the voice: as loud as the voice at every moment, its level shaken
    at random by `shake`"""
    from scipy.signal import butter, sosfiltfilt
    top = np.percentile(np.abs(x), 99.5) + 1e-9; y = x / top
    q = filt(filt(np.tanh(drive * y + .25) - np.tanh(.25), below_hz, "lowpass"), 200, "highpass")
    q = q - smooth(q * x) / (smooth(x * x).clip(0) + (.02 * top) ** 2) * x          # the voice itself out of it, moment by moment
    q = q * np.minimum(2, np.sqrt(smooth(x * x).clip(0) + 1e-9) / (np.sqrt(smooth(q * q).clip(0) + 1e-9) + .02 * loud_rms(q)))
    r = sosfiltfilt(butter(2, [15, 90], "bandpass", fs=SR, output="sos"), np.random.default_rng(7).normal(0, 1, len(x)))
    return q * np.clip(1 + shake * r / (r.std() + 1e-12), 0, 2.2)


def style(x: np.ndarray, spans, D: dict, secs, more_breath: float = 0.0, more_grit: float = 0.0) -> tuple[np.ndarray, list[dict]]:
    """x = the lead (mono, 48 kHz), spans = vocal_lib.sung_spans -> (the lead with its layers, what every span got)"""
    out, rep, f = x.copy(), [], int(FADE * SR)
    for t0, t1, sec in spans:
        i, j = max(0, int((t0 - FADE / 2) * SR)), min(len(x), int((t1 + FADE / 2) * SR)); z = x[i:j]
        br, gr = M.first_rule(D.get("breath"), sec, secs), M.first_rule(D.get("grit"), sec, secs)
        b_db = None if br is None or br.get("db") is None else float(br["db"]) + more_breath
        g_mix = 0.0 if gr is None else float(gr.get("mix", 0)) * more_grit
        row = {"section": sec["name"], "t0": round(t0, 2), "t1": round(t1, 2), "breath_db": b_db, "grit": round(g_mix, 3)}; rep.append(row)
        if len(z) < SR // 2 or np.abs(z).max() < 1e-4: row["skipped"] = "no voice here"; continue
        layer = np.zeros(len(z))
        if b_db is not None: layer += breath(z, float(D.get("breath_above_hz", 1800)), float(br.get("pulse", 0))) * 10 ** (b_db / 20)
        if g_mix: layer += grit(z, float(D.get("grit_below_hz", 3500)), float(D.get("grit_shake", 0.75))) * g_mix
        w = np.ones(len(z)); w[:f] = np.linspace(0, 1, f); w[-f:] = np.linspace(1, 0, f)
        out[i:j] += layer * w; row["added_db"] = round(20 * np.log10(loud_rms(layer) / loud_rms(z)), 1)      # everything added, against the voice
    return out, rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--lead", help="the finished lead (default: the most finished one in vocal/)")
    ap.add_argument("--out", default="vocal/lead_styled.wav")
    ap.add_argument("--breath", type=float, default=0.0, metavar="DB", help="more (+) or less (-) breath everywhere, dB")
    ap.add_argument("--grit", type=float, default=0.0, metavar="X", help="grit in the loud sections, times the rig's values (default 0 = none; listeners heard it as hoarse)")
    ap.add_argument("--rig", help="rig file (default <work>/rig.json)")
    a = ap.parse_args()
    work = C.work_dir(a.work); out = C.in_work(work, a.out)
    lead = C.in_work(work, a.lead) if a.lead else next((p for n in LEADS if (p := work / "vocal" / f"{n}.wav").exists()), None)
    if lead is None or not lead.exists(): sys.exit("no lead vocal: give --lead or make vocal/lead.wav")
    if lead.resolve() == out.resolve(): sys.exit("--lead and --out are the same file: the layers would add up run after run")
    D = M.clean(M.load_rig(work, a.rig)[0]).get("vocal", {}).get("delivery", {})
    x = C.read_audio(lead, SR)[0].mean(1).astype(np.float64); secs = M.sections(C.load_form(work), end_s=len(x) / SR)
    y, rows = style(x, V.sung_spans(work, secs), D, secs, a.breath, a.grit)
    y *= min(1.0, 0.98 / (np.abs(y).max() + 1e-9)); clicks = V.write_vocal(out, y, SR)
    C.write_json(work / "reports" / f"delivery_{lead.stem}.json", {"lead": str(lead), "out": str(out), "settings": D, "breath_added_db": a.breath, "grit_times": a.grit,
                                                                "spans": rows, "clicks_repaired_s": clicks})
    print(f"{lead.name} -> {out.name}")
    for r in rows:
        print(f"  {r['section']:24s} {r['t0']:7.2f}-{r['t1']:7.2f} s  breath " + (f"{r['breath_db']:+5.1f} dB" if r["breath_db"] is not None else "   none ")
              + f"  grit {r['grit']:.2f}" + (f"  (added sound {r['added_db']:+.1f} dB against the voice)" if "added_db" in r else f"  ({r['skipped']})"))
    C.log(work, f"delivery.py {lead.name} -> {out.name}: " + "; ".join(f"{r['section']} breath {r['breath_db']} dB, grit {r['grit']}" for r in rows))


if __name__ == "__main__":
    main()
