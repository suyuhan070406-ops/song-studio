"""The user's OWN voice -> a clean timbre reference for singing voice conversion (scripts/vocal/convert_voice.py).

ONLY FOR THE USER'S OWN VOICE, recorded by the user. Never use someone else's voice. The script refuses to run
unless song.json says so in words: "vocal": {"user_voice": {"reference": "...", "consent": "my own voice ..."}}.

    python scripts/vocal/prepare_reference.py <work> [--input FILE ...] [--max-s 24]

Reads  the recording(s) named in song.json vocal.user_voice.reference (a path or a list; relative paths are
       relative to the work folder), or --input FILE ... (consent is required either way). Speech or singing,
       any format soundfile reads; other formats (e.g. a phone video) are converted with macOS afconvert.
Writes <work>/vocal/user_reference.wav (44.1 kHz mono, about 24 s, -20 LUFS) and vocal/user_reference.json

Why a reference and not training: voice conversion takes the words, the pronunciation, the pitch and the timing
from the source singer (the AI lead) and only the timbre from the reference. So a person can sing in their own
timbre with a standard accent, and nothing has to be trained.

How: cut out the pauses (35 dB below the peak), drop phrases shorter than 0.8 s or clipped, keep the loudest
phrases (closest to the mic, best signal-to-noise) up to --max-s seconds (the conversion model uses at most
25-30 s of reference; more is ignored), put them back in speaking order with short gaps and soft edges, high-pass at 70 Hz,
set the loudness to -20 LUFS.
"""
from __future__ import annotations
import argparse, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import vocal_lib as V

SR = 44100


def read_any(p: Path) -> np.ndarray:
    """mono float32 at 44.1 kHz from an audio file, or from any file macOS afconvert can decode"""
    try:
        x, _ = C.read_audio(p, SR)
    except Exception:
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "in.wav"
            r = subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", str(p), str(w)], capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(f"cannot read {p.name}: {r.stderr.strip()[:300]}")
            x, _ = C.read_audio(w, SR)
    return x.mean(1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--input", nargs="+", help="the user's own recording(s) (default: song.json vocal.user_voice.reference)")
    ap.add_argument("--max-s", type=float, default=24.0, help="seconds of reference to keep")
    a = ap.parse_args()
    import librosa
    from pedalboard import Pedalboard, HighpassFilter
    work = C.work_dir(a.work)
    uv = V.user_voice(work)                               # exits unless consent is given in words
    srcs = [Path(p).expanduser().resolve() for p in a.input] if a.input else [Path(p) for p in uv.get("reference", [])]
    if not srcs:
        sys.exit("no recording: set song.json vocal.user_voice.reference or give --input")
    phrases = []                                          # (loudness relative to its file, file index, audio)
    for fi, p in enumerate(srcs):
        if not p.exists():
            sys.exit(f"recording not found: {p}")
        y = read_any(p)
        iv = librosa.effects.split(y, top_db=35, frame_length=2048, hop_length=512)
        cand = []
        for s, e in iv:
            seg = y[s:e]
            if (e - s) / SR < 0.8 or np.abs(seg).max() > 0.99:
                continue
            cand.append((20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9), s, seg))
        if not cand:
            continue
        med = np.median([c[0] for c in cand])             # several files: rank phrases within their own file
        phrases += [(db - med, fi, s, seg) for db, s, seg in cand]
    if not phrases:
        sys.exit("no usable phrases (all shorter than 0.8 s, clipped, or silent)")
    phrases.sort(key=lambda r: -r[0])
    keep, tot = [], 0.0
    for r in phrases:
        if tot >= a.max_s: break
        keep.append(r); tot += len(r[3]) / SR
    keep.sort(key=lambda r: (r[1], r[2]))                 # back in speaking order
    gap = np.zeros(int(.15 * SR), np.float32)
    f = int(.012 * SR)
    soft = lambda z: z * np.concatenate([np.linspace(0, 1, f), np.ones(len(z) - 2 * f), np.linspace(1, 0, f)]).astype(np.float32)      # a hard cut is a click, and the model carries on from this audio
    ref = np.concatenate([np.concatenate([soft(r[3]), gap]) for r in keep])
    ref = Pedalboard([HighpassFilter(70)])(ref[None], SR)[0]
    ref = ref * 10 ** ((-20 - C.lufs(ref, SR)) / 20)
    ref = np.clip(ref, -0.99, 0.99).astype(np.float32)
    out = work / "vocal" / "user_reference.wav"
    C.write_audio(out, ref, SR, "PCM_16")
    C.write_json(out.with_suffix(".json"), {"sources": [p.name for p in srcs], "phrases": len(keep),
                                           "seconds": round(len(ref) / SR, 1), "lufs": -20.0,
                                           "consent": uv.get("consent")})
    print(f"vocal/user_reference.wav: {len(ref) / SR:.1f} s from {len(keep)} phrase(s) of {len(srcs)} recording(s)")


if __name__ == "__main__":
    main()
