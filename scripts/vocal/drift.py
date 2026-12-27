"""Natural movement for held notes: an AI singer often holds a note as straight as a ruler, which reads as tuned.

    python scripts/vocal/drift.py <work> [--lead vocal/lead_comp.wav] [--out vocal/lead_drift.wav] [--cents 11] [--seed 5]

Every note of 0.75 s or more gets a slow irregular wander (about --cents, never more than 32), and some notes over 1.5 s an uneven vibrato in their
last part. It is done by playing the recording very slightly faster and slower (varispeed), so the voice itself is untouched, and every
note ends where it began: timing moves by a few milliseconds at most. Measured on one song: median movement in long notes 9 -> 14 cents,
notes under 8 cents 31 % -> 7 % (a person: 15-20 cents). Give a double its own --seed, so it is a second performance and not a copy."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import vocal_lib as V
SR = 48000


def drift(x: np.ndarray, notes: list[dict], cents=11., seed=5) -> tuple[np.ndarray, int]:
    import soxr
    from scipy.ndimage import gaussian_filter1d
    r = np.random.default_rng(seed); n = len(x); curve = np.zeros(n); k = 0; hop = 240
    for e in notes:
        d = max(e["d"], e["wd"] * .94)
        if d < .75: continue
        a = e["t"] + .10; m = int((d - .16 - (.25 if e["last"] else 0)) * SR); i0 = int(a * SR); m = min(m, n - i0)
        if m < SR // 4: continue
        t = np.arange(m) / SR; q = m // hop + 2
        fast = gaussian_filter1d(r.normal(0, 1, q + 400), r.uniform(12, 20))[200:200 + q]; slow = gaussian_filter1d(r.normal(0, 1, q + 400), r.uniform(35, 55))[200:200 + q]
        z = np.interp(np.arange(m) / hop, np.arange(q), fast / (fast.std() + 1e-9) * .75 + slow / (slow.std() + 1e-9) * .65) * cents * r.uniform(.7, 1.25)
        if d >= 1.5 and r.random() < .65:
            L = m / SR; st = r.uniform(.42, .6) * L; rate = r.uniform(4.6, 5.6) + .35 * np.sin(2 * np.pi * r.uniform(.3, .7) * t + r.uniform(0, 6))
            z += np.clip((t - st) / (.3 * L), 0, 1) * r.uniform(13, 21) * (1 + .25 * np.sin(2 * np.pi * r.uniform(.5, 1.1) * t + r.uniform(0, 6))) * np.sin(2 * np.pi * np.cumsum(rate) / SR)
        f = int(.09 * SR); w = np.ones(m); w[:f] = .5 - .5 * np.cos(np.pi * np.arange(f) / f); w[-f:] = w[:f][::-1]
        z = 32 * np.tanh(z / 32) * w; z -= w * (z.sum() / w.sum()); curve[i0:i0 + m] += z; k += 1
    pos = np.arange(n) + np.cumsum(2 ** (curve / 1200) - 1); up = soxr.resample(x, SR, SR * 4)
    return np.interp(np.clip(pos, 0, n - 1) * 4, np.arange(len(up)), up), k


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("work"); ap.add_argument("--lead"); ap.add_argument("--out", default="vocal/lead_drift.wav")
    ap.add_argument("--cents", type=float, default=11.); ap.add_argument("--seed", type=int, default=5); a = ap.parse_args(); work = C.work_dir(a.work)
    src = C.in_work(work, a.lead) if a.lead else next((p for p in (work / "vocal/lead_comp.wav", work / "vocal/lead.wav") if p.exists()), None)
    if src is None or not src.exists(): sys.exit("no lead vocal yet: run scripts/vocal/sing.py (and comp.py) first, or give --lead")
    x, _ = C.read_audio(src, SR); y, k = drift(x.mean(1).astype(np.float64), V.lead_notes(work), a.cents, a.seed)
    C.write_audio(C.in_work(work, a.out), np.stack([y, y], 1).astype(np.float32), SR); print(f"{k} held notes given natural movement -> {a.out}")


if __name__ == "__main__":
    main()
