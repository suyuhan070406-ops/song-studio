"""Split the AI band take into the song's stem groups: Demucs (htdemucs_6s) first, then a score-informed
refinement that hands Demucs' six generic stems to the parts that are actually written.

    python scripts/band/separate.py <work> [--audio band/band_take.wav] [--out <work>/stems] [--device cpu|mps]
                                           [--offset 0] [--redo-demucs] [--no-detone]

Reads  <work>/band/band_take.wav (or --audio), song.json ("stems" groups), score/tracks.json (roles),
       demo/stems/NN <Track>.wav (the soundfont render of each written part)
Writes <work>/band/demucs/<name>/{vocals,drums,bass,guitar,piano,other}.wav (cached; --redo-demucs to rerun)
       <out>/NN <Stem>.wav for every group of common.stem_groups(spec, tracks), replacing old NN *.wav there
       <out>/source.json (which tracks each group holds, which Demucs stems fed it, levels, the sum error)

How the refinement works and why:
- Demucs only knows drums, bass, piano, guitar, "other" and vocals. An arrangement has its own parts (two
  guitars, strings, a lead instrument, atmosphere...), and Demucs' guitar and "other" stems leak into each other.
- The demo stems are rendered from the same score, so they line up in time and pitch with the band take. Each
  group's demo audio (the sum of its member tracks) becomes a soft mask: STFT magnitude, smoothed over about
  60 Hz and 0.3 s (so small timing and tuning differences in the AI take do not matter), squared, normalised
  to sum to 1 across the groups that share a Demucs pool. Where the score says nothing plays, the audio goes
  to the pool's fallback group (atmosphere if it is in the pool, else the loudest group).
- Pools (Demucs stems -> the roles that may take them): drums -> drums; bass -> bass; piano + guitar + other +
  vocals -> keys, pad, guitars, strings, lead, atmosphere. Demucs' piano, guitar and "other" stems leak into
  each other, so they are pooled and the score decides who gets what: on a demo where the true stems are
  known, pooling piano as well (rather than passing it straight to the keys group) raised the keys stem from
  about 3.6 to 6.3 dB SDR without hurting the others. The band take is instrumental, so anything Demucs calls
  "vocals" is leftover (a hum, a lead line it took for a voice) and goes to whichever part the score says is
  playing. A pool with no group in this song is handed to the melodic pool (or, failing that, to the
  remaining groups). A pool with one group passes through untouched.
- The AI render's fixed electronic tones (exact multiples of 500 Hz, see detone.py) are taken out of the finished
  stems, after the sum has been checked.
- Every split sums exactly to its input and the Demucs stems sum to the take, so the stems sum back to the band
  take (the error is printed; about -100 dB or lower is rounding only).
"""
from __future__ import annotations
import argparse, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C
from detone import detone

DEMUCS = ["vocals", "drums", "bass", "guitar", "piano", "other"]
POOLS = {   # pool -> (Demucs stems, roles that may take them)
    "drums": (["drums"], {"drums"}),
    "bass": (["bass"], {"bass"}),
    "melodic": (["piano", "guitar", "other", "vocals"], {"keys", "pad", "clean_guitar", "acoustic_guitar", "dist_guitar",
                                                         "strings", "lead", "atmosphere", "lead_vocal", "harmony_vocal"}),
}
N_FFT, HOP = 4096, 1024


def run_demucs(audio: Path, ddir: Path, device: str, redo: bool):
    if not redo and all((ddir / f"{n}.wav").exists() for n in DEMUCS) and \
            min((ddir / f"{n}.wav").stat().st_mtime for n in DEMUCS) > audio.stat().st_mtime:
        print(f"Demucs stems cached in {ddir}"); return
    print(f"Demucs htdemucs_6s on {audio.name} ({device}) ...", flush=True)
    r = subprocess.run([C.DEMUCS_PY, str(Path(__file__).with_name("demucs_run.py")), str(audio), str(ddir),
                        "--device", device], capture_output=True, text=True)
    if r.returncode:
        sys.exit("Demucs failed:\n" + r.stderr[-2000:])
    print("\n".join(l for l in r.stdout.splitlines() if l.strip()))


def group_roles(g: dict, tracks: list[dict]) -> list[str]:
    roles = list(g.get("roles", []))
    roles += [t["role"] for t in tracks if t["name"] in g.get("tracks", []) and t.get("role")]
    return roles or ["atmosphere"]


def assign_pools(groups: list[dict], tracks: list[dict]) -> dict[str, list[dict]]:
    """each group goes to the pool most of its roles belong to (drums, then bass, then melodic on a tie)"""
    pools = {p: [] for p in POOLS}
    for g in groups:
        roles = group_roles(g, tracks)
        votes = {p: sum(r in POOLS[p][1] for r in roles) for p in POOLS}
        best = max(POOLS, key=lambda p: (votes[p], -list(POOLS).index(p)))
        if votes[best] <= 0: best = "melodic"
        pools[best].append(g)
    return pools


def demo_template(g: dict, demo: dict[str, Path], L: int, sr: int, off: int) -> np.ndarray:
    names = list(g.get("members", []))
    if "atmosphere" in g.get("roles", []) and "Atmosphere" in demo: names.append("Atmosphere")
    acc = np.zeros(L, np.float32)
    for nm in dict.fromkeys(names):
        if nm not in demo: continue
        x, _ = C.read_audio(demo[nm], sr); x = x.mean(1)[off:off + L]
        acc[:len(x)] += x
    return acc


def masks(templates: list[np.ndarray], sr: int, fallback: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter
    from scipy.signal import stft
    t_smooth = max(1, int(0.3 * sr / HOP))
    E = []
    for t in templates:
        m = np.abs(stft(t, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)[2])
        E.append(uniform_filter(m, size=(5, t_smooth)) ** 2)
    E = np.stack(E); tot = E.sum(0)
    quiet = tot < 1e-9 * (tot.max() + 1e-30)
    E[fallback][quiet] = 1.0
    return E / E.sum(0)


def split(signal: np.ndarray, templates: list[np.ndarray], sr: int, fallback: int) -> list[np.ndarray]:
    """signal (L, ch) -> one part per template, summing exactly to the signal"""
    from scipy.signal import stft, istft
    if len(templates) == 1: return [signal.copy()]
    L = len(signal); M = masks(templates, sr, fallback)
    outs = [np.zeros_like(signal) for _ in templates]
    for ch in range(signal.shape[1]):
        S = stft(signal[:, ch], sr, nperseg=N_FFT, noverlap=N_FFT - HOP)[2]
        for k in range(len(templates)):
            y = istft(S * M[k], sr, nperseg=N_FFT, noverlap=N_FFT - HOP)[1][:L]
            outs[k][:len(y), ch] = y
    outs[fallback] += signal - sum(outs)            # STFT rounding goes to the fallback group
    return outs


def main():
    ap = argparse.ArgumentParser(description="Demucs + score-informed split of the band take into stem groups")
    ap.add_argument("work")
    ap.add_argument("--audio", help="the band take (default band/band_take.wav)")
    ap.add_argument("--out", help="stems folder (default <work>/stems)")
    ap.add_argument("--device", default="cpu", help="Demucs device: cpu (safe) or mps")
    ap.add_argument("--offset", type=float, default=0.0, help="seconds into the demo where the take starts")
    ap.add_argument("--redo-demucs", action="store_true")
    ap.add_argument("--no-detone", action="store_true", help="leave the AI render's fixed tones at multiples of 500 Hz in")
    a = ap.parse_args()
    work = C.work_dir(a.work); spec = C.load_spec(work); tracks = C.load_tracks(work)["tracks"]
    audio = C.in_work(work, a.audio).resolve() if a.audio else work / "band" / "band_take.wav"
    if not audio.exists(): sys.exit(f"no {audio}: run scripts/band/render_band.py first")
    out = C.in_work(work, a.out).resolve() if a.out else work / "stems"; out.mkdir(parents=True, exist_ok=True)
    ddir = C.sub(work, "band", "demucs", re.sub(r"[^A-Za-z0-9_.-]+", "_", audio.stem))
    run_demucs(audio, ddir, a.device, a.redo_demucs)

    take, sr = C.read_audio(audio)
    dm = {n: C.read_audio(ddir / f"{n}.wav", sr)[0] for n in DEMUCS}
    L = min(len(take), *(len(v) for v in dm.values())); dm = {n: v[:L] for n, v in dm.items()}
    demo = {re.sub(r"^\d+ ", "", p.stem): p for p in sorted((work / "demo" / "stems").glob("*.wav"))}
    if not demo: sys.exit("no demo stems (demo/stems): run scripts/score/render_demo.py first")
    groups = C.stem_groups(spec, tracks)
    groups = [g for g in groups if not set(group_roles(g, tracks)) <= C.VOCAL_ROLES]   # vocals are never band stems
    pools = assign_pools(groups, tracks)

    # pools without a group in this song hand their Demucs stems on
    feed = {p: list(POOLS[p][0]) for p in POOLS}
    for p in POOLS:
        if pools[p] or not feed[p]: continue
        to = "melodic" if pools["melodic"] else next((q for q in ("bass", "drums") if pools[q]), None)
        if to is None: sys.exit("no stem groups to separate into")
        feed[to] += feed[p]; feed[p] = []

    off = int(round(a.offset * sr)); result = {}; fed = {}
    for p, gs in pools.items():
        if not gs: continue
        sig = sum(dm[n] for n in feed[p])
        temps = [demo_template(g, demo, L, sr, off) for g in gs]
        energy = [float(np.sum(t ** 2)) for t in temps]
        fb = next((i for i, g in enumerate(gs) if "atmosphere" in group_roles(g, tracks)), int(np.argmax(energy)))
        for g, y in zip(gs, split(sig, temps, sr, fb)):
            result[g["name"]] = y; fed[g["name"]] = feed[p]

    tot = sum(result.values())
    err = 20 * np.log10(float(np.sqrt(np.mean((tot - take[:L]) ** 2)) + 1e-12) / float(np.sqrt(np.mean(take[:L] ** 2)) + 1e-12))
    tones = {}
    if not a.no_detone:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex:
            for g, (y, rep) in zip(groups, ex.map(lambda g: detone(result[g["name"]], sr), groups)): result[g["name"]] = y; tones[g["name"]] = rep

    for old in out.glob("*.wav"):
        if re.match(r"^\d+ ", old.name): old.unlink()
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))) + 1e-12)
    levels = {}
    for g in groups:
        y = result[g["name"]]
        C.write_audio(out / f"{g['name']}.wav", y.astype(np.float32), sr)
        levels[g["name"]] = round(20 * np.log10(rms(y)), 1)
    rel = lambda p: str(p.relative_to(work)) if p.is_relative_to(work) else str(p)
    C.write_json(out / "source.json", {
        "source": "ai band", "audio": rel(audio), "demucs": rel(ddir), "model": "htdemucs_6s",
        "groups": {g["name"]: g.get("members") or ["Atmosphere"] for g in groups},
        "fed_by": fed, "pools": {p: [g["name"] for g in gs] for p, gs in pools.items() if gs},
        "levels_dbfs": levels, "sum_error_db": round(err, 1), "fixed_tones_removed": tones})
    print(f"\n{'stem':28s} level   Demucs stems")
    for g in groups:
        print(f"{g['name'][:28]:28s} {levels[g['name']]:6.1f}  {'+'.join(fed[g['name']])}"
              f"{'  (masked: ' + ', '.join(g.get('members') or ['Atmosphere']) + ')' if len(pools_of(pools, g)) > 1 else ''}")
    worst = {n: max(t.items(), key=lambda q: q[1]["seconds"] * 10 ** (q[1]["over_db"] / 20)) for n, t in tones.items() if t}
    if worst: print("fixed tones of the render removed, the worst per stem: " + "; ".join(f"{n[3:]} {f} Hz ({t['seconds']:.0f} s)" for n, (f, t) in worst.items()))
    print(f"sum(stems) - take: {err:.1f} dB{'' if a.no_detone else ' (before the tones came out)'}   wrote {len(groups)} stems + source.json to {rel(out)}")


def pools_of(pools, g):
    return next((gs for gs in pools.values() if g in gs), [])


if __name__ == "__main__":
    main()
