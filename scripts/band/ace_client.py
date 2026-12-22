"""Minimal client for the ACE-Step 1.5 API server (common.ACE_URL). Importable, plus a tiny CLI.

    import ace_client as A                      # (with scripts/band on sys.path)
    A.health()                                  # True when the server answers /health
    A.cover(src_wav, out_wav, caption, lyrics, duration, bpm, key, time_signature, seed,
            noise=0.25, strength=1.0, steps=32, guidance=7.0, **extra)   -> Path of the saved WAV

    python scripts/band/ace_client.py --health
    python scripts/band/ace_client.py cover SRC.wav OUT.wav --caption "..." --lyrics-file L.txt --bpm 96 --key "D major"
           [--time-signature 4] [--seed 1] [--noise 0.25] [--strength 1.0] [--duration s] [--steps 32] [--guidance 7]

Writes OUT.wav and OUT.json (the full request, minus long lyrics, and the server's result metadata), so every
take can be traced back to exactly what produced it.

Why these fields and values:
- The server refuses local file paths for the source audio, so the source is uploaded (multipart form).
- task_type "cover" re-performs the uploaded audio. audio_cover_strength 1.0 = follow the source's structure
  as closely as the model can.
- cover_noise_strength ("noise" here) is where the cover starts: 0 = from pure noise (the model only gets a
  coarse outline of the source and drops its chords), 1 = from the source's own latents (a near copy). Low
  values (about 0.2-0.5) keep the source's harmony and timing while still sounding like a real band.
  Only the PyTorch diffusion path honours it: start the server with scripts/band/ace_server.py.
- Seeds are fixed (use_random_seed false) so a take can be reproduced; the language model "thinking",
  caption rewriting and CoT are off so the caption is used as written.
- ACE-Step understands time signatures 2, 3, 4 and 6 (beats per bar) and durations of 10-600 s.
- The server's default DiT is the turbo model: it clamps steps to 8 and ignores guidance (no CFG). Pass
  model="acestep-v15-base" (if that checkpoint is installed) to use the full steps and guidance; it is slower.
- The server loads its models on the first request, so the first take after a start takes about 30 s longer.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C

API = C.ACE_URL.rstrip("/")
VALID_TS = (2, 3, 4, 6)


def health_info(timeout: float = 3.0) -> dict | None:
    """the server's /health payload (dict), or None when it does not answer"""
    try:
        with urllib.request.urlopen(f"{API}/health", timeout=timeout) as r:
            d = json.load(r)
        return d.get("data", d) if isinstance(d, dict) else None
    except Exception:
        return None


def health(timeout: float = 3.0) -> bool:
    """True when the ACE-Step server answers /health with status ok"""
    d = health_info(timeout)
    return bool(d) and d.get("status", "ok") == "ok"


def ace_time_signature(time_signature) -> str:
    """'4/4' -> '4', '3/4' -> '3', '6/8' -> '6', '12/8' -> '4', '9/8' -> '3', 4 -> '4'. Meters ACE-Step does not
    know (5/4, 7/8 ...) -> '' (left out of the request; the model then follows the source audio)."""
    s = str(time_signature).strip()
    if "/" in s:
        n, d = (int(v) for v in s.split("/"))
        if d == 8 and n in (9, 12): n = n // 3          # compound meters: count the dotted pulses
    else:
        n = int(float(s)) if s else 0
    return str(n) if n in VALID_TS else ""


def ace_bpm(bpm: float, time_signature="4/4") -> int:
    """tempo for ACE-Step, in quarter notes per minute. The song's bpm counts the meter's beat unit (eighths
    in 6/8), so 6/8 at 180 is sent as 90."""
    s = str(time_signature)
    unit = int(s.split("/")[1]) if "/" in s else 4
    return int(round(max(30.0, min(300.0, float(bpm) * 4.0 / unit))))


def _post_task(fields: dict, src: Path | None) -> str:
    cmd = ["curl", "-s", "-S", "-X", "POST", f"{API}/release_task"]
    for k, v in fields.items():
        cmd += ["--form-string", f"{k}={v}"]
    if src is not None:
        name = str(src).replace("\\", "\\\\").replace('"', '\\"')
        cmd += ["-F", f'src_audio=@"{name}"']      # quoted: file names may contain ; or ,
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        resp = json.loads(r.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"ACE-Step release_task: no JSON back ({r.stderr.strip() or r.stdout[:200]})")
    if not resp.get("data"):
        raise RuntimeError(f"ACE-Step release_task failed: {resp}")
    return resp["data"]["task_id"]


def _wait(task_id: str, poll: float = 5.0, timeout: float = 3600.0) -> list[dict]:
    t0 = time.time()
    while True:
        time.sleep(poll)
        req = urllib.request.Request(f"{API}/query_result", data=json.dumps({"task_id_list": [task_id]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.load(r)["data"][0]
        if d["status"] == 1:
            return json.loads(d["result"])
        if d["status"] == 2:
            raise RuntimeError(f"ACE-Step generation failed: {str(d)[:500]}")
        if time.time() - t0 > timeout:
            raise TimeoutError(f"ACE-Step task {task_id} not done after {timeout:.0f}s")


def generate(out_wav, fields: dict, src_wav=None, quiet: bool = False) -> Path:
    """send one task with the given form fields (src_wav uploaded when given), save the first result to out_wav
    and the request + result metadata to out_wav with .json. Returns the WAV path."""
    out = Path(out_wav).with_suffix(".wav"); out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tid = _post_task(fields, Path(src_wav) if src_wav else None)
    if not quiet: print(f"  ACE-Step task {tid} ({out.name})", flush=True)
    results = _wait(tid)
    if not results:
        raise RuntimeError("ACE-Step returned no audio")
    tmp = out.with_suffix(".part.wav")
    urllib.request.urlretrieve(API + results[0]["file"], tmp)
    tmp.replace(out)                                   # only a finished download gets the final name
    meta = {"request": {k: (v if k != "lyrics" else str(v)[:2000]) for k, v in fields.items()},
            "src": str(src_wav) if src_wav else None, "seconds": round(time.time() - t0),
            "results": [{k: v for k, v in r.items() if k != "wave"} for r in results]}
    C.write_json(out.with_suffix(".json"), meta)
    if not quiet: print(f"  saved {out.name} in {meta['seconds']}s", flush=True)
    return out


def cover(src_wav, out_wav, caption: str, lyrics: str, duration: float, bpm: float, key: str, time_signature,
          seed: int, noise: float = 0.25, strength: float = 1.0, steps: int = 32, guidance: float = 7.0,
          **extra) -> Path:
    """re-perform src_wav with ACE-Step ("cover"). bpm/time_signature may be given as the song's own values
    (e.g. 96 and "4/4"); they are converted for ACE-Step. extra: any other release_task form field
    (e.g. model="acestep-v15-base", instruction="...", vocal_language="en", quiet=True)."""
    quiet = bool(extra.pop("quiet", False))
    ts = ace_time_signature(time_signature)
    fields = {"task_type": "cover", "bpm": ace_bpm(bpm, time_signature if "/" in str(time_signature) else "4/4"),
              "key_scale": key or "", "vocal_language": "en", "audio_format": "wav", "batch_size": 1,
              "use_random_seed": "false", "seed": int(seed), "thinking": "false",
              "use_format": "false", "use_cot_caption": "false",
              "prompt": caption, "lyrics": lyrics,
              "audio_cover_strength": strength, "audio_duration": round(float(duration), 2),
              "inference_steps": steps, "guidance_scale": guidance, "cover_noise_strength": noise}
    if ts: fields["time_signature"] = ts
    if not fields["key_scale"]: del fields["key_scale"]
    for k, v in extra.items():
        if v is not None: fields[k] = v
    return generate(out_wav, fields, src_wav, quiet=quiet)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--health", action="store_true", help="only report whether the server answers")
    ap.add_argument("task", nargs="?", choices=["cover"], help="cover = re-perform SRC")
    ap.add_argument("src", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--caption", default=""); ap.add_argument("--caption-file")
    ap.add_argument("--lyrics", default="[Instrumental]"); ap.add_argument("--lyrics-file")
    ap.add_argument("--duration", type=float, help="seconds (default: the source's length)")
    ap.add_argument("--bpm", type=float, required=False); ap.add_argument("--key", default="")
    ap.add_argument("--time-signature", default="4/4")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.25); ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=32); ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--model")
    a = ap.parse_args()
    if a.health or not a.task:
        d = health_info()
        print(f"ACE-Step at {API}: " + (json.dumps(d) if d else "not answering")); sys.exit(0 if d else 1)
    if not (a.src and a.out and a.bpm):
        ap.error("cover needs SRC OUT and --bpm")
    import soundfile as sf
    cap = Path(a.caption_file).read_text().strip() if a.caption_file else a.caption
    lyr = Path(a.lyrics_file).read_text().strip() if a.lyrics_file else a.lyrics
    dur = a.duration or sf.info(a.src).duration
    p = cover(a.src, a.out, cap, lyr, dur, a.bpm, a.key, a.time_signature, a.seed, a.noise, a.strength,
              a.steps, a.guidance, model=a.model)
    print(p)


if __name__ == "__main__":
    main()
