"""Give the AI lead vocal the user's OWN timbre with Seed-VC (zero-shot singing voice conversion).

ONLY FOR THE USER'S OWN VOICE. The script refuses to run unless song.json vocal.user_voice.consent says, in
words, that the reference is the user's own voice. Never use it on anyone else's voice.

    python scripts/vocal/convert_voice.py <work> [--chunks A,B] [--reference vocal/user_reference.wav]
                                                 [--source vocal/lead.wav] [--steps 40] [--cfg 0.7]

Reads  <work>/vocal/lead.wav (the AI lead, gated; scripts/vocal/sing.py), vocal/user_reference.wav
       (scripts/vocal/prepare_reference.py), vocal/pick.json (the chunk plan; else it is recomputed),
       vocal/guide.wav, score/*, song.json (vocal.user_voice.consent)
Writes <work>/vocal/lead_user.wav (song length, 48 kHz), vocal/voice_report.json,
       vocal/vc/ (per chunk: the input, Seed-VC's output, a sidecar that says what it was made from)
Runs   Seed-VC's inference.py with Seed-VC's own python (common.SEEDVC_DIR/.venv) in common.SEEDVC_DIR.
Resumable: a chunk whose input, reference and settings have not changed is not converted again.

Why: the user wants to hear their own timbre, not their own pronunciation or pitch. Voice conversion does
exactly that split: the words, the accent, the pitch and the timing come from the source singer (the AI lead,
sung from a standard-accent TTS guide) and only the timbre comes from the reference. Expect the speaker
similarity to the user (resemblyzer cosine, in voice_report.json) to rise clearly after conversion while the
pitch on the written notes stays the same. For scale: two different recordings of one person usually score
higher than a converted vocal does, because singing and speech differ; the rise is what to look for.

Settings: the singing model (--f0-condition True: it follows the source's pitch exactly), 40 diffusion steps,
cfg 0.7, no automatic pitch shift, fp32. Per chunk, because only the sung parts need converting (faster), and
the model has a ~30 s context window anyway. After conversion: back to 48 kHz, each chunk's loudness matched to
the source, the same note gate as sing.py, short fades.

Memory: Seed-VC and the ACE-Step server together can overload a 24 GB Mac (a short test then takes several
times longer). If the server is up and nothing else needs it, stop it first (python
scripts/band/ace_server.py --stop stops only a server that script started). This script never stops it.
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import vocal_lib as V
import metrics as M

SR = 48000

SIMILARITY = r"""
import json, sys, librosa
from resemblyzer import VoiceEncoder, preprocess_wav
enc = VoiceEncoder("cpu")
def emb(p, o=0.0, d=None):
    return enc.embed_utterance(preprocess_wav(librosa.load(p, sr=16000, offset=o, duration=d)[0]))
a = json.loads(sys.argv[1]); ref = emb(a["reference"]); out = {}
for k, (p, o, d) in a["files"].items():
    out[k] = round(float(emb(p, o, d) @ ref), 3)
print(json.dumps(out))
"""


def seedvc_python() -> str:
    return str(Path(C.SEEDVC_DIR) / ".venv" / "bin" / "python")


def similarity(reference: Path, files: dict) -> dict:
    """resemblyzer cosine similarity of each file (path, offset s, duration s) to the reference, run with
    Seed-VC's python (resemblyzer is installed there)"""
    r = subprocess.run([seedvc_python(), "-c", SIMILARITY,
                        json.dumps({"reference": str(reference), "files": {k: [str(p), o, d] for k, (p, o, d) in files.items()}})],
                       capture_output=True, text=True)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": (r.stderr or r.stdout)[-500:]}


def convert_chunk(work: Path, ch: dict, seg: np.ndarray, ref: Path, steps: int, cfg: float, src_id: str) -> np.ndarray:
    """Seed-VC on one chunk -> converted audio at 48 kHz, same length as seg"""
    import soxr
    vc = C.sub(work, "vocal", "vc")
    inp = vc / f"in_{ch['name']}.wav"
    res = vc / f"vc_in_{ch['name']}_{ref.stem}_1.0_{steps}_{cfg}.wav"
    side = vc / f"{ch['name']}.json"
    want = {"source": src_id, "t0": ch["t0"], "t1": ch["t1"], "reference": str(ref), "steps": steps, "cfg": cfg}
    if not (res.exists() and side.exists() and C.read_json(side) == want):
        C.write_audio(inp, seg, SR, "PCM_16")
        print(f"  {ch['name']}: Seed-VC on {len(seg) / SR:.1f} s ...", flush=True)
        r = subprocess.run([seedvc_python(), "inference.py", "--source", str(inp), "--target", str(ref),
                            "--output", str(vc), "--diffusion-steps", str(steps), "--length-adjust", "1.0",
                            "--inference-cfg-rate", str(cfg), "--f0-condition", "True", "--auto-f0-adjust", "False",
                            "--semi-tone-shift", "0", "--fp16", "False"], cwd=C.SEEDVC_DIR, capture_output=True, text=True)
        if r.returncode != 0 or not res.exists():
            sys.exit(f"Seed-VC failed on chunk {ch['name']}:\n{(r.stderr or r.stdout)[-1500:]}")
        C.write_json(side, want)
    y, ysr = C.read_audio(res)
    y = y.mean(1)
    if ysr != SR:
        y = soxr.resample(y, ysr, SR).astype(np.float32)
    return np.pad(y, (0, max(0, len(seg) - len(y))))[:len(seg)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--chunks", help="only convert these chunks now, e.g. A (chunks converted earlier are reused)")
    ap.add_argument("--reference", help="timbre reference (default vocal/user_reference.wav)")
    ap.add_argument("--source", default="vocal/lead.wav", help="the vocal to convert, relative to the work folder")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=0.7)
    a = ap.parse_args()
    work = C.work_dir(a.work)
    uv = V.user_voice(work)                                   # exits unless consent is given in words
    ref = C.in_work(work, a.reference) if a.reference else work / "vocal" / "user_reference.wav"
    ref = (work / ref if not ref.is_absolute() else ref).resolve()   # absolute: Seed-VC runs in its own folder
    if not ref.exists():
        sys.exit(f"no reference {ref.name}: run scripts/vocal/prepare_reference.py first")
    src = work / a.source
    if not src.exists():
        sys.exit(f"no {a.source}: run scripts/vocal/sing.py first")
    if not (Path(C.SEEDVC_DIR) / "inference.py").exists() or not Path(seedvc_python()).exists():
        sys.exit(f"Seed-VC not found at {C.SEEDVC_DIR} (config \"seedvc_dir\"; it needs its own .venv)")
    pk = work / "vocal" / "pick.json"
    plan = C.read_json(pk)["plan"] if pk.exists() else V.chunk_plan(work)
    want = set(a.chunks.split(",")) if a.chunks else {c["name"] for c in plan}
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "band")); import ace_client as A
        if A.health():
            print("note: the ACE-Step server is running; with both models loaded, conversion can be several times "
                  "slower on a 24 GB Mac (this script does not stop it)")
    except Exception:
        pass
    V.keep_awake()
    notes = V.lead_notes(work)
    x, _ = C.read_audio(src, SR)
    src_id = f"{src.name}:{src.stat().st_mtime_ns}"
    out = np.zeros((len(x), 2), np.float32)
    done = []
    vc = work / "vocal" / "vc"
    for ch in plan:
        a0, b0 = int(ch["t0"] * SR), min(len(x), int(ch["t1"] * SR))
        seg = x[a0:b0].mean(1)
        side = vc / f"{ch['name']}.json"
        cached = side.exists() and C.read_json(side).get("source") == src_id
        if ch["name"] not in want and not cached:
            continue
        if np.abs(seg).max() < 1e-4:
            print(f"  {ch['name']}: silent in the source, skipped"); continue
        y = convert_chunk(work, ch, seg, ref, a.steps, a.cfg, src_id)
        l0 = C.lufs(np.stack([seg, seg], 1), SR); l1 = C.lufs(np.stack([y, y], 1), SR)
        if np.isfinite(l0) and np.isfinite(l1):
            y = y * 10 ** ((l0 - l1) / 20)
        y = y * V.note_gate(len(y), ch["t0"], SR, notes)
        f = int(.03 * SR); r = min(len(y), int(.3 * SR))
        y[:f] *= np.linspace(0, 1, f); y[len(y) - r:] *= np.linspace(1, 0, r)
        out[a0:b0] += np.stack([y, y], 1)
        done.append(ch)
        print(f"  {ch['name']}: {ch['t0']:.2f}-{ch['t1']:.2f} s converted", flush=True)
    if not done:
        sys.exit("nothing converted")
    dst = work / "vocal" / "lead_user.wav"
    C.write_audio(dst, out, SR)
    missing = [c["name"] for c in plan if c not in done]
    print(f"wrote vocal/lead_user.wav ({len(done)} chunk(s){'; not yet converted: ' + ','.join(missing) if missing else ''})")

    # report: is it the user's timbre, and is the singing intact?
    rep = {"reference": ref.name, "source": a.source, "consent": uv.get("consent"), "chunks": {},
           "settings": {"steps": a.steps, "cfg": a.cfg, "f0_condition": True}}
    files = {}
    for ch in done:
        d = ch["t1"] - ch["t0"]
        files[f"{ch['name']}_ai"] = (src, ch["t0"], d); files[f"{ch['name']}_user"] = (dst, ch["t0"], d)
    sim = similarity(ref, files)
    for ch in done:
        row = {"speaker_similarity": {"ai_lead": sim.get(f"{ch['name']}_ai"), "converted": sim.get(f"{ch['name']}_user")}}
        for tag, path in (("ai_lead", src), ("converted", dst)):
            seg = C.read_audio(path, SR)[0][int(ch["t0"] * SR):int(ch["t1"] * SR)]
            tmp = vc / f"check_{ch['name']}_{tag}.wav"; C.write_audio(tmp, seg, SR, "PCM_16")
            r = M.score(work, tmp, offset=ch["t0"])
            row[tag] = {k: r.get(k) for k in ("pitch_within_50c", "pitch_within_50c_oct", "note_coverage", "word_recall", "words_on_time",
                                              "vibrato_share", "guide_copy", "vocal_lufs")}
        rep["chunks"][ch["name"]] = row
        print(f"  {ch['name']}: similarity to the reference {row['speaker_similarity']['ai_lead']} (AI) -> "
              f"{row['speaker_similarity']['converted']} (converted); pitch {row['ai_lead']['pitch_within_50c']} -> "
              f"{row['converted']['pitch_within_50c']} (octave-tolerant {row['ai_lead']['pitch_within_50c_oct']} -> "
              f"{row['converted']['pitch_within_50c_oct']}); words {row['ai_lead']['word_recall']} -> {row['converted']['word_recall']}")
    if "error" in sim:
        rep["speaker_similarity_error"] = sim["error"]
    C.write_json(work / "vocal" / "voice_report.json", rep)
    print("wrote vocal/voice_report.json")


if __name__ == "__main__":
    main()
