"""Seed-VC with the models loaded once and whole groups of lines per window. Started by scripts/vocal/convert_voice.py
with Seed-VC's own python, in Seed-VC's folder (common.SEEDVC_DIR); not meant to be run by hand.

ONLY FOR THE USER'S OWN VOICE: a job file without the user's consent in words is refused, like everywhere here.

    <seedvc>/.venv/bin/python vc_engine.py pitch SRC.wav OUT.npz A B [A B ...]     pitch track of [A, B] s ranges
    <seedvc>/.venv/bin/python vc_engine.py convert JOBS.json                       voice conversion, window by window

pitch    RMVPE (the pitch detector Seed-VC itself uses): one array per range, named by its start, Hz per 10 ms, 0 =
         unvoiced. scripts/vocal/pitch_plan.py checks it against the score.
convert  {"consent": str, "jobs": [{"src", "ref", "prompt_s", "steps", "cfg", "seed", "f0": plan.npz, "key": "lead" |
         "harm", "windows": [{"t0", "t1", "out"}]}]}. Every window becomes its own file (44.1 kHz mono), written
         when it is finished: that is the checkpoint. A window whose file exists is not made again.

Why not inference.py: the model sees 30 s at a time, prompt included. inference.py fills up to 25 s of that with the
reference voice, so the song is made in pieces of about 5 s with seams inside words: words vanish there, and the
pitch is whatever the detector read, octave slips included. Here the prompt is a short stretch of the reference
(prompt_s), while the voice print, which carries the timbre, still comes from all of it. That leaves room for whole
lines, and the pitch comes from the plan.
"""
import argparse, json, os, sys, time


def seedvc():
    """Seed-VC's inference module (importing it loads no model). Its folder must be the current one."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.getcwd()] + [p for p in sys.path if os.path.abspath(p or ".") != here]   # our metrics.py etc. stay out of its imports
    if not os.path.exists("inference.py"):
        sys.exit(f"vc_engine: {os.getcwd()} is not a Seed-VC folder (no inference.py)")
    try:
        import inference as I
    except Exception as e:
        sys.exit(f"vc_engine: Seed-VC's inference.py does not import here: {type(e).__name__}: {e}")
    miss = [n for n in ("load_models", "load_custom_model_from_hf", "device") if not hasattr(I, n)]
    if miss:
        sys.exit(f"vc_engine: this Seed-VC version has no {', '.join(miss)} in inference.py; the tested commit is in scripts/setup/install_mac.sh")
    return I


def pitch(src, out, marks):
    I = seedvc()
    import numpy as np, torch, librosa
    from modules.rmvpe import RMVPE
    m = RMVPE(I.load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None), is_half=False, device=I.device)
    d = {}
    for a, b in zip(marks[::2], marks[1::2]):
        x = librosa.load(src, sr=16000, offset=a, duration=b - a)[0]
        d[f"{a:.3f}"] = np.asarray(m.infer_from_audio(torch.from_numpy(x).to(I.device), thred=0.03), np.float32)
    np.savez(out + ".part.npz", **d); os.replace(out + ".part.npz", out)
    print(f"  pitch track: {sum(marks[1::2]) - sum(marks[::2]):.0f} s in {len(d)} range(s)", flush=True)


def convert(path):
    P = json.load(open(path))
    if not (isinstance(P.get("consent"), str) and P["consent"].strip()):
        sys.exit("vc_engine: refused: the job file does not carry the user's consent (their own voice only)")
    todo = [(j, w) for j in P["jobs"] for w in j["windows"] if not os.path.exists(w["out"])]
    if not todo:
        print("  every window is already converted", flush=True); return
    I = seedvc()
    import numpy as np, torch, torchaudio, librosa, soundfile as sf
    dev = I.device
    # fp32: half precision is not reliable on Apple GPUs
    model, semantic, f0_fn, vocoder, campplus, to_mel, mel_args = I.load_models(
        argparse.Namespace(fp16=False, f0_condition=True, checkpoint=None, config=None))
    sr = mel_args["sampling_rate"]; fps = sr / mel_args["hop_size"]
    to16 = lambda x: torchaudio.functional.resample(x, sr, 16000)
    regulate = lambda feat, mel, f0: model.length_regulator(feat, ylens=torch.LongTensor([mel.size(2)]).to(dev), n_quantizers=3, f0=f0)[0]

    def reference(p, prompt_s):
        full = torch.tensor(librosa.load(p, sr=sr)[0]).unsqueeze(0).float().to(dev)
        feat = torchaudio.compliance.kaldi.fbank(to16(full), num_mel_bins=80, dither=0, sample_frequency=16000)
        style = campplus((feat - feat.mean(dim=0, keepdim=True)).unsqueeze(0))         # voice print: the whole reference
        part = full[:, :int(prompt_s * sr)]; p16 = to16(part); mel = to_mel(part)     # prompt: a short stretch of it
        f0 = torch.from_numpy(np.asarray(f0_fn(p16[0], thred=0.03))).float().to(dev)[None]
        return style, mel, regulate(semantic(p16), mel, f0)

    refs, plans, sung, t_start = {}, {}, 0.0, time.time()
    with torch.no_grad():
        for k, (j, w) in enumerate(todo):
            key = (j["ref"], j["prompt_s"])
            if key not in refs: refs[key] = reference(*key)
            if j["f0"] not in plans: plans[j["f0"]] = dict(np.load(j["f0"]))
            style, mel2, prompt = refs[key]; plan = plans[j["f0"]]
            x = torch.tensor(librosa.load(j["src"], sr=sr, offset=w["t0"], duration=w["t1"] - w["t0"])[0]).unsqueeze(0).float().to(dev)
            x16 = to16(x); mel = to_mel(x)
            i = np.round((w["t0"] + np.arange(x16.size(-1) // 160 + 1) * 0.01) / 0.01).astype(int)     # plan frames are 10 ms
            f0 = plan[j["key"]][np.clip(i, 0, len(plan[j["key"]]) - 1)].astype(np.float32)
            cat = torch.cat([prompt, regulate(semantic(x16), mel, torch.from_numpy(f0).to(dev)[None])], 1)
            if cat.size(1) > 30 * fps:
                print(f"  note: this window is {cat.size(1) / fps:.1f} s with the prompt; the model was trained on 30", flush=True)
            torch.manual_seed(int(j["seed"]) * 1000003 + int(round(w["t0"] * 100)))    # by song time: the same window always sounds the same
            y = model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(dev), mel2, style, None, int(j["steps"]),
                                    inference_cfg_rate=float(j["cfg"]))[:, :, mel2.size(-1):]
            v = vocoder(y.float()).squeeze().cpu().numpy()
            if not np.isfinite(v).all(): sys.exit(f"vc_engine: the model returned broken audio at {w['t0']:.2f} s")
            sf.write(w["out"] + ".part.wav", v, sr, subtype="FLOAT"); os.replace(w["out"] + ".part.wav", w["out"])
            sung += w["t1"] - w["t0"]
            print(f"  {j['key']} window {k + 1}/{len(todo)}: {w['t0']:.2f}-{w['t1']:.2f} s, {(time.time() - t_start) / sung:.1f} s of work per second", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = ap.add_subparsers(dest="mode", required=True)
    p = s.add_parser("pitch", help="pitch track of parts of a file"); p.add_argument("src"); p.add_argument("out"); p.add_argument("marks", nargs="+", type=float)
    c = s.add_parser("convert", help="run a job file"); c.add_argument("jobs")
    a = ap.parse_args()
    if a.mode == "pitch":
        if len(a.marks) % 2: ap.error("give the ranges as pairs: start end")
        pitch(os.path.abspath(a.src), os.path.abspath(a.out), a.marks)
    else:
        convert(os.path.abspath(a.jobs))


if __name__ == "__main__":
    main()
