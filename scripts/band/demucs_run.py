"""Demucs htdemucs_6s on one audio file. Run with the Demucs python (common.DEMUCS_PY), not the tools python;
scripts/band/separate.py calls it. Needs only numpy, soundfile, soxr, torch and demucs (no ffmpeg).

    <demucs python> scripts/band/demucs_run.py MIX.wav OUT_DIR [--device cpu|mps] [--shifts 1]

Writes OUT_DIR/{vocals,drums,bass,guitar,piano,other}.wav (24-bit, the mix's sample rate and length).

Demucs stems do not sum exactly to the mix: it drops most content above about 16 kHz and some sub-bass. That
residual is handed back to the stems bin by bin, in proportion to each stem's energy there (a soft mask whose
weights sum to 1); whatever STFT rounding is left goes into "other". So the six stems sum to the mix exactly,
and nothing of the band take is lost on the way to the mix.
"""
import argparse
from pathlib import Path
import numpy as np, soundfile as sf, torch
from demucs.pretrained import get_model
from demucs.apply import apply_model

ap = argparse.ArgumentParser()
ap.add_argument("mix"); ap.add_argument("out")
ap.add_argument("--device", default="cpu"); ap.add_argument("--shifts", type=int, default=1)
a = ap.parse_args()
src, out = Path(a.mix), Path(a.out); out.mkdir(parents=True, exist_ok=True)
model = get_model("htdemucs_6s"); model.eval()
x, sr = sf.read(src, dtype="float32", always_2d=True)
if x.shape[1] == 1: x = np.repeat(x, 2, 1)
x = x[:, :2]
wav = torch.from_numpy(x.T.copy())
inp = wav
if sr != model.samplerate:
    import soxr
    inp = torch.from_numpy(soxr.resample(x, sr, model.samplerate).T.copy())
ref = inp.mean(0); mu, sd = ref.mean(), ref.std() + 1e-8
with torch.no_grad():
    est = apply_model(model, ((inp - mu) / sd)[None], device=a.device, shifts=a.shifts, split=True,
                      overlap=0.25, progress=True)[0] * sd + mu
est = est.cpu()
if sr != model.samplerate:
    import soxr
    est = torch.stack([torch.from_numpy(soxr.resample(e.T.numpy(), model.samplerate, sr).T.copy()) for e in est])
L = wav.shape[1]
if est.shape[2] < L: est = torch.nn.functional.pad(est, (0, L - est.shape[2]))
est = est[:, :, :L].float()
res = wav - est.sum(0)
n_fft, hop = 4096, 1024; win = torch.hann_window(n_fft)
st = lambda s: torch.stft(s, n_fft, hop, window=win, return_complex=True)
E = torch.stack([st(s).abs() ** 2 for s in est]) + 1e-10
R = st(res)
for i in range(len(est)):
    est[i] += torch.istft(R * (E[i] / E.sum(0)), n_fft, hop, window=win, length=L)
est[model.sources.index("other")] += wav - est.sum(0)
for name, s in zip(model.sources, est):
    sf.write(out / f"{name}.wav", s.T.numpy(), sr, subtype="PCM_24")
rms = lambda v: float(np.sqrt(np.mean(np.square(v))) + 1e-12)
print("sum(stems) - mix:", f"{20 * np.log10(rms((wav - est.sum(0)).numpy()) / rms(x)):.1f} dB")
for name, s in zip(model.sources, est):
    print(f"  {name:7s} {20 * np.log10(rms(s.numpy())):6.1f} dBFS")
