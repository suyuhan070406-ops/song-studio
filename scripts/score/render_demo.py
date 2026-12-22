"""Render the written score to audio: one WAV stem per part (GM soundfont + an effect chain per role), an
atmosphere stem, a demo mix and an instrumental demo. All stems start at 0:00 and have the same length.

    python scripts/score/render_demo.py <work> [--bright]

Reads  <work>/score/tracks.json, form.json; the soundfont from config ("soundfont")
Writes <work>/demo/stems/NN <Track>.wav, demo/demo_mix.wav, demo/demo_instrumental.wav, demo/levels.json
       (levels.json records the tone: "classic" or "bright")

The instrumental demo is what ACE-Step "covers" to make the band take, so its balance matters: each stem is
set to a target loudness (active RMS, measured where it plays) per role, below.

--bright: the band take copies the demo's TONE as well as its notes. Measured on one chorus: from the classic
demo the band had 8-12 kHz 16 dB under 1-2 kHz (dull, nothing for an EQ to lift); from a bright demo
(this option: less reverb, low-passes opened, a high shelf per role, generated air on the instrumental) the
same chorus came back with 8-12 kHz only 4 dB under, at the same chord accuracy when the full (base) model
rendered it (start the server with ace_server.py --model base). Not the default: no one has yet judged by ear
whether that top end sounds real (it follows the soundfont's own cymbals and pick noise), and 2-5 kHz rose
about 2 dB, which can turn harsh. Try it on one chunk first (render_band.py --sections) and listen.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C

SR = 48000
# active-RMS target per role (dB). Loud roles (drums, bass, distorted guitars) are what makes a band
# take sound like a band; quiet colour parts sit 5-8 dB under.
TARGET = {"lead_vocal": -23.0, "harmony_vocal": -29.0, "clean_guitar": -28.0, "acoustic_guitar": -27.0,
          "dist_guitar": -26.0, "bass": -24.5, "drums": -23.5, "keys": -30.0, "pad": -31.0, "strings": -28.5,
          "lead": -25.0}


def fx_chain(role: str, beat_s: float, bright: bool = False):
    from pedalboard import (Reverb, Chorus, Distortion, Compressor, LowpassFilter, HighpassFilter, Delay, HighShelfFilter)
    if bright:   # drier, open, a shelf per role (guitar shelves from 6 kHz, not 4-5, to spare the 2-5 kHz range)
        return {
            "lead_vocal": [HighpassFilter(120), Compressor(-18, 3), Reverb(.35, .5, .18, .9)],
            "harmony_vocal": [HighpassFilter(150), Reverb(.5, .5, .25, .85)],
            "clean_guitar": [Chorus(.7, .45, 7, 0, .55), Delay(beat_s * .75, .25, .12), Reverb(.4, .5, .12, .9), HighShelfFilter(6000, 4.0)],
            "acoustic_guitar": [HighpassFilter(80), Compressor(-18, 2.5), Reverb(.3, .5, .08, .95), HighShelfFilter(6000, 3.0)],
            "dist_guitar": [Distortion(30), HighpassFilter(90), LowpassFilter(10000), Compressor(-18, 4), Reverb(.35, .5, .07, .95), HighShelfFilter(6000, 3.0)],
            "bass": [Distortion(9), LowpassFilter(6000), HighpassFilter(35), Compressor(-20, 4)],
            "drums": [Compressor(-16, 3, 2, 120), Reverb(.25, .5, .06, .95), HighShelfFilter(6000, 5.0)],
            "keys": [Reverb(.4, .5, .09, .95), HighShelfFilter(5000, 2.0)],
            "pad": [Chorus(.5, .3, 6, 0, .4), Reverb(.7, .4, .22, .85), HighShelfFilter(6000, 2.0)],
            "strings": [Reverb(.7, .35, .2, .85), HighShelfFilter(5000, 3.0)],
            "lead": [Reverb(.4, .5, .11, .9), HighShelfFilter(5000, 2.0)],
        }[role]
    return {
        "lead_vocal": [HighpassFilter(120), Compressor(-18, 3), Reverb(.35, .5, .18, .9)],
        "harmony_vocal": [HighpassFilter(150), Reverb(.5, .5, .25, .85)],
        "clean_guitar": [Chorus(.7, .45, 7, 0, .55), Delay(beat_s * .75, .25, .18), Reverb(.55, .5, .25, .85)],
        "acoustic_guitar": [HighpassFilter(80), Compressor(-18, 2.5), Reverb(.4, .5, .15, .9)],
        "dist_guitar": [Distortion(30), HighpassFilter(90), LowpassFilter(6000), Compressor(-18, 4), Reverb(.45, .5, .14, .9)],
        "bass": [Distortion(9), LowpassFilter(3800), HighpassFilter(35), Compressor(-20, 4)],
        "drums": [Compressor(-16, 3, 5, 120), Reverb(.32, .5, .14, .9)],
        "keys": [Reverb(.45, .5, .18, .9)],
        "pad": [Chorus(.5, .3, 6, 0, .4), Reverb(.8, .4, .35, .8)],
        "strings": [Reverb(.88, .35, .38, .75)],
        "lead": [Reverb(.5, .5, .22, .85)],
    }[role]


def active_db(y):
    x = y.mean(1); h = 4800
    e = np.sqrt(np.convolve(x ** 2, np.ones(h) / h, "same")[::h])
    act = e[e > e.max() * .05] if e.max() > 0 else e
    return 20 * np.log10(np.sqrt(np.mean(act ** 2)) + 1e-12)


def render_track(tr, n, beat_s, sf2):
    import tinysoundfont as tsf
    s = tsf.Synth(samplerate=SR, gain=-3)
    sid = s.sfload(sf2)
    ch = 9 if tr["drums"] else 0
    if tr["drums"]:
        try: s.program_select(ch, sid, 128, tr["program"], True)
        except TypeError: s.program_select(ch, sid, 128, tr["program"])
    else:
        s.program_select(ch, sid, 0, tr["program"])
    sched = []
    for e in tr["events"]:
        t, d, p, v = e[:4]
        sched += [(t * beat_s, 1, p, v), ((t + d) * beat_s, 0, p, 0)]
    sched.sort(key=lambda x: (x[0], x[1]))
    out = np.zeros((n, 2), np.float32); pos = 0
    for t, on, p, v in sched:
        i = min(n, int(t * SR))
        if i > pos:
            out[pos:i] = np.frombuffer(s.generate(i - pos), np.float32).reshape(-1, 2); pos = i
        if on: s.noteon(ch, p, v)
        else: s.noteoff(ch, p)
    if pos < n: out[pos:] = np.frombuffer(s.generate(n - pos), np.float32).reshape(-1, 2)
    return out


def pan(x, p):
    l, r = np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)
    mono = x.mean(1)
    return np.stack([mono * l * 1.414, mono * r * 1.414], 1) * .5 + x * .5 * np.array([l, r]) * 1.414


def atmosphere(form, tr, n):
    from pedalboard import Pedalboard, HighpassFilter, LowpassFilter
    rng = np.random.default_rng(13)
    noise = rng.standard_normal((n, 2)).astype(np.float32)
    hiss = Pedalboard([HighpassFilter(2000), LowpassFilter(9000)])(noise.T.copy(), SR).T * .2
    room = Pedalboard([LowpassFilter(220)])(noise.T.copy(), SR).T
    room *= np.sqrt(np.mean(hiss ** 2)) / (np.sqrt(np.mean(room ** 2)) + 1e-12) * 2
    env = np.zeros(n, np.float32)
    F = C.Form(form)
    for name in tr.get("sections", []):
        a, b = F.span(name); i, j = int(a * SR), min(n, int(b * SR)); f = min(int(2.0 * SR), (j - i) // 3)
        seg = np.ones(j - i, np.float32)
        if f > 1: seg[:f] = np.linspace(0, 1, f); seg[-f:] = np.minimum(seg[-f:], np.linspace(1, 0, f))
        env[i:j] = np.maximum(env[i:j], seg)
    y = (hiss + room) * env[:, None]
    act = y[env > 0.5]
    if len(act):
        y *= 10 ** ((tr.get("level_db", -40) - 20 * np.log10(np.sqrt(np.mean(act ** 2)) + 1e-12)) / 20)
    return y


def main(work: Path, bright: bool = False):
    from pedalboard import Pedalboard, Compressor
    sf2 = C.SOUNDFONT
    if not Path(sf2).exists():
        sys.exit(f"soundfont not found: {sf2} (run scripts/setup/install_mac.sh or set \"soundfont\" in the config)")
    form = C.read_json(work / "score" / "form.json"); tracks = C.load_tracks(work)["tracks"]
    beat_s = 60.0 / form["bpm"]; n = int((form["seconds"] + 4) * SR)
    out = C.sub(work, "demo", "stems")
    for old in out.glob("*.wav"): old.unlink()
    stems, levels = {}, {}
    for k, tr in enumerate(tracks):
        if tr["role"] == "atmosphere":
            y = atmosphere(form, tr, n)
        else:
            raw = render_track(tr, n, beat_s, sf2)
            wet = Pedalboard(fx_chain(tr["role"], beat_s, bright))(raw.T.copy(), SR).T
            y0 = pan(wet, tr["pan"])
            g = 10 ** ((TARGET[tr["role"]] - active_db(y0)) / 20)
            y = (y0 * g).astype(np.float32)
            levels[tr["name"]] = round(float(20 * np.log10(g)), 2)
        stems[tr["name"]] = (tr["role"], y)
        C.write_audio(out / f"{k + 1:02d} {tr['name']}.wav", y, SR)
        print(f"{k + 1:02d} {tr['name']:22s} peak {20 * np.log10(np.abs(y).max() + 1e-9):6.1f} dBFS")
    bus = Pedalboard([Compressor(-14, 2, 15, 200)])
    def finish(x):
        x = bus(x.T.copy(), SR).T
        return (x / (np.abs(x).max() + 1e-9) * 10 ** (-1 / 20)).astype(np.float32)
    C.write_audio(work / "demo" / "demo_mix.wav", finish(sum(y for _, y in stems.values())), SR)
    sys.path.insert(0, str(C.SCRIPTS / "mix")); import clarity_fx as CF
    inst = sum(y for r, y in stems.values() if r not in C.VOCAL_ROLES)
    if bright:          # real harmonics above 9 kHz for the band to copy (the soundfont has little up there)
        inst = CF.air(inst, SR, 0.6)
    inst = finish(inst)
    C.write_audio(work / "demo" / "demo_instrumental.wav", inst, SR)
    tone = "bright" if bright else "classic"
    top = round(CF.top_end_db(inst, SR), 1)
    C.write_json(work / "demo" / "levels.json", {"sr": SR, "seconds": n / SR, "tone": tone, "top_end_db": top, "gain_db": levels})
    print(f"demo ({tone}): {n / SR:.1f} s, instrumental top end {top:+.1f} dB (8-12 kHz vs 1-2 kHz) -> {work / 'demo'}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="render the score to soundfont stems and a demo mix")
    ap.add_argument("work", nargs="?")
    ap.add_argument("--bright", action="store_true", help="drier, brighter demo (the AI band copies its tone)")
    a = ap.parse_args()
    main(C.work_dir(a.work), a.bright)
