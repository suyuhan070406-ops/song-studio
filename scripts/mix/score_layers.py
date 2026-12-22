"""Play back, from the score, a part the AI band left out, and set it under the band so master_band.py adds
it into the right stem.

    python scripts/mix/score_layers.py <work> [--rig FILE] [--stems DIR] [--suggest]

Reads  <work>/score/tracks.json, form.json, song.json, <work>/rig.json ("score_layers"), <work>/stems/*.wav,
       the soundfont from the config
Writes <work>/stems/score_layers/<layer>.wav (the layer alone, at its level, full length),
       <work>/stems/score_layers/layers.json (which stem each layer goes into; read by master_band.py),
       <work>/reports/score_layers.json (levels per section, the band's timing offset, suggestions)

Why: a generated band often drops a written part. A keys stem that is silent in most bars means
the chord colour the arrangement relies on is simply not there. Here the written part is rendered with a
sampled instrument (the same soundfont as the demo), given a small room, and set N LU under the WHOLE band
per section, only where the rig says, with 1-bar fades. Quiet on purpose: the colour is heard, the
generated parts are not covered.

Timing: a generated band can sit a little behind the score grid (tens of ms). --suggest measures it
(drum onsets of the band against the written drum part) and reports the offset_ms to use.

rig "score_layers" (one entry per layer; any name):
  {"keys_from_score": {"on": true, "part": "Piano",           a track name in score/tracks.json
                       "into_stem": "03 Keys",                default: the stem group that holds the part
                       "program": 0,                          GM program; default the part's own
                       "sections": {"Verse 1": -13},          LU under the band per section, or instead:
                       "when": {"energy_max": 0.6}, "db_under_band": -14,
                       "offset_ms": 0, "reverb": {"room": 0.5, "damping": 0.6, "mix": 0.22},
                       "lowpass_hz": 7000, "highpass_hz": 80}}
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "score"))
import numpy as np
import common as C
import mixlib as M

SR = M.SR


def render_part(tr: dict, n: int, form: C.Form, program: int | None, offset_s: float) -> np.ndarray:
    import render_demo
    t = dict(tr); t["program"] = int(tr.get("program", 0) if program is None else program)
    y = render_demo.render_track(t, n, form.beat_s, C.SOUNDFONT)
    k = int(round(offset_s * SR))
    if k > 0: y = np.concatenate([np.zeros((k, 2), np.float32), y[:-k]])
    elif k < 0: y = np.concatenate([y[-k:], np.zeros((-k, 2), np.float32)])
    return y


def band_offset_ms(work: Path, X: dict, roles: dict, tracks: list, form: C.Form, n: int) -> float | None:
    """how late the band plays against the score grid: cross-correlate the onset envelope of the drum stem
    with that of the written drum part (rendered), within +-80 ms"""
    import librosa
    dr = next((t for t in tracks if t.get("drums") and t.get("events")), None)
    st = next((k for k in X if "drums" in roles[k]), None)
    if not dr or not st: return None
    ref = render_part(dr, n, form, None, 0.0).mean(1)
    hop = 128
    a = librosa.onset.onset_strength(y=X[st].mean(1), sr=SR, hop_length=hop)
    b = librosa.onset.onset_strength(y=ref, sr=SR, hop_length=hop)
    m = min(len(a), len(b)); a, b = a[:m] - a[:m].mean(), b[:m] - b[:m].mean()
    L = int(0.08 * SR / hop)
    lags = range(-L, L + 1)
    cc = [float(np.dot(a[max(0, l):m + min(0, l)], b[max(0, -l):m - max(0, l)])) for l in lags]
    return round(lags[int(np.argmax(cc))] * hop / SR * 1000, 1)


def suggest(form, secs, tracks, groups, X, band, roles):
    """written parts whose stem is (nearly) silent where the score has notes: candidates for a score layer"""
    out = []
    bl = M.section_lufs(band, SR, secs)
    for tr in tracks:
        if tr["role"] in C.VOCAL_ROLES or tr["role"] == "atmosphere" or tr.get("drums") or not tr.get("events"): continue
        g = next((g["name"] for g in groups if tr["name"] in g.get("members", [])), None)
        sl = M.section_lufs(X[g], SR, secs) if g in X else {}
        miss = {}
        for s in secs:
            b0, b1 = s["t0"] / form.beat_s, s["t1"] / form.beat_s
            if not any(b0 <= e[0] < b1 for e in tr["events"]) or s["name"] not in bl: continue
            d = sl.get(s["name"], -70) - bl[s["name"]]
            if d < -25: miss[s["name"]] = round(d, 1)
        if miss: out.append({"part": tr["name"], "stem": g or "(no stem)", "stem_minus_band_lu": miss})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--rig", help="rig file (default <work>/rig.json)")
    ap.add_argument("--stems", help="band stems (default <work>/stems)")
    ap.add_argument("--suggest", action="store_true", help="also list written parts the band left out, and the band's timing offset")
    a = ap.parse_args()
    from pedalboard import Pedalboard, Reverb, HighpassFilter, LowpassFilter

    work = C.work_dir(a.work)
    form = C.load_form(work); spec = C.load_spec(work); tracks = C.load_tracks(work)["tracks"]
    rig, rig_src = M.load_rig(work, a.rig); R = M.clean(rig)
    stems_dir = C.in_work(work, a.stems) if a.stems else work / "stems"
    X = {p.stem: C.read_audio(p, SR)[0] for p in sorted(stems_dir.glob("*.wav"))}
    if not X: sys.exit(f"no stems in {stems_dir}")
    n = min(len(x) for x in X.values()); X = {k: M.fit(x, n) for k, x in X.items()}
    band = sum(X.values()); roles = M.stem_roles(work, list(X))
    secs = M.sections(form, end_s=n / SR); groups = C.stem_groups(spec, tracks)
    byname = {t["name"]: t for t in tracks}
    if not Path(C.SOUNDFONT).exists(): sys.exit(f"soundfont not found: {C.SOUNDFONT}")

    out = C.sub(stems_dir, "score_layers")
    for old in out.glob("*.wav"): old.unlink()
    layers, rep = [], {"rig": rig_src, "layers": {}}
    for name, L in (R.get("score_layers") or {}).items():
        if not L.get("on", True): continue
        part = L.get("part") or L.get("track")
        if part not in byname: print(f"  ! {name}: part {part!r} not in score/tracks.json"); continue
        tr = byname[part]
        into = L.get("into_stem") or next((g["name"] for g in groups if part in g.get("members", [])), f"99 {part}")
        y = render_part(tr, n, form, L.get("program"), float(L.get("offset_ms", 0)) / 1000)
        rv = L.get("reverb", {})
        y = Pedalboard([HighpassFilter(float(L.get("highpass_hz", 80))), LowpassFilter(float(L.get("lowpass_hz", 7000))),
                        Reverb(room_size=rv.get("room", .5), damping=rv.get("damping", .6), wet_level=rv.get("mix", .2),
                               dry_level=1 - rv.get("mix", .2), width=.9)])(y.T.copy(), SR).T
        pan = float(tr.get("pan", 0.0))
        y = (y * np.array([np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)]) * 1.414).astype(np.float32)
        if L.get("sections"): want = {k: float(v) for k, v in L["sections"].items()}
        else: want = {s["name"]: float(L.get("db_under_band", -14)) for s in secs if M.match_when(s, L.get("when"), secs)}
        gains, levels = {}, {}
        for s in secs:
            rel = want.get(s["name"], want.get(s.get("parent")))
            if rel is None: continue
            a_, b_ = int(s["t0"] * SR), min(n, int(s["t1"] * SR))
            lb, ly = M.lufs(band[a_:b_]), M.lufs(y[a_:b_])
            if ly <= -69 or lb <= -69: continue            # the part does not play here (or the band is silent)
            gains[s["name"]] = 10 ** ((lb + rel - ly) / 20)
            levels[s["name"]] = {"band_lufs": round(lb, 1), "layer_lufs": round(lb + rel, 1), "layer_minus_band_lu": rel}
        if not gains: print(f"  ! {name}: the part has no notes in the chosen sections"); continue
        y = (y * M.section_curve(form, gains, n, SR)[:, None]).astype(np.float32)
        fn = f"{name}.wav"; C.write_audio(out / fn, y, SR)
        layers.append({"name": name, "part": part, "into_stem": into, "file": fn, "offset_ms": float(L.get("offset_ms", 0))})
        rep["layers"][name] = {"part": part, "into_stem": into, "sections": levels}
        print(f"  {name}: {part} -> {into}: " + ", ".join(f"{k} {v['layer_minus_band_lu']:+.0f} LU" for k, v in levels.items()))
    C.write_json(out / "layers.json", {"layers": layers})
    if a.suggest:
        rep["suggestions"] = suggest(form, secs, tracks, groups, X, band, roles)
        rep["band_offset_ms"] = band_offset_ms(work, X, roles, tracks, form, n)
        for s_ in rep["suggestions"]:
            print(f"  missing? {s_['part']} (stem {s_['stem']}): {s_['stem_minus_band_lu']}")
        print(f"  band timing vs score: {rep['band_offset_ms']} ms (use as offset_ms)")
    C.write_json(C.sub(work, "reports") / "score_layers.json", rep)
    print(f"{len(layers)} layer(s) -> {out}  (master_band.py adds them)")


if __name__ == "__main__":
    main()
