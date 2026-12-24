"""Put the vocal on the band: the lead (and the harmony) through the vocal chain, over the band exactly as
master_band.py mixed it, then the same master.

    python scripts/mix/mix_vocal.py <work> [--lead WAV] [--harmony WAV|none] [--name vocal] [--band instrumental]
                                           [--rig FILE] [--set presence_db=3 --set reverb.send_db=-14 ...]

Reads  <work>/mix/<band>/stems (as mixed)/*.wav (default band: instrumental; they sum to its pre-master mix, so
       the instrumental and the vocal version share one band), the lead (--lead, else vocal/lead_user.wav, else
       vocal/lead.wav), the harmony (--harmony, else vocal/harmony.wav if it exists), score/form.json,
       <work>/rig.json ("vocal" and "master"; --set overrides single vocal knobs for this run)
Writes <work>/mix/<name>/"<Title>.wav" (name "vocal") or "<Title> (<name>).wav", the .mp3, "stems (as mixed)/"
       (the band stems + "09 Lead Vocal", "10 Vocal Reverb + Echo", "11 Vocal Harmony"), "mix (pre-master).wav",
       loudness_report.json (section LUFS, vocal minus band per section and per octave, limiter, climax rule),
       vocal_settings.json (every vocal knob used)

Vocal chain (knobs: rig "vocal", references/rig.md): high-pass -> box cut -> low-mid cut -> second cut -> 3 kHz presence ->
5 kHz shelf -> 10 kHz shelf -> exciter (air) -> de-esser -> two compressors (fast 3:1, then a slow 2:1 leveller).
The de-esser comes AFTER the brightening on purpose: presence, shelf and exciter all raise the sibilants.
Then:
  - level per section, relative to the band where the voice sings (louder over quiet sections, about
    +1.5 dB over loud ones: at 0 dB a loud chorus swallows the words), plus a phrase leveller (400 ms
    loudness pulled halfway toward the section median, at most +-4 dB)
  - the harmony gets the same level moves, harmony_db under the lead, panned a little off centre
  - sends: a plate (30 ms pre-delay, 200 Hz-7 kHz) and a tempo-synced echo (an eighth note by default)
  - room for the words: the mid-range instruments dip in 1.5-4 kHz while the voice sings
  - in front of the band, not just louder (rig "vocal" -> "front", scripts/mix/front.py): parallel compression
    + saturation, a rider holding the voice over the band in 1-4 kHz, the melodic parts' CENTRE channel opened
    in 1-4 kHz while the voice sings, reverb/echo ducked under the voice, and a last de-esser
  - climax rule: the voice makes the sung sections louder, so after normalisation an instrumental climax
    falls below them; the whole mix (band and voice together, so their balance holds) is lifted from the
    loudest section of the instrumental on until it leads again
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import mixlib as M
import front as F

SR = M.SR


def bp(lo, hi):
    from scipy.signal import butter
    return butter(2, [lo, hi], "bandpass", fs=SR, output="sos")


def exciter(v, mix):
    """a voice with no air (almost nothing above 12 kHz, common after voice conversion) cannot be fixed with
    EQ: there is nothing to boost. Make some: saturate the 3-7 kHz band, keep only what the saturation
    creates above 8 kHz, and add it back"""
    from scipy.signal import butter, sosfiltfilt
    band = sosfiltfilt(bp(3000, 7000), v, axis=0)
    lvl = np.sqrt(np.mean(band ** 2)) + 1e-12
    g = 4.0 / (lvl * 10)
    h = sosfiltfilt(butter(4, 8000, "highpass", fs=SR, output="sos"), np.tanh(band * g) / g, axis=0)
    return (v + mix * h * (lvl / (np.sqrt(np.mean(h ** 2)) + 1e-12))).astype(np.float32)


def vchain(v, V):
    from pedalboard import Pedalboard, HighpassFilter, PeakFilter, HighShelfFilter, Compressor
    from scipy.signal import sosfiltfilt
    v = Pedalboard([HighpassFilter(float(V.get("hpf_hz", 90))),
                    PeakFilter(float(V.get("box_hz", 300)), float(V.get("box_db", -2.0)), 1.0),
                    PeakFilter(float(V.get("lowmid_hz", 450)), float(V.get("lowmid_db", 0.0)), 0.8),
                    PeakFilter(float(V.get("cut2_hz", 650)), float(V.get("cut2_db", 0.0)), 1.0),
                    PeakFilter(3000, float(V.get("presence_db", 2.0)), 0.9),
                    HighShelfFilter(5000, float(V.get("shelf5k_db", 0.0)), 0.7),
                    HighShelfFilter(10000, float(V.get("air_shelf_db", 1.5)), 0.7)])(v.T.copy(), SR).T
    if float(V.get("air", 0)): v = exciter(v, float(V["air"]))
    d = V.get("deess", {})
    lo, hi = d.get("band_hz", [5000, 9000])
    ess = sosfiltfilt(bp(lo, hi), v, axis=0).astype(np.float32)
    ess_c = Pedalboard([Compressor(threshold_db=float(d.get("threshold_db", -30)), ratio=float(d.get("ratio", 4)),
                                   attack_ms=1, release_ms=40)])(ess.T.copy(), SR).T
    v = v - ess + ess_c
    c1, c2 = V.get("comp1", {}), V.get("comp2", {})
    return Pedalboard([Compressor(threshold_db=float(c1.get("threshold_db", -24)), ratio=float(c1.get("ratio", 3)),
                                  attack_ms=float(c1.get("attack_ms", 5)), release_ms=float(c1.get("release_ms", 80))),
                       Compressor(threshold_db=float(c2.get("threshold_db", -18)), ratio=float(c2.get("ratio", 2)),
                                  attack_ms=float(c2.get("attack_ms", 30)), release_ms=float(c2.get("release_ms", 250)))])(v.T.copy(), SR).T


def target_db(sec, lv):
    """vocal minus band (dB) for a section: by name > by role > interpolated by energy"""
    if sec["name"] in lv.get("by_name", {}): return float(lv["by_name"][sec["name"]])
    if sec.get("parent") in lv.get("by_name", {}): return float(lv["by_name"][sec["parent"]])
    if sec["role"] in lv.get("by_role", {}): return float(lv["by_role"][sec["role"]])
    pts = sorted(lv.get("by_energy", [[0.0, 3.0], [0.5, 2.0], [1.0, 1.5]]))
    return float(np.interp(sec["energy"], [p[0] for p in pts], [p[1] for p in pts]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--lead", help="lead vocal WAV (default vocal/lead_user.wav, else vocal/lead.wav)")
    ap.add_argument("--harmony", help="harmony WAV, or 'none' (default vocal/harmony.wav if present)")
    ap.add_argument("--name", default="vocal", help="mix folder name under <work>/mix (default vocal)")
    ap.add_argument("--band", default="instrumental", help="band mix folder under <work>/mix (default instrumental)")
    ap.add_argument("--rig", help="rig file (default <work>/rig.json)")
    ap.add_argument("--set", action="append", metavar="KNOB=VALUE", help="override a vocal knob for this run, e.g. presence_db=3")
    a = ap.parse_args()
    from pedalboard import Pedalboard, HighpassFilter, LowpassFilter, Reverb, Delay
    from scipy.signal import sosfiltfilt
    from scipy.ndimage import uniform_filter1d

    work = C.work_dir(a.work)
    form = C.load_form(work); spec = C.load_spec(work); title = C.title_of(work)
    rig, rig_src = M.load_rig(work, a.rig); R = M.clean(rig)
    V = M.set_values(R.get("vocal", {}), a.set)
    lead_p = C.in_work(work, a.lead) if a.lead else next((p for p in (work / "vocal" / "lead_user.wav", work / "vocal" / "lead.wav") if p.exists()), None)
    if not lead_p or not lead_p.exists(): sys.exit("no lead vocal: give --lead or make vocal/lead.wav")
    harm_p = None if (a.harmony or "").lower() == "none" else (C.in_work(work, a.harmony) if a.harmony else
                                                               (work / "vocal" / "harmony.wav" if (work / "vocal" / "harmony.wav").exists() else None))
    bdir = work / "mix" / a.band / "stems (as mixed)"
    band = {k: x for k, x in M.read_stems(bdir).items() if k not in M.VOCAL_STEMS}
    if not band: sys.exit(f"no band stems in {bdir}: run master_band.py first")
    N = min(len(x) for x in band.values()); band = {k: M.fit(x, N) for k, x in band.items()}
    roles = M.stem_roles(work, list(band))
    secs = M.sections(form, end_s=N / SR)
    curve = lambda vals: M.section_curve(form, vals, N, SR)
    print(f"{title}: lead {lead_p.name}" + (f", harmony {harm_p.name}" if harm_p else "") + f" over mix/{a.band} ({len(band)} stems)")

    FR = V.get("front", {})
    v = vchain(M.fit(C.read_audio(lead_p, SR)[0], N), V)
    hv = vchain(M.fit(C.read_audio(harm_p, SR)[0], N), V) if harm_p else None
    if float(FR.get("density", 0)):                  # parallel compression + soft saturation: denser, closer
        v = F.density(v, SR, float(FR["density"]))
    band0 = sum(band.values())                       # the instrumental as mixed (its pre-master mix)

    # ---- level per section (vocal minus band where the voice sings) + phrase leveller
    gain_db = np.full(N, np.nan); vsec = {}
    peak = max(1e-9, float(np.abs(v).max()))
    lev = V.get("leveller", {}); st = int(float(lev.get("window_ms", 400)) / 1000 * SR); hop = int(.1 * SR)
    for s in secs:
        a_, b_ = int(s["t0"] * SR), min(N, int(s["t1"] * SR))
        seg = v[a_:b_].mean(1)
        active = M.env_follow(seg, SR, .01, .3) > 10 ** (-45 / 20) * peak
        # a section gets its own level only where the voice really sings in it; a word spilling over a
        # section boundary belongs to the previous phrase and keeps its level
        if active.mean() < float(lev.get("min_sung_share", 0.15)) or active.sum() < 2 * SR: continue
        tgt = target_db(s, V.get("level", {})) + float(V.get("vox_db", 0))
        lb, lv_ = M.lufs(band0[a_:b_]), M.lufs(v[a_:b_][active])
        g0 = (lb + tgt) - lv_
        rms = np.array([np.sqrt(np.mean(seg[i:i + st] ** 2) + 1e-12) for i in range(0, max(1, len(seg) - st), hop)])
        ok = rms > np.percentile(rms, 40); pl = np.zeros_like(rms)
        if ok.any():
            med = np.median(20 * np.log10(rms[ok]))
            mx = float(lev.get("max_db", 4)); k = float(lev.get("strength", 0.5))
            pl[ok] = np.clip(k * (med - 20 * np.log10(rms[ok])), -mx, mx)
        pl = uniform_filter1d(pl, 5)
        gain_db[a_:b_] = g0 + np.interp(np.arange(b_ - a_), np.arange(len(pl)) * hop + st // 2, pl)
        vsec[s["name"]] = {"target_vocal_minus_band_db": round(tgt, 2), "static_gain_db": round(float(g0), 1),
                           "sung_share": round(float(active.mean()), 2)}
    if not vsec: sys.exit("the lead vocal is silent in every section")
    nan = np.isnan(gain_db); e = np.flatnonzero(np.diff(np.concatenate([[0], nan.astype(np.int8), [0]])))
    voiced = M.env_follow(v.mean(1), SR, .01, .3) > 10 ** (-45 / 20) * peak
    for a_, b_ in zip(e[::2], e[1::2]):              # unsung stretch: a word spilling in keeps the last gain, a pickup takes the next one
        q = np.flatnonzero(voiced[a_:b_]); q = np.concatenate([[0], q, [b_ - a_]]); g = int(np.argmax(np.diff(q)))
        m = a_ if a_ == 0 else b_ if b_ == N else a_ + int(q[g] + q[g + 1]) // 2      # the middle of the longest silence
        gain_db[a_:m] = gain_db[a_ - 1] if a_ else 0.0; gain_db[m:b_] = gain_db[b_] if b_ < N else 0.0
    gain_db = uniform_filter1d(gain_db, int(.5 * SR))
    v = (v * (10 ** (gain_db / 20)).astype(np.float32)[:, None]).astype(np.float32)
    if hv is not None:
        pan = float(V.get("harmony_pan", 0.3))
        hm = hv.mean(1) * (10 ** ((gain_db + float(V.get("harmony_db", -6))) / 20)).astype(np.float32)
        hv = (np.stack([hm * np.cos((pan + 1) * np.pi / 4), hm * np.sin((pan + 1) * np.pi / 4)], 1) * 1.414).astype(np.float32)
    # ---- in front of the band: a rider lifts the words the band covers (1-4 kHz), then the last de-esser
    front_rep = {}
    if FR.get("rider_db"):
        rg, front_rep["rider"] = F.rider_gain(v, band0, SR, target_db=float(FR["rider_db"]),
                                              max_up=float(FR.get("rider_max_up_db", 5)), max_down=float(FR.get("rider_max_down_db", 1.5)))
        v = (v * (10 ** (rg / 20))[:, None]).astype(np.float32)
        if hv is not None: hv = (hv * (10 ** (rg / 20))[:, None]).astype(np.float32)
    if FR.get("deess_last_db"):
        dmax = float(FR.get("deess_last_max_db", 8))   # most the 's' band is turned down; raise it if the cap is hit
        v = F.deess(v, SR, thresh_db=float(FR["deess_last_db"]), max_db=dmax)
        if hv is not None: hv = F.deess(hv, SR, thresh_db=float(FR["deess_last_db"]), max_db=dmax)
    vsend = v + hv if hv is not None else v

    # ---- sends: plate + tempo-synced echo (the harmony goes into them too)
    rv, ec = V.get("reverb", {}), V.get("echo", {})
    plate = Pedalboard([Delay(delay_seconds=float(rv.get("predelay_ms", 30)) / 1000, feedback=0, mix=1.0),
                        Reverb(room_size=float(rv.get("room", .55)), damping=float(rv.get("damping", .55)), wet_level=1.0, dry_level=0.0, width=1.0),
                        HighpassFilter(float(rv.get("hp_hz", 200))), LowpassFilter(float(rv.get("lp_hz", 7000)))])(vsend.T.copy(), SR).T
    echo_s = M.note_seconds(ec.get("note", "1/8"), form)
    echo = Pedalboard([HighpassFilter(float(ec.get("hp_hz", 300))), LowpassFilter(float(ec.get("lp_hz", 5000))),
                       Delay(delay_seconds=echo_s, feedback=float(ec.get("feedback", .25)), mix=1.0)])(vsend.T.copy(), SR).T
    fx = (plate * 10 ** (float(rv.get("send_db", -16)) / 20) + echo * 10 ** (float(ec.get("send_db", -21)) / 20)).astype(np.float32)
    venv_f = F.vocal_env(v, SR)
    if float(FR.get("fx_duck_db", 0)):               # the space steps back while the voice sings, blooms in the gaps
        fx = F.duck_fx(fx, venv_f, SR, float(FR["fx_duck_db"]))

    # ---- room for the words: mid-range instruments dip in 1.5-4 kHz while the voice sings
    bd = V.get("band_duck", {}); ducked = []
    venv = M.env_follow(v.mean(1), SR, .02, .25)
    if (venv > 1e-6).any(): venv = venv / (np.percentile(venv[venv > 1e-6], 95) + 1e-9)
    if float(bd.get("db", 0)):
        g = (10 ** (-np.clip(venv, 0, 1) * float(bd["db"]) / 20) - 1).astype(np.float32)[:, None]
        sos = bp(*bd.get("band_hz", [1500, 4000]))
        for k in band:
            if set(roles[k]) & set(bd.get("roles", [])):
                band[k] = band[k] + g * sosfiltfilt(sos, band[k], axis=0).astype(np.float32); ducked.append(k)
    if float(FR.get("ms_carve_db", 0)):              # open the band's CENTRE in 1-4 kHz (the voice is there), keep its width
        for k in band:
            if set(roles[k]) & set(FR.get("carve_roles", bd.get("roles", []))):
                band[k] = F.ms_carve(band[k], venv_f, SR, 1000, 4000, float(FR["ms_carve_db"]))

    # ---- climax rule: the loudest section of the instrumental stays the loudest with the voice in
    cl = V.get("climax", {}); clim = {"on": bool(cl.get("on", True))}
    lift = np.ones(N, np.float32)
    Lb = M.section_lufs(band0, SR, secs)
    if clim["on"] and len(Lb) > 1:
        star = max(Lb, key=Lb.get); m0 = Lb[star] - max(v_ for k, v_ in Lb.items() if k != star)
        sstar = next(s for s in secs if s["name"] == star)
        region = [s["name"] for s in secs if s["index"] >= sstar["index"]] if sstar["frac"] >= 0.5 else [star]
        target = min(max(m0, 0.0), float(cl.get("margin_db", 1.0))); lift_db = 0.0
        total = sum(band.values()) + v + fx + (hv if hv is not None else 0)
        for _ in range(4):
            Lm = M.section_lufs(total * lift[:, None], SR, secs)
            outside = [Lm[k] for k in Lm if k not in region]
            margin = Lm[star] - max(outside) if outside else target
            # aim 0.3 LU over the target: the master's glue and limiter take a little of the margin back
            if margin >= target + 0.2 or lift_db >= float(cl.get("max_lift_db", 4.0)): break
            lift_db = min(float(cl.get("max_lift_db", 4.0)), lift_db + (target + 0.3 - margin) * 1.1)
            lift = (10 ** (curve({r: lift_db for r in region}) / 20)).astype(np.float32)
        clim.update({"loudest_section": star, "instrumental_margin_lu": round(m0, 1), "target_margin_lu": round(target, 1),
                     "lifted_sections": region if lift_db else [], "lift_db": round(lift_db, 2), "pre_master_margin_lu": round(margin, 1)})
        if lift_db:   # the whole mix moves (band, voice, harmony, sends): the voice keeps its place over the band
            band = {k: (x * lift[:, None]).astype(np.float32) for k, x in band.items()}
            v, fx = (v * lift[:, None]).astype(np.float32), (fx * lift[:, None]).astype(np.float32)
            if hv is not None: hv = (hv * lift[:, None]).astype(np.float32)

    # ---- stems, mix, master
    out = C.sub(work, "mix", a.name); sd = C.sub(out, "stems (as mixed)")
    for old in sd.glob("*.wav"): old.unlink()
    stems = {**band, "09 Lead Vocal": v, "10 Vocal Reverb + Echo": fx}
    if hv is not None: stems["11 Vocal Harmony"] = hv
    mix = np.zeros((N, 2), np.float32)
    for k, x in stems.items():
        M.write_stem(sd / f"{k}.wav", x, SR); mix += x
    C.write_audio(out / "mix (pre-master).wav", mix, SR, subtype="FLOAT")
    z, ms = M.master_chain(mix, SR, R.get("master", {}), secs)
    stem = M.master_name(title, a.name)
    C.write_audio(out / f"{stem}.wav", z, SR, "FLOAT" if float(np.abs(z).max()) > 0.999 else "PCM_24")   # a stem may peak above full scale although the master does not: float keeps it whole
    M.write_mp3(out / f"{stem}.mp3", z, SR, M.mp3_tags(spec, stem))

    # ---- report
    sec_l = M.section_lufs(z, SR, secs)
    bsum = sum(x for k, x in stems.items() if k not in M.VOCAL_STEMS)
    vmb, vmb_oct = {}, {}
    for s in secs:
        if s["name"] not in vsec: continue
        a_, b_ = int(s["t0"] * SR), min(N, int(s["t1"] * SR))
        act = M.env_follow(v[a_:b_].mean(1), SR, .01, .3) > 10 ** (-45 / 20) * np.abs(v).max()
        if act.sum() < SR: continue
        vmb[s["name"]] = round(M.lufs(v[a_:b_][act]) - M.lufs(bsum[a_:b_]), 1)
        d = M.octave_db(v[a_:b_], SR) - M.octave_db(bsum[a_:b_], SR)
        vmb_oct[s["name"]] = {f"{lo}-{hi}": round(float(x), 1) for (lo, hi), x in zip(M.OCTAVES, d)}
    Lz = [sec_l[k] for k in sec_l]
    if clim.get("loudest_section") in sec_l:
        clim["master_margin_lu"] = round(sec_l[clim["loudest_section"]] - max(sec_l[k] for k in sec_l if k not in clim.get("lifted_sections", []) + [clim["loudest_section"]]), 1) if len(Lz) > 1 else None
    settings = {"lead": str(lead_p), "harmony": str(harm_p) if harm_p else None, "band": f"mix/{a.band}", "rig": rig_src,
                "overrides": a.set or [], "vocal": V, "echo_seconds": round(echo_s, 4)}
    rep = {"title": title, "mix": a.name, "master": ms, "pre_master_lufs": round(M.lufs(mix), 2), "sections_lufs": sec_l,
           "contrasts": M.contrasts(secs, sec_l), "section_energy": {s["name"]: s["energy"] for s in secs},
           "vocal_sections": vsec, "vocal_minus_band_db": vmb, "vocal_minus_band_octaves_db": vmb_oct,
           "ducked_for_words": ducked, "front": {**FR, **front_rep}, "climax_rule": clim, "settings": settings}
    C.write_json(out / "loudness_report.json", rep)
    C.write_json(out / "vocal_settings.json", settings)

    print(f"master: {ms['lufs']} LUFS, true peak {ms['true_peak_dbtp']} dBTP, limiter peak reduction {ms['limiter_peak_reduction_db']} dB")
    for s in secs:
        if s["name"] in sec_l:
            print(f"  {s['name']:24s} {sec_l[s['name']]:6.1f} LUFS" + (f"  vocal-band {vmb[s['name']]:+.1f} dB (target {vsec[s['name']]['target_vocal_minus_band_db']:+.1f})" if s["name"] in vmb else ""))
    print(f"  climax rule: {clim}")
    print(f"-> {out}")
    C.log(work, f"mix_vocal.py -> mix/{a.name}: lead {lead_p.name}, {ms['lufs']} LUFS, {ms['true_peak_dbtp']} dBTP; vocal-band {vmb}; overrides {a.set or []}")


if __name__ == "__main__":
    main()
