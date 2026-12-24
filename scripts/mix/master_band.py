"""Mix and master the band (no vocal): the stems through the rig, then the master chain.

    python scripts/mix/master_band.py <work> [--rig FILE] [--stems DIR] [--name instrumental] [--arc demo|energy|none|FILE]

Reads  <work>/stems/NN <Stem>.wav (the band split into stem groups), <work>/stems/score_layers/ (from
       score_layers.py, if any), <work>/score/form.json, <work>/song.json, <work>/rig.json (created from
       rig/default_rig.json when missing), <work>/demo/demo_instrumental.wav (the arc reference)
Writes <work>/mix/<name>/"<Title> (<name>).wav" (24-bit/48 kHz) + .mp3 (320k), "stems (as mixed)/"
       (they sum exactly to the pre-master mix), "mix (pre-master).wav", loudness_report.json

Signal flow, per stem: gain -> score layer (added) -> pedals (footswitched by section role/energy) ->
drum bus compression -> clarity EQ -> width -> drum-keyed duck of the guitar wall -> section carve ->
drum peak shave -> clarity (air, drum attack, kick duck, mono lows; rig "clarity"). Then for the whole band:
arc ride (toward the written loudness arc) -> tone ride or tone match -> automation and section rides ->
master (EQ, glue, loudness, limiter, true peak).

Why this order:
  - Pedals are loudness-matched, so they change character, not level; level is gains, rides, automation.
  - Drum peaks are shaved on the drum stem itself with a fast release; otherwise the master limiter
    ducks the whole band on every hit, and that pumping is heard as blur.
  - The arc ride and the tone ride steer toward a target; automation drawn by hand comes AFTER them,
    or they would pull it back.
  - The tone ride changes colour, not the arc: each section gets its loudness back afterwards.
  - The report measures soft->loud contrast before and after the master: a glue compressor that works
    on the whole song quietly flattens the arrangement.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import mixlib as M
import rig_fx
import clarity_fx as CL

SR = M.SR


def bandpass(lo, hi=None):
    from scipy.signal import butter
    if hi is None: return butter(2, lo, "highpass", fs=SR, output="sos")
    if lo is None: return butter(2, hi, "lowpass", fs=SR, output="sos")
    if hi >= SR / 2: return butter(2, lo, "highpass", fs=SR, output="sos")
    return butter(2, [lo, hi], "bandpass", fs=SR, output="sos")


def add_layers(stems_dir: Path, X: dict, R: dict, n: int) -> dict:
    """add the score layers rendered by score_layers.py into their stems (only those still "on" in the rig)"""
    idx = stems_dir / "score_layers" / "layers.json"
    want = {k: v for k, v in (R.get("score_layers") or {}).items() if v.get("on", True)}
    if not want: return {}
    if not idx.exists():
        print(f"  ! rig has score_layers but none are rendered: run scripts/mix/score_layers.py first"); return {}
    done = {}
    for L in C.read_json(idx).get("layers", []):
        if L["name"] not in want: continue
        y = M.fit(C.read_audio(stems_dir / "score_layers" / L["file"], SR)[0], n)
        if L["into_stem"] not in X: print(f"  score layer {L['name']}: new stem {L['into_stem']!r} (the band has none)")
        X[L["into_stem"]] = X.get(L["into_stem"], 0) + y
        done[L["name"]] = L["into_stem"]
    for k in want:
        if k not in done: print(f"  ! score layer {k}: not rendered (run score_layers.py)")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--rig", help="rig file (default <work>/rig.json)")
    ap.add_argument("--stems", help="stem folder (default <work>/stems)")
    ap.add_argument("--name", default="instrumental", help="mix folder name under <work>/mix (default instrumental)")
    ap.add_argument("--arc", help="arc reference: demo (default, from the rig), energy, none, or a WAV path")
    ap.add_argument("--no-layers", action="store_true", help="do not add score layers")
    a = ap.parse_args()
    from pedalboard import Pedalboard, Compressor
    from scipy.signal import butter, sosfilt, sosfiltfilt
    from scipy.ndimage import uniform_filter1d

    work = C.work_dir(a.work)
    form = C.load_form(work); spec = C.load_spec(work); title = C.title_of(work)
    rig, rig_src = M.load_rig(work, a.rig); R = M.clean(rig)
    stems_dir = C.in_work(work, a.stems) if a.stems else work / "stems"
    paths = sorted(stems_dir.glob("*.wav"))
    if not paths: sys.exit(f"no stems in {stems_dir}")
    X = {p.stem: C.read_audio(p, SR)[0] for p in paths}
    n = min(len(x) for x in X.values()); X = {k: M.fit(x, n) for k, x in X.items()}
    secs = M.sections(form, end_s=n / SR)
    names = [s["name"] for s in secs]
    note_s = lambda v: M.note_seconds(v, form)
    curve = lambda vals, default=0.0: M.section_curve(form, vals, n, SR, default=default)

    def gate(p):
        if p.get("sections") or p.get("when"):
            return curve(M.when_values(form, secs, p.get("when"), p.get("sections")))
        return None

    print(f"{title}: {len(X)} stems, {n / SR:.1f} s, rig {rig_src}")
    layers = {} if a.no_layers else add_layers(stems_dir, X, R, n)
    X = dict(sorted(X.items())); roles = M.stem_roles(work, list(X))

    # ---- per stem: gain, pedals, drum bus, clarity EQ, width
    D = R.get("drums", {}); drum_ceil = {}
    for k in list(X):
        r, x = roles[k], X[k]
        x = x * 10 ** (float(M.lookup(R.get("gains_db"), k, r, 0.0)) / 20)
        x = rig_fx.chain(x, SR, M.lookup(R.get("pedals"), k, r, []), gate=gate, note_s=note_s)
        if "drums" in r:
            comp = Pedalboard([Compressor(threshold_db=float(D.get("comp_threshold_db", -22)), ratio=float(D.get("comp_ratio", 4)),
                                          attack_ms=float(D.get("comp_attack_ms", 15)), release_ms=float(D.get("comp_release_ms", 90)))])
            x = M.rms_match(comp(x.T.copy(), SR).T, x)
        eq = M.lookup(R.get("eq"), k, r)
        if eq: x = Pedalboard(rig_fx.eq_points(eq))(x.T.copy(), SR).T
        wd = M.lookup(R.get("width_db"), k, r)
        if wd: x = rig_fx.widen(x, SR, float(wd))
        if "drums" in r and float(D.get("peak_shave_db", 0)):
            drum_ceil[k] = 20 * np.log10(np.abs(x).max() + 1e-12) - float(D["peak_shave_db"])
        X[k] = x.astype(np.float32)

    # ---- drum-keyed duck: on each hit the wall's 800 Hz-5 kHz band dips for ~80 ms (snare crack through the wall)
    dd = R.get("duck_on_drum_hits") or {}; duck_stats = {}
    dk = [k for k in X if "drums" in roles[k]]
    dt = [k for k in X if any(M.matches_stem(s, k, roles[k]) for s in dd.get("stems", []))]
    if float(dd.get("db", 0)) and dk and dt:
        hpd = np.abs(sosfilt(butter(2, 1500, "highpass", fs=SR, output="sos"), sum(X[k] for k in dk).mean(1)))
        fast = uniform_filter1d(hpd, int(.003 * SR)); slow = uniform_filter1d(hpd, int(.15 * SR)) + 1e-9
        t = np.clip((fast / slow - 1.2) / 2.0, 0, 1)
        Bd = 32; nb = len(t) // Bd; tb = t[:nb * Bd].reshape(nb, Bd).max(1); dec = np.exp(-Bd / (.08 * SR)); env = np.empty(nb); cur = 0.0
        for i, v in enumerate(tb):
            cur = v if v > cur else cur * dec; env[i] = cur
        env = np.interp(np.arange(n), np.arange(nb) * Bd + Bd / 2, env)
        g = (10 ** (-float(dd["db"]) * env / 20) - 1).astype(np.float32)[:, None]
        lo, hi = dd.get("band_hz", [800, 5000])
        for k in dt:
            X[k] = X[k] + g * sosfiltfilt(bandpass(lo, hi), X[k], axis=0).astype(np.float32)
        duck_stats = {"stems": dt, "share_of_time_over_1db": round(float(np.mean(env * float(dd["db"]) > 1)), 2)}

    # ---- section carve: where two parts collide in a loud section, each gives the other its range
    band_sec = M.section_lufs(sum(X.values()), SR, secs)
    stem_sec = {k: M.section_lufs(x, SR, secs) for k, x in X.items()}
    carve_rep = []
    for rule in R.get("carve") or []:
        tg = [k for k in X if M.matches_stem(rule["stem"], k, roles[k])]
        if not tg: continue
        others = [k for k in X if rule.get("if_playing") and M.matches_stem(rule["if_playing"], k, roles[k])]
        within = float(rule.get("playing_within_lu", 15))
        emin = float((rule.get("when") or {}).get("energy_min", 0.0))
        vals = {}
        for s in secs:
            if not M.match_when(s, rule.get("when"), secs): continue
            if rule.get("if_playing") and not any(stem_sec[o].get(s["name"], -70) > band_sec.get(s["name"], -70) - within for o in others):
                continue
            f = 0.5 + 0.5 * float(np.clip((s["energy"] - emin) / max(1e-6, 1 - emin), 0, 1)) if rule.get("scale_by_energy") else 1.0
            vals[s["name"]] = round(float(rule["db"]) * f, 2)
        if not vals: continue
        g = (10 ** (curve(vals) / 20) - 1).astype(np.float32)[:, None]
        band = rule.get("band_hz")
        for k in tg:
            part = X[k] if not band else sosfiltfilt(bandpass(*band), X[k], axis=0).astype(np.float32)
            X[k] = X[k] + g * part
        carve_rep.append({"stems": tg, "band_hz": band, "db_by_section": vals})

    # ---- drum peak shave (after the carve, which may lift the drums): more shave in the loudest sections
    for k, ceil in drum_ceil.items():
        base = M.limit(X[k], ceil, SR, 1.5, 40)
        extra = float(D.get("extra_shave_db", 0)); w_on = M.when_values(form, secs, D.get("extra_shave_when"))
        if extra and w_on and D.get("extra_shave_when"):
            w = curve(w_on).astype(np.float32)[:, None]
            X[k] = base * (1 - w) + M.limit(X[k], ceil - extra, SR, 1.5, 40) * w
        else:
            X[k] = base

    # ---- clarity (rig "clarity", clarity_fx.py): air where the band has no top end, drum attack, kick-keyed bass,
    # mono lows. The attack comes AFTER the drum peak shave: before it, the shave took the attack straight back
    # (drums over the band on each hit: +3.4 dB, against +3.6 without it). After it the master limiter catches
    # the new peaks, so keep the boost small (check "limiter p95" per section in the report).
    clar_rep = CL.apply(X, roles, SR, R.get("clarity") or {})

    # ---- arc ride: the whole band, per section, toward the written arc (relative to the median section)
    raw = sum(X.values())
    A = R.get("arc", {}); ref = a.arc or A.get("reference", "demo")
    pl = np.array([M.lufs(raw[int(s["t0"] * SR):int(s["t1"] * SR)]) if s["t1"] - s["t0"] > .5 else -70 for s in secs])
    dl, ref_used = None, ref
    if ref not in ("none", "energy", None):
        rp = Path(ref).expanduser() if ref != "demo" else next((p for p in (work / "demo" / "demo_instrumental.wav", work / "demo" / "demo_mix.wav") if p.exists()), None)
        if rp and Path(rp).exists():
            d = M.fit(C.read_audio(rp, SR)[0], n); ref_used = str(Path(rp).relative_to(work)) if str(rp).startswith(str(work)) else str(rp)
            dl = np.array([M.lufs(d[int(s["t0"] * SR):int(s["t1"] * SR)]) if s["t1"] - s["t0"] > .5 else -70 for s in secs])
        else:
            ref_used = "energy"
    if dl is None and ref_used == "energy":
        dl = float(A.get("lu_per_energy", 12.0)) * np.array([s["energy"] for s in secs])
    ride_db = np.zeros(len(secs)); arc_rep = {}
    if dl is not None:
        ok = (pl > -60) & (dl > -60 if ref_used != "energy" else True)
        if ok.any():
            off = np.median((dl - pl)[ok])
            top = max(s["energy"] for s in secs)
            hi = np.array([float(A.get("max_db_loudest", 8)) if s["energy"] >= top - 1e-9 else float(A.get("max_db", 6)) for s in secs])
            ride_db = np.where(ok, np.clip((dl - pl) - off, -float(A.get("max_db", 6)), hi), 0.0)
            arc_rep = {s["name"]: {"reference_rel": round(float(d_ - np.median(dl[ok])), 1), "band_rel": round(float(p_ - np.median(pl[ok])), 1),
                                   "ride_db": round(float(r_), 1)} for s, d_, p_, r_ in zip(secs, dl, pl, ride_db)}
    ride = (10 ** (curve(dict(zip(names, ride_db))) / 20)).astype(np.float32)

    # ---- tone: match a reference mix (rig master.tone_ref) or ride three bands toward the song's median balance
    T = R.get("tone", {}); Mst = R.get("master", {})
    pre = raw * ride[:, None]
    bands, tone_curves, tone_rep = {}, {}, {}
    tref = Mst.get("tone_ref")
    if tref:
        tp_ = Path(tref).expanduser()
        if not tp_.is_absolute(): tp_ = work / tp_
        refx = C.read_audio(tp_, SR)[0]; refx = refx if refx.shape[1] == 2 else np.repeat(refx, 2, 1)
        same_song = abs(len(refx) - n) / n < 0.03
        octs = [(31, 63)] + M.OCTAVES
        bands = {f"{lo}-{hi}": bandpass(lo, hi) for lo, hi in octs}
        mono, refm = pre.mean(1), M.fit(refx, n).mean(1) if same_song else refx.mean(1)
        st, mx = float(Mst.get("tone_match_strength", 1.0)), float(Mst.get("tone_ref_max_db", 9.0))
        def bal(sig, full, a_, b_):
            seg = sig[a_:b_]; return {nm: 10 * np.log10(np.mean(sosfiltfilt(sos, seg) ** 2) + 1e-20) - M.lufs(full[a_:b_]) for nm, sos in bands.items()}
        if same_song:      # a previous mix of this song: section by section
            for s in secs:
                a_, b_ = int(s["t0"] * SR), int(s["t1"] * SR)
                if b_ - a_ < SR: continue
                bm, br = bal(mono, pre, a_, b_), bal(refm, M.fit(refx, n), a_, b_)
                for nm in bands: tone_rep.setdefault(nm, {})[s["name"]] = float(np.clip(-st * (bm[nm] - br[nm]), -mx, mx))
        else:              # a reference track of another song: one static balance for the whole song
            bm, br = bal(mono, pre, 0, n), bal(refm, refx, 0, len(refx))
            for nm in bands: tone_rep[nm] = {s["name"]: float(np.clip(-st * (bm[nm] - br[nm]), -mx, mx)) for s in secs}
        tone_rep = {nm: {k: round(v, 1) for k, v in d.items()} for nm, d in tone_rep.items()}
        tone_rep["_mode"] = "per section (same song)" if same_song else "whole song (other song)"
    elif T.get("ride", True):
        bands = {"low": bandpass(None, 120), "lowmid": bandpass(200, 600), "presence": bandpass(3500)}
        mono = pre.mean(1); refb = sosfiltfilt(bandpass(1000, 2000), mono)
        def sec_db(sig): return np.array([10 * np.log10(np.mean(sig[int(s["t0"] * SR):int(s["t1"] * SR)] ** 2) + 1e-20) for s in secs])
        refdb = sec_db(refb); tilt = T.get("tilt_db", {}); mx = float(T.get("max_db", 3))
        for nm, sos in bands.items():
            rel = sec_db(sosfiltfilt(sos, mono)) - refdb
            g = np.clip(float(T.get("strength", 0.5)) * (np.median(rel) - rel) + float(tilt.get(nm, 0)), -mx, mx)
            tone_rep[nm] = {s["name"]: round(float(v), 1) for s, v in zip(secs, g)}
    for nm in bands:
        if nm in tone_rep: tone_curves[nm] = curve({k: v for k, v in tone_rep[nm].items()})

    def tone(x):
        for nm, c in tone_curves.items():
            x = x + ((10 ** (c / 20) - 1)[:, None] * sosfiltfilt(bands[nm], x, axis=0)).astype(np.float32)
        return x
    if tone_curves:   # give each section its loudness back (gain commutes with the linear filters)
        before, after = M.section_lufs(pre, SR, secs), M.section_lufs(tone(pre), SR, secs)
        comp = {k: before[k] - after[k] for k in before if before[k] > -60}
        ride = ride * (10 ** (curve(comp) / 20)).astype(np.float32)
        tone_rep["_loudness_comp_db"] = {k: round(v, 1) for k, v in comp.items()}

    # ---- automation (fader points per bar) and section rides (by role/energy): last, so nothing undoes them
    fader = {k: np.ones(n, np.float32) for k in X}; ride_rep = {}
    for key, pts in (R.get("automation") or {}).items():
        if not pts: continue
        g = form.bar_gain(pts, n, SR)[:, 0]
        for k in X:
            if M.matches_stem(key, k, roles[k]): fader[k] = fader[k] * g
    for key, rules in (R.get("section_rides") or {}).items():
        vals = {}
        for rule in rules or []:
            for s in secs:
                if M.match_when(s, rule.get("when"), secs): vals[s["name"]] = vals.get(s["name"], 0.0) + float(rule["db"])
        if not vals: continue
        g = (10 ** (curve(vals) / 20)).astype(np.float32)
        hit = [k for k in X if M.matches_stem(key, k, roles[k])]
        for k in hit: fader[k] = fader[k] * g
        if hit: ride_rep[key] = {"stems": hit, "db_by_section": vals}

    out = C.sub(work, "mix", a.name); sd = C.sub(out, "stems (as mixed)")
    for old in sd.glob("*.wav"): old.unlink()
    mix = np.zeros((n, 2), np.float32)
    for k, x in X.items():
        y = (tone(x * ride[:, None]) * fader[k][:, None]).astype(np.float32)
        M.write_stem(sd / f"{k}.wav", y, SR); mix += y
    C.write_audio(out / "mix (pre-master).wav", mix, SR, subtype="FLOAT")

    # ---- master
    z, ms = M.master_chain(mix, SR, Mst, secs)
    stem = M.master_name(title, a.name)
    C.write_audio(out / f"{stem}.wav", z, SR, "FLOAT" if float(np.abs(z).max()) > 0.999 else "PCM_24")   # a stem may peak above full scale although the master does not: float keeps it whole
    M.write_mp3(out / f"{stem}.mp3", z, SR, M.mp3_tags(spec, stem))

    pre_sec, sec_l = M.section_lufs(mix, SR, secs), M.section_lufs(z, SR, secs)
    rep = {"title": title, "mix": a.name, "rig": rig_src, "stems": {k: roles[k] for k in X}, "score_layers": layers,
           "pre_master_lufs": round(M.lufs(mix), 2), "master": ms, "sections_lufs": sec_l,
           "contrasts": M.contrasts(secs, sec_l), "contrasts_pre_master": M.contrasts(secs, pre_sec),
           "section_energy": {s["name"]: s["energy"] for s in secs},
           "arc_ride": {"reference": ref_used, "by_section": arc_rep}, "tone": tone_rep, "carve": carve_rep,
           "drum_duck": duck_stats, "clarity": clar_rep, "section_rides": ride_rep,
           "automation": {k: v for k, v in (R.get("automation") or {}).items() if v}}
    C.write_json(out / "loudness_report.json", rep)

    print(f"master: {ms['lufs']} LUFS, true peak {ms['true_peak_dbtp']} dBTP, limiter peak reduction {ms['limiter_peak_reduction_db']} dB, {ms['seconds']} s")
    for s in secs:
        if s["name"] in sec_l:
            lim = ms["limiter_by_section"].get(s["name"], {})
            print(f"  {s['name']:24s} energy {s['energy']:.2f}  {sec_l[s['name']]:6.1f} LUFS  (pre {pre_sec.get(s['name'], float('nan')):6.1f})"
                  f"  arc ride {arc_rep.get(s['name'], {}).get('ride_db', 0):+.1f} dB  limiter p95 {lim.get('gr_p95_db', 0)} dB")
    c = rep["contrasts"]
    print(f"  soft->loud: {c['jumps_lu']}  {c['quietest_to_loudest_lu']}  loudest measured: {c['loudest_measured']} (written: {c['loudest_written']})")
    print(f"-> {out}")
    C.log(work, f"master_band.py -> mix/{a.name}: {ms['lufs']} LUFS, {ms['true_peak_dbtp']} dBTP; contrasts {c['jumps_lu']}; rig {rig_src}")


if __name__ == "__main__":
    main()
