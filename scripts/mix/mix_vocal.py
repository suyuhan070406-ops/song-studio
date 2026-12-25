"""Put the vocal on the band: the lead (and the harmony) through the vocal chain, over the band exactly as
master_band.py mixed it, then the same master.

    python scripts/mix/mix_vocal.py <work> [--lead WAV] [--harmony WAV|none] [--doubles L.wav R.wav] [--name vocal]
                                           [--band instrumental] [--rig FILE] [--set presence_db=3 --set reverb.send_db=-14 ...]

Reads  <work>/mix/<band>/stems (as mixed)/*.wav (default band: instrumental; they sum to its pre-master mix, so
       the instrumental and the vocal version share one band), the lead (--lead, else vocal/lead_user.wav, else
       vocal/lead.wav), the harmony (--harmony, else vocal/harmony.wav if it exists), the doubles (only with --doubles),
       score/ (form, and which section every line belongs to),
       <work>/rig.json ("vocal" and "master"; --set overrides single vocal knobs for this run)
Writes <work>/mix/<name>/"<Title>.wav" (name "vocal") or "<Title> (<name>).wav", the .mp3, "stems (as mixed)/"
       (the band stems + "09 Lead Vocal", "10 Vocal Reverb + Echo", "11 Vocal Harmony", "12 Vocal Doubles"), "mix (pre-master).wav",
       loudness_report.json (section LUFS, vocal minus band per section and per octave, limiter, climax rule),
       vocal_settings.json (every vocal knob used)

Vocal chain (knobs: rig "vocal", references/rig.md): high-pass -> box cut -> low-mid cut -> second cut -> 3 kHz presence ->
5 kHz shelf -> 10 kHz shelf -> exciter (air) -> de-esser -> two compressors (fast 3:1, then a slow 2:1 leveller).
The de-esser comes AFTER the brightening on purpose: presence, shelf and exciter all raise the sibilants.
Then:
  - level per section, relative to the band where the voice sings (louder over quiet sections, about
    +1.5 dB over loud ones: at 0 dB a loud chorus swallows the words), plus a phrase leveller (400 ms
    loudness pulled halfway toward the section median, at most +-4 dB)
  - the harmony gets the same level moves, harmony_db under the lead where both sing (measured: the files' own levels don't
    matter, a lead that was re-written 3 dB quieter used to leave the harmony 3 dB too loud), panned a little off centre
  - doubles (rig "vocal" -> "doubles"): two more takes of the lead, one far left and one far right, dark, each brought to
    the lead's level inside a section and then the section's dB under it (default: 11 dB in the choruses, 9 in the
    last one, none elsewhere). They must be other takes of the same line: a copy of the lead, however delayed or
    filtered, only smears it. Every line is compared (wave correlation): one that is the lead's own recording is left out,
    and if that is most of them the script stops
  - sends: a plate (30 ms pre-delay, 200 Hz-7 kHz) and a tempo-synced echo (an eighth note by default)
  - throws (rig "vocal" -> "throws"): chosen words alone go into a louder, longer echo that answers in the gap after them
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vocal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
import mixlib as M
import front as F
import vocal_lib as VL

SR = M.SR
SAME_WAVE, COPY_LINE, COPY = 0.95, 0.5, 0.25      # see alike(): identical pieces; their share in a line, and in all doubled lines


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


def pan(m, p):
    """mono -> stereo at p (-1 left .. 1 right), as loud as the same signal in the centre"""
    return (np.stack([m * np.cos((p + 1) * np.pi / 4), m * np.sin((p + 1) * np.pi / 4)], 1) * 1.414).astype(np.float32)


def alike(x, y):
    """is y the same recording as x? The correlation (0-1) of every piece of 0.3 s, each free to sit up to 60 ms earlier or
    later, whatever the level or polarity. In a copy the pieces stay above 0.95 when it is delayed, filtered, driven or
    styled (nearly all of them), and still 0.3-0.6 of them when it was tuned note by note (the notes left alone are
    identical). Two takes of a line follow the same notes, not the same wave: under 0.25 even with the same pitch curve.
    What it cannot see: a copy whose delay or pitch is moved all the time."""
    from scipy.signal import correlate
    k, L = int(.3 * SR), int(.06 * SR); r = []; loud = .04 * np.mean(np.sort(np.square(x))[-max(1, len(x) // 2):])
    for i in range(L, len(x) - k - L, k):
        u, z = x[i:i + k].astype(np.float64), y[i - L:i + k + L].astype(np.float64)
        if np.mean(u ** 2) <= loud or np.abs(z).max() < 1e-4: continue
        e = np.concatenate([[0.0], np.cumsum(z ** 2)]); c = np.abs(correlate(z, u, "valid", "fft"))
        r.append(float((c / np.sqrt(np.maximum(e[k:] - e[:-k], 1e-9))[:len(c)]).max() / np.sqrt(np.dot(u, u))))
    return np.array(r)


def doubles(work, files, lead, v, gain, secs, D, V, N):
    """the two doubles, ready to be added (stereo), and a report. lead: the lead as recorded (mono, for the check), v: the lead as
    mixed so far, gain: its level moves (linear), D: the "doubles" part of the rig's vocal settings"""
    from scipy.signal import butter, sosfilt
    spans = [(a, b, s, float(r["db"])) for a, b, s in VL.sung_spans(work, secs) if (r := M.first_rule(D.get("levels"), s, secs))]
    if not spans: sys.exit("--doubles: no section has a level (rig \"vocal\" -> \"doubles\" -> \"levels\")")
    raw = [M.fit(C.read_audio(p, SR)[0], N).mean(1) for p in files]; at = lambda t: int(min(N, max(0, t * SR)))
    lines = [ln for ln in VL.phrases(VL.lead_notes(work)) if any(a <= (ln["t0"] + ln["t1"]) / 2 < b for a, b, _, _ in spans)] or [
             {"k": s["name"], "t0": a, "t1": b} for a, b, s, _ in spans]
    share = lambda r: float(np.mean(r >= SAME_WAVE)) if len(r) else 0.0
    keep = [np.ones(N, np.float32) for _ in files]; rep = {"files": [str(p) for p in files], "same_wave_share": {}, "left_out": []}
    sung, copies, rest = [0, 0], [0, 0], [[np.zeros(0)], [np.zeros(0)]]
    for ln in lines:                                 # each against the lead, and the right one also against the left one
        q = slice(at(ln["t0"] - .1), at(ln["t1"] + .3)); L, R = raw[0][q], raw[1][q]
        r = [alike(lead[q], L), max(alike(lead[q], R), alike(L, R), key=share)]; rep["same_wave_share"][str(ln["k"])] = [round(share(x), 2) for x in r]
        for i, x in enumerate((L, R)):
            sung[i] += int(np.abs(x).max() > 1e-4)
            if share(r[i]) >= COPY_LINE: copies[i] += 1; keep[i][q] = 0; rep["left_out"].append(f"line {ln['k']} {'LR'[i]}")
            else: rest[i].append(r[i])
    if not any(sung): sys.exit("--doubles: both files are silent where the doubles sing")
    rest = [np.concatenate(r) for r in rest]; bad = [i for i in (0, 1) if copies[i] and copies[i] >= sung[i] / 2 or share(rest[i]) >= COPY]
    if bad:
        sys.exit("--doubles: " + " and ".join(f"{files[i].name} ({copies[i]} of {sung[i]} lines copied outright, {share(rest[i]):.0%} of the others identical)" for i in bad)
                 + " is the same recording as the lead or as the other double. A copy is not a double: it makes the voice hollow, not wide. Use other "
                   "takes (convert_voice.py --passes 3 --doubles, another take of sing.py, or the person singing it again).")
    if rep["left_out"]: print(f"  doubles: left out, the same recording as the lead there: {', '.join(rep['left_out'])}")
    rep["correlation"] = [round(float(np.median(r)), 2) if len(r) else None for r in rest]
    if max(c or 0 for c in rep["correlation"]) > .9:
        print(f"  doubles: very close to the lead (correlation {rep['correlation']}): they may sound hollow. Takes that differ more sound wider (convert_voice.py --loose 1)")
    out = np.zeros((N, 2), np.float32); lp = butter(2, float(D.get("lowpass_hz", 5000)), "lowpass", fs=SR, output="sos"); wide = float(D.get("pan", 0.7))
    loud = lambda z: float(np.sqrt(np.mean(np.sort(np.square(z, dtype=np.float64))[-max(1, len(z) // 2):]) + 1e-15)); lm = v.mean(1); f = int(.05 * SR)
    for i, x in enumerate(raw):
        x = x * np.convolve(keep[i], np.ones(f, np.float32) / f, "same"); m = sosfilt(lp, vchain(M.fit(x[:, None], N), V).mean(1)) * gain; y = np.zeros(N, np.float32)
        for a, b, s, db in spans:
            q = slice(at(a), at(b)); have, want = loud(m[q]), loud(lm[q]); w = np.ones(q.stop - q.start, np.float32); g = min(f, len(w) // 2)
            if want < 1e-5 or have < want * 1e-3: continue            # this double has nothing here
            w[:g] *= np.linspace(0, 1, g); w[len(w) - g:] *= np.linspace(1, 0, g)
            y[q] += (m[q] * w * min(want / have, 8.0) * 10 ** (db / 20)).astype(np.float32); rep.setdefault("db_under_lead", {})[s["name"]] = db
        out += pan(y, -wide if i == 0 else wide)
    return out, rep


def throws(work, items):
    """rig "vocal" -> "throws" as times: [(t0, t1, what)]. An item is [t0, t1] in seconds, "7" (the last word of lyric line 7) or
    "7:stay" (that word in line 7, its last time there). Lines are numbered as in vocal/comp.json."""
    out, lines = [], None
    for it in items or []:
        if isinstance(it, (list, tuple)) and len(it) == 2: out.append((float(it[0]), float(it[1]), f"{float(it[0]):.2f} s")); continue
        lines = lines or {str(ln["k"]): VL.words_of(ln["notes"]) for ln in VL.phrases(VL.lead_notes(work))}
        k, _, w = str(it).partition(":"); words = lines.get(k.strip(), []); w = VL.clean_word(w) or (words[-1][0] if words else "")
        ns = next((n for x, n in reversed(words) if x == w), None)
        if ns is None: sys.exit(f"rig vocal.throws: no word for {it!r}" + (f"; line {k} is: {' '.join(x for x, _ in words)}" if words else f"; the lines are 1 to {len(lines)}"))
        nxt = min((n["t"] for ws in lines.values() for _, m in ws for n in m if n["t"] > ns[-1]["t"] + 1e-6), default=1e9)
        out.append((ns[0]["t"] - .05, min(ns[-1]["t"] + ns[-1]["d"] + .2, nxt - .03), f"{w} (line {k})"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--lead", help="lead vocal WAV (default vocal/lead_user.wav, else vocal/lead.wav)")
    ap.add_argument("--harmony", help="harmony WAV, or 'none' (default vocal/harmony.wav if present)")
    ap.add_argument("--doubles", nargs=2, metavar=("L", "R"), help="two other takes of the lead, for the left and the right (never copies of it)")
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
    dbl_p = [C.in_work(work, p) for p in a.doubles or []]
    for p in dbl_p:
        if not p.exists(): sys.exit(f"no {p}")
    bdir = work / "mix" / a.band / "stems (as mixed)"
    band = {k: x for k, x in M.read_stems(bdir).items() if k not in M.VOCAL_STEMS}
    if not band: sys.exit(f"no band stems in {bdir}: run master_band.py first")
    N = min(len(x) for x in band.values()); band = {k: M.fit(x, N) for k, x in band.items()}
    roles = M.stem_roles(work, list(band))
    secs = M.sections(form, end_s=N / SR)
    curve = lambda vals: M.section_curve(form, vals, N, SR)
    print(f"{title}: lead {lead_p.name}" + (f", harmony {harm_p.name}" if harm_p else "") + (f", doubles {' + '.join(p.name for p in dbl_p)}" if dbl_p else "") + f" over mix/{a.band} ({len(band)} stems)")

    FR = V.get("front", {})
    lead0 = M.fit(C.read_audio(lead_p, SR)[0], N); v = vchain(lead0, V)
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
    if hv is not None:                               # harmony_db means "under the lead", whatever level the two files were written at
        h = hv.mean(1); on = M.env_follow(h, SR, .01, .3) > 10 ** (-35 / 20) * (np.abs(h).max() + 1e-9); r_ = lambda z: float(np.sqrt(np.mean(np.square(z[on])) + 1e-12))
        h_trim = float(np.clip(20 * np.log10(r_(v.mean(1)) / r_(h)), -18, 18)) if on.sum() > SR // 2 else 0.0
        hv = pan(h * (10 ** ((gain_db + h_trim + float(V.get("harmony_db", -6))) / 20)).astype(np.float32), float(V.get("harmony_pan", 0.3)))
    v = (v * (10 ** (gain_db / 20)).astype(np.float32)[:, None]).astype(np.float32)
    # ---- in front of the band: a rider lifts the words the band covers (1-4 kHz), then the last de-esser
    front_rep = {}; rg = 0.0
    if FR.get("rider_db"):
        rg, front_rep["rider"] = F.rider_gain(v, band0, SR, target_db=float(FR["rider_db"]),
                                              max_up=float(FR.get("rider_max_up_db", 5)), max_down=float(FR.get("rider_max_down_db", 1.5)))
        v = (v * (10 ** (rg / 20))[:, None]).astype(np.float32)
        if hv is not None: hv = (hv * (10 ** (rg / 20))[:, None]).astype(np.float32)
    dv, dbl_rep = doubles(work, dbl_p, lead0.mean(1), v, 10 ** ((gain_db + rg) / 20), secs, V.get("doubles", {}), V, N) if dbl_p else (None, None)
    if FR.get("deess_last_db"):
        dmax = float(FR.get("deess_last_max_db", 8))   # most the 's' band is turned down; raise it if the cap is hit
        v = F.deess(v, SR, thresh_db=float(FR["deess_last_db"]), max_db=dmax)
        if hv is not None: hv = F.deess(hv, SR, thresh_db=float(FR["deess_last_db"]), max_db=dmax)
        if dv is not None: dv = F.deess(dv, SR, thresh_db=float(FR["deess_last_db"]), max_db=dmax)
    dl = FR.get("deess_low") or {}      # "s" sounds of converted voices sit at 4-4.5 kHz, under the band of the de-esser above; presence and shelf make them as loud as the vowels
    if dl.get("max_db"):
        low = lambda x: F.deess(x, SR, lo=float(dl["band_hz"][0]), hi=float(dl["band_hz"][1]), thresh_db=float(dl.get("threshold_db", -13)), max_db=float(dl["max_db"]))
        v = low(v); hv = low(hv) if hv is not None else None; dv = low(dv) if dv is not None else None
    vsend = v + hv if hv is not None else v
    if dv is not None: vsend = vsend + dv

    # ---- sends: plate + tempo-synced echo (the harmony and the doubles go into them too)
    rv, ec = V.get("reverb", {}), V.get("echo", {})
    plate = Pedalboard([Delay(delay_seconds=float(rv.get("predelay_ms", 30)) / 1000, feedback=0, mix=1.0),
                        Reverb(room_size=float(rv.get("room", .55)), damping=float(rv.get("damping", .55)), wet_level=1.0, dry_level=0.0, width=1.0),
                        HighpassFilter(float(rv.get("hp_hz", 200))), LowpassFilter(float(rv.get("lp_hz", 7000)))])(vsend.T.copy(), SR).T
    echo_s = M.note_seconds(ec.get("note", "1/8"), form)
    echo = Pedalboard([HighpassFilter(float(ec.get("hp_hz", 300))), LowpassFilter(float(ec.get("lp_hz", 5000))),
                       Delay(delay_seconds=echo_s, feedback=float(ec.get("feedback", .25)), mix=1.0)])(vsend.T.copy(), SR).T
    fx = (plate * 10 ** (float(rv.get("send_db", -16)) / 20) + echo * 10 ** (float(ec.get("send_db", -21)) / 20)).astype(np.float32)
    thrown = throws(work, V.get("throws"))
    if thrown:                                       # only these words, and only the lead: a longer, louder echo
        g = np.zeros(N)
        for t0, t1, _ in thrown: g[max(0, int(t0 * SR)):max(0, int(t1 * SR))] = 1
        w = v * uniform_filter1d(g, int(.02 * SR)).astype(np.float32)[:, None]
        fx = fx + Pedalboard([HighpassFilter(float(ec.get("hp_hz", 300))), LowpassFilter(float(ec.get("lp_hz", 5000))),
                              Delay(delay_seconds=M.note_seconds(ec.get("throw_note", "1/4"), form), feedback=float(ec.get("throw_feedback", .35)), mix=1.0)
                              ])(w.T.copy(), SR).T * np.float32(10 ** (float(ec.get("throw_db", -6)) / 20))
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
        total = sum(band.values()) + v + fx + (hv if hv is not None else 0) + (dv if dv is not None else 0)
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
            if dv is not None: dv = (dv * lift[:, None]).astype(np.float32)

    # ---- stems, mix, master
    out = C.sub(work, "mix", a.name); sd = C.sub(out, "stems (as mixed)")
    for old in sd.glob("*.wav"): old.unlink()
    stems = {**band, "09 Lead Vocal": v, "10 Vocal Reverb + Echo": fx}
    if hv is not None: stems["11 Vocal Harmony"] = hv
    if dv is not None: stems["12 Vocal Doubles"] = dv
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
    settings = {"lead": str(lead_p), "harmony": str(harm_p) if harm_p else None, "doubles": [str(p) for p in dbl_p] or None, "band": f"mix/{a.band}", "rig": rig_src,
                "overrides": a.set or [], "vocal": V, "echo_seconds": round(echo_s, 4)}
    rep = {"title": title, "mix": a.name, "master": ms, "pre_master_lufs": round(M.lufs(mix), 2), "sections_lufs": sec_l,
           "contrasts": M.contrasts(secs, sec_l), "section_energy": {s["name"]: s["energy"] for s in secs},
           "vocal_sections": vsec, "vocal_minus_band_db": vmb, "vocal_minus_band_octaves_db": vmb_oct,
           "ducked_for_words": ducked, "doubles": dbl_rep, "throws": [{"what": w, "t0": round(a_, 2), "t1": round(b_, 2)} for a_, b_, w in thrown], "front": {**FR, **front_rep}, "climax_rule": clim, "settings": settings}
    C.write_json(out / "loudness_report.json", rep)
    C.write_json(out / "vocal_settings.json", settings)

    print(f"master: {ms['lufs']} LUFS, true peak {ms['true_peak_dbtp']} dBTP, limiter peak reduction {ms['limiter_peak_reduction_db']} dB")
    for s in secs:
        if s["name"] in sec_l:
            print(f"  {s['name']:24s} {sec_l[s['name']]:6.1f} LUFS" + (f"  vocal-band {vmb[s['name']]:+.1f} dB (target {vsec[s['name']]['target_vocal_minus_band_db']:+.1f})" if s["name"] in vmb else ""))
    if dbl_rep: print(f"  doubles under the lead: {dbl_rep.get('db_under_lead')}")
    if thrown: print(f"  echo throws: {', '.join(w for _, _, w in thrown)}")
    print(f"  climax rule: {clim}")
    print(f"-> {out}")
    C.log(work, f"mix_vocal.py -> mix/{a.name}: lead {lead_p.name}, {ms['lufs']} LUFS, {ms['true_peak_dbtp']} dBTP; vocal-band {vmb}; overrides {a.set or []}")


if __name__ == "__main__":
    main()
