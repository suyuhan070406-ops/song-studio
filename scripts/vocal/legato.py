"""Sung-through syllables for the guide vocal (guide.py --legato): where the vowels of a spoken word are, and a line built so that
only the vowels are stretched.

Why: a guide that stretches each spoken word as a whole also stretches its closing consonants. A final s, v or t becomes 0.2-0.5 s
of near silence in the middle of a line that is written without a rest, and the AI singer copies the hole faithfully. The listener
hears a voice that keeps breaking off. Here the vowel is held until just before the next consonant, consonants keep a speaker's
length, two closures in a row become one, and one unbroken pitch line runs through the whole lyric line.

No dictionary is needed: a word with k written syllables has k vowels, and they are found from the sound alone."""
from __future__ import annotations
import numpy as np

FP = 5.0
CAP_MS = {"closure": 45, "hiss": 110, "burst": 60, "voiced": 80}      # the longest a consonant may last between two sung vowels


def ms(x: float) -> int:
    return max(1, int(round(x / FP)))


def frame_levels(voiced, sp, sr):
    """per 5 ms frame, dB: the whole level T, the vowel band M (both against the word's loudest frame), hiss H (3-5.6 kHz against T)"""
    hz = np.linspace(0, sr / 2, sp.shape[1])
    e = lambda a, b: 10 * np.log10(sp[:, (hz >= a) & (hz < b)].sum(1) + 1e-16)
    T, M, Hi = e(80, 5500), e(600, 3000), e(3000, 5600)
    return T - T.max(), M - M.max(), Hi - T


def vowels(voiced, sp, sr, k: int) -> list[tuple[int, int]]:
    """the k vowels of a spoken word as (first, last) frames. Dynamic programme over other / vowel / other / vowel ... : a vowel is voiced
    and strong, above all at 600-3000 Hz, whatever separates two vowels is weaker there, and a change of state prefers a change in the spectrum"""
    voiced = np.asarray(voiced, float); T, M, _ = frame_levels(voiced, sp, sr); n = len(voiced)
    M = .4 * M + .6 * T                                  # a short unstressed vowel is strong below 600 Hz only, a nasal is weak in both
    ls = np.log(sp[:, ::8] + 1e-12); ls -= ls.mean(1, keepdims=True); flux = np.zeros(n)
    if n > 6: flux[2:-2] = np.sqrt(((ls[4:] - ls[:-4]) ** 2).mean(1)); flux /= np.percentile(flux, 95) + 1e-9
    cv = np.r_[0, np.cumsum((1 - voiced) * 2.5 + np.clip(-9 - M, 0, None) / 5)]
    S_ = np.convolve(np.pad(M, 4, mode="edge"), np.ones(9) / 9, "valid")                      # a consonant between vowels is a dip in the vowel band
    dip = np.minimum(np.maximum.accumulate(S_), np.maximum.accumulate(S_[::-1])[::-1]) - S_
    co = np.r_[0, np.cumsum(np.clip(M + 11, 0, None) / 5 * voiced * np.clip(1 - dip / 6, .15, 1) + .02)]
    lo, usual = min(9, max(2, n // (3 * k))), max(8., .45 * n / k); st = ["o", "v"] * k + ["o"]
    best = np.full((len(st) + 1, n + 1), 1e9); back = np.zeros((len(st) + 1, n + 1), int); best[0, 0] = 0.
    for j, s in enumerate(st):
        inner = s == "o" and 0 < j < len(st) - 1
        for e in range(n + 1):
            d0 = lo if s == "v" else (2 if inner else 0)
            if e < d0: continue
            a = np.arange(0, e - d0 + 1); c = cv if s == "v" else co; q = best[j, a] + c[e] - c[a]
            if s == "v": q = q + 1.5 * np.log((e - a) / usual) ** 2
            if s == "v" and k > 1: q = q + 6. * (((a + e) / 2 - n * (j // 2 + .45) / k) / (n / k)) ** 2      # syllables are spread over the word
            i = int(np.argmin(q)); best[j + 1, e] = q[i] - (1.2 * flux[min(e, n - 1)] if 0 < e < n else 0); back[j + 1, e] = a[i]
    out, e = [], n
    for j in range(len(st), 0, -1):
        a = back[j, e]
        if st[j - 1] == "v": out.append((int(a), int(e)))
        e = a
    return out[::-1]


def hold(n_src: int, n_dst: int, lo=.2, hi=.6) -> np.ndarray:
    """frame positions for a vowel held longer: its middle takes the extra time, so the second half of "ay" or "oh" stays a glide"""
    if n_dst <= n_src: return np.linspace(0, n_src - 1, n_dst)
    u = np.linspace(0, 1, 2000); w = np.clip(np.minimum((u - lo) / .12 + 1, (hi - u) / .12 + 1), 0, 1)
    t = u * (n_src - 1) + np.cumsum(w) / w.sum() * (n_dst - n_src)
    return np.interp(np.arange(n_dst), t / t[-1] * (n_dst - 1), u * (n_src - 1))


def consonants(voiced, sp, sr, a: int, b: int, word_end: bool, before: str) -> list[tuple[str, int, int, int]]:
    """the stretch a..b between two vowels as (kind, first frame, last frame, sung length). before: what comes next: "vowel", "consonant" or "end".
    The release of a final t, k, p is dropped before another consonant, as in connected speech ("light you", not "light-uh you")"""
    if b - a < 1: return []
    T, _, H = frame_levels(voiced, sp, sr); v = np.asarray(voiced, bool)
    kind = np.where(T < -28, "closure", np.where(v, "voiced", np.where(H > -12, "hiss", "burst"))); runs = []; i = a
    while i < b:
        j = i
        while j < b and kind[j] == kind[i]: j += 1
        if j - i < 2 and runs: runs[-1][2] = j
        else: runs.append([str(kind[i]), i, j])
        i = j
    if word_end:
        cl = next((q for q, r in enumerate(runs) if r[0] == "closure"), None)
        if cl is not None and before != "end": runs = runs[:cl + 1] if before == "consonant" else runs[:cl + 2]
        while runs and runs[-1][0] == "closure" and before == "end": runs.pop()
    return [(k, x, y, min(y - x, ms(CAP_MS[k]))) for k, x, y in runs]


def sing_line(notes, spoken, rng, sr=48000, formant=1.0, breath_s=0.34, next_t=None, slide=1.0, straight=True, open_=0.5, relax=0.4):
    """one lyric line as one unbroken piece. notes: dicts with t, d, wd, midi, word, k_of (which syllable), k (syllables in the word), stressed.
    spoken: {word: (voiced, sp, ap)}. open_: the manner of the line, 0 = close, almost talking (a verse), 1 = open, sung out (a chorus):
    a close line is softer above 1 kHz, lies a little behind the beat, lets notes die away and line ends fall, without vibrato; an open one is
    held to the end, swells and blooms into a vibrato late in long notes. relax: how an open line gets its size, 0 = pushed (edge at 1.5-5 kHz, raised first
    resonance: carries, but soon sounds squeezed), 1 = a loose, low throat (full fundamental, open 1-2 kHz and air, no edge at 2-4 kHz). Returns (samples, start time in s, [vowel start per note])"""
    import pyworld as pw
    from scipy.ndimage import gaussian_filter1d
    n = len(notes); z = float(np.clip(open_, 0, 1)); rx = float(np.clip(relax, 0, 1)) * float(np.clip((z - .4) / .2, 0, 1)); push = rng.uniform(-.008, .008) + .022 * (1 - z) ** 2; T = np.array([x["t"] + push + rng.normal(0, .007 + .006 * (1 - z)) for x in notes]); T[0] = notes[0]["t"] + push
    end = notes[-1]["t"] + max(notes[-1]["d"], notes[-1]["wd"] * .94)
    breath_s *= 1 - .4 * z                                 # sung out: hold on, then a quick breath
    if next_t is not None and next_t - end < breath_s: end = max(T[-1] + min(.36, notes[-1]["wd"] - .04), next_t - breath_s)     # the singer has to breathe somewhere, but a short last word keeps its vowel
    end = T[-1] + max(min(.3, end - T[-1]), (end - T[-1]) * (1 - .16 * (1 - z)))                    # a close line lets go early
    pit = np.array([x["midi"] for x in notes], float); dur = np.array([(T[j + 1] if j + 1 < n else end) - T[j] for j in range(n)])
    top = int(np.argmax(pit + .8 * np.minimum(dur, 2))); part = []
    for j, x in enumerate(notes):                          # split every syllable: consonants before the vowel, the vowel, consonants after it
        v, sp, ap = spoken[x["word"]]; vw = x["vowels"]; q = x["k_of"]; a, b = vw[q]; lastsyl = q == x["k"] - 1
        on0 = 0 if q == 0 else None; nx = notes[j + 1] if j + 1 < n else None
        nxt = "end" if nx is None else ("vowel" if nx["k_of"] == 0 and nx["vowels"][0][0] <= 5 else "consonant")
        co = consonants(v, sp, sr, b, len(v), True, nxt) if lastsyl else []
        on = consonants(v, sp, sr, 0 if q == 0 else vw[q - 1][1], a, False, "vowel")
        if q == 0 and on and on[0][0] == "burst": on = [("closure", 0, 1, ms(42))] + on     # a t, k, p at the start of a word needs its silence
        if j and on and part[-1]["co"] and part[-1]["co"][-1][0] == "closure" and on[0][0] == "closure": part[-1]["co"].pop()
        part.append(dict(on=on, v=(a, b), co=co, src=(v, sp, ap)))
    size = lambda q: sum(c[3] for c in q)
    f0 = int(round((T[0] - size(part[0]["on"]) * FP / 1000 - .02) * 1000 / FP)); fr = lambda t: int(round(t * 1000 / FP)) - f0
    nf = fr(end) + ms(60); nb = part[0]["src"][1].shape[1]; SP = np.full((nf, nb), 1e-14); AP = np.ones((nf, nb)); VO = np.zeros(nf, bool); joint = set(); starts = []
    def put(at, s, p, v):
        at0 = max(0, at); m = max(0, min(len(s) - (at0 - at), nf - at0)); o = at0 - at; SP[at0:at0 + m] = s[o:o + m]; AP[at0:at0 + m] = p[o:o + m]; VO[at0:at0 + m] = v[o:o + m]
    for j, (x, y) in enumerate(zip(notes, part)):
        v, sp, ap = y["src"]; a, b = y["v"]; st = fr(T[j]); stop = fr(T[j + 1]) - size(part[j + 1]["on"]) if j + 1 < n else fr(end)
        if stop - st - size(y["co"]) < ms(95) and y["co"]:                                 # a crowded short note: the consonants give way, not the vowel
            g = max(.5, 1 - (ms(95) - (stop - st - size(y["co"]))) / size(y["co"])); y["co"] = [(*c[:3], max(2, int(c[3] * g))) for c in y["co"]]
        vl = max(ms(60), stop - st - size(y["co"])); d = abs(j - top) / max(1, n - 1)
        db = -3.2 * d * (1.1 - .5 * z) + .12 * (pit[j] - np.median(pit)) - ((2.4 - 1.6 * z) if j == n - 1 else 0) + (.8 if dur[j] > 1 else 0) - ((2.6 - 1.6 * z) if dur[j] < .6 and not x["stressed"] and j != top else 0)
        want = 10 ** (db / 20); pw_ = np.sqrt(np.sort(sp[a:b].sum(1))[-max(3, (b - a) // 2):].mean()); g0 = want / (pw_ + 1e-12)
        def take(pos):
            i = np.clip(np.floor(pos).astype(int), 0, len(sp) - 1); r = (pos - i)[:, None]; k = np.minimum(i + 1, len(sp) - 1)
            return np.exp((1 - r) * np.log(sp[i] + 1e-14) + r * np.log(sp[k] + 1e-14)) * g0 * g0, (1 - r) * ap[i] + r * ap[k], v[i].copy()
        s, p, _ = take(a + hold(b - a, vl)); lv = np.sqrt(s.sum(1)); s *= (np.clip(want / np.maximum(lv, want * .05), .5, 4) ** 1.6)[:, None]
        if vl > ms(300):                                   # a held vowel is never frozen
            w = gaussian_filter1d(rng.normal(0, 1, (vl, 7)), ms(110), axis=0); w /= w.std() + 1e-9; grid = np.linspace(0, 1, nb); pts = np.array([0, .02, .045, .08, .12, .17, .3]); u = np.linspace(0, 1, vl)
            s *= 10 ** (.11 * np.stack([np.interp(grid, pts, q) for q in w])) * (10 ** ((z * (1 - .4 * rx) * (.8 - 1.2 * np.clip(u / .25, 0, 1) + 2.4 * np.clip((u - .35) / .4, 0, 1) - 1.5 * np.clip((u - .88) / .12, 0, 1)) + (1 - z) * (1.2 - 5 * u ** 1.2)) / 20))[:, None] ** 2
        put(st, s, p, np.ones(vl, bool)); starts.append(st)
        for side, at in (("co", st + vl), ("on", st - size(y["on"]))):
            for kind, i, k, m in y[side]:
                if kind == "closure": put(at, np.full((m, nb), 1e-14), np.ones((m, nb)), np.zeros(m, bool))
                else:
                    s, p, q = take(np.linspace(i, max(i, k - 1), m)); lv = np.sqrt(s.sum(1)); lim = {"voiced": .75, "hiss": .3, "burst": .22}[kind] * want; s *= min(1.6, lim / max(lv.max(), 1e-9)) ** 2
                    if kind == "voiced": q[:] = True
                    else: q[:] = False; p[:] = 1.
                    put(at, s, p, q)
                joint |= {at, at + m}; at += m
    lg = np.log(SP); sm = lg.copy()
    for c in joint:                                        # voiced neighbours melt into each other over 30 ms
        if 9 <= c < nf - 9 and VO[c - 3:c + 3].all(): sm[c - 3:c + 3] = gaussian_filter1d(lg[c - 9:c + 9], 1.8, axis=0)[6:12]
    u = np.clip((np.arange(nf) - (fr(end) - ms(110))) / ms(130), 0, 1); SP = np.exp(sm) * (np.cos(np.pi / 2 * u) ** 2)[:, None] + 1e-14
    # the pitch: one line. People change the note inside the consonant, so the vowel starts on its pitch; a change of 1-2 semitones that takes 150 ms or
    # more is heard as a slide, and the same slide on every note is the plainest sign of a machine. So: quick, never twice alike, and one chosen word per open line slides.
    t = (np.arange(nf) + f0) * FP / 1000; c = np.full(nf, pit[0] * 100.); ups = [j for j in range(1, n) if pit[j] - pit[j - 1] >= 2 and dur[j] > .7 and notes[j]["stressed"]]
    chosen = max(ups, key=lambda j: pit[j] + dur[j]) if ups and rng.random() < .25 + .7 * z else -1
    for j in range(1, n):
        iv = pit[j] - pit[j - 1]; gap = size(part[j]["on"]) + size(part[j - 1]["co"])
        if j == chosen:                                    # most of the way in the consonant, the rest as an audible slide into the vowel
            dp = min(rng.uniform(1.0, 1.7) + .9 * z, .8 * abs(iv)); g = rng.uniform(.11, .17) * slide; k = np.clip((t - T[j] + .035) / (g + .035), 0, 1) ** .9
            c += (iv - dp) * 100 * (.5 - .5 * np.cos(np.pi * np.clip((t - T[j] + .09) / .09, 0, 1))) + dp * 100 * (.5 - .5 * np.cos(np.pi * k)); continue
        if gap > ms(30): g = (.09 + .006 * abs(iv)) * rng.uniform(.75, 1.3) * slide; at = T[j] + rng.uniform(-.006, .022)
        else: g = (.10 + .008 * abs(iv)) * rng.uniform(.8, 1.25) * slide; at = T[j] + rng.uniform(.022, .045)      # vowel to vowel: heard, so a little later and softer
        c += iv * 100 * (.5 - .5 * np.cos(np.pi * np.clip((t - at + g) / g, 0, 1) ** rng.uniform(.82, 1.2)))
        if iv >= 2 and z > .5 and dur[j] > .5: c += rng.uniform(8, 30) * np.clip((t - at + .02) / .05, 0, 1) * np.exp(-np.clip(t - at, 0, None) / .07)      # a little past the note, then back
    if rng.random() < .45 + .3 * z: c -= (rng.uniform(35, 75) + 60 * z * rng.random()) * (1 - np.clip((t - T[0] + .02) / rng.uniform(.06, .10), 0, 1)) ** 2       # a scoop into some lines, not all
    for j in range(n):
        u = np.clip((t - T[j]) / max(dur[j], .1), 0, 1); c += (1 - z) * rng.uniform(-4, 16) * (.5 - u) * np.clip((t - T[j]) / .05, 0, 1) * np.clip((T[j] + dur[j] - t) / .05, 0, 1)                    # speech leans down inside a syllable
        if dur[j] > 1.0 and (z > .55 or not straight):
            dep = (rng.uniform(19, 29) if straight else rng.uniform(22, 36)) * max(z, .5) * (1 if dur[j] > 1.4 else .55); w = gaussian_filter1d(rng.normal(0, 1, nf), 60); w /= w.std() + 1e-9
            ph = 2 * np.pi * np.cumsum(rng.uniform(5.0, 5.7) * (1 + .045 * w)) * FP / 1000; c += np.clip((t - T[j] - max(.42, .42 * dur[j])) / (.35 * dur[j]), 0, 1) * np.clip((T[j] + dur[j] - .03 - t) / .12, 0, 1) * dep * (1 + .18 * np.roll(w, 37)) * np.sin(ph)
    if rng.random() < .75 - .5 * z and dur[-1] > .5: c -= rng.uniform(60, 160) * (1 - .4 * z) * np.clip((t - end + .17) / .17, 0, 1) ** 1.8
    for sig, dep in ((35, 3.2), (230, 8. - 3 * z)): w = gaussian_filter1d(rng.normal(0, 1, nf), ms(sig)); c += dep * w / (w.std() + 1e-9)
    hz = 440 * 2 ** ((c / 100 - 69) / 12)
    if formant != 1.0: q = np.arange(nb) / formant; i = np.minimum(q.astype(int), nb - 2); r = np.minimum(q - i, 1); lg = np.log(SP); SP = np.exp(lg[:, i] * (1 - r) + lg[:, i + 1] * r)
    fq = np.arange(nb) * sr / 2 / (nb - 1); k1 = 1 + .085 * (1 - rx) * max(0., z - .3) / .7 * np.clip((1500 - fq) / 700, 0, 1) * np.clip((fq - 250) / 200, 0, 1)      # sung out and pushed: the first resonance rises
    q = np.arange(nb) / k1; i = np.minimum(q.astype(int), nb - 2); r = q - i; lg = np.log(SP); lg = lg[:, i] * (1 - r) + lg[:, i + 1] * r; pts = [0, 300, 700, 1500, 3000, 5000, 8000, 24000]
    db = (1 - z) ** 1.3 * np.interp(fq, pts, [1.5, 1.2, 0, -1.5, -3.3, -4.2, -4.2, -4]) + z ** 1.3 * ((1 - rx) * np.interp(fq, pts, [-1, -.5, .5, 2.2, 4.2, 2.4, 1, 0]) + rx * np.interp(fq, pts, [0, 0, .8, 2.2, .3, 1., 1.8, 1])); SP = np.exp(lg + np.where(VO[:, None], db[None] / 4.343, 0))
    if rx > 0: SP = SP * np.where(VO[:, None], 10 ** (.7 * rx * np.exp(-(np.log2(np.maximum(fq, 1)[None] / hz[:, None]) / .42) ** 2)), 1.)      # a loose throat: the fundamental stands out, on every pitch
    y = pw.synthesize(np.ascontiguousarray(np.where(VO, hz, 0.)), np.ascontiguousarray(SP), np.ascontiguousarray(np.clip(AP, 0, 1)), sr, FP)
    return y, f0 * FP / 1000, [round((s + f0) * FP / 1000, 3) for s in starts]
