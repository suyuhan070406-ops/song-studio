"""Sung guide vocal: every written syllable on its written pitch and beat, in a plain speaking voice made to sing.
The guide teaches the AI singer (scripts/vocal/sing.py) the words, the notes and the timing.

    python scripts/vocal/guide.py <work> [--by-word | --plain] [--manner auto] [--slide 1.0] [--vibrato] [--seed 7] [--voice NAME]
                                         [--formant 1.0] [--range T0,T1] [--out vocal/guide.wav]

Reads  <work>/score/tracks.json (the lead_vocal track), score/lyrics.json (stress, line starts and ends),
       score/form.json, song.json (vocal.tts_voice)
Writes <work>/vocal/guide.wav (song length, stereo, 48 kHz) and vocal/guide.json (what was done to each note,
       counts of each gesture, the largest timing shift, the share of notes that came out within 50 cents)

How: macOS `say` speaks each word. The WORLD vocoder (pyworld) splits it into pitch, spectral envelope (the
voice and the vowel) and aperiodicity (breath, consonants). The word is cut into its syllables at unvoiced
frames. For each syllable, the leading and trailing consonants keep their natural length and the vowel is
stretched to fill the written note; the pitch is REPLACED by the written note; WORLD resynthesises.

Why not pitch-shift the spoken syllable: the measured pitch of short TTS syllables is often an octave or a
fifth wrong, so a guide made by shifting "by written / measured" sang many notes several semitones off, and an AI
cover copies what the guide sings. Replacing the pitch outright puts every note exactly on pitch and on time.

Why the expressive layer (on by default; --plain turns it off): the AI singer re-sings the guide closely and
voice conversion keeps the pitch contour, so the phrasing of the final vocal IS the guide's phrasing. A guide
with one template for every note (same glide, same vibrato rate and depth, always at the same delay) is the
main "machine" feel left after the timbre is fixed. In one song, the finished lead's within-note pitch
movement measured almost the same as the guide's. So the expressive guide varies each note the way a singer
does, while keeping note centres within about 15 cents of the written pitch so the AI still learns the notes:
  vibrato   only on notes of 0.4 s or more; starts 0.18-0.45 s in and fades in; rate 4.9-6.2 Hz per note with
            a slow wobble; depth 15-35 cents, wider on long line-final and high notes, narrower on low ones;
            about 1 long note in 5 is sung straight or almost straight
  onsets    a scoop from below (40-110 cents over 50-140 ms) into line-first, stressed and some long notes;
            legato glides whose time grows with the interval; a small overshoot after upward leaps of 4+
            semitones
  endings   about half of the line-final notes fall off (40-140 cents over the last 90-200 ms)
  drift     a slow wander of a few cents; a little flat on the lowest notes, a little sharp on the highest
  timing    each line pushes or drags by up to 30 ms, each syllable by about 12 ms more, never more than 45 ms
            from the score (sing.py's note gate keeps 0.12 s before and 0.35 s after each written note)
  dynamics  a loudness arc per line (up toward its highest note, softer at the end); long notes swell
  breaths   a short, quiet, band-passed inhale before lines that follow a rest of 0.6 s or more
Deterministic for a given --seed.
"""
from __future__ import annotations
import argparse, re, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings; warnings.filterwarnings("ignore", message="pkg_resources")
import numpy as np
import common as C
import vocal_lib as V
import legato as LG

SR = 48000
FP = 5.0                                    # WORLD frame period, ms
TTS_RATE = 140                              # words per minute: slow enough for clear consonants
SAY_AS = {"i": "eye", "a": "uh"}            # one-letter words: TTS reads them as letter names otherwise

# macOS voices that are effects, not speech: WORLD cannot get a usable vowel out of them
NOVELTY = {"Albert", "Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Wobble", "Good News", "Jester",
           "Organ", "Superstar", "Trinoids", "Whisper", "Zarvox"}

# expressive knobs (why: see the docstring)
VIB_MIN_NOTE, VIB_DELAY, VIB_RATE, VIB_DEPTH = 0.40, (0.18, 0.45), (4.9, 6.2), (15.0, 35.0)
STRAIGHT_SHARE = 0.20
SCOOP_CENTS, SCOOP_MS = (40.0, 110.0), (50.0, 140.0)
FALL_SHARE, FALL_CENTS, FALL_MS = 0.5, (40.0, 140.0), (90.0, 200.0)
LINE_PUSH_MS, SYL_JITTER_MS, MAX_SHIFT_MS = 30.0, 12.0, 45.0
# how open each kind of section is sung (0 = close, almost talking; 1 = sung out); a section's "manner" in song.json wins
MANNER = {"verse": .08, "intro": .05, "pre-chorus": .45, "prechorus": .45, "chorus": .9, "hook": .9, "bridge": .55, "outro": .1, "coda": .1}
BREATH_GAP, BREATH_DB = 0.6, -30.0
# plain template (the --plain guide): one glide and one vibrato for every note
PLAIN_GLIDE_S, PLAIN_VIB_DELAY, PLAIN_VIB_HZ, PLAIN_VIB_CENTS = 0.07, 0.28, 5.5, 22.0


def pick_voice(spec: dict) -> str:
    """song.json vocal.tts_voice, else the first en_US speaking voice listed by `say -v '?'`"""
    v = (spec.get("vocal") or {}).get("tts_voice")
    if v:
        return v
    listing = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    for line in listing.splitlines():
        m = re.match(r"^(.+?)\s+([a-z]{2}_[A-Z]{2})\s+#", line)
        if m and m.group(2) == "en_US" and m.group(1).split(" (")[0].strip() not in NOVELTY:
            return m.group(1).strip()
    sys.exit("no en_US voice found by `say -v '?'`: install one (System Settings > Accessibility > Spoken Content) "
             "or set song.json vocal.tts_voice")


def tts(text: str, voice: str) -> np.ndarray:
    import librosa
    with tempfile.NamedTemporaryFile(suffix=".aiff") as f:
        subprocess.run(["say", "-v", voice, "-r", str(TTS_RATE), "-o", f.name, text], check=True)
        y, _ = librosa.load(f.name, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=35)
    return y.astype(np.float64)


def stretch_idx(n_src: int, n_dst: int, head: int, tail: int) -> np.ndarray:
    """frame map, n_dst long: the first `head` frames (onset consonant) and the last `tail` frames (closing
    consonant) 1:1, the frames between (the vowel) stretched or squeezed to fill the rest"""
    head = max(0, min(head, n_src - 1, n_dst - 1))
    tail = max(0, min(tail, n_src - 1 - head, n_dst - 1 - head))
    mid = max(1, n_dst - head - tail)
    return np.concatenate([np.arange(head), np.linspace(head, n_src - 1 - tail, mid),
                           np.arange(n_src - tail, n_src)])[:n_dst]


def breath(dur: float, rng) -> np.ndarray:
    """a quiet inhale: pinkish noise through a band-pass, rise-and-fall envelope"""
    from scipy.signal import butter, sosfilt
    m = int(dur * SR); x = rng.standard_normal(m)
    x = np.cumsum(x) * 0.02 + x * 0.6
    c = rng.uniform(900, 1600)
    x = sosfilt(butter(2, [c * 0.55, c * 1.9], "bandpass", fs=SR, output="sos"), x)
    env = np.sin(np.linspace(0, np.pi, m)) ** 1.5 * np.linspace(0.7, 1.0, m)
    return x * env / (np.abs(x).max() + 1e-9)


def syllable_cuts(voiced: np.ndarray, k: int) -> list[int]:
    """split a word's frames into k syllables: even cuts, each snapped to the nearest unvoiced frame (a consonant)
    within 60 ms, kept strictly increasing with at least 4 frames per syllable"""
    nfr = len(voiced); cuts = [0]
    for j in range(1, k):
        c = int(round(j * nfr / k)); win = np.arange(max(1, c - 12), min(nfr - 1, c + 12)); unv = win[~voiced[win]]
        cuts.append(int(unv[np.argmin(np.abs(unv - c))]) if len(unv) else c)
    cuts.append(nfr)
    if nfr < 4 * k:
        return [int(round(j * nfr / k)) for j in range(k + 1)]
    for j in range(1, k):
        cuts[j] = int(np.clip(cuts[j], cuts[j - 1] + 4, nfr - 4 * (k - j)))
    return cuts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--plain", action="store_true", help="one template for every note (no expressive layer)")
    ap.add_argument("--by-word", action="store_true", help="the older way: every word sung by itself, its closing consonants stretched along")
    ap.add_argument("--vibrato", action="store_true", help="sung-through guide: a fuller vibrato late in long notes (default: almost straight)")
    ap.add_argument("--slide", type=float, default=1.0, help="sung-through guide: length of the slides between notes (0.7 crisp, 1.4 lazy)")
    ap.add_argument("--manner", default="auto", help="sung-through guide: 0 = close, almost talking .. 1 = open, sung out. auto = by section role (verse close, chorus open)")
    ap.add_argument("--relax", type=float, default=.4, help="open lines: 0 = pushed, edgy (easily sounds squeezed) .. 1 = loose and full")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--voice", help="macOS voice name (default: song.json vocal.tts_voice, else the first en_US voice)")
    ap.add_argument("--formant", type=float, default=1.0, help="<1 lowers the formants (e.g. a female TTS voice for a male part)")
    ap.add_argument("--range", help="T0,T1: render only words starting in this time range (seconds), for tests")
    ap.add_argument("--out", default="vocal/guide.wav", help="output, relative to the work folder")
    a = ap.parse_args()
    import librosa, pyworld as pw
    from pedalboard import Pedalboard, HighpassFilter, Compressor, Reverb, PeakFilter

    work = C.work_dir(a.work)
    spec = C.load_spec(work)
    voice = a.voice or pick_voice(spec)
    rng = np.random.default_rng(a.seed)
    rng_t = np.random.default_rng(a.seed + 1)            # breath noise: own stream, so notes do not depend on it
    expressive = not a.plain
    rng_range = [float(v) for v in a.range.split(",")] if a.range else None
    notes = V.lead_notes(work)
    if not notes:
        sys.exit("no lead_vocal notes in score/tracks.json")
    n = len(notes)
    on = np.array([x["t"] for x in notes]); off = np.array([x["t"] + x["d"] for x in notes])
    gap_before = np.r_[9.9, on[1:] - off[:-1]]
    first = np.array([x["first"] for x in notes]); last = np.array([x["last"] for x in notes])
    stressed = np.array([x["stressed"] for x in notes])
    pitch = np.array([x["midi"] for x in notes], float)
    p_lo, p_hi, p_mid = np.percentile(pitch, 20), np.percentile(pitch, 90), np.median(pitch)

    # timing: one push / drag per line plus a small per-syllable jitter, capped
    phrase = np.cumsum(first) - 1
    shift = np.zeros(n)
    amp = np.ones(n)
    if expressive:
        push = {p: rng.uniform(-LINE_PUSH_MS, LINE_PUSH_MS) / 1000 for p in sorted(set(phrase))}
        shift = np.array([np.clip(push[phrase[i]] + rng.normal(0, SYL_JITTER_MS / 1000),
                                  -MAX_SHIFT_MS / 1000, MAX_SHIFT_MS / 1000) for i in range(n)])
        for p in sorted(set(phrase)):                     # loudness arc: peak at the line's highest note, end softer
            idx = np.where(phrase == p)[0]; top = idx[np.argmax(pitch[idx])]; base = rng.uniform(0.88, 1.02)
            for i in idx:
                dd = abs(i - top) / max(1, len(idx) - 1)
                amp[i] = base * (1.0 - 0.18 * dd) * (1 + 0.06 * (pitch[i] - p_mid) / 12)
            amp[idx[-1]] *= 0.9

    N = int(V.song_length_s(work) * SR)
    out = np.zeros(N); breaths = np.zeros(N)
    prev_hz, prev_end = None, -1.0
    report, cache, dropped = [], {}, 0
    through = expressive and not a.by_word
    for word, wnotes in V.words_of(notes):
        if rng_range and not (rng_range[0] <= wnotes[0]["t"] < rng_range[1]):
            continue
        say = SAY_AS.get(word, word)
        if say not in cache:
            y = tts(say, voice)
            f0, t = pw.harvest(y, SR, f0_floor=60, f0_ceil=500, frame_period=FP)
            sp = pw.cheaptrick(y, f0, t, SR); apr = pw.d4c(y, f0, t, SR)
            if a.formant != 1.0:                         # scale the envelope along frequency: formants move by FORMANT
                kk = np.arange(sp.shape[1]); src = np.clip(kk / a.formant, 0, sp.shape[1] - 1)
                sp = np.stack([np.interp(src, kk, row) for row in sp])
            cache[say] = (f0 > 0, sp, apr)
        voiced, sp, apr = cache[say]
        if through:                                      # only note where the vowels are; the lines are sung below
            vw = LG.vowels(voiced, sp, SR, len(wnotes))
            for q, note in enumerate(wnotes): note.update(word=say, k_of=q, k=len(wnotes), vowels=vw)
            continue
        cuts = syllable_cuts(voiced, len(wnotes))
        for (fa, fb), note in zip(zip(cuts[:-1], cuts[1:]), wnotes):
            i = note["i"]; p = note["midi"]
            if fb - fa < 2:
                dropped += 1; continue
            seg_v = voiced[fa:fb]
            onset = min(int(np.argmax(seg_v)) if seg_v.any() else 0, int(90 / FP))
            last_v = len(seg_v) - 1 - int(np.argmax(seg_v[::-1])) if seg_v.any() else len(seg_v) - 1
            note_len = max(0.12, min(note["d"], note["wd"] * 0.94))
            n_note = int(note_len * 1000 / FP)
            coda = min(len(seg_v) - 1 - last_v, int(120 / FP), int(0.4 * n_note)) if note is wnotes[-1] else 0
            n_dst = onset + n_note
            idx = stretch_idx(fb - fa, n_dst, onset, coda)
            i0 = np.floor(idx).astype(int); fr = idx - i0; i1 = np.minimum(i0 + 1, fb - fa - 1)
            S, A = sp[fa:fb], apr[fa:fb]
            sp_s = np.exp((1 - fr)[:, None] * np.log(S[i0] + 1e-12) + fr[:, None] * np.log(S[i1] + 1e-12))
            ap_s = (1 - fr)[:, None] * A[i0] + fr[:, None] * A[i1]
            v_s = seg_v[np.round(idx).astype(int)].copy()
            v_s[onset:n_dst - coda] = True                # the vowel is voiced from the onset to the closing consonant
            if coda == 0:                                 # no closing consonant: let the last 40 ms follow the TTS
                j = max(onset, n_dst - int(40 / FP))
                v_s[j:] = seg_v[np.round(idx[j:]).astype(int)]
            hz = float(librosa.midi_to_hz(p))
            tt = np.arange(n_dst) * FP / 1000 - onset * FP / 1000      # seconds from the note start
            start_s = note["t"] + shift[i] - onset * FP / 1000         # the consonant lands just before the beat
            cents = np.zeros(n_dst); kinds = []
            legato = prev_hz is not None and start_s - prev_end < 0.12
            g = 1200 * np.log2(prev_hz / hz) if legato else 0.0
            if not expressive:
                if legato:
                    k = (tt >= 0) & (tt < PLAIN_GLIDE_S)
                    cents[k] = g * (1 - tt[k] / PLAIN_GLIDE_S) ** 2; cents[tt < 0] = g; kinds.append("glide")
                cents += np.clip((tt - PLAIN_VIB_DELAY) / 0.25, 0, 1) * PLAIN_VIB_CENTS * np.sin(2 * np.pi * PLAIN_VIB_HZ * np.maximum(tt, 0))
                if note_len >= PLAIN_VIB_DELAY + 0.1: kinds.append("vibrato")
            else:
                if legato:                                # glide from the previous note; its time grows with the interval
                    gt = min(0.14, 0.04 + 0.012 * abs(g) / 100)
                    k = (tt >= 0) & (tt < gt); cents[k] = g * (0.5 + 0.5 * np.cos(np.pi * tt[k] / gt)); cents[tt < 0] = g
                    if abs(g) > 50: kinds.append("glide")
                    if g <= -400:                         # upward leap of 4+ semitones: small overshoot, settles in ~80 ms
                        o = rng.uniform(15, 35); k2 = (tt >= gt) & (tt < gt + 0.08)
                        cents[k2] += o * np.cos(0.5 * np.pi * (tt[k2] - gt) / 0.08); kinds.append("overshoot")
                big_glide = legato and abs(g) > 250
                r1, r2, r3 = rng.random(), rng.random(), rng.random()
                if not big_glide and (first[i] or (stressed[i] and note_len >= 0.25 and r1 < 0.7)
                                      or (note_len >= 0.5 and r2 < 0.45) or (note_len >= 0.3 and r3 < 0.15)):
                    sc = rng.uniform(*SCOOP_CENTS); st = rng.uniform(*SCOOP_MS) / 1000      # scoop up from below
                    k = (tt >= 0) & (tt < st); cents[k] -= sc * (1 - tt[k] / st) ** 2; cents[tt < 0] -= sc
                    kinds.append("scoop")
                if note_len >= VIB_MIN_NOTE:
                    straight = rng.random() < STRAIGHT_SHARE
                    dep = rng.uniform(*VIB_DEPTH) * (0.25 if straight else 1.0)
                    if last[i] and note_len >= 1.0: dep += 12
                    if p >= p_hi: dep += 6
                    if p <= p_lo: dep = max(5.0, dep - 7)
                    delay = rng.uniform(*VIB_DELAY); rate = rng.uniform(*VIB_RATE)
                    fade = np.clip((tt - delay) / rng.uniform(0.25, 0.5), 0, 1)
                    rate_t = rate + 0.3 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * tt + rng.uniform(0, 6.28))
                    phase = 2 * np.pi * np.cumsum(rate_t) * FP / 1000
                    cents += fade * dep * np.sin(phase) * (1 + 0.08 * np.sin(2 * np.pi * 1.1 * tt))
                    kinds.append("straight" if straight else "vibrato")
                if last[i] and note_len >= 0.3 and rng.random() < FALL_SHARE:
                    fl = rng.uniform(*FALL_CENTS); fd = rng.uniform(*FALL_MS) / 1000; t_end = tt[-1]
                    k = tt > t_end - fd; cents[k] -= fl * ((tt[k] - (t_end - fd)) / fd) ** 2; kinds.append("fall")
                cents += sum(a_ * np.sin(2 * np.pi * f_ * tt + rng.uniform(0, 6.28)) for a_, f_ in ((3.0, 0.3), (2.0, 0.7), (1.5, 1.6)))
                cents += -4.0 if p <= p_lo else 5.0 if p >= p_hi else 0.0
            f0_s = np.where(v_s, hz * 2 ** (cents / 1200), 0.0)
            z = pw.synthesize(np.ascontiguousarray(f0_s), np.ascontiguousarray(sp_s), np.ascontiguousarray(ap_s), SR, FP)
            fn = int(.012 * SR); z[:fn] *= np.linspace(0, 1, fn); z[-fn:] *= np.linspace(1, 0, fn)
            if expressive and note_len >= 0.8:            # a long note swells a little toward its middle
                u = np.linspace(0, 1, len(z)); z *= 0.92 + 0.12 * np.sin(np.pi * u) ** 1.5
            # check: the pitch that came out, middle 60% of the note (WORLD's own estimator on this note alone)
            f0m, tm = pw.dio(z, SR, f0_floor=60, f0_ceil=1100, frame_period=FP); f0m = pw.stonemask(z, f0m, tm, SR)
            w = (tm - onset * FP / 1000 > 0.2 * note_len) & (tm - onset * FP / 1000 < 0.8 * note_len) & (f0m > 0)
            err = float(1200 * np.log2(np.median(f0m[w]) / hz)) if w.sum() >= 3 else None
            k0 = int(start_s * SR); k1 = min(N, k0 + len(z))
            if k0 >= 0: out[k0:k1] += z[:k1 - k0] * (note["vel"] / 100) * amp[i]
            if expressive and first[i] and gap_before[i] >= BREATH_GAP:     # an inhale before the line
                bd = rng_t.uniform(0.22, 0.38); bs = int((start_s - 0.04 - bd) * SR)
                if bs > 0:
                    br = breath(bd, rng_t); breaths[bs:bs + len(br)] += br; kinds.append("breath")
            prev_hz, prev_end = hz, note["t"] + shift[i] + note_len
            report.append({"syl": note["syl"], "beat": note["beat"], "midi": p, "shift_ms": round(1000 * shift[i], 1),
                           "cents_error": None if err is None else round(err, 1), "kinds": kinds})

    if through:
        form = C.load_form(work); asked = {q["name"]: q["manner"] for q in spec.get("sections", []) if "manner" in q}; nth = Counter(); ways = []
        for q in form.sections:                            # later choruses open a little more than the first
            role = str(q.get("role") or q["name"]).lower(); key = next((k for k in MANNER if k in role), None); nth[key] += 1
            ways.append((q["start_s"], q["name"], float(asked.get(q["name"], min(1., MANNER.get(key, .4) + (.05 * (nth[key] - 1) if key == "chorus" else 0))) if a.manner == "auto" else a.manner)))
        manner_at = lambda t_: next((w for s_, _, w in reversed(ways) if t_ >= s_ - .3), .4)
        print("manner:", ", ".join(f"{nm} {w:.2f}" for _, nm, w in ways))
        sung = [x for x in notes if "word" in x]; lines = []
        for x in sung: lines.append([x]) if x["first"] or not lines else lines[-1].append(x)
        for li, ln in enumerate(lines):
            nxt = lines[li + 1][0]["t"] if li + 1 < len(lines) else None
            y, t0, starts = LG.sing_line(ln, cache, rng, SR, next_t=nxt, slide=a.slide, straight=not a.vibrato, open_=manner_at(ln[0]["t"]), relax=a.relax)
            k0 = max(0, int(t0 * SR)); y = y[max(0, -int(t0 * SR)):]; k1 = min(N, k0 + len(y)); out[k0:k1] += y[:k1 - k0]
            f0m, tm = pw.dio(y, SR, f0_floor=60, f0_ceil=1100, frame_period=FP); f0m = pw.stonemask(y, f0m, tm, SR); tm = tm + k0 / SR
            for j, x in enumerate(ln):
                e = ln[j + 1]["t"] if j + 1 < len(ln) else x["t"] + x["d"]; w = (tm > x["t"] + .35 * (e - x["t"])) & (tm < x["t"] + .8 * (e - x["t"])) & (f0m > 0)
                err = float(1200 * np.log2(np.median(f0m[w]) / librosa.midi_to_hz(x["midi"]))) if w.sum() >= 3 else None
                moved = j > 0 and x["midi"] != ln[j - 1]["midi"]
                report.append({"syl": x["syl"], "beat": x["beat"], "midi": x["midi"], "shift_ms": round(1000 * (starts[j] - x["t"]), 1),
                               "cents_error": None if err is None else round(err, 1), "kinds": (["slide"] if moved else []) + (["scoop"] if j == 0 else [])})
            end = k1 / SR - .06
            if nxt and .25 < nxt - end < 6:              # an inhale before the next line
                bd = min(.34, nxt - end - .06); br = breath(bd, rng_t); bs = int((nxt - bd - .12) * SR); breaths[bs:bs + len(br)] += br
    out = Pedalboard([HighpassFilter(110), PeakFilter(3000, 2.5, 1.0), Compressor(-22, 3, 5, 120),
                      Reverb(.2, .6, .08, .95)])(out.astype(np.float32)[None, :], SR)[0]
    out = out / (np.abs(out).max() + 1e-9) * .5
    out = out + (breaths * 0.5 * 10 ** (BREATH_DB / 20)).astype(np.float32)
    dst = work / a.out
    C.write_audio(dst, np.stack([out, out], 1).astype(np.float32), SR)
    errs = [r["cents_error"] for r in report if r["cents_error"] is not None]
    cnt = Counter(k for r in report for k in r["kinds"])
    if expressive:
        pushes = {p: round(1000 * float(np.mean(shift[phrase == p])), 1) for p in sorted(set(phrase))} if not through else {}
        cnt["line_push"] = sum(v > 0 for v in pushes.values()); cnt["line_drag"] = sum(v < 0 for v in pushes.values())
    summary = {"mode": "plain" if a.plain else "sung-through" if through else "expressive", "voice": voice, "seed": a.seed, "notes": len(report),
               "notes_dropped": dropped, "gestures": dict(sorted(cnt.items())),
               "max_shift_ms": round(max((abs(r["shift_ms"]) for r in report), default=0.0), 1),
               "notes_measured": len(errs),
               "within_50_cents": round(float(np.mean(np.abs(errs) < 50)), 3) if errs else None,
               "median_abs_cents": round(float(np.median(np.abs(errs))), 1) if errs else None}
    C.write_json(dst.with_suffix(".json"), {**summary, "notes_detail": report})
    print(f"{summary['mode']} guide ({voice}): {len(report)} notes -> {dst.relative_to(work)}")
    print(f"  within 50 cents: {summary['within_50_cents']:.0%} of {len(errs)} measured, median |error| "
          f"{summary['median_abs_cents']} c; max timing shift {summary['max_shift_ms']} ms; dropped {dropped}")
    print("  gestures:", ", ".join(f"{k} {v}" for k, v in summary["gestures"].items()))


if __name__ == "__main__":
    main()
