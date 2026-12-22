"""Music theory helpers: note names, chord symbols, voicings for each kind of part.

Chord symbols: root [A-G] with optional # or b, then a quality and extensions, then an optional /bass.
Understood: "" m dim aug + sus2 sus4 sus 5 6 m6 7 maj7 M7 m7 m7b5 dim7 mmaj7 9 maj9 m9 add9 madd9 11 m11 13 maj13
7sus4 6/9, plus alterations b5 #5 b9 #9 #11 b13 13 (e.g. "G7#9", "Cmaj7#11", "Bb13", "C#m7b5", "C/G", "D/F#").
"N.C." (or "-") means no chord: parts that follow chords rest for that bar.
"""
from __future__ import annotations
import re

PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


def pc_of(name: str) -> int:
    """'F#' -> 6, 'Eb' -> 3, 'Cb' -> 11"""
    p = PC[name[0].upper()]
    for ch in name[1:]:
        p += 1 if ch == "#" else -1 if ch == "b" else 0
    return p % 12


def note_to_midi(n: str) -> int:
    """'F#4' -> 66, 'Bb2' -> 46, 'C-1' -> 0 (C4 = 60)"""
    m = re.fullmatch(r"([A-Ga-g])([#b]*)(-?\d+)", n.strip())
    if not m:
        raise ValueError(f"not a note name: {n!r} (use e.g. F#4, Bb3)")
    return 12 * (int(m.group(3)) + 1) + pc_of(m.group(1).upper() + m.group(2))


def midi_to_name(m: int, flats: bool = False) -> str:
    return (FLAT_NAMES if flats else SHARP_NAMES)[m % 12] + str(m // 12 - 1)


# quality -> intervals (semitones above the root)
_QUAL = [  # longest first
    ("maj13", [0, 4, 7, 11, 14, 21]), ("maj9", [0, 4, 7, 11, 14]), ("maj7", [0, 4, 7, 11]), ("M7", [0, 4, 7, 11]),
    ("mmaj7", [0, 3, 7, 11]), ("m7b5", [0, 3, 6, 10]), ("dim7", [0, 3, 6, 9]), ("madd9", [0, 3, 7, 14]),
    ("m13", [0, 3, 7, 10, 14, 21]), ("m11", [0, 3, 7, 10, 14, 17]), ("m9", [0, 3, 7, 10, 14]), ("m7", [0, 3, 7, 10]),
    ("m6", [0, 3, 7, 9]), ("7sus4", [0, 5, 7, 10]), ("6/9", [0, 4, 7, 9, 14]), ("add9", [0, 4, 7, 14]),
    ("sus2", [0, 2, 7]), ("sus4", [0, 5, 7]), ("sus", [0, 5, 7]), ("dim", [0, 3, 6]), ("aug", [0, 4, 8]),
    ("13", [0, 4, 7, 10, 14, 21]), ("11", [0, 7, 10, 14, 17]), ("9", [0, 4, 7, 10, 14]), ("7", [0, 4, 7, 10]),
    ("6", [0, 4, 7, 9]), ("5", [0, 7]), ("ø", [0, 3, 6, 10]), ("+", [0, 4, 8]), ("m", [0, 3, 7]), ("", [0, 4, 7]),
]
_ALT = {"b5": (7, 6), "#5": (7, 8), "b9": (None, 13), "#9": (None, 15), "#11": (None, 18), "b13": (None, 20),
        "13": (None, 21), "11": (None, 17), "9": (None, 14)}


def parse_chord(sym: str) -> dict | None:
    """'F#m7b5/E' -> {"symbol", "root", "bass", "intervals", "pcs"}; None for no chord ('N.C.', '-', '')"""
    s = sym.strip()
    if s in ("", "-", "N.C.", "NC", "n.c."):
        return None
    bass = None
    if "/" in s and not s.endswith("6/9"):
        s, b = s.rsplit("/", 1)
        bass = pc_of(b)
    m = re.fullmatch(r"([A-G])([#b]?)(.*)", s)
    if not m:
        raise ValueError(f"not a chord symbol: {sym!r}")
    root = pc_of(m.group(1) + m.group(2))
    rest = m.group(3)
    for q, iv in _QUAL:
        if rest.startswith(q):
            ivs, rest = list(iv), rest[len(q):]
            break
    rest = rest.replace("(", "").replace(")", "").replace(",", "")
    while rest:
        for a in sorted(_ALT, key=len, reverse=True):
            if rest.startswith(a):
                old, new = _ALT[a]
                if old is not None and old in ivs:
                    ivs.remove(old)
                if new not in ivs:
                    ivs.append(new)
                rest = rest[len(a):]
                break
        else:
            raise ValueError(f"chord {sym!r}: don't understand {rest!r}")
    ivs = sorted(set(ivs))
    return {"symbol": sym.strip(), "root": root, "bass": root if bass is None else bass,
            "intervals": ivs, "pcs": sorted({(root + i) % 12 for i in ivs} | ({bass} if bass is not None else set()))}


def _nearest(pc: int, target: int) -> int:
    """the MIDI note with pitch class pc closest to target"""
    base = target - ((target - pc) % 12)
    return base if target - base <= 6 else base + 12


def bass_note(ch: dict, lo: int = 31, hi: int = 43) -> int:
    """the chord's bass note (slash bass if given) placed in [lo, hi] (default G1..G2)"""
    n = lo + ((ch["bass"] - lo) % 12)
    return n if n <= hi else n - 12


def close_voicing(ch: dict, lo: int = 52, hi: int = 69, prev: list[int] | None = None, max_notes: int = 4) -> list[int]:
    """3-4 chord tones (no doubled root, the 5th dropped first when there are too many) between lo and hi,
    voice-led from prev when given (smallest total movement)"""
    ivs = [i % 12 for i in ch["intervals"]]
    order = [0] + [i for i in ivs if i in (3, 4)] + [i for i in ivs if i in (10, 11, 9)] + \
            [i for i in ivs if i in (1, 2, 5, 6, 8)] + [i for i in ivs if i == 7]
    seen, tones = set(), []
    for i in order:
        if i not in seen:
            seen.add(i); tones.append((ch["root"] + i) % 12)
    tones = tones[:max_notes]
    cands = []
    for inv in range(len(tones)):
        pcs = tones[inv:] + tones[:inv]
        start = _nearest(pcs[0], lo + 3)
        if start < lo: start += 12
        v, cur = [], start
        for p in pcs:
            while cur % 12 != p: cur += 1
            v.append(cur); cur += 1
        while v[-1] > hi and v[0] - 12 >= lo - 2: v = [x - 12 for x in v]
        cands.append(v)
    if prev:
        c0 = sum(prev) / len(prev)
        return min(cands, key=lambda v: sum(min(abs(a - b) for b in prev) for a in v) + 0.1 * abs(sum(v) / len(v) - c0))
    mid = (lo + hi) / 2
    return min(cands, key=lambda v: abs(sum(v) / len(v) - mid))


def guitar_grip(ch: dict) -> list[int]:
    """a 5-6 note open-position-like guitar voicing: low root (E2..D#3), 5th, octave, 3rd, 7th/9th on top"""
    r = 40 + ((ch["bass"] - 40) % 12)              # E2..D#3
    if r > 47: r -= 12 if r - 12 >= 40 else 0
    ivs = ch["intervals"]
    third = next((i for i in ivs if i in (3, 4, 2, 5)), 7)
    seventh = next((i for i in ivs if i in (10, 11, 9)), None)
    ext = next((i for i in ivs if i > 12), None)
    root = r if ch["bass"] == ch["root"] else _nearest(ch["root"], r + 7)
    notes = [r, root + 7 if root == r else root, root + 12, root + 12 + third]
    top = [root + 12 + (seventh if seventh is not None else 7)]
    if ext is not None: top.append(root + ext + 12 if root + ext + 12 <= 79 else root + ext)
    elif seventh is not None: top.append(root + 24)
    out = sorted(set(n for n in notes + top if 40 <= n <= 81))
    return out


def power_chord(ch: dict, low: int = 40) -> list[int]:
    r = low + ((ch["bass"] - low) % 12)
    return [r, r + 7, r + 12]


def chord_tone_above(p: int, ch: dict | None, steps=(3, 4, 5)) -> int:
    """a chord tone 3-5 semitones above p (the first that fits), else a minor third above"""
    if ch:
        for k in steps:
            if (p + k) % 12 in ch["pcs"]: return p + k
    return p + steps[0]


def is_chord_tone(p: int, ch: dict | None) -> bool:
    return bool(ch) and p % 12 in ch["pcs"]
