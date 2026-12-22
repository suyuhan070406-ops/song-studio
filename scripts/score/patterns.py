"""Part patterns: what each kind of part plays in one bar, for any meter.

Every pattern is  fn(bar: Bar, opts: dict) -> list of (beat_offset_in_bar, dur_beats, midi, velocity).
`Bar` carries the meter grid, the chord, the velocity for this bar and the voicing memory of the part.
The list of styles per role is STYLES (also documented in references/song-spec.md).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import theory as T

# General MIDI drum notes
K, SN, SS, HHC, HHP, HHO, RIDE, BELL, CRASH, CRASH2 = 36, 38, 37, 42, 44, 46, 51, 53, 49, 57
FT, LT, MT, HT = 41, 43, 47, 50


@dataclass
class Meter:
    bpb: int                    # beats per bar (in the meter's beat unit)
    unit: int                   # 4 = quarter-note beats, 8 = eighth-note beats

    @property
    def compound(self) -> bool:            # 6/8, 9/8, 12/8: pulses are dotted quarters (3 eighths)
        return self.unit == 8 and self.bpb % 3 == 0 and self.bpb > 3

    @property
    def pulses(self) -> list[float]:       # felt beats inside a bar, in beats
        return [float(p) for p in range(0, self.bpb, 3)] if self.compound else [float(p) for p in range(self.bpb)]

    @property
    def sub(self) -> float:                # the "eighth-note" grid step, in beats
        return 1.0 if self.unit == 8 else 0.5

    @property
    def grid(self) -> list[float]:
        n = int(round(self.bpb / self.sub))
        return [k * self.sub for k in range(n)]

    @property
    def strong(self) -> list[float]:       # pulses that carry the kick / bass / chord hits
        p = self.pulses
        if len(p) == 4: return [p[0], p[2]]
        if len(p) == 5: return [p[0], p[3]]
        if len(p) == 6: return [p[0], p[3]]
        return [p[0]]

    @property
    def backbeats(self) -> list[float]:    # snare pulses
        p = self.pulses
        if len(p) == 1: return []
        if len(p) == 2: return [p[1]]
        if len(p) == 3: return [p[1], p[2]]        # rock waltz: snare on 2 and 3, the 2 lighter
        if len(p) == 5: return [p[2], p[4]]
        return [x for i, x in enumerate(p) if i % 2 == 1]


@dataclass
class Bar:
    meter: Meter
    chord: dict | None              # theory.parse_chord result (None = no chord)
    vel: int
    index: int                      # bar index inside the section block (0-based)
    count: int                      # bars in the block
    memory: dict = field(default_factory=dict)   # per-part state (previous voicing)

    @property
    def last(self) -> bool: return self.index == self.count - 1
    @property
    def length(self) -> float: return float(self.meter.bpb)


def _v(v, d=0): return int(max(1, min(127, v + d)))


# ------------------------------------------------------------------ drums
def _fill(b: Bar, beats: float) -> list:
    """16th-note fill over the last `beats` beats: snare -> high/mid/low/floor toms, crescendo"""
    step = b.meter.sub / 2
    n = int(round(beats / step)); seq = [SN, SN, HT, HT, MT, MT, LT, LT, FT, FT, SN, FT, SN, SN, FT, SN]
    seq = (seq * 4)[-n:] if n > len(seq) else seq[-n:]
    t0 = b.length - beats
    out = [(t0 + k * step, step, p, _v(b.vel - 14 + int(22 * k / max(1, n - 1)))) for k, p in enumerate(seq)]
    out.append((b.length - step, step, K, _v(b.vel - 8)))
    return out


def drums(style: str):
    def fn(b: Bar, o: dict) -> list:
        m, v, out = b.meter, b.vel, []
        fill_beats = 3.0 if m.compound else (1.0 if m.bpb <= 3 else 2.0)
        do_fill = o.get("fill_last", style in ("rim", "groove", "driving", "half", "ride", "toms")) and b.last and b.count > 1
        cut = b.length - fill_beats if do_fill else b.length
        def hit(t, p, vv, d=None):
            if t < cut - 1e-6 or p == K and t == 0: out.append((t, d or m.sub / 2, p, _v(vv)))
        if style == "hats":
            for t in m.pulses: hit(t, HHC, v - 10 - (0 if t == 0 else 6))
            if b.index % 2 == 0: hit(0, K, v - 6)
        elif style == "rim":
            for i, t in enumerate(m.grid): hit(t, HHC, v - 16 - (8 if i % 2 else 0))
            for t in m.strong[:1]: hit(t, K, v - 4)
            for t in m.backbeats: hit(t, SS, v - 4)
        elif style in ("groove", "driving"):
            for i, t in enumerate(m.grid):
                if style == "driving": hit(t, RIDE if i % 2 == 0 else HHC, v - 8 - (8 if i % 2 else 0))
                else: hit(t, HHC if i < len(m.grid) - 1 else HHO, v - 14 - (8 if i % 2 else 0))
            for t in (m.pulses if style == "driving" else m.strong): hit(t, K, v - (0 if t == 0 else 6))
            if style == "groove" and len(m.pulses) == 4: hit(2.5 if m.unit == 4 else 5, K, v - 14)
            for t in m.backbeats: hit(t, SN, v - (12 if len(m.pulses) == 3 and t == m.backbeats[0] else 0))
            if m.sub == 0.5 and m.backbeats: hit(m.backbeats[-1] - 0.25, SN, v - 50)        # ghost note
        elif style == "half":
            for t in m.pulses: hit(t, HHC, v - 16)
            hit(0, K, v - 4)
            mid = m.pulses[len(m.pulses) // 2] if len(m.pulses) > 1 else None
            if mid is not None: hit(mid, SN, v - 4)
        elif style == "ride":
            for i, t in enumerate(m.grid): hit(t, BELL if i == 0 else RIDE, v - 10 - (10 if i % 2 else 0))
            hit(0, K, v - 4)
            for t in m.backbeats: hit(t, SN, v - 8)
        elif style == "toms":
            for i, t in enumerate(m.grid): hit(t, FT if i % 3 == 0 else LT, v - (10 if i % 2 else 0))
            hit(0, K, v)
        elif style == "build":                     # snare roll, crescendo over the whole block
            step = m.sub / 2; n = int(round(b.length / step))
            for k in range(n):
                frac = (b.index * n + k) / max(1, b.count * n - 1)
                out.append((k * step, step, SN, _v(45 + 75 * frac)))
            hit(0, K, v)
        elif style != "none":
            raise ValueError(f"drums: unknown style {style!r}")
        if do_fill and style not in ("none", "build"):
            out += _fill(b, fill_beats)
        ce = o.get("crash_every", 0)
        cf = o.get("crash_first", style in ("groove", "driving") and b.vel >= 90)
        if (b.index == 0 and cf) or (ce and b.index % ce == 0 and b.index):
            out += [(0.0, 1.5, CRASH, _v(v + 8)), (0.0, m.sub / 2, K, _v(v))]
        return out
    return fn


# ------------------------------------------------------------------ bass
def bass(style: str):
    def fn(b: Bar, o: dict) -> list:
        if not b.chord or style == "none": return []
        m, v = b.meter, b.vel
        r = T.bass_note(b.chord, *(o.get("range", (31, 43))))
        if style == "hold": return [(0.0, b.length - 0.05, r, v)]
        if style == "roots": return [(t, (m.strong + [b.length])[i + 1] - t - 0.05, r, _v(v - (0 if i == 0 else 6))) for i, t in enumerate(m.strong)]
        if style == "pulse": return [(t, (m.pulses[1] - m.pulses[0] if len(m.pulses) > 1 else b.length) * .85, r, _v(v - (0 if i == 0 else 6))) for i, t in enumerate(m.pulses)]
        if style == "eighths": return [(t, m.sub * .85, r, _v(v + (8 if i == 0 else 0) - (6 if i % 2 else 0))) for i, t in enumerate(m.grid)]
        if style == "root_fifth":
            return [(t, (m.pulses[1] - m.pulses[0] if len(m.pulses) > 1 else b.length) * .85, r + (7 if i % 2 else 0), _v(v - (6 if i % 2 else 0))) for i, t in enumerate(m.pulses)]
        raise ValueError(f"bass: unknown style {style!r}")
    return fn


# ------------------------------------------------------------------ guitars
def clean_guitar(style: str):
    def fn(b: Bar, o: dict) -> list:
        if not b.chord or style == "none": return []
        m, v = b.meter, b.vel
        g = T.guitar_grip(b.chord); oc = 12 * o.get("octave", 0); g = [p + oc for p in g]
        if style == "arpeggio":
            order = [g[0], g[2], g[3], g[-1], g[3], g[2], g[1], g[3]] if len(g) >= 5 else (g + g[-2:0:-1]) * 2
            return [(t, m.sub * 1.8, order[i % len(order)], _v(v - (6 if i % 2 else 0))) for i, t in enumerate(m.grid)]
        if style == "slow_arpeggio":
            ps = [g[0], g[2], g[-1]]
            return [(t, b.length - t, ps[i % 3], _v(v - 4 * i)) for i, t in enumerate(m.pulses[:3])]
        if style == "strum":
            out = []
            for i, t in enumerate(m.grid):
                down = i % 2 == 0
                if not down and i % 4 == 1: continue                     # D . D U style feel
                ps = g if down else g[2:]
                for k, p in enumerate(ps if down else reversed(ps)):
                    out.append((t + 0.012 * k, m.sub * 1.6, p, _v(v - (0 if down else 12) - (4 if t not in m.strong else 0))))
            return out
        if style == "hold":
            return [(0.012 * k, b.length - 0.05, p, v) for k, p in enumerate(g)]
        raise ValueError(f"guitar: unknown style {style!r}")
    return fn


def dist_guitar(style: str):
    """side: 'L' plays the low part of the grip, 'R' the high part a hair late (two takes = a wall)"""
    def fn(b: Bar, o: dict) -> list:
        if not b.chord or style == "none": return []
        m, v, side = b.meter, b.vel, o.get("side", "")
        g = T.guitar_grip(b.chord)
        ps = g[:4] if side in ("", "L") else g[-4:]
        lag, dv = (0.03, -4) if side == "R" else (0.0, 0)
        out = []
        if style == "wall":
            hits = m.strong + [x for x in m.pulses if x not in m.strong][-1:]
            hits = sorted(set(hits))
            for j, t in enumerate(hits):
                d = (hits + [b.length])[j + 1] - t - 0.05
                for p in ps: out.append((t + lag, d, p, _v(v + dv - (0 if j == 0 else 8) + (6 if b.index % 4 == 0 and j == 0 else 0))))
        elif style == "chug":
            r = T.power_chord(b.chord)[:2]
            for i, t in enumerate(m.grid):
                for p in r: out.append((t + lag, m.sub * .6, p + (12 if side == "R" else 0), _v(v + dv - (8 if i % 2 else 0))))
        elif style == "hold":
            for p in ps: out.append((lag, b.length - 0.05, p, _v(v + dv)))
        elif style == "power":
            for t in m.pulses:
                for p in T.power_chord(b.chord): out.append((t + lag, (m.pulses[1] - m.pulses[0] if len(m.pulses) > 1 else b.length) * .9, p + (12 if side == "R" else 0), _v(v + dv)))
        else:
            raise ValueError(f"dist_guitar: unknown style {style!r}")
        return out
    return fn


# ------------------------------------------------------------------ keys, pads, strings
def keys(style: str, lo=52, hi=69):
    def fn(b: Bar, o: dict) -> list:
        if not b.chord or style == "none": return []
        m, v = b.meter, b.vel
        oc = 12 * o.get("octave", 0)
        voi = T.close_voicing(b.chord, lo + oc, hi + oc, b.memory.get("prev"))
        b.memory["prev"] = voi
        if style in ("pad", "swell", "hold"):
            vv = v
            if style == "swell": vv = _v(int(v * (0.55 + 0.45 * (b.index + 1) / b.count)))
            return [(0.0, b.length - 0.05, p, vv) for p in voi]
        if style == "block": return [(t, (m.pulses[1] - m.pulses[0] if len(m.pulses) > 1 else b.length) * .9, p, _v(v - (0 if i == 0 else 6))) for i, t in enumerate(m.pulses) for p in voi]
        if style == "comp":
            offs = [t + m.sub for t in m.pulses if t + m.sub < b.length][:2]
            return [(t, m.sub * 1.8, p, _v(v - 4 * i)) for i, t in enumerate(offs) for p in voi]
        if style == "arpeggio":
            seq = voi + voi[-2:0:-1]
            return [(t, m.sub * 1.9, seq[i % len(seq)], _v(v - (5 if i % 2 else 0))) for i, t in enumerate(m.grid)]
        if style == "low":
            r = T.bass_note(b.chord, 40, 51)
            return [(0.0, b.length - 0.05, r, v), (0.0, b.length - 0.05, r + 12, v)]
        if style == "pulse":
            return [(t, m.sub * .8, p, _v(v - (6 if i % 2 else 0))) for i, t in enumerate(m.grid) for p in voi]
        if style == "line":                        # the top voice only, half-bar notes: a slow counter-melody
            top = voi[-1]
            half = b.length / 2
            nxt = max(voi[:-1]) if len(voi) > 1 else top
            return [(0.0, half - 0.05, top, v), (half, half - 0.05, nxt, _v(v - 6))]
        raise ValueError(f"keys/pad/strings: unknown style {style!r}")
    return fn


STYLES = {
    "drums": ["none", "hats", "rim", "groove", "driving", "half", "ride", "toms", "build"],
    "bass": ["none", "hold", "roots", "pulse", "eighths", "root_fifth"],
    "clean_guitar": ["none", "arpeggio", "slow_arpeggio", "strum", "hold"],
    "acoustic_guitar": ["none", "arpeggio", "slow_arpeggio", "strum", "hold"],
    "dist_guitar": ["none", "wall", "chug", "hold", "power"],
    "keys": ["none", "pad", "block", "comp", "arpeggio", "low", "pulse", "line"],
    "pad": ["none", "pad", "swell", "pulse", "line"],
    "strings": ["none", "pad", "swell", "pulse", "line"],
}


def pattern(role: str, style: str):
    if role not in STYLES:
        raise ValueError(f"role {role!r} has no patterns (lead parts take explicit notes in the section's \"lines\")")
    if style not in STYLES[role]:
        raise ValueError(f"{role}: style {style!r} not one of {STYLES[role]}")
    if role == "drums": return drums(style)
    if role == "bass": return bass(style)
    if role in ("clean_guitar", "acoustic_guitar"): return clean_guitar(style)
    if role == "dist_guitar": return dist_guitar(style)
    if role == "keys": return keys(style)
    if role == "pad": return keys(style, 55, 72)
    if role == "strings": return keys(style, 60, 79)
    raise ValueError(role)
