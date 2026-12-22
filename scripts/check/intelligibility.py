"""How many lyric words can be heard in a MIX (voice + band), per sung section, against the vocal alone.

    python scripts/check/intelligibility.py <work> --mix MIX.wav [--vocal VOCAL.wav] [--label NAME]
                                                   [--by section|chunk] [--offset S]

Reads  the mix and the vocal (default vocal/lead_user.wav if it exists, else vocal/lead.wav), both on the song
       clock (0 s = bar 1; --offset S if the mix starts S seconds later), <work>/score/lyrics.json, tracks.json,
       form.json
Writes <work>/reports/intelligibility_<label>.json (label default: the mix file's name) and prints a table

For each sung section (or each vocal chunk with --by chunk), Whisper transcribes the mix and the vocal alone:
  recall    share of the written words heard (bag of words)
  on_time   share of the heard words (matched in order to the written ones) that start within 0.5 s of their
            written note
  drop      vocal recall - mix recall. If the band buries the words, the mix number falls well below the vocal
            number (flagged "buried" at 15 points or more). If both are low, the singing itself is unclear: fix
            the vocal, not the mix.

Why per section: Whisper over a whole song falls into loops and invents words over long instrumental
stretches; short windows that hold only sung lines (plus a little air) avoid that. Previous text is never
fed back in (condition_on_previous_text off) for the same reason.
"""
from __future__ import annotations
import argparse, difflib, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vocal"))
import numpy as np
import common as C
import vocal_lib as V

BURIED = 0.15


def units(work: Path, by: str) -> list[dict]:
    """[{"name", "t0", "t1"}] windows that hold the sung lines"""
    if by == "chunk":
        return [{"name": c["name"] + " (" + " + ".join(c["sections"]) + ")", "t0": c["t0"], "t1": c["t1"]}
                for c in V.chunk_plan(work)]
    out = []
    for s in V.load_lyrics(work)["sections"]:
        if s.get("lines"):
            out.append({"name": s["name"], "t0": max(0.0, min(l["start_s"] for l in s["lines"]) - 0.3),
                        "t1": max(l["end_s"] for l in s["lines"]) + 0.6})
    return out


def hear(path: Path, t0: float, t1: float, offset: float, written: list[tuple[str, float]]) -> dict:
    y = V.load_mono(path, 16000, t0 + offset, t1 + offset)
    text, heard = V.whisper(y)
    heard = [(w, t + t0) for w, t in heard]
    sm = difflib.SequenceMatcher(a=[w for w, _ in heard], b=[w for w, _ in written], autojunk=False)
    dts = [heard[i + k][1] - written[j + k][1] for i, j, n in sm.get_matching_blocks() for k in range(n)
           if len(heard[i + k][0]) > 2]
    return {"recall": round(V.bag_recall([w for w, _ in written], [w for w, _ in heard]), 3),
            "on_time": round(float(np.mean(np.abs(dts) < 0.5)), 3) if dts else 0.0, "heard": text[:300]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--mix", required=True, help="the mix (path, or relative to the work folder)")
    ap.add_argument("--vocal", help="the vocal alone (default vocal/lead_user.wav, else vocal/lead.wav)")
    ap.add_argument("--label", help="report name (default: the mix file's name)")
    ap.add_argument("--by", choices=["section", "chunk"], default="section")
    ap.add_argument("--offset", type=float, default=0.0, help="seconds the mix and vocal start after the song clock")
    a = ap.parse_args()
    work = C.work_dir(a.work)
    find = lambda p: Path(p).expanduser() if Path(p).expanduser().is_absolute() else work / p
    mix = find(a.mix)
    voc = find(a.vocal) if a.vocal else next((work / "vocal" / f for f in ("lead_user.wav", "lead.wav")
                                               if (work / "vocal" / f).exists()), None)
    if not mix.exists(): sys.exit(f"no mix at {mix}")
    if voc is None or not voc.exists(): sys.exit("no vocal: give --vocal")
    label = a.label or mix.stem
    label = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)
    notes = V.lead_notes(work)
    rows, tot = [], {"words": 0, "mix": 0.0, "vocal": 0.0}
    print(f"{'section':24s} {'words':>5s} {'mix':>6s} {'vocal':>6s} {'drop':>6s}  on time (mix/vocal)")
    for u in units(work, a.by):
        written = V.chunk_words(notes, u["t0"], u["t1"])
        if not written:
            continue
        m = hear(mix, u["t0"], u["t1"], a.offset, written); v = hear(voc, u["t0"], u["t1"], a.offset, written)
        drop = round(v["recall"] - m["recall"], 3)
        row = {**u, "words": len(written), "mix": m, "vocal": v, "drop": drop, "buried": drop >= BURIED}
        rows.append(row)
        tot["words"] += len(written); tot["mix"] += m["recall"] * len(written); tot["vocal"] += v["recall"] * len(written)
        print(f"{u['name'][:24]:24s} {len(written):5d} {m['recall']:6.0%} {v['recall']:6.0%} {drop:+6.0%}  "
              f"{m['on_time']:.0%}/{v['on_time']:.0%}{'  BURIED' if row['buried'] else ''}", flush=True)
    n = max(1, tot["words"])
    total = {"words": tot["words"], "mix": round(tot["mix"] / n, 3), "vocal": round(tot["vocal"] / n, 3)}
    total["drop"] = round(total["vocal"] - total["mix"], 3)
    out = work / "reports" / f"intelligibility_{label}.json"
    C.write_json(out, {"mix": str(mix.name), "vocal": str(voc.name), "by": a.by, "total": total, "units": rows})
    print(f"{'TOTAL':24s} {total['words']:5d} {total['mix']:6.0%} {total['vocal']:6.0%} {total['drop']:+6.0%}")
    print("->", out.relative_to(work))


if __name__ == "__main__":
    main()
