"""Band stems straight from the soundfont demo (no AI band render): each stem group = the sum of its parts'
demo stems. Use it to hear the arrangement through the real mix chain before spending time on AI renders,
or as the band itself when the AI render is not wanted.

    python scripts/band/stems_from_demo.py <work>

Reads  <work>/demo/stems/*.wav, score/tracks.json, song.json ("stems" groups)
Writes <work>/stems/NN <Stem>.wav (replacing what is there), <work>/stems/source.json
"""
from __future__ import annotations
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import common as C


def main(work: Path):
    spec = C.load_spec(work); tracks = C.load_tracks(work)["tracks"]
    demo = {re.sub(r"^\d+ ", "", p.stem): p for p in sorted((work / "demo" / "stems").glob("*.wav"))}
    if not demo: sys.exit("no demo stems: run scripts/score/render_demo.py first")
    out = C.sub(work, "stems")
    for old in out.glob("*.wav"): old.unlink()
    groups = C.stem_groups(spec, tracks)
    made = {}
    for g in groups:
        ys = [C.read_audio(demo[m])[0] for m in g["members"] if m in demo]
        if g.get("roles") == ["atmosphere"] and "Atmosphere" in demo:
            ys = [C.read_audio(demo["Atmosphere"])[0]]
        if not ys: continue
        n = max(len(y) for y in ys)
        y = sum(np.pad(v, ((0, n - len(v)), (0, 0))) for v in ys).astype(np.float32)
        C.write_audio(out / f"{g['name']}.wav", y, 48000)
        made[g["name"]] = g["members"] or ["Atmosphere"]
        print(f"{g['name']:24s} <- {', '.join(made[g['name']])}")
    C.write_json(out / "source.json", {"source": "demo", "groups": made})


if __name__ == "__main__":
    main(C.work_dir(sys.argv[1] if len(sys.argv) > 1 else None))
