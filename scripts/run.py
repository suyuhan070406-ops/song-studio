"""Run the pipeline's stages in order, under caffeinate, logging each one.

    python scripts/run.py <work>                         # everything that applies to this song
    python scripts/run.py <work> --from band --to band_mix
    python scripts/run.py <work> --only vocal_mix
    python scripts/run.py <work> --demo-band             # band stems from the soundfont demo (no AI band)
    python scripts/run.py <work> --bright-demo --ace-model base   # a brighter demo for the AI band to copy, full model
    python scripts/run.py <work> --seeds 4 --comp        # build the lead line by line from all takes (vocal/comp.py)
    python scripts/run.py <work> --list                  # the stages and what each runs

Stages that don't apply are skipped and say why: no melody means no vocal stages; no harmony sections means
no harmony; no user_voice in song.json means no own-timbre conversion. Each stage's output goes to
<work>/logs/<stage>.log, and a line with its time and status is appended to <work>/log.md.
A stage that fails stops the run; fix it and re-run with --from <that stage>. The scripts are resumable.
"""
from __future__ import annotations
import argparse, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

S = C.SCRIPTS


def has_vocal(spec): return any(s.get("melody") for s in spec.get("sections", []))
def has_harmony(spec): return has_vocal(spec) and any(s.get("harmony") for s in spec.get("sections", []))
def has_user_voice(spec): return bool(((spec.get("vocal") or {}).get("user_voice") or {}).get("consent"))
def ace_up():
    try:
        with urllib.request.urlopen(C.ACE_URL.rstrip("/") + "/health", timeout=3): return True
    except Exception: return False


def stages(work: Path, a) -> list[tuple[str, list[str] | None, str]]:
    """(name, command or None, reason when skipped)"""
    spec = C.load_spec(work)
    v, h, u = has_vocal(spec), has_harmony(spec), has_user_voice(spec)
    sung = "vocal/lead_comp.wav" if a.comp else "vocal/lead.wav"
    raw = "vocal/lead_user.wav" if u else sung
    lead = raw.replace(".wav", "_tuned.wav") if not a.no_tune else raw
    rig = work / "rig.json"
    layers = rig.exists() and bool(C.read_json(rig).get("score_layers"))
    seeds = ["--seeds", str(a.seeds)]
    out = [
        ("arrange", [S / "score/arrange.py", work], ""),
        ("demo", [S / "score/render_demo.py", work] + (["--bright"] if a.bright_demo else []), ""),
        ("band", None if a.demo_band else [S / "band/render_band.py", work, *seeds] + (["--model", a.ace_model] if a.ace_model else []),
         "--demo-band"),
        ("stems", [S / "band/stems_from_demo.py", work] if a.demo_band else [S / "band/separate.py", work], ""),
        ("band_layers", [S / "mix/score_layers.py", work] if layers else None, "no score_layers in rig.json"),
        ("band_mix", [S / "mix/master_band.py", work], ""),
        ("guide", [S / "vocal/guide.py", work] if v else None, "no melody in song.json"),
        ("sing", [S / "vocal/sing.py", work, *seeds] if v else None, "no melody in song.json"),
        ("comp", [S / "vocal/comp.py", work] if v and a.comp else None, "optional: --comp" if v else "no melody in song.json"),
        ("voice", [S / "vocal/convert_voice.py", work, "--source", sung] if v and u else None,
         "no vocal.user_voice with consent in song.json" if v else "no melody"),
        ("tune", [S / "vocal/tune.py", work, "--lead", raw] if v and not a.no_tune else None,
         "--no-tune" if v else "no melody in song.json"),
        ("harmony", [S / "vocal/harmony.py", work, "--lead", lead] if h else None, "no section has \"harmony\": true"),
        ("vocal_mix", [S / "mix/mix_vocal.py", work, "--lead", lead] + (["--harmony", "vocal/harmony.wav"] if h else ["--harmony", "none"])
         if v else None, "no melody in song.json"),
        ("checks", "checks", ""),
        ("package", [S / "release/package.py", work, "--version", a.version, "--mixes", *(["vocal"] if v else []), "instrumental"], ""),
    ]
    return [(n, [str(x) for x in c] if isinstance(c, list) else c, r) for n, c, r in out]


def checks(work: Path, spec) -> list[list[str]]:
    cmds = []
    if (work / "band" / "band_take.wav").exists():
        cmds.append([S / "check/chords.py", work, "--audio", work / "band" / "band_take.wav", "--label", "band_take"])
    for m in ("instrumental", "vocal"):
        if (work / "mix" / m).exists():
            cmds += [[S / "check/mud.py", work, "--mix", m], [S / "check/clarity.py", work, "--mix", m]]
    if has_vocal(spec) and (work / "mix" / "vocal").exists():
        cmds.append([S / "check/vocal_front.py", work, "--mix", "vocal"])
        master = next((p for p in (work / "mix" / "vocal").glob("*.wav") if "pre-master" not in p.name), None)
        if master:
            cmds.append([S / "check/intelligibility.py", work, "--mix", master, "--label", "vocal"])
    return [[str(x) for x in c] for c in cmds]


def run_one(work: Path, name: str, cmd: list[str]) -> bool:
    logs = C.sub(work, "logs")
    t0 = time.time()
    print(f"\n== {name}: {' '.join(Path(c).name if c.endswith('.py') else c for c in cmd[:1])} ...", flush=True)
    with open(logs / f"{name}.log", "a") as f:
        f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n"); f.flush()
        p = subprocess.Popen(["caffeinate", "-i", "-s", C.PY, *cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = []
        for line in p.stdout:
            f.write(line); tail = (tail + [line.rstrip()])[-12:]
            if not line.startswith(("  warnings.warn", "/")): print("   " + line.rstrip(), flush=True)
        ok = p.wait() == 0
    dt = time.time() - t0
    C.log(work, f"run.py {name}: {'ok' if ok else 'FAILED'} in {dt / 60:.1f} min (logs/{name}.log)")
    if not ok:
        print(f"!! {name} failed after {dt:.0f} s; last lines:\n   " + "\n   ".join(tail))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--from", dest="start"); ap.add_argument("--to", dest="end"); ap.add_argument("--only")
    ap.add_argument("--demo-band", action="store_true", help="band stems from the soundfont demo instead of the AI band")
    ap.add_argument("--seeds", type=int, default=2, help="takes per chunk for the band and the vocal (default 2)")
    ap.add_argument("--version", default=time.strftime("v%Y%m%d-%H%M"), help="release folder version label")
    ap.add_argument("--comp", action="store_true", help="comp the lead line by line from every vocal take (use with 4+ seeds)")
    ap.add_argument("--no-tune", action="store_true", help="skip the score-informed pitch correction of the lead")
    ap.add_argument("--bright-demo", action="store_true", help="render a drier, brighter demo: the AI band copies its tone")
    ap.add_argument("--ace-model", choices=["turbo", "base"], help="require the ACE-Step server to run this model for the band")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    work = C.work_dir(a.work)
    if not (work / "song.json").exists():
        sys.exit(f"{work}/song.json is missing: write it first (references/song-spec.md, templates/song.example.json)")
    st = stages(work, a)
    names = [n for n, _, _ in st]
    if a.list:
        for n, c, r in st:
            print(f"{n:10s} " + (" ".join(Path(x).name if x.endswith(".py") else x for x in c) if isinstance(c, list) else c or f"(skipped: {r})"))
        return
    lo = names.index(a.only or a.start) if (a.only or a.start) else 0
    hi = names.index(a.only or a.end) if (a.only or a.end) else len(names) - 1
    for n, c, r in st[lo:hi + 1]:
        if c is None:
            print(f"\n== {n}: skipped ({r})"); continue
        if n in ("band", "sing") and not ace_up():
            mdl = f" --model {a.ace_model}" if a.ace_model and n == "band" else ""
            sys.exit(f"\n{n} needs the ACE-Step server: start it with  python {S / 'band/ace_server.py'}{mdl}  "
                     f"(it runs in the background), then re-run with --from {n}")
        cmds = checks(work, C.load_spec(work)) if c == "checks" else [c]
        for k, cmd in enumerate(cmds):
            if not run_one(work, n if len(cmds) == 1 else f"{n}-{k + 1}", cmd):
                sys.exit(1)
    print("\ndone. Results:", work)


if __name__ == "__main__":
    main()
