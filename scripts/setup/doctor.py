"""Check that everything the pipeline needs is installed and reachable; print what to fix.

    python scripts/setup/doctor.py          # exit 0 = ready for the full pipeline

Each line says OK / MISSING / OPTIONAL and, when something is wrong, the command that fixes it.
"""
from __future__ import annotations
import json, platform, shutil, subprocess, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C

rows, bad = [], 0


def row(status, what, detail=""):
    global bad
    rows.append((status, what, detail))
    if status == "MISSING": bad += 1


def py_has(py, mods):
    code = "import importlib,sys\nmiss=[m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]\nprint(','.join(miss))"
    try:
        r = subprocess.run([py, "-c", code, *mods], capture_output=True, text=True, timeout=120)
        return r.stdout.strip().split(",") if r.stdout.strip() else []
    except Exception as e:
        return [f"(cannot run {py}: {e})"]


fix = "bash scripts/setup/install_mac.sh"
row("OK" if platform.system() == "Darwin" and platform.machine() == "arm64" else "MISSING", "Apple Silicon Mac",
    "" if platform.machine() == "arm64" else "the pipeline is tested on Apple Silicon only")

miss = py_has(C.PY, ["numpy", "scipy", "soundfile", "soxr", "librosa", "pedalboard", "pyloudnorm", "pyworld",
                     "lameenc", "tinysoundfont", "mlx_whisper"])
row("OK" if not miss else "MISSING", f"audio tools ({C.PY})", f"missing {miss}: {fix}" if miss else "")

miss = py_has(C.DEMUCS_PY, ["demucs"])
row("OK" if not miss else "MISSING", f"Demucs ({C.DEMUCS_PY})", f"{fix}" if miss else "")

ace = Path(C.ACE_DIR)
row("OK" if (ace / "pyproject.toml").exists() else "MISSING", f"ACE-Step 1.5 ({ace})", "" if (ace / "pyproject.toml").exists() else fix)
try:
    with urllib.request.urlopen(C.ACE_URL.rstrip("/") + "/health", timeout=3) as r:
        row("OK", f"ACE-Step server ({C.ACE_URL})", "running")
except Exception:
    row("OPTIONAL", f"ACE-Step server ({C.ACE_URL})", "not running; start it when needed: python scripts/band/ace_server.py")

sv = Path(C.SEEDVC_DIR)
if (sv / "inference.py").exists():
    patched = "voc_dev" in (sv / "inference.py").read_text(errors="ignore")   # the Apple Silicon vocoder fix
    venv = (sv / ".venv" / "bin" / "python").exists()
    row("OK" if patched and venv else "MISSING", f"Seed-VC ({sv})",
        "" if patched and venv else ("Apple Silicon patch not applied: " if not patched else "no .venv: ") + fix)
else:
    row("OPTIONAL", "Seed-VC (only for the user's own timbre)", fix)

sf2 = Path(C.SOUNDFONT)
row("OK" if sf2.exists() and sf2.stat().st_size > 1_000_000 else "MISSING", f"soundfont ({sf2})", "" if sf2.exists() else fix)

try:
    voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=20).stdout
    en = [l.split()[0] for l in voices.splitlines() if "en_US" in l]
    row("OK" if en else "MISSING", "macOS voices (guide vocal)", f"{len(en)} en_US voices" if en else
        "no en_US voice: System Settings > Accessibility > Spoken Content > System voice > Manage Voices")
except Exception:
    row("MISSING", "macOS 'say'", "the guide vocal needs macOS text-to-speech")

row("OK" if shutil.which("xmllint") else "OPTIONAL", "xmllint (DAW project validation)", "" if shutil.which("xmllint") else "comes with Xcode command line tools")
free = shutil.disk_usage(Path.home()).free / 1e9
row("OK" if free > 30 else "MISSING", "free disk space", f"{free:.0f} GB (models ~15 GB, one song's work folder 2-10 GB)")
row("OK", "work folders", str(C.WORK_ROOT))

w = max(len(r[1]) for r in rows)
for s, what, d in rows:
    print(f"{s:8s} {what:{w}s}  {d}")
print("\nready" if not bad else f"\n{bad} thing(s) to fix")
sys.exit(1 if bad else 0)
