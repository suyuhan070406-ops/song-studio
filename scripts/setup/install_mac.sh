#!/bin/bash
# song-studio: install everything the local pipeline needs on an Apple Silicon Mac.
#
#   bash scripts/setup/install_mac.sh            # install / update what is missing, then run the doctor
#   bash scripts/setup/install_mac.sh --no-seedvc --no-ace
#
# What it installs (all from the projects' own sources, nothing else):
#   - an audio-tools virtualenv (numpy, librosa, pedalboard, pyworld, mlx-whisper, tinysoundfont, ...)
#   - a Demucs virtualenv (stem separation)
#   - ACE-Step 1.5 (music generation; github.com/ace-step/ACE-Step-1.5), pinned to a tested commit
#   - Seed-VC (singing voice conversion; github.com/Plachtaa/seed-vc), pinned, plus a small patch so it runs on
#     Apple GPUs (scripts/setup/seed-vc-mac.patch). Only needed to give a vocal the user's OWN timbre.
#   - the GeneralUser GS soundfont (github.com/mrbumpy409/GeneralUser-GS) for the score demos
# and writes ~/.config/song-studio/config.json with where each one is.
#
# Model weights (several GB) download on first use, not here. Re-running is safe.
set -euo pipefail

SKILL="$(cd "$(dirname "$0")/../.." && pwd)"
TOOLS_VENV="${TOOLS_VENV:-$HOME/.venvs/song-studio}"
DEMUCS_VENV="${DEMUCS_VENV:-$HOME/.venvs/song-studio-demucs}"
ACE_DIR="${ACE_DIR:-$HOME/ACE-Step-1.5}"
SEEDVC_DIR="${SEEDVC_DIR:-$HOME/seed-vc}"
SF2="${SF2:-$HOME/.local/share/song-studio/GeneralUser-GS.sf2}"
WORK_ROOT="${WORK_ROOT:-$HOME/Music/song-studio}"
CONFIG="${SONG_STUDIO_CONFIG:-$HOME/.config/song-studio/config.json}"
ACE_COMMIT="ca1e85fe9430179831e6bc6be790c332190a3866"      # tested 2026-12
SEEDVC_COMMIT="51383efd921027683c89e5348211d93ff12ac2a8"   # tested 2026-12
DO_ACE=1; DO_SEEDVC=1
for a in "$@"; do
  case "$a" in
    --no-ace) DO_ACE=0 ;;
    --no-seedvc) DO_SEEDVC=0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done

say_step() { printf "\n== %s\n" "$1"; }
[ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] || { echo "This installer is for Apple Silicon Macs."; exit 1; }
command -v git >/dev/null || { echo "git is missing: run  xcode-select --install"; exit 1; }
if ! command -v uv >/dev/null; then
  echo "uv (Python installer) is missing. Install it from https://docs.astral.sh/uv/ , e.g.:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

say_step "audio tools -> $TOOLS_VENV"
[ -x "$TOOLS_VENV/bin/python" ] || uv venv --python 3.12 "$TOOLS_VENV"
uv pip install --python "$TOOLS_VENV/bin/python" -q \
  numpy scipy soundfile soxr librosa pedalboard pyloudnorm pyworld lameenc requests tinysoundfont mlx-whisper setuptools

say_step "Demucs -> $DEMUCS_VENV"
[ -x "$DEMUCS_VENV/bin/python" ] || uv venv --python 3.11 "$DEMUCS_VENV"
uv pip install --python "$DEMUCS_VENV/bin/python" -q demucs soundfile

if [ "$DO_ACE" = 1 ]; then
  say_step "ACE-Step 1.5 -> $ACE_DIR"
  [ -d "$ACE_DIR/.git" ] || git clone https://github.com/ace-step/ACE-Step-1.5 "$ACE_DIR"
  if [ "$(git -C "$ACE_DIR" rev-parse HEAD)" != "$ACE_COMMIT" ]; then
    git -C "$ACE_DIR" fetch -q origin && git -C "$ACE_DIR" checkout -q "$ACE_COMMIT" \
      || echo "  (could not check out the tested commit; using $(git -C "$ACE_DIR" rev-parse --short HEAD))"
  fi
  (cd "$ACE_DIR" && uv sync -q)
fi

if [ "$DO_SEEDVC" = 1 ]; then
  say_step "Seed-VC -> $SEEDVC_DIR"
  [ -d "$SEEDVC_DIR/.git" ] || git clone https://github.com/Plachtaa/seed-vc "$SEEDVC_DIR"
  if ! grep -q "voc_dev" "$SEEDVC_DIR/inference.py" 2>/dev/null; then
    git -C "$SEEDVC_DIR" checkout -q "$SEEDVC_COMMIT"
    git -C "$SEEDVC_DIR" apply "$SKILL/scripts/setup/seed-vc-mac.patch" && echo "  applied the Apple Silicon patch"
  fi
  [ -x "$SEEDVC_DIR/.venv/bin/python" ] || uv venv --python 3.10 "$SEEDVC_DIR/.venv"
  REQ="$SEEDVC_DIR/requirements-mac.txt"; [ -f "$REQ" ] || REQ="$SEEDVC_DIR/requirements.txt"
  uv pip install --python "$SEEDVC_DIR/.venv/bin/python" -q -r "$REQ"
  uv pip install --python "$SEEDVC_DIR/.venv/bin/python" -q resemblyzer   # speaker similarity in voice_report.json
fi

say_step "soundfont -> $SF2"
if [ ! -s "$SF2" ]; then
  mkdir -p "$(dirname "$SF2")"
  curl -fL --retry 3 -o "$SF2" "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2" \
    || echo "  download failed: get GeneralUser-GS.sf2 from github.com/mrbumpy409/GeneralUser-GS and put it at $SF2"
fi

say_step "config -> $CONFIG"
mkdir -p "$(dirname "$CONFIG")" "$WORK_ROOT"
if [ -f "$CONFIG" ]; then
  echo "  keeping the existing config (delete it to regenerate)"
else
  cat > "$CONFIG" <<EOF
{
 "py": "$TOOLS_VENV/bin/python",
 "demucs_py": "$DEMUCS_VENV/bin/python",
 "ace_dir": "$ACE_DIR",
 "ace_url": "http://127.0.0.1:8001",
 "seedvc_dir": "$SEEDVC_DIR",
 "soundfont": "$SF2",
 "work_root": "$WORK_ROOT"
}
EOF
fi

say_step "doctor"
"$TOOLS_VENV/bin/python" "$SKILL/scripts/setup/doctor.py" || true
