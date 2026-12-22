"""Start the ACE-Step 1.5 API server (from common.ACE_DIR) with its native-MLX DiT turned OFF, so diffusion runs
in PyTorch on MPS. Port and host come from common.ACE_URL.

    python scripts/band/ace_server.py            # start it in the background (if not already up), wait until it answers
    python scripts/band/ace_server.py --check    # only report whether it answers
    python scripts/band/ace_server.py --stop     # stop the server THIS script started (its pid file); never any other

Reads  nothing from a work folder. Writes ~/.cache/song-studio/ace_server.log and ace_server.pid.

Why the MLX path is turned off: on Apple Silicon, ACE-Step uses an MLX DiT by default, and on that path
cover_noise_strength is ignored: every cover starts from pure noise, so the model only gets a coarse outline of
the source and drops its chords (in one long song, most bars were no longer heard as written). The PyTorch
path starts the cover from the source audio's own latents plus noise (cover_noise_strength = how close to the
source), which keeps the harmony and the timing. It is slower, but correct. The ACE-Step install itself is not
modified: the MLX initialiser is replaced in memory only, in the server process.

The server is shared: if something already answers on the port, this script uses it and does not start another.
Loading takes a few minutes the first time (model weights); the script polls /health until it answers.
"""
from __future__ import annotations
import sys

# ---------------------------------------------------------------- inner mode: runs inside ACE-Step's own venv
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--inner":
    from acestep.core.generation.handler import mlx_dit_init as M

    def _mlx_off(self, compile_model=False):
        self.mlx_decoder = None; self.use_mlx_dit = False; self.mlx_dit_compiled = False
        print("[song-studio] MLX DiT disabled: PyTorch diffusion (cover_noise_strength honoured)", flush=True)
        return False

    M.MlxDitInitMixin._init_mlx_dit = _mlx_off
    sys.argv = [sys.argv[0]] + sys.argv[2:]          # the rest (--host, --port) goes to ACE-Step's own parser
    from acestep.api_server import main
    sys.exit(main())

# ---------------------------------------------------------------- launcher mode: any python with common.py
import argparse, os, shutil, signal, subprocess, time
from pathlib import Path
from urllib.parse import urlparse
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import ace_client as A

STATE = Path.home() / ".cache" / "song-studio"
LOG, PID = STATE / "ace_server.log", STATE / "ace_server.pid"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def _our_pid() -> int | None:
    try:
        pid = int(PID.read_text().split()[0])
    except Exception:
        return None
    return pid if _alive(pid) else None


def check() -> bool:
    d = A.health_info()
    if d:
        print(f"ACE-Step up at {A.API}: models_initialized={d.get('models_initialized')} "
              f"model={d.get('loaded_model')}")
    else:
        print(f"ACE-Step not answering at {A.API}")
    pid = _our_pid()
    if pid: print(f"(started by song-studio, pid {pid}; log {LOG})")
    return bool(d)


def start(wait: float) -> bool:
    if A.health():
        print(f"ACE-Step already answering at {A.API}: using it (not starting another)")
        return True
    pid = _our_pid()
    if pid is None:
        ace = Path(C.ACE_DIR)
        if not (ace / "acestep").is_dir():
            sys.exit(f"ACE-Step not found at {ace} (set ace_dir in ~/.config/song-studio/config.json)")
        uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        u = urlparse(A.API)
        cmd = [uv, "run", "python", str(Path(__file__).resolve()), "--inner",
               "--host", u.hostname or "127.0.0.1", "--port", str(u.port or 8001)]
        if shutil.which("caffeinate"):             # keep the Mac awake while the server runs
            cmd = ["caffeinate", "-i", "-s"] + cmd
        STATE.mkdir(parents=True, exist_ok=True)
        logf = open(LOG, "a"); logf.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n"); logf.flush()
        p = subprocess.Popen(cmd, cwd=str(ace), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        PID.write_text(f"{p.pid}\n"); pid = p.pid
        print(f"started ACE-Step (PyTorch diffusion) pid {pid}, log {LOG}")
    else:
        print(f"ACE-Step started earlier by song-studio (pid {pid}) is still loading")
    t0 = time.time()
    while time.time() - t0 < wait:
        if A.health():
            print(f"ACE-Step answering at {A.API} after {time.time() - t0:.0f}s")
            break
        if not _alive(pid):
            print(f"ACE-Step exited while loading; last lines of {LOG}:")
            print("".join(LOG.read_text().splitlines(True)[-15:])); return False
        time.sleep(10)
    else:
        print(f"not answering yet after {wait:.0f}s; it may still be loading (check: ace_server.py --check)")
    print(f"stop it with:  python {Path(__file__).resolve()} --stop   (or kill {pid})")
    return A.health()


def stop():
    pid = _our_pid()
    if pid is None:
        print("no ACE-Step server started by song-studio is running (servers started elsewhere are left alone)")
        return
    os.killpg(os.getpgid(pid), signal.SIGTERM)
    for _ in range(30):
        if not _alive(pid): break
        time.sleep(1)
    PID.unlink(missing_ok=True)
    print(f"stopped ACE-Step pid {pid}")


def main():
    ap = argparse.ArgumentParser(description="start/check/stop the ACE-Step API server (PyTorch diffusion)")
    ap.add_argument("--check", action="store_true", help="only report health")
    ap.add_argument("--stop", action="store_true", help="stop the server this script started")
    ap.add_argument("--wait", type=float, default=900, help="seconds to wait for /health after starting")
    a = ap.parse_args()
    if a.check: sys.exit(0 if check() else 1)
    if a.stop: stop(); return
    sys.exit(0 if start(a.wait) else 1)


if __name__ == "__main__":
    main()
