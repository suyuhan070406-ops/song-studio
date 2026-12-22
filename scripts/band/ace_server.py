"""Start the ACE-Step 1.5 API server (from common.ACE_DIR) with its native-MLX DiT turned OFF, so diffusion runs
in PyTorch on MPS. Port and host come from common.ACE_URL.

    python scripts/band/ace_server.py                 # start it in the background (if not already up), wait until it answers
    python scripts/band/ace_server.py --model base    # ... with the full DiT (32 steps + guidance) instead of turbo
    python scripts/band/ace_server.py --check         # only report whether it answers, and its model
    python scripts/band/ace_server.py --stop          # stop the server THIS script started (its pid file); never any other

Reads  nothing from a work folder. Writes ~/.cache/song-studio/ace_server.log and ace_server.pid ("<pid> <model>").

The model is fixed when the server starts (ACESTEP_CONFIG_PATH); a request cannot switch it. turbo (default)
clamps steps to 8 and ignores guidance; base runs them all and takes about twice as long. Measured on one
chorus: from the classic demo, base and turbo gave the same audio (waveform correlation 0.99), so base alone
buys nothing; from a bright demo (render_demo.py --bright) base kept more bars on the written chords (70-80%
against 65-70%). If a server this script started runs another model, it is restarted with the one asked for
(not while it has jobs running or queued, unless --force); a server started elsewhere is never touched. "Started
by this script" is checked on the process itself, not only the pid file, which can outlive a crash or reboot.
The 5 Hz language model is not loaded (ACESTEP_INIT_LLM=false; --lm loads it): this pipeline never uses it
(thinking, caption rewriting and both CoT passes are off in every request), and without it a 32-step base render no longer
ran out of memory on an 18 GB Mac.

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

PID = A.PID_FILE; STATE = PID.parent; LOG = STATE / "ace_server.log"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def _is_server(pid: int) -> bool:
    """True when pid is a server this script launched (its command line names this script and --inner). A pid
    file can outlive its server (a crash, a reboot) and the number can then belong to any other program."""
    try:
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
    except Exception:
        return False
    return "ace_server.py" in cmd and "--inner" in cmd


def _our_pid() -> int | None:
    """the pid of a live server this script started, else None (a stale pid file is removed)"""
    try:
        pid = int(PID.read_text().split()[0])
    except Exception:
        return None
    if _alive(pid) and _is_server(pid):
        return pid
    PID.unlink(missing_ok=True)
    return None


def _busy() -> bool:
    n = A.busy()
    if n:
        print(f"ACE-Step has {n} job(s) running or queued: not restarting it under them. Wait for them to finish, "
              f"or pass --force.")
    return bool(n)


def check() -> bool:
    d = A.health_info()
    if d:
        print(f"ACE-Step up at {A.API}: models_initialized={d.get('models_initialized')} "
              f"model={A.server_model() or 'unknown'}")
    else:
        print(f"ACE-Step not answering at {A.API}")
    pid = _our_pid()
    if pid: print(f"(started by song-studio, pid {pid}; log {LOG})")
    return bool(d)


def start(wait: float, model: str | None = None, lm: bool = False, force: bool = False) -> bool:
    want = A.model_name(model)
    if A.health():
        have = A.server_model()
        if want and have != want:
            if _our_pid():
                if not force and _busy(): return False
                print(f"ACE-Step (started by song-studio) runs {have or 'an unknown model'}: restarting it with {want}")
                stop()
            else:
                print(f"ACE-Step at {A.API} runs {have or 'an unknown model'}, not {want}, and was not started by "
                      f"song-studio: it is left alone. Stop it yourself, then run this again.")
                return False
        else:
            print(f"ACE-Step already answering at {A.API} ({have or 'model unknown'}): using it (not starting another)")
            return True
    pid = _our_pid()
    if pid is not None and want:            # ours, still loading: with the model asked for?
        rec = (PID.read_text().split() + ["default"])[1]
        loading = A.MODELS["turbo"] if rec == "default" else rec
        if loading != want:
            print(f"ACE-Step started earlier by song-studio is loading {loading}: restarting it with {want}")
            stop(); pid = None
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
        env = dict(os.environ)
        if want: env["ACESTEP_CONFIG_PATH"] = want
        env["ACESTEP_INIT_LLM"] = "true" if lm else "false"
        STATE.mkdir(parents=True, exist_ok=True)
        logf = open(LOG, "a")
        logf.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} model={want or 'default'} lm={lm} {' '.join(cmd)}\n"); logf.flush()
        p = subprocess.Popen(cmd, cwd=str(ace), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        PID.write_text(f"{p.pid} {want or 'default'}\n"); pid = p.pid
        print(f"started ACE-Step (PyTorch diffusion, {want or 'default model (turbo)'}) pid {pid}, log {LOG}")
    else:
        print(f"ACE-Step started earlier by song-studio (pid {pid}) is still loading")
    t0 = time.time()
    while time.time() - t0 < wait:
        if A.health():
            print(f"ACE-Step answering at {A.API} after {time.time() - t0:.0f}s")
            if want and A.server_model() != want:     # something else took the port
                print(f"... but it runs {A.server_model() or 'an unknown model'}, not {want}"); return False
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
    ap.add_argument("--model", help="DiT to load: turbo (default) or base, or a checkpoint name under ACE-Step's checkpoints/")
    ap.add_argument("--lm", action="store_true", help="also load the 5 Hz language model (not used by this pipeline)")
    ap.add_argument("--force", action="store_true", help="restart for another model even while jobs are running")
    a = ap.parse_args()
    if a.check: sys.exit(0 if check() else 1)
    if a.stop: stop(); return
    if a.model:
        ck = Path(C.ACE_DIR) / "checkpoints" / A.model_name(a.model)
        if (Path(C.ACE_DIR) / "checkpoints").is_dir() and not ck.exists():
            print(f"note: {ck} is not there yet; ACE-Step downloads it on first start (several GB)")
    sys.exit(0 if start(a.wait, a.model, a.lm, a.force) else 1)


if __name__ == "__main__":
    main()
