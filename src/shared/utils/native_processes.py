"""Stop only the processes belonging to one native run, including detached Ray children."""
import os
from pathlib import Path


def run_processes(run_dir, ray_tmp):
    # Ray already supplies psutil in its bundled dependencies; no extra install.
    from ray._private.services import psutil
    root = str(Path(run_dir).resolve())
    ray_root = str(Path(ray_tmp).resolve()) + "/"
    matches = []
    for process in psutil.process_iter(["pid", "uids", "name"]):
        if process.pid == os.getpid() or process.info["uids"].real != os.getuid():
            continue
        name = (process.info["name"] or "").lower()
        if not name.startswith(("python", "ray", "gcs_server", "flwr", "flower", "docker")):
            continue
        try:
            if process.status() == psutil.STATUS_ZOMBIE:
                continue
            env = process.environ()
            owned = env.get("ZTA_NATIVE_MPS") == "1" and env.get("PROJECT_ROOT") == root
            if not owned:
                args = process.cmdline()
                owned = (bool(args) and Path(args[0]).name in {"raylet", "gcs_server"}
                         and any(arg.startswith(ray_root) or "=" + ray_root in arg for arg in args))
            if owned and process.status() != psutil.STATUS_ZOMBIE:
                matches.append(process)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            # Never signal a process whose ownership cannot be established.
            # If its command identifies this run, report unverified cleanup.
            try:
                if any(root in arg or ray_root in arg for arg in process.cmdline()):
                    raise RuntimeError(f"Cannot inspect native process {process.pid}")
            except psutil.NoSuchProcess:
                continue
    return matches


def stop_run_processes(run_dir, ray_tmp):
    from ray._private.services import psutil
    # Scan again after teardown to catch detached/reparented children created
    # during the first scan. Process objects protect against PID reuse.
    for _ in range(2):
        processes = run_processes(run_dir, ray_tmp)
        if not processes:
            return
        for process in processes:
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(processes, timeout=10)
        for process in alive:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(alive, timeout=5)
    remaining = run_processes(run_dir, ray_tmp)
    if remaining:
        raise RuntimeError(f"Native processes still alive: {[p.pid for p in remaining]}")
