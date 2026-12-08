"""Sequential native Flower/MPS experiments, each with its own Docker TPMs."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ops.batch_runs import BatchError, completion_evidence, plan_queue, read_json
from src.shared.utils.simulation_lifecycle import atomic_json, stamp
from src.shared.utils.storage import require_space, reserve_bytes, storage_root

RETRYABLE = {"FAILED", "INCOMPLETE", "DEGRADED", "TIMEOUT", "CANCELLED", "INTERRUPTED", "DISK_FULL", "STUCK"}


def rolled_back_streak(run_dir, completed_round, limit):
    """Require explicit rollback evidence for every completed round in the window."""
    if limit <= 0 or completed_round < limit:
        return False
    try:
        lines = (run_dir / "logs/cloud_server.jsonl").read_text().splitlines()
    except FileNotFoundError:
        return False
    rounds = set()
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # The writer may not have finished its final line yet.
        if isinstance(record, dict) and record.get("message") == "Global candidate rolled back":
            number = record.get("round")
            if type(number) is int:
                rounds.add(number)
    return all(number in rounds for number in range(completed_round - limit + 1, completed_round + 1))


def check_storage(root, session, settings):
    destination = storage_root(settings.get("storage_root", root))
    require_space(destination, reserve_bytes(settings.get("min_free_gib", 10)))
    require_space(session, reserve_bytes(settings.get("min_local_free_gib", 2)))
    require_space("/tmp", reserve_bytes(settings.get("min_local_free_gib", 2)))
    return destination


def recover_cleanup(session, state):
    """Recover missing shutdown evidence without trusting stale PIDs or killing processes."""
    unresolved = [e for e in state["runs"] if e.get("run_dir") and e["status"] != "SUCCESS"
                  and ("cleanup_errors" not in read_json(Path(e["run_dir"]) / "native_status.json")
                       or read_json(Path(e["run_dir"]) / "native_status.json").get("cleanup_errors"))]
    if not unresolved:
        return
    processes = subprocess.run(["ps", "-axo", "pid=,command="], check=True,
                               capture_output=True, text=True, timeout=15).stdout
    markers = ("run_native_mps.py", "flower-superlink", "flower-server-app", "flwr-serverapp",
               "flwr run", "ray::", "raylet", "gcs_server")
    if any(marker in processes for marker in markers):
        raise BatchError("Cleanup recovery requires native Flower/Ray training to be stopped first; "
                         "active training processes were found. No processes were killed.")
    for entry in unresolved:
        run = Path(entry["run_dir"])
        compose_path = run / "compose.yaml"
        if not compose_path.is_file():
            raise BatchError(f"Cannot verify cleanup without the original compose file: {compose_path}")
        project = "zta-mps-" + run.name.rsplit("_", 1)[1]
        compose_data = yaml.safe_load(compose_path.read_text())
        if compose_data.get("name") != project or not project.startswith("zta-mps-"):
            raise BatchError(f"Unexpected Compose project in {compose_path}")
        subprocess.run(["docker", "compose", "-p", project, "-f", str(compose_path), "down"],
                       check=True, timeout=90)
        remaining = subprocess.run(["docker", "ps", "-aq", "--filter",
                                    f"label=com.docker.compose.project={project}"],
                                   check=True, capture_output=True, text=True, timeout=15)
        if remaining.stdout.strip():
            raise BatchError(f"Containers still exist for {project}; cleanup is not confirmed")
        previous = read_json(run / "native_status.json")
        # Keep failed/completed status separate from the newly observed cleanup evidence.
        atomic_json(run / "native_status.json", {**previous,
                    "status": previous.get("status", "FAILED"), "run_dir": str(run),
                    "cleanup_errors": [], "cleanup_recovered_at": stamp(),
                    "cleanup_recovery": "No native Flower/Ray processes; compose down; no project containers",
                    "previous_cleanup_errors": previous.get("cleanup_errors")})


def stop_launcher(child, grace):
    """Let the native launcher clean up its independent Flower groups and TPMs."""
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
        raise BatchError("Native launcher did not finish cleanup; inspect its processes and compose.yaml before resuming")


def run_one(root, folder, entry, settings, cancelled, update):
    config_dir = folder / "config"
    config_dir.mkdir(parents=True)
    for name, config in entry["configs"].items():
        (config_dir / name).write_text(yaml.safe_dump(config, sort_keys=False))
    run_dir = Path(entry["run_dir"])
    command = [sys.executable, "-u", "-B", str(root / "scripts/simulation/run_native_mps.py"),
               "--config-dir", str(config_dir), "--run-dir", str(run_dir),
               "--workers", str(settings["workers"]), "--tpm-image", settings["tpm_image"]]
    command += ["--artifact-cache", str(Path(settings.get("storage_root", root)) / "artifact-cache"),
                "--min-free-gib", str(settings.get("min_free_gib", 10)),
                "--min-local-free-gib", str(settings.get("min_local_free_gib", 2))]
    if settings["smoke_test"]:
        command.append("--smoke-test")
    deadline = time.monotonic() + settings["run_timeout"]
    interrupted = None
    with (folder / "launcher.log").open("wb") as log:
        child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        update(launcher_pid=child.pid)
        try:
            best = -1
            next_disk_check = 0
            while child.poll() is None:
                if time.monotonic() >= next_disk_check:
                    try:
                        check_storage(root, folder, settings)
                    except (OSError, ValueError) as exc:
                        interrupted = "DISK_FULL"
                        disk_reason = str(exc)
                        break
                    next_disk_check = time.monotonic() + 10
                if cancelled():
                    interrupted = "CANCELLED"
                    break
                if time.monotonic() >= deadline:
                    interrupted = "TIMEOUT"
                    break
                progress = read_json(run_dir / "results" / run_dir.name / "batch_progress.json")
                number = progress.get("completed_round", -1)
                if isinstance(number, int) and number > best:
                    best = number
                    update(completed_round=number)
                limit = settings.get("stuck_rounds", 0)
                target = 2 if settings["smoke_test"] else entry["target_rounds"]
                if type(number) is int and number < target and rolled_back_streak(run_dir, number, limit):
                    interrupted = "STUCK"
                    update(stuck_rounds=limit, stuck_at_round=number)
                    break
                time.sleep(1)
        finally:
            stop_launcher(child, settings["shutdown_timeout"])
    status = read_json(run_dir / "native_status.json")
    if not status:
        raise BatchError(f"Native launcher exited {child.returncode} without native_status.json; "
                         f"startup may have failed. Inspect {folder / 'launcher.log'}. Cleanup is unverified.")
    if "cleanup_errors" not in status or status["cleanup_errors"]:
        raise BatchError(f"Cleanup not confirmed: {status.get('cleanup_errors', 'missing cleanup evidence')}; "
                         f"inspect {run_dir / 'native_status.json'}")
    if interrupted:
        if interrupted == "STUCK":
            return "STUCK", f"{settings['stuck_rounds']} consecutive rolled-back rounds; cleanup confirmed"
        return interrupted, disk_reason if interrupted == "DISK_FULL" else "Native launcher stopped and cleanup completed"
    if child.returncode != 0 or status.get("status") != "COMPLETED":
        return "FAILED", status.get("error", f"Native launcher exited {child.returncode}")
    target = 2 if settings["smoke_test"] else entry["target_rounds"]
    outcome, reason = completion_evidence(run_dir, run_dir.name, target)
    if outcome in {"SUCCESS", "DEGRADED"}:
        update(completed_round=target)
    return outcome, reason


def execute(root, session, state):
    cancelled_flag = False
    def cancel(*_):
        nonlocal cancelled_flag
        cancelled_flag = True
    handlers = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for index, entry in enumerate(state["runs"]):
            if cancelled_flag:
                return 130
            if entry["status"] != "PENDING":
                continue
            destination = check_storage(root, session, state["settings"])
            attempt = f"native_{session.name}_{index + 1:03d}_{uuid.uuid4().hex[:8]}"
            folder = session / "attempts" / attempt
            folder.mkdir(parents=True)
            entry.update(status="RUNNING", attempt=attempt, started_at=stamp(), completed_round=-1,
                         run_dir=str(destination / "runtime/native-mps" / attempt))
            def update(**values):
                entry.update(values)
                atomic_json(session / "batch.json", state)
                atomic_json(folder / "status.json", entry)
            update()
            print(f"Starting {entry['name']}: {entry['run_dir']}", flush=True)
            try:
                outcome, reason = run_one(root, folder, entry, state["settings"], lambda: cancelled_flag, update)
            except Exception as exc:
                update(status="FAILED", reason=str(exc), finished_at=stamp())
                raise
            update(status=outcome, reason=reason, finished_at=stamp())
            print(f"{entry['name']}: {outcome} — {reason}", flush=True)
            if outcome not in {"SUCCESS", "STUCK"}:
                return 130 if outcome == "CANCELLED" else 1
        return 0 if all(e["status"] == "SUCCESS" for e in state["runs"]) else 1
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def resume_state(session, retry_failed):
    state = read_json(session / "batch.json")
    if state.get("runtime") != "native-mps" or state.get("version") != 1:
        raise BatchError("Not a native MPS batch archive")
    for entry in state["runs"]:
        if entry.get("run_dir") and entry["status"] != "SUCCESS":
            previous = read_json(Path(entry["run_dir"]) / "native_status.json")
            if not previous or "cleanup_errors" not in previous or previous["cleanup_errors"]:
                raise BatchError("Previous attempt has no confirmed cleanup; inspect it before resuming")
        if entry["status"] == "RUNNING":
            status = read_json(Path(entry["run_dir"]) / "native_status.json")
            if not status or "cleanup_errors" not in status or status["cleanup_errors"]:
                raise BatchError("Previous running attempt has no confirmed cleanup; inspect it before resuming")
            if status.get("status") == "COMPLETED":
                run_dir = Path(entry["run_dir"])
                target = 2 if state["settings"]["smoke_test"] else entry["target_rounds"]
                entry["status"], entry["reason"] = completion_evidence(run_dir, run_dir.name, target)
            else:
                entry["status"] = "INTERRUPTED"
        if retry_failed and entry["status"] in RETRYABLE:
            # Never retry an attempt whose launcher might still own resources.
            if entry.get("run_dir"):
                status = read_json(Path(entry["run_dir"]) / "native_status.json")
                if not status or "cleanup_errors" not in status or status["cleanup_errors"]:
                    raise BatchError("Retry requires confirmed cleanup of the previous attempt")
            history = entry.get("previous_attempts", []) + [{
                k: v for k, v in entry.items() if k not in {"configs", "overrides", "previous_attempts"}}]
            for key in ("attempt", "run_dir", "launcher_pid", "started_at", "finished_at", "completed_round", "reason", "stuck_rounds", "stuck_at_round"):
                entry.pop(key, None)
            entry.update(status="PENDING", previous_attempts=history)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-root", type=Path, help="Existing directory for new runs and shared artifacts; saved on resume")
    parser.add_argument("--min-free-gib", type=float, help="Destination reserve (default: 10 GiB)")
    parser.add_argument("--min-local-free-gib", type=float, help="Local /tmp and archive reserve (default: 2 GiB)")
    parser.add_argument("--recover-cleanup", action="store_true",
                        help="On resume, verify stopped native processes and remove only previous attempt TPM containers")
    parser.add_argument("--queue", type=Path, default=ROOT / "experiments_queue")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tpm-image", default="panagiotispapadopoulos/zta-edge-node:latest")
    parser.add_argument("--run-timeout", type=float, default=172800, help="Seconds per experiment including preparation (default: 48 hours)")
    parser.add_argument("--shutdown-timeout", type=float, default=180)
    parser.add_argument("--stuck-rounds", type=int, default=0,
                        help="Stop after this many consecutive rolled-back rounds and continue after cleanup (0 disables; saved on resume)")
    parser.add_argument("--smoke-test", action="store_true", help="Explicitly run each entry as two rounds/two clients using the native smoke profile")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--retry-failed", action="store_true", help="On resume, restart unsuccessful entries from round one")
    args = parser.parse_args(argv)
    if args.stuck_rounds < 0:
        parser.error("--stuck-rounds must be nonnegative")
    if not args.tpm_image.strip():
        parser.error("--tpm-image must not be empty; supply an image name directly or omit the option")
    if not 1 <= args.workers <= (os.cpu_count() or 1) or not 0 < args.run_timeout < float("inf") or not 0 < args.shutdown_timeout < float("inf"):
        parser.error("workers must fit this host; timeouts must be finite and positive")
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    if args.recover_cleanup and (not args.resume or args.dry_run):
        parser.error("--recover-cleanup requires --resume and cannot be combined with --dry-run")
    try:
        for value in (args.min_free_gib, args.min_local_free_gib):
            if value is not None:
                reserve_bytes(value)
        destination = storage_root(args.storage_root) if args.storage_root else ROOT
        def configure_storage(state):
            settings = state["settings"]
            if args.storage_root:
                settings["storage_root"] = str(destination)
            settings.setdefault("storage_root", str(ROOT))
            for key, default in (("min_free_gib", 10), ("min_local_free_gib", 2)):
                if getattr(args, key) is not None:
                    settings[key] = getattr(args, key)
                settings.setdefault(key, default)
            return state
        if args.resume:
            session = args.resume.resolve()
        else:
            _, runs = plan_queue(ROOT, args.queue.resolve(), fixed_topology=False)
            if not runs:
                raise BatchError("Queue contains no experiment configurations")
            settings = {key: getattr(args, key) for key in ("workers", "tpm_image", "run_timeout", "shutdown_timeout", "smoke_test", "stuck_rounds")}
            state = {"version":1, "runtime":"native-mps", "created_at":stamp(), "queue":str(args.queue.resolve()),
                     "settings":settings, "runs":runs}
            session = destination / "results/native_batch_archives" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
        if args.dry_run:
            if args.resume:
                state = resume_state(session, args.retry_failed)
            configure_storage(state)
            print(json.dumps(state, indent=2))
            return 0
        if args.resume and not (session / "batch.json").is_file():
            raise BatchError(f"Batch archive not found: {session}")
        preliminary = configure_storage(read_json(session / "batch.json") if args.resume else state)
        check_storage(ROOT, session, preliminary["settings"])
        session.mkdir(parents=True, exist_ok=True)
        with (session / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise BatchError("This batch is already running") from None
            if args.resume:
                if args.recover_cleanup:
                    recover_cleanup(session, read_json(session / "batch.json"))
                state = resume_state(session, args.retry_failed)
            configure_storage(state)
            atomic_json(session / "batch.json", state)
            print(f"Native batch archive: {session}", flush=True)
            return execute(ROOT, session, state)
    except (BatchError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Native batch stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
