"""transcribe-worker -- drain a remote job queue with `transcribe`, for a machine that sleeps a lot.

The queue lives on an always-on box; this machine (where the GPU is) polls it while awake. launchd keeps
`transcribe-worker loop` running (RunAtLoad + KeepAlive: back after login, reboot or a crash): one cheap claim every
POLL seconds, and when there is a job, transcribe it, report the result, claim again. A Mac that is asleep simply
doesn't poll; jobs wait and start on wake. The first claim after the process starts says `restart`, so the queue puts
back a job this machine was cut off in the middle of (reboot, crash) and it starts over; the queue caps the retries.

The queue is any command that speaks this protocol (JSON on stdin, JSON on stdout):

    $TRANSCRIBE_QUEUE claim       {"worker": "<host>", "restart"}  -> {"id", "link", "title"} or null
    $TRANSCRIBE_QUEUE heartbeat   {"id"}                          (every few minutes while working)
    $TRANSCRIBE_QUEUE done        {"id", "files", "drive_url", "title", "audio_seconds", "took_seconds"}
    $TRANSCRIBE_QUEUE fail        {"id", "error"}

e.g. TRANSCRIBE_QUEUE="ssh my-server python3 queue.py" in ~/.config/transcribe/env (nothing private in this repo).
Notifications, if any, are the queue's business.

    transcribe-worker              one round: drain the queue, exit
    transcribe-worker loop         poll forever (what launchd runs)
    transcribe-worker install      write + load the launchd agent (KeepAlive, at login)
    transcribe-worker uninstall
"""

from __future__ import annotations

import fcntl
import json
import os
import plistlib
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .cli import _load_env_file, _rclone

_load_env_file()

LABEL = "local.transcribe-worker"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOG = Path.home() / "Library" / "Logs" / "transcribe-worker.log"
LOCK = Path.home() / ".cache" / "transcribe-worker.lock"
HEARTBEAT = 300
POLL = 60


def log(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def queue(cmd: str, payload: dict, timeout: int = 60) -> object:
    q = os.environ.get("TRANSCRIBE_QUEUE")
    if not q:
        raise SystemExit("TRANSCRIBE_QUEUE is not set (see ~/.config/transcribe/env)")
    r = subprocess.run([*shlex.split(q), cmd], input=json.dumps(payload), capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"queue {cmd} failed ({r.returncode}): {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout or "null")


def drive_url(remote_path: str) -> str:
    """'gdrive:Transcripts/x.txt' -> its Google Drive web link (by file id; sharing is not touched)."""
    rc = _rclone()
    folder, _, name = remote_path.rpartition("/")
    if not rc or not folder:
        return ""
    r = subprocess.run([rc, "lsjson", "--files-only", folder], capture_output=True, text=True, timeout=120)
    if r.returncode:
        return ""
    for f in json.loads(r.stdout or "[]"):
        if f.get("Name") == name and f.get("ID"):
            return f"https://drive.google.com/file/d/{f['ID']}/view"
    return ""


def _beat(job_id: int, stop: threading.Event) -> None:
    while not stop.wait(HEARTBEAT):
        try:
            queue("heartbeat", {"id": job_id})
        except Exception as e:  # a missed beat is harmless; the job is only re-handed out after hours
            log(f"heartbeat: {e}")


def run_job(job: dict) -> None:
    exe = Path(sys.executable).parent / "transcribe"
    with tempfile.TemporaryDirectory(prefix="transcribe-worker-") as tmp:
        report = Path(tmp) / "report.json"
        cmd = [str(exe), job["link"], "--report", str(report)]
        if job.get("title"):
            cmd += ["--title", job["title"]]
        # caffeinate: don't idle-sleep in the middle of a job (a closed lid still sleeps; the job then resumes).
        cmd = ["/usr/bin/caffeinate", "-i", *cmd] if Path("/usr/bin/caffeinate").exists() else cmd
        log(f"job {job['id']}: {job.get('title') or ''} {job['link']}")
        stop = threading.Event()
        threading.Thread(target=_beat, args=(job["id"], stop), daemon=True).start()
        tail: list[str] = []
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                line = line.rstrip()
                if line and "%|" not in line and "[download]" not in line:  # progress bars: not worth keeping
                    print(line, flush=True)
                    tail = (tail + [line])[-12:]
            rc = p.wait()
        finally:
            stop.set()
        if rc == 0 and report.exists():
            res = json.loads(report.read_text())
            files = res.get("files") or []
            url = drive_url(files[0]) if res.get("uploaded") and files else ""
            queue("done", {"id": job["id"], "files": files, "drive_url": url, "title": res.get("title"),
                           "audio_seconds": res.get("audio_seconds"), "took_seconds": res.get("took_seconds")})
            log(f"job {job['id']}: done {url or files}")
        else:
            err = "\n".join(l for l in tail if "Error" in l or "error" in l) or "\n".join(tail[-5:])
            queue("fail", {"id": job["id"], "error": f"exit {rc}: {err}"})
            log(f"job {job['id']}: failed (exit {rc})")


def _drain(restart: bool) -> bool:
    """Claim and run jobs until the queue is empty. -> whether the queue answered at all."""
    while True:
        try:
            job = queue("claim", {"worker": socket.gethostname(), "restart": restart}, timeout=30)
        except (RuntimeError, subprocess.TimeoutExpired) as e:  # offline / just woke up: next poll
            log(f"claim: {e}")
            return False
        restart = False
        if not job:
            return True
        try:
            run_job(job)
        except Exception as e:
            log(f"job {job['id']}: worker error {e}")
            try:
                queue("fail", {"id": job["id"], "error": f"worker error: {e}"})
            except Exception:
                pass


def _locked(fn):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("another worker is running")
            return 0
        return fn()


def loop() -> int:
    def run():
        log("worker started")
        restart = True
        while True:
            if _drain(restart):
                restart = False  # only once the queue has actually heard the restart
            time.sleep(POLL)
    return _locked(run)


def once() -> int:
    return _locked(lambda: (_drain(True), 0)[1])


def install() -> int:
    exe = Path(sys.executable).parent / "transcribe-worker"
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    path = ":".join([str(Path(sys.executable).parent), str(Path.home() / ".local/bin"),
                     "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"])
    PLIST.write_bytes(plistlib.dumps({
        "Label": LABEL, "ProgramArguments": [str(exe), "loop"], "RunAtLoad": True, "KeepAlive": True,
        "ThrottleInterval": 30,
        "StandardOutPath": str(LOG), "StandardErrorPath": str(LOG),
        "EnvironmentVariables": {"PATH": path, "PYTHONUNBUFFERED": "1"},
    }))
    uid = os.getuid()
    subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(PLIST)], capture_output=True)
    subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(PLIST)], check=True)
    print(f"installed {PLIST}\nlog: {LOG}")
    return 0


def uninstall() -> int:
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(PLIST)], capture_output=True)
    PLIST.unlink(missing_ok=True)
    print("removed")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    cmd = args[0] if args else "run"
    return {"run": once, "loop": loop, "install": install, "uninstall": uninstall}.get(cmd, lambda: print(__doc__) or 2)()


if __name__ == "__main__":
    sys.exit(main())
