"""transcribe-worker -- drain a remote job queue with `transcribe`, for a machine that sleeps a lot.

The queue lives on an always-on box; this machine (where the GPU is) polls it while awake. launchd keeps
`transcribe-worker loop` running (RunAtLoad + KeepAlive: back after login, reboot or a crash): one cheap claim every
POLL seconds, and when there is a job, transcribe it, report the result, claim again. A Mac that is asleep simply
doesn't poll; jobs wait and start on wake. While the queue has work the worker holds `caffeinate -i`, so a Mac on
its own with the screen off stays up until the queue is empty (a closed lid still sleeps). The first claim after the process starts says `restart`, so the queue puts
back a job this machine was cut off in the middle of (reboot, crash) and it starts over; the queue caps the retries.

The queue is any command that speaks this protocol (JSON on stdin, JSON on stdout):

    $TRANSCRIBE_QUEUE claim       {"worker", "restart", "on_ac"}  -> {"id", "link", "title", "kind", "local"} or null
    $TRANSCRIBE_QUEUE heartbeat   {"id"}                          -> {"preempt": bool, "cancel": bool} (every 30 s)
    $TRANSCRIBE_QUEUE requeue     {"id", "reason"}                (stopped on purpose: not a failed attempt)
    $TRANSCRIBE_QUEUE done        {"id", "files", "drive_url", "title", "audio_seconds", "took_seconds",
                                   "source", "note"}
    $TRANSCRIBE_QUEUE fail        {"id", "error"}

e.g. TRANSCRIBE_QUEUE="ssh my-server python3 queue.py" in ~/.config/transcribe/env (nothing private in this repo).
"local": true = skip Panopto's captions and transcribe here (`--no-captions`). "source" says where a Panopto text came
from (panopto = its captions, local = transcribed), "note" why captions weren't used. Notifications, if any, are the queue's business. Jobs are `manual` (someone asked: runs on battery too) or `auto`
(background: the queue hands them out only when on_ac -- sent as true only on AC, inside TRANSCRIBE_AUTO_HOURS
(default 2-7) and COOLDOWN seconds (default 600) after the previous auto job; they run under taskpolicy/nice at low priority, and stop and
requeue the moment a manual job is waiting or the Mac goes on battery; skipped if the transcript is already in Drive).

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
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .cli import REMOTE, _load_env_file, _rclone, safe_name

_load_env_file()

LABEL = "local.transcribe-worker"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOG = Path.home() / "Library" / "Logs" / "transcribe-worker.log"
LOCK = Path.home() / ".cache" / "transcribe-worker.lock"
PREEMPT_CHECK = 30   # heartbeat: cancelled? (any job) / manual job waiting, AC power (auto jobs)
POLL = 60
# Auto jobs only in a night window (local time, "start-end" hours, may wrap midnight) and with a rest between two of
# them, so a fanless Mac isn't held at full load for hours. Manual jobs ignore both.
AUTO_HOURS = os.environ.get("TRANSCRIBE_AUTO_HOURS", "2-7")
COOLDOWN = int(os.environ.get("TRANSCRIBE_AUTO_COOLDOWN", "600"))
EVENING_FROM = int(os.environ.get("TRANSCRIBE_EVENING_FROM", "20"))  # on AC from this hour, stay awake until the window
AUTO = os.environ.get("TRANSCRIBE_AUTO", "1") not in ("0", "off", "no")  # off: this machine takes manual jobs only
_last_auto = 0.0  # when the last auto job ended (monotonic-free wall clock; sleep counts as rest)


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


def on_ac() -> bool:
    """On AC power? (pmset; anything unreadable counts as AC -- a desktop Mac has no battery line.)"""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return True
    return "Battery Power" not in out


def in_window(now: float | None = None) -> bool:
    try:
        a, b = (int(x) for x in AUTO_HOURS.split("-"))
    except ValueError:
        return True
    h = time.localtime(now).tm_hour
    return a <= h < b if a < b else h >= a or h < b


def evening(now: float | None = None) -> bool:
    """Between EVENING_FROM and the window start: a Mac left plugged in with the lid open shouldn't doze off before
    the night window opens (no scheduled wake needed)."""
    try:
        start = int(AUTO_HOURS.split("-")[0])
    except ValueError:
        return False
    h = time.localtime(now).tm_hour
    return EVENING_FROM <= h or h < start if EVENING_FROM > start else EVENING_FROM <= h < start


def cooling() -> bool:
    return time.time() - _last_auto < COOLDOWN


def auto_ok() -> bool:
    """May the queue hand out an auto job now? On AC, inside the night window, rested since the last one."""
    return AUTO and on_ac() and in_window() and not cooling()


def _drive_file(remote_path: str) -> dict | None:
    rc = _rclone()
    folder, _, name = remote_path.rpartition("/")
    if not rc or not folder:
        return None
    r = subprocess.run([rc, "lsjson", "--files-only", folder], capture_output=True, text=True, timeout=120)
    if r.returncode:
        return None
    return next((f for f in json.loads(r.stdout or "[]") if f.get("Name") == name and f.get("ID")), None)


def drive_url(remote_path: str) -> str:
    """'gdrive:Transcripts/x.txt' -> its Google Drive web link (by file id; sharing is not touched)."""
    f = _drive_file(remote_path)
    return f"https://drive.google.com/file/d/{f['ID']}/view" if f else ""


def _watch(job: dict, p: subprocess.Popen, stop: threading.Event, why: list[str]) -> None:
    """Heartbeat every PREEMPT_CHECK seconds while working. Any job the queue says was cancelled is stopped (whole
    process group) and dropped. An auto job is also stopped to be requeued when a manual job is waiting or the Mac
    leaves AC power."""
    auto = job.get("kind") == "auto"
    while not stop.wait(PREEMPT_CHECK):
        try:
            res = queue("heartbeat", {"id": job["id"]}) or {}
        except Exception as e:  # a missed beat is harmless; the job is only re-handed out after hours
            log(f"heartbeat: {e}")
            res = {}
        if res.get("cancel"):
            reason = "cancelled"
        elif auto:
            reason = "a manual job came first" if res.get("preempt") else "on battery" if not on_ac() else ""
        else:
            reason = ""
        if reason:
            why.append(reason)
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            return


def run_job(job: dict) -> None:
    exe = Path(sys.executable).parent / "transcribe"
    auto = job.get("kind") == "auto"
    if auto and job.get("title"):  # already transcribed some other way: don't do it twice
        name = safe_name(job["title"])
        f = _drive_file(f"{REMOTE.rstrip('/')}/{name}.txt")
        if f:
            queue("done", {"id": job["id"], "title": job["title"], "files": [f"{REMOTE.rstrip('/')}/{name}.txt"],
                           "drive_url": f"https://drive.google.com/file/d/{f['ID']}/view"})
            log(f"job {job['id']}: already in Drive")
            return
    with tempfile.TemporaryDirectory(prefix="transcribe-worker-") as tmp:
        report = Path(tmp) / "report.json"
        cmd = [str(exe), job["link"], "--report", str(report)]
        if job.get("title"):
            cmd += ["--title", job["title"]]
        if job.get("local"):
            cmd.append("--no-captions")
        if auto:  # background work on a fanless Mac: low priority, throttling is fine
            cmd = ["/usr/sbin/taskpolicy", "-c", "utility", "/usr/bin/nice", "-n", "10", *cmd]
        # caffeinate: don't idle-sleep in the middle of a job (a closed lid still sleeps; the job then resumes).
        cmd = ["/usr/bin/caffeinate", "-i", *cmd]
        log(f"job {job['id']} ({job.get('kind', 'manual')}): {job.get('title') or ''} {job['link']}")
        stop, why = threading.Event(), []
        tail: list[str] = []
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             start_new_session=True)
        threading.Thread(target=_watch, args=(job, p, stop, why), daemon=True).start()
        try:
            for line in p.stdout:
                line = line.rstrip()
                if line and "%|" not in line and "[download]" not in line and "[hlsnative]" not in line:
                    print(line, flush=True)
                    tail = (tail + [line])[-12:]
            rc = p.wait()
        finally:
            stop.set()
        if why and why[0] == "cancelled":  # the queue already marked it; nothing to report
            log(f"job {job['id']}: cancelled, stopped")
        elif why:
            queue("requeue", {"id": job["id"], "reason": why[0]})
            log(f"job {job['id']}: stopped and requeued ({why[0]})")
        elif rc == 0 and report.exists():
            res = json.loads(report.read_text())
            files = res.get("files") or []
            url = drive_url(files[0]) if res.get("uploaded") and files else ""
            queue("done", {"id": job["id"], "files": files, "drive_url": url, "title": res.get("title"),
                           "audio_seconds": res.get("audio_seconds"), "took_seconds": res.get("took_seconds"),
                           "source": res.get("source"), "note": res.get("note")})
            log(f"job {job['id']}: done {url or files}")
        else:
            err = "\n".join(l for l in tail if "Error" in l or "error" in l) or "\n".join(tail[-5:])
            queue("fail", {"id": job["id"], "error": f"exit {rc}: {err}"})
            log(f"job {job['id']}: failed (exit {rc})")


def _awake() -> subprocess.Popen | None:
    """Keep the Mac from idle-sleeping (screen off is fine) for as long as the queue has work: one caffeinate for the
    whole round, so it can't doze off in the gap between two jobs. -w ties it to this process (dies with a crash)."""
    try:
        return subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    except OSError:
        return None


def _drain(restart: bool) -> bool:
    """Claim and run jobs until the queue is empty, the Mac held awake meanwhile. -> whether the queue answered."""
    hold = None
    try:
        while True:
            try:
                # on_ac here means "auto jobs allowed": the queue hands out auto work only when it's true.
                job = queue("claim", {"worker": socket.gethostname(), "restart": restart, "on_ac": auto_ok()},
                            timeout=30)
            except (RuntimeError, subprocess.TimeoutExpired) as e:  # offline / just woke up: next poll
                log(f"claim: {e}")
                return False
            restart = False
            if not job:
                if hold is not None and cooling() and in_window() and on_ac():
                    time.sleep(POLL)  # resting between auto jobs: stay awake, manual jobs still get through
                    continue
                return True
            if hold is None:
                hold = _awake()
            _run_claimed(job)
    finally:
        if hold is not None:
            hold.terminate()


def _run_claimed(job: dict) -> None:
    global _last_auto
    try:
        run_job(job)
    except Exception as e:
        log(f"job {job['id']}: worker error {e}")
        try:
            queue("fail", {"id": job["id"], "error": f"worker error: {e}"})
        except Exception:
            pass
    finally:
        if job.get("kind") == "auto":
            _last_auto = time.time()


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
        hold = None
        while True:
            want = AUTO and on_ac() and evening()
            if want and (hold is None or hold.poll() is not None):
                hold = _awake()
            elif not want and hold is not None:
                hold.terminate()
                hold = None
            if _drain(restart):
                restart = False  # only once the queue has actually heard the restart
            # Wall-clock wait in short steps: after a wake (e.g. the scheduled one before the night window) the next
            # claim goes out within seconds instead of finishing a sleep that paused with the Mac.
            due = time.time() + POLL
            while time.time() < due:
                time.sleep(5)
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
