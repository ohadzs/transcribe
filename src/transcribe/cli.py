"""transcribe <file or link> -- speech to text: Hebrew with ivrit.ai Whisper, other languages with stock Whisper."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import engine, sources


def _load_env_file(path: Path = Path.home() / ".config" / "transcribe" / "env") -> None:
    """KEY=VALUE lines from ~/.config/transcribe/env, as defaults under the real environment (local settings
    such as TRANSCRIBE_PANOPTO_COOKIES stay out of the repo and out of shell profiles)."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        k, sep, v = line.strip().partition("=")
        if sep and k and not k.startswith("#"):
            os.environ.setdefault(k.strip(), os.path.expandvars(v.strip().strip('"').strip("'")))


_load_env_file()

DEFAULT_OUT = Path.home() / "Documents" / "Transcripts"
# rclone destination for transcripts (default mode); set TRANSCRIBE_REMOTE to change it.
REMOTE = os.environ.get("TRANSCRIBE_REMOTE", "gdrive:Transcripts")
PARAGRAPH_GAP = 1.5      # a pause this long (seconds) starts a new paragraph
PARAGRAPH_CHARS = 700    # ...or a paragraph this long, at the next sentence end
SPEAKER = {"he": "דובר {}: "}   # speaker label per language (Hebrew: "Speaker N: ")
SPEAKER_DEFAULT = "Speaker {}: "


def ts(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def safe_name(title: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", title)
    name = re.sub(r"\s+", " ", name).strip(" .")
    return name[:120] or "transcript"


def speaker_tag(s: engine.Segment, lang: str = "he") -> str:
    return SPEAKER.get(lang, SPEAKER_DEFAULT).format(s.speaker) if s.speaker else ""


def paragraphs(segs: list[engine.Segment], lang: str = "he") -> list[str]:
    """Paragraphs break on long pauses, on length, and on every speaker change (labelled)."""
    paras, cur, prev = [], [], None
    for s in segs:
        new_turn = prev is not None and s.speaker != prev.speaker
        long_pause = prev is not None and s.start - prev.end >= PARAGRAPH_GAP
        too_long = sum(len(x) for x in cur) >= PARAGRAPH_CHARS and cur and cur[-1].endswith((".", "?", "!"))
        if cur and (new_turn or long_pause or too_long):
            paras.append(" ".join(cur))
            cur = []
        cur.append((speaker_tag(s, lang) if prev is None or new_turn else "") + s.text)
        prev = s
    if cur:
        paras.append(" ".join(cur))
    return paras


def stamped_paragraphs(segs: list[engine.Segment]) -> list[str]:
    """Captions come as short back-to-back lines: join them into paragraphs, each opening with its start time."""
    out, cur = [], []
    for s in segs:
        size = sum(len(x.text) for x in cur)
        if cur and (s.speaker != cur[-1].speaker or s.start - cur[-1].end >= PARAGRAPH_GAP
                    or size >= PARAGRAPH_CHARS and cur[-1].text.endswith((".", "?", "!")) or size >= 2 * PARAGRAPH_CHARS):
            out.append(cur)
            cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    return [f"[{ts(p[0].start)}] " + " ".join(s.text for s in p) for p in out]


def write_outputs(segs: list[engine.Segment], title: str, out_dir: Path, lang: str = "he",
                  origin: str | None = None) -> tuple[Path, Path]:
    """origin (Panopto recordings): "panopto" = its captions, "local" = transcribed here; stated on the first line."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = safe_name(title)
    txt, stamped = out_dir / f"{base}.txt", out_dir / f"{base} - timestamps.txt"
    n = 2
    while txt.exists() or stamped.exists():
        txt, stamped = out_dir / f"{base} ({n}).txt", out_dir / f"{base} ({n}) - timestamps.txt"
        n += 1
    captions = origin == "panopto"
    head = f"מקור: {origin}\n\n" if origin else ""
    paras = stamped_paragraphs(segs) if captions else paragraphs(segs, lang)
    tag = (lambda s: "") if captions else (lambda s: speaker_tag(s, lang))
    txt.write_text(head + "\n\n".join(paras) + "\n", encoding="utf-8")
    stamped.write_text(head + "".join(f"[{ts(s.start)} - {ts(s.end)}] {tag(s)}{s.text}\n" for s in segs), encoding="utf-8")
    return txt, stamped


def _rclone() -> str | None:
    return shutil.which("rclone") or next((p for p in ("/opt/homebrew/bin/rclone", "/usr/local/bin/rclone") if Path(p).exists()), None)


def upload(files: tuple[Path, Path], remote: str) -> list[str] | None:
    """Move both files to the rclone remote; return their remote paths, or None (local files kept)."""
    rc = _rclone()
    if not rc:
        print("\nWarning: rclone not found -- transcript kept locally.", file=sys.stderr)
        return None
    run = lambda *args: subprocess.run([rc, *args], capture_output=True, text=True)
    listing = run("lsf", "--files-only", remote)
    existing = set(listing.stdout.splitlines()) if listing.returncode == 0 else set()
    # Don't overwrite an earlier transcript with the same title on the remote.
    txt, stamped = files
    base, n = txt.stem, 2
    names = (txt.name, stamped.name)
    while names[0] in existing or names[1] in existing:
        names = (f"{base} ({n}).txt", f"{base} ({n}) - timestamps.txt")
        n += 1
    done = []
    for f, name in zip(files, names):
        dest = f"{remote.rstrip('/')}/{name}"
        r = run("moveto", str(f), dest)
        if r.returncode != 0 or f.exists():
            print(f"\nWarning: upload to {remote} failed -- transcript kept locally.\n{r.stderr.strip()}", file=sys.stderr)
            return None
        done.append(dest)
    return done


def _one_at_a_time(held: contextlib.ExitStack) -> None:
    """Only one local transcription on this machine: each takes ~8 GB, and a few together freeze a 16 GB Mac.
    The lock is let go when `held` closes (or the process dies)."""
    path = Path.home() / ".cache" / "transcribe-local.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = held.enter_context(open(path, "w"))
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another transcription is running on this machine -- waiting for it to finish...", flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)


def _with_speakers(audio: str, eng: str, model: str, lang: str, num_speakers: int | None) -> list[engine.Segment]:
    """Transcribe (GPU) and diarize (CPU, separate process) at the same time, then merge."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from . import diarize

    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        turns = pool.submit(diarize.diarize, audio, num_speakers)
        segs = engine.transcribe(audio, eng, model, lang)
        print("Waiting for speaker detection to finish...")
        turns = turns.result()
    labelled = diarize.label(segs, turns)
    n = len({s.speaker for s in labelled})
    if n <= 1:  # a lecture or monologue: no labels at all
        print("One speaker -- no speaker labels.")
        return segs
    print(f"Speakers found: {n}")
    return labelled


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="transcribe", description="Transcribe speech to text (Hebrew: ivrit.ai Whisper; other languages: stock Whisper).")
    p.add_argument("source", help="audio/video file, YouTube link, or podcast episode link (Spotify / Apple / RSS)")
    p.add_argument("--local", action="store_true", help=f"keep the transcript on this machine instead of uploading it to {REMOTE}")
    p.add_argument("-o", "--out", type=Path, help=f"local output folder (implies --local; default: {DEFAULT_OUT})")
    p.add_argument("--lang", default="auto", metavar="CODE",
                   help='spoken language, e.g. he, en, fr (default: auto -- detected from a 30-second sample)')
    p.add_argument("--accurate", action="store_true", help="use the larger large-v3 model (slower, a bit more accurate)")
    p.add_argument("--title", help="override the output file name")
    p.add_argument("--no-speakers", dest="speakers", action="store_false",
                   help='don\'t mark speaker turns ("דובר 1:", "דובר 2:", ...); a bit faster')
    p.add_argument("--speakers", action="store_true", help=argparse.SUPPRESS)  # the default now; kept for old scripts
    p.add_argument("--captions", action="store_true",
                   help="YouTube: take the video's own captions (manual, else auto-generated) instead of "
                        "transcribing -- seconds instead of minutes, but no speaker labels")
    p.add_argument("--no-captions", action="store_true",
                   help="Panopto: transcribe here even when the recording has captions (by default they are used, "
                        "and it is transcribed only when they are missing, empty or cut off)")
    p.add_argument("--num-speakers", type=int, metavar="N", help="how many speakers there are, if known")
    p.add_argument("--cookies", metavar="FILE", help="Netscape cookies file for yt-dlp (a site behind a login)")
    p.add_argument("--report", type=Path, metavar="FILE",
                   help="also write the result as JSON (title, files, uploaded, seconds) -- for scripts")
    p.set_defaults(speakers=True)
    a = p.parse_args(argv)
    if a.num_speakers == 1:
        a.speakers = False

    quality = "accurate" if a.accurate else None
    eng, model, m = engine.choose(quality)
    print(f"Machine: {m['cpu']}, {m['ram_gb']:.0f} GB RAM -> engine {eng}")

    with tempfile.TemporaryDirectory(prefix="transcribe-") as tmp, contextlib.ExitStack() as held:
        try:
            src = sources.resolve(a.source, Path(tmp), a.lang.lower() if a.captions else None, a.cookies,
                                  not a.no_captions)
        except sources.SourceError as e:
            print(f"\nError: {e}", file=sys.stderr)
            return 2
        if src.segments:  # the video's captions: nothing to transcribe
            segs, lang, dur, took = src.segments, src.lang, src.duration, 0.0
        else:
            _one_at_a_time(held)
            lang = a.lang.lower()
            if lang == "auto":
                lang = engine.detect_language(str(src.audio), eng)
                print(f"Detected language: {lang}")
            eng, model, _ = engine.choose(quality, lang)
            print(f"Language {lang} -> model {model}")
            dur = engine.audio_duration(str(src.audio))
            print(f"Audio length: {ts(dur)}. Transcribing (first run downloads the model, ~1.6-3 GB)...")
            t0 = time.time()
            if a.speakers:
                segs = _with_speakers(str(src.audio), eng, model, lang, a.num_speakers)
            else:
                segs = engine.transcribe(str(src.audio), eng, model, lang)
            took = time.time() - t0

    if not segs:
        print("No speech was recognized.", file=sys.stderr)
        return 1
    txt, stamped = write_outputs(segs, a.title or src.title, a.out or DEFAULT_OUT, lang, src.origin)
    speed = f" ({dur / took:.1f}x real time)" if took and dur else ""
    where = None if a.local or a.out else upload((txt, stamped), REMOTE)
    if a.report:
        import json
        a.report.write_text(json.dumps({"title": a.title or src.title, "lang": lang, "audio_seconds": round(dur),
                                        "took_seconds": round(took), "uploaded": bool(where),
                                        "source": src.origin, "note": src.note,
                                        "files": [str(x) for x in (where or (txt, stamped))]}, ensure_ascii=False))
    print(f"\nDone in {ts(took)}{speed}.")
    print("".join(f"  {x}\n" for x in (where or (txt, stamped))), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
