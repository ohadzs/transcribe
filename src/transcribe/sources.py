"""Turn an input (local file, YouTube link, podcast link) into a local audio file + a title."""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from .engine import Segment, clean

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126 Safari/537.36"
AUDIO_EXT = {".mp3", ".m4a", ".wav", ".mp4", ".aac", ".ogg", ".flac", ".webm", ".mov", ".mkv", ".opus"}


class SourceError(Exception):
    """A problem the user should see as a plain message."""


@dataclass
class Source:
    audio: Path | None
    title: str
    segments: list[Segment] | None = None  # set when the text came from the video's captions
    lang: str | None = None
    duration: float = 0.0        # of the recording, when the text came from captions
    origin: str | None = None    # Panopto links only: "panopto" (its captions) or "local" (transcribed here)
    note: str | None = None      # why Panopto's captions were not used


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def _get_json(url: str) -> dict:
    return json.loads(_get(url))


def _download(url: str, dest: Path, label: str) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0) or None
        ctype = r.headers.get("Content-Type", "")
        ext = Path(urllib.parse.urlparse(r.geturl()).path).suffix.lower()
        if ext not in AUDIO_EXT:
            ext = ".m4a" if "mp4" in ctype or "m4a" in ctype else ".mp3"
        out = dest.with_suffix(ext)
        with open(out, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=label) as bar:
            while chunk := r.read(1 << 16):
                f.write(chunk)
                bar.update(len(chunk))
    return out


# ---------- local files ----------

def _local(path: Path) -> Source:
    if not path.exists():
        raise SourceError(f"File not found: {path}")
    return Source(audio=path.resolve(), title=path.stem)


# ---------- YouTube and anything else yt-dlp understands ----------

# YouTube sometimes answers the default client's stream with "HTTP 403: Forbidden";
# other player clients usually still work, so on failure retry through these in order.
YT_CLIENT_FALLBACKS = [None, "web_safari,android", "tv,web_embedded", "ios,mweb"]


def _is_youtube(url: str) -> bool:
    host = urllib.parse.urlparse(url).netloc.lower()
    return any(h in host for h in ("youtube.com", "youtu.be"))


def _norm_lang(code: str) -> str:
    base = code.split("-")[0].lower()
    return "he" if base == "iw" else base  # YouTube still uses the old Hebrew code


def _pick_track(info: dict, want: str) -> tuple[str, bool] | None:
    """(track, is_auto): the video's manual captions in the wanted (or its own) language,
    else YouTube's auto-generated ones in that language."""
    lang = want if want != "auto" else info.get("language") or ""
    lang = _norm_lang(lang) if lang else ""
    manual = [k for k in (info.get("subtitles") or {}) if k != "live_chat"]
    if not lang and len(manual) == 1:
        return manual[0], False
    hit = next((k for k in manual if _norm_lang(k) == lang), None)
    if hit:
        return hit, False
    auto = list(info.get("automatic_captions") or {})
    # Auto captions come translated into every language; "-orig" marks the spoken one.
    hit = next((k for k in auto if k.endswith("-orig") and (not lang or _norm_lang(k) == lang)), None)
    if not hit and lang:
        hit = next((k for k in auto if _norm_lang(k) == lang), None)
    return (hit, True) if hit else None


def _captions(exe: str, extra: list[str], url: str, info: dict, want: str, workdir: Path) -> tuple[list[Segment], str] | None:
    picked = _pick_track(info, want)
    if not picked:
        print("The video has no captions in its language -- transcribing instead.")
        return None
    track, is_auto = picked
    print(f"Using the video's {'auto-generated' if is_auto else 'manual'} captions ({track}) instead of transcribing.")
    r = subprocess.run(
        [exe, "--no-playlist", "--skip-download", "--write-auto-subs" if is_auto else "--write-subs",
         "--sub-langs", track, "--sub-format", "json3", *extra, "-o", str(workdir / "subs"), url],
        capture_output=True, text=True,
    )
    files = sorted(workdir.glob("subs*.json3"))
    if r.returncode != 0 or not files:
        print("Could not download the captions -- transcribing instead.")
        return None
    segs = []
    for ev in json.loads(files[0].read_text(encoding="utf-8")).get("events", []):
        text = clean("".join(x.get("utf8", "") for x in ev.get("segs") or []).replace("\n", " "))
        if text:
            start = ev.get("tStartMs", 0) / 1000
            segs.append(Segment(start, start + ev.get("dDurationMs", 0) / 1000, text))
    return (segs, _norm_lang(track)) if segs else None


def _is_panopto(url: str) -> bool:
    u = urllib.parse.urlparse(url)
    return "panopto." in u.netloc.lower() and re.search(r"/(Viewer|Embed)\.aspx$", u.path, re.I) is not None


CAPTIONS_MAX_MISSING = 600   # captions ending this long (seconds) before the recording does are cut off
_SRT_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{3}) --> (\d+):(\d\d):(\d\d)[,.](\d{3})")
_CUE_NAME = re.compile(r"([^:\n]{1,60}):(?: |$)")


def parse_srt(text: str) -> list[Segment]:
    """Panopto's captions. Every cue starts with the speaker's account name ("Dana Levi: ..."): the name is dropped,
    and only a change of speaker is kept (Segment.speaker), as a paragraph break."""
    cues = []
    for block in re.split(r"\n\s*\n", text.lstrip("\ufeff").replace("\r\n", "\n")):
        m = _SRT_TIME.search(block)
        if not m:
            continue
        h1, m1, s1, f1, h2, m2, s2, f2 = map(int, m.groups())
        body = " ".join(block[m.end():].split())
        body = re.sub(r"^\W*auto-?generated transcript\w*\W*", "", body, flags=re.I)
        if body:
            cues.append((h1 * 3600 + m1 * 60 + s1 + f1 / 1000, h2 * 3600 + m2 * 60 + s2 + f2 / 1000, body))
    names = [_CUE_NAME.match(c[2]) for c in cues]
    named = bool(cues) and sum(1 for n in names if n) >= 0.9 * len(cues)  # else a colon is just part of the speech
    ids: dict[str, int] = {}
    segs = []
    for (start, end, body), n in zip(cues, names):
        who = None
        if named and n:
            who = ids.setdefault(n[1], len(ids) + 1)
            body = body[n.end():].strip()
        if body:
            segs.append(Segment(start, end, body, who))
    return segs


def captions_problem(segs: list[Segment], duration: float) -> str | None:
    """None when usable. A late start is fine: the recording often starts before the class does."""
    if not segs:
        return "Panopto's captions file is empty"
    missing = duration - max(s.end for s in segs)
    if missing > CAPTIONS_MAX_MISSING:
        return f"Panopto's captions stop {round(missing / 60)} minutes before the end of the recording"
    return None


def _panopto_captions(exe: str, extra: list[str], url: str, info: dict, workdir: Path) -> tuple[list[Segment], str | None]:
    """(segments, None), or ([], why there are no usable captions). The language Panopto states is ignored: it says
    en-US for Hebrew too."""
    if not info.get("subtitles"):
        return [], "Panopto has no captions for this recording"
    for _ in range(2):
        r = subprocess.run([exe, "--no-playlist", "--skip-download", "--write-subs", "--sub-langs", "all",
                            "--sub-format", "srt/best", *extra, "-o", str(workdir / "subs.%(ext)s"), url],
                           capture_output=True, text=True)
        files = sorted(workdir.glob("subs*.srt"))
        if r.returncode == 0 and files:
            break
    else:
        return [], "Panopto's captions could not be downloaded"
    segs = max((parse_srt(f.read_text(encoding="utf-8", errors="replace")) for f in files), key=len)
    why = captions_problem(segs, float(info.get("duration") or 0))
    return ([], why) if why else (segs, None)


def _panopto_cookies(refresh: bool = False) -> list[str]:
    """Panopto recordings sit behind the institution's login. yt-dlp takes the session as a cookies file:
    TRANSCRIBE_PANOPTO_COOKIES (Netscape format). TRANSCRIBE_PANOPTO_LOGIN is an optional command that
    (re)writes that file -- run once when the file is missing, or when a download with it fails."""
    path = os.environ.get("TRANSCRIBE_PANOPTO_COOKIES")
    login = os.environ.get("TRANSCRIBE_PANOPTO_LOGIN")
    if not path:
        return []
    f = Path(path).expanduser()
    if login and (refresh or not f.exists()):
        print("Signing in to Panopto...")
        if subprocess.run(login, shell=True).returncode != 0:
            raise SourceError("Panopto sign-in failed (TRANSCRIBE_PANOPTO_LOGIN).")
    return ["--cookies", str(f)] if f.exists() else []


def _yt_dlp(url: str, workdir: Path, captions: str | None = None, cookies: str | None = None,
            panopto_captions: bool = True) -> Source:
    # Prefer the yt-dlp bundled with this tool (kept current with it) over a system one.
    bundled = Path(sys.executable).parent / "yt-dlp"
    exe = str(bundled) if bundled.exists() else (shutil.which("yt-dlp") or "yt-dlp")
    panopto = _is_panopto(url)
    base = ["--cookies", str(Path(cookies).expanduser())] if cookies else (_panopto_cookies() if panopto else [])
    clients = YT_CLIENT_FALLBACKS if _is_youtube(url) else [None]
    if panopto and not cookies and os.environ.get("TRANSCRIBE_PANOPTO_LOGIN"):
        clients = [None, "relogin"]  # a stale session: sign in again once and retry
    # Panopto serves only video+audio streams; the smallest one has the same audio.
    fmt = "bestaudio/worst" if panopto else "bestaudio/best"
    out = workdir / "download.%(ext)s"
    title, last_err, note = None, "", None
    for i, client in enumerate(clients):
        if client == "relogin":
            print("Panopto refused the saved session -- signing in again.")
            base, client = _panopto_cookies(refresh=True), None
        extra = base + (["--extractor-args", f"youtube:player_client={client}"] if client else [])
        if i:
            print(f"Retrying with YouTube player client: {client}")
        if title is None:
            info = subprocess.run(
                # yt-dlp lists Panopto's captions only when asked for subtitles; nothing is downloaded here.
                [exe, "--no-playlist", "--dump-single-json", *(["--write-subs"] if panopto else []), *extra, url],
                capture_output=True, text=True,
            )
            if info.returncode != 0:
                last_err = info.stderr.strip()[-500:]
                continue
            meta = json.loads(info.stdout)
            title = meta.get("title") or "audio"
            if captions and _is_youtube(url):
                got = _captions(exe, extra, url, meta, captions, workdir)
                if got:
                    return Source(audio=None, title=title, segments=got[0], lang=got[1])
            if panopto and panopto_captions:
                segs, note = _panopto_captions(exe, extra, url, meta, workdir)
                if segs:
                    print("Using Panopto's captions.")
                    hebrew = sum(len(re.findall(r"[א-ת]", s.text)) for s in segs)
                    latin = sum(len(re.findall(r"[A-Za-z]", s.text)) for s in segs)
                    return Source(audio=None, title=title, segments=segs, lang="he" if hebrew > latin else "en",
                                  duration=float(meta.get("duration") or 0), origin="panopto")
                print(f"{note} -- transcribing instead.")
        for f in workdir.glob("download.*"):  # leftovers from a failed attempt
            f.unlink()
        print("Downloading audio...")
        dl = subprocess.run(
            [exe, "--no-playlist", "-f", fmt, "-x", "--audio-format", "m4a",
             *extra, "--progress", "--newline", "-o", str(out), url],
        )
        files = sorted(workdir.glob("download.*.m4a")) or sorted(workdir.glob("download.*"))
        if dl.returncode == 0 and files:
            return Source(audio=files[0], title=title, origin="local" if panopto else None, note=note)
        last_err = "Download failed (see the yt-dlp messages above)."
    if title is None:
        raise SourceError(f"Could not read this link:\n{last_err}")
    raise SourceError(last_err)


# ---------- podcasts: RSS feeds ----------

def _norm(s: str) -> str:
    return re.sub(r"[\W_]+", " ", s).strip().lower()


def _find_in_feed(feed_url: str, episode_title: str) -> tuple[str, str] | None:
    """Return (title, audio_url) of the best matching episode in the RSS feed."""
    try:
        root = ET.fromstring(_get(feed_url))
    except Exception:
        return None
    want = _norm(episode_title)
    best, best_score = None, 0.0
    for item in root.iter("item"):
        t = (item.findtext("title") or "").strip()
        enc = item.find("enclosure")
        if enc is None or not enc.get("url"):
            continue
        got = _norm(t)
        score = 1.0 if got == want else difflib.SequenceMatcher(None, want, got).ratio()
        if want and (want in got or got in want):
            score = max(score, 0.95)
        if score > best_score:
            best, best_score = (t, enc.get("url")), score
    return best if best_score >= 0.85 else None


def _itunes_feeds(show: str) -> list[str]:
    q = urllib.parse.urlencode({"term": show, "media": "podcast", "entity": "podcast", "limit": 10})
    res = _get_json(f"https://itunes.apple.com/search?{q}").get("results", [])
    want = _norm(show)
    res.sort(key=lambda r: -difflib.SequenceMatcher(None, want, _norm(r.get("collectionName", ""))).ratio())
    return [r["feedUrl"] for r in res if r.get("feedUrl")]


def _spotify(url: str, workdir: Path) -> Source:
    m = re.search(r"open\.spotify\.com/(?:intl-[a-z]+/)?episode/([A-Za-z0-9]+)", url)
    if not m:
        raise SourceError("Only Spotify *episode* links are supported (open.spotify.com/episode/...).")
    html = _get(f"https://open.spotify.com/embed/episode/{m.group(1)}").decode("utf-8", "replace")
    nd = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', html, re.S)
    try:
        ent = json.loads(nd.group(1))["props"]["pageProps"]["state"]["data"]["entity"]
        episode, show = ent["title"], ent["subtitle"]
    except Exception:
        raise SourceError("Could not read the episode details from Spotify.")
    print(f"Spotify episode: {episode!r} from show {show!r}")
    print("Looking for the same episode in the show's public RSS feed...")
    feeds = _itunes_feeds(show)
    for feed in feeds[:5]:
        hit = _find_in_feed(feed, episode)
        if hit:
            title, audio_url = hit
            print("Found it in the public feed.")
            return Source(audio=_download(audio_url, workdir / "download", "Downloading"), title=title)
    if not feeds:
        why = "the show is not listed in any public podcast directory"
    else:
        why = "the show's public RSS feed does not contain this episode"
    raise SourceError(
        f"This episode looks like a Spotify exclusive: {why}.\n"
        "There is no public audio file to download, so it cannot be transcribed.\n"
        "(Spotify's own audio is DRM-protected and this tool will not try to bypass it.)"
    )


def _apple(url: str, workdir: Path) -> Source:
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    ep_id = (q.get("i") or [None])[0]
    show_id = re.search(r"/id(\d+)", url)
    if ep_id:
        res = _get_json(f"https://itunes.apple.com/lookup?id={show_id.group(1) if show_id else ''}"
                        f"&entity=podcastEpisode&limit=300").get("results", [])
        for r in res:
            if str(r.get("trackId")) == ep_id and r.get("episodeUrl"):
                return Source(audio=_download(r["episodeUrl"], workdir / "download", "Downloading"),
                              title=r.get("trackName", "episode"))
    raise SourceError("Send a link to a specific Apple Podcasts episode (it contains '?i=').")


# ---------- dispatch ----------

def resolve(arg: str, workdir: Path, captions: str | None = None, cookies: str | None = None,
            panopto_captions: bool = True) -> Source:
    """captions: language code or "auto" to take a YouTube video's own captions instead of transcribing.
    cookies: a Netscape cookies file for yt-dlp (sites behind a login).
    panopto_captions: take a Panopto recording's own captions when it has usable ones; False always gets the audio."""
    if not re.match(r"^https?://", arg):
        return _local(Path(arg).expanduser())
    host = urllib.parse.urlparse(arg).netloc.lower()
    if "spotify.com" in host:
        return _spotify(arg, workdir)
    if "podcasts.apple.com" in host:
        return _apple(arg, workdir)
    path_ext = Path(urllib.parse.urlparse(arg).path).suffix.lower()
    if path_ext in AUDIO_EXT:  # direct link to an audio file
        name = urllib.parse.unquote(Path(urllib.parse.urlparse(arg).path).stem)
        return Source(audio=_download(arg, workdir / "download", "Downloading"), title=name)
    return _yt_dlp(arg, workdir, captions, cookies, panopto_captions)  # YouTube, Panopto and most podcast sites
