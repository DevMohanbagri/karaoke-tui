"""Lightweight YouTube Music search (ytmusicapi), yt-dlp caching, and native lyrics fallback."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ProgressCallback = Callable[[str], None]
_AUDIO_EXTS = (".m4a", ".opus", ".webm", ".mp3", ".ogg", ".wav", ".flac")
_SAFE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,32}$")


def sanitize_video_id(video_id: str) -> str:
    """Validate and return a safe YouTube video ID (prevents path traversal / flag injection)."""
    vid = (video_id or "").strip()
    if not _SAFE_VIDEO_ID_RE.fullmatch(vid):
        raise ValueError(f"Invalid or unsupported track ID: {video_id!r}")
    return vid


def _extract_video_id(item: dict[str, Any]) -> str:
    """Extract a valid video ID across ytmusicapi song/video/playlist result shapes."""
    candidates = [
        item.get("videoId"),
        item.get("id"),
        (item.get("playlistItemData") or {}).get("videoId")
        if isinstance(item.get("playlistItemData"), dict)
        else None,
    ]
    for raw in candidates:
        vid = str(raw or "").strip()
        if _SAFE_VIDEO_ID_RE.fullmatch(vid):
            return vid
    return ""


@dataclass(slots=True)
class YTMusicTrack:
    video_id: str
    title: str
    artist: str
    duration_seconds: int
    duration_text: str
    is_karaoke: bool = False


def get_yt_cache_dir(create: bool = True) -> Path:
    """Return local YouTube audio cache directory (`~/.cache/karaoke`)."""
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    path = base / "karaoke"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _parse_duration_seconds(item: dict[str, Any]) -> tuple[int, str]:
    dur_text = str(item.get("duration") or "").strip()
    dur_sec = item.get("duration_seconds")
    if isinstance(dur_sec, (int, float)) and dur_sec > 0:
        sec = int(dur_sec)
        if not dur_text:
            dur_text = f"{sec // 60}:{sec % 60:02d}"
        return sec, dur_text

    if dur_text and ":" in dur_text:
        parts = dur_text.split(":")
        try:
            nums = [int(p) for p in parts]
            if len(nums) == 2:
                return nums[0] * 60 + nums[1], dur_text
            if len(nums) == 3:
                return nums[0] * 3600 + nums[1] * 60 + nums[2], dur_text
        except ValueError:
            pass
    return 0, dur_text or "--:--"


def _extract_artists(item: dict[str, Any]) -> str:
    artists = item.get("artists") or []
    names = [str(a.get("name", "")).strip() for a in artists if isinstance(a, dict) and a.get("name")]
    return ", ".join(names) if names else "Unknown Artist"


def search_ytmusic(
    query: str,
    *,
    karaoke_mode: bool = False,
    limit: int = 8,
) -> list[YTMusicTrack]:
    """Search YouTube Music without authentication or API keys."""
    from ytmusicapi import YTMusic

    q = query.strip()
    if not q:
        return []

    search_q = q
    if karaoke_mode and "karaoke" not in q.lower() and "instrumental" not in q.lower():
        search_q = f"{q} karaoke instrumental"

    yt = YTMusic()
    raw_items: list[dict[str, Any]] = []

    if karaoke_mode:
        # Karaoke instrumentals appear under both videos and songs on YouTube Music
        for flt in ("videos", "songs"):
            try:
                raw_items.extend(yt.search(search_q, filter=flt, limit=limit))
            except Exception:
                continue
    else:
        try:
            raw_items.extend(yt.search(search_q, filter="songs", limit=limit))
        except Exception:
            pass
        if not raw_items:
            try:
                raw_items.extend(yt.search(search_q, limit=limit))
            except Exception:
                pass

    tracks: list[YTMusicTrack] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        vid = _extract_video_id(item)
        title = str(item.get("title") or "").strip()
        if not vid or not title or vid in seen:
            continue
        seen.add(vid)
        dur_sec, dur_text = _parse_duration_seconds(item)
        tracks.append(
            YTMusicTrack(
                video_id=vid,
                title=title,
                artist=_extract_artists(item),
                duration_seconds=dur_sec,
                duration_text=dur_text,
                is_karaoke=karaoke_mode,
            )
        )
        if len(tracks) >= limit:
            break
    return tracks


def find_matching_official_track(
    query: str,
    *,
    target_duration: float = 0.0,
    exclude_video_id: str = "",
) -> YTMusicTrack | None:
    """Find the best matching official vocal track on YouTube Music for a karaoke song.

    Prefers non-karaoke official song results with duration closest to `target_duration`
    so the extracted vocal pitch contour aligns cleanly with the karaoke backing track.
    """
    cleaned = re.sub(
        r"\b(?:karaoke|instrumental|backing\s+track|minus\s+one|without\s+vocals?|lyrics)\b",
        " ",
        query or "",
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None

    try:
        candidates = search_ytmusic(cleaned, karaoke_mode=False, limit=6)
    except Exception:
        return None

    filtered: list[YTMusicTrack] = []
    for tr in candidates:
        if exclude_video_id and tr.video_id == exclude_video_id:
            continue
        title_low = tr.title.lower()
        if any(tok in title_low for tok in ("karaoke", "instrumental", "minus one")):
            continue
        filtered.append(tr)

    if not filtered:
        return None

    if target_duration > 0.0:
        ranked = sorted(
            enumerate(filtered),
            key=lambda pair: (
                0
                if (pair[1].duration_seconds > 0 and abs(pair[1].duration_seconds - target_duration) <= 30.0)
                else 1,
                abs(pair[1].duration_seconds - target_duration) if pair[1].duration_seconds > 0 else 9999.0,
                pair[0],
            ),
        )
        return ranked[0][1]

    return filtered[0]


def find_cached_track_audio(video_id: str, cache_dir: Path | None = None) -> Path | None:
    """Return cached audio path for `video_id` if already downloaded."""
    try:
        safe_id = sanitize_video_id(video_id)
    except ValueError:
        return None
    root = (cache_dir or get_yt_cache_dir(create=False)).resolve()
    if not root.exists():
        return None
    for ext in _AUDIO_EXTS:
        candidate = (root / f"{safe_id}{ext}").resolve()
        if candidate.parent == root and candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def download_track(
    track: YTMusicTrack,
    *,
    cache_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Download and cache a YouTube Music track locally using yt-dlp."""
    safe_id = sanitize_video_id(track.video_id)
    root = (cache_dir or get_yt_cache_dir(create=True)).resolve()
    root.mkdir(parents=True, exist_ok=True)

    cached = find_cached_track_audio(safe_id, cache_dir=root)
    if cached is not None:
        if on_progress:
            on_progress(f"Using cached audio for {track.title}...")
        return cached

    url = f"https://music.youtube.com/watch?v={safe_id}"
    out_tmpl = str(root / f"{safe_id}.%(ext)s")

    if on_progress:
        on_progress(f"Downloading audio: {track.title}...")

    try:
        import yt_dlp

        ydl_opts: dict[str, Any] = {
            "format": "bestaudio[ext=m4a]/bestaudio/best",
            "outtmpl": out_tmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "noprogress": True,
            "socket_timeout": 20,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except ImportError:
        yt_dlp_bin = shutil.which("yt-dlp")
        if not yt_dlp_bin:
            raise RuntimeError("yt-dlp is not installed. Run `uv sync` to install it.")
        proc = subprocess.run(
            [
                yt_dlp_bin,
                "-f",
                "bestaudio[ext=m4a]/bestaudio/best",
                "--no-playlist",
                "--quiet",
                "-o",
                out_tmpl,
                "--",
                url,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"yt-dlp failed: {proc.stderr.strip()}")

    downloaded = find_cached_track_audio(safe_id, cache_dir=root)
    if downloaded is None:
        for candidate in sorted(root.glob(f"{safe_id}.*")):
            resolved = candidate.resolve()
            if (
                resolved.parent == root
                and candidate.suffix not in (".json", ".lrc", ".part")
                and candidate.stat().st_size > 0
            ):
                downloaded = resolved
                break

    if downloaded is None:
        raise RuntimeError(f"Download completed but cached audio file for {safe_id} was not found.")

    meta_path = (root / f"{safe_id}.meta.json").resolve()
    if meta_path.parent == root:
        try:
            meta_path.write_text(
                json.dumps(
                    {
                        "video_id": safe_id,
                        "title": track.title,
                        "artist": track.artist,
                        "duration_seconds": track.duration_seconds,
                        "is_karaoke": track.is_karaoke,
                    }
                ),
                encoding="utf-8",
            )
        except OSError:
            pass

    return downloaded


def _format_lrc_timestamp(ms: float) -> str:
    sec_total = max(0.0, ms / 1000.0)
    minutes = int(sec_total // 60)
    seconds = sec_total - minutes * 60
    return f"[{minutes:02d}:{seconds:05.2f}]"


def fetch_ytmusic_lyrics(
    video_id: str | None = None,
    query: str = "",
) -> tuple[str | None, str | None]:
    """Fetch lyrics from YouTube Music via `ytmusicapi.get_lyrics()`.

    Returns `(synced_lrc, plain_text)`. Never raises.
    """
    try:
        from ytmusicapi import YTMusic

        yt = YTMusic()
        vid = (video_id or "").strip()
        if not vid and query.strip():
            hits = yt.search(query.strip(), filter="songs", limit=1)
            if hits and isinstance(hits[0], dict):
                vid = str(hits[0].get("videoId") or "").strip()
        if not vid:
            return None, None

        watch = yt.get_watch_playlist(videoId=vid)
        browse_id = watch.get("lyrics") if isinstance(watch, dict) else None
        if not browse_id:
            return None, None

        try:
            data = yt.get_lyrics(browse_id, timestamps=True)
        except TypeError:
            data = yt.get_lyrics(browse_id)

        if not isinstance(data, dict):
            return None, None

        raw_lyrics = data.get("lyrics")
        if not raw_lyrics:
            return None, None

        # Timestamped lyrics list returned when hasTimestamps=True
        if data.get("hasTimestamps") and isinstance(raw_lyrics, list):
            lrc_lines: list[str] = []
            for entry in raw_lyrics:
                start_ms = getattr(entry, "start_time", None)
                text = getattr(entry, "text", None)
                if start_ms is None and isinstance(entry, dict):
                    start_ms = entry.get("start_time")
                    text = entry.get("text")
                if start_ms is not None and text is not None:
                    lrc_lines.append(f"{_format_lrc_timestamp(float(start_ms))} {str(text).strip()}")
            if lrc_lines:
                return "\n".join(lrc_lines) + "\n", None

        if isinstance(raw_lyrics, str) and raw_lyrics.strip():
            return None, raw_lyrics.strip()
        if isinstance(raw_lyrics, list):
            joined = "\n".join(str(getattr(x, "text", x)).strip() for x in raw_lyrics if x)
            if joined.strip():
                return None, joined.strip()
    except Exception:
        pass
    return None, None
