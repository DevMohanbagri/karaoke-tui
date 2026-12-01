"""Synced .lrc parser, Hinglish conversion, and multi-source lyrics provider chain.

Provider order (Metrolist-style):
  1. Local `.lrc` file / cache next to audio
  2. LRCLIB (`https://lrclib.net/api/search`)
  3. SimpMusic Lyrics API (`https://lyrics.simpmusic.org/api`)
  4. YouTube Music native lyrics (`ytmusicapi.get_lyrics`)
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from karaoke_tui.hinglish import (
    devanagari_to_hinglish,
    has_devanagari,
    transliterate_lrc_text,
)
from karaoke_tui.models import LyricLine, LyricsData
from karaoke_tui.ytmusic import fetch_ytmusic_lyrics

LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
SIMPMUSIC_API_BASE = "https://lyrics.simpmusic.org/api"

_TIME_TAG_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_OFFSET_RE = re.compile(r"^\[offset:\s*([+-]?\d+)\s*\]$", re.IGNORECASE)
_NOISE_PATTERNS = (
    re.compile(r"\b(?:pagalnew|pagalworld|djpunjab|mr-jatt|songs\.pk|mp3skull)\b", re.IGNORECASE),
    re.compile(r"\b(?:karaoke|instrumental|backing\s+track|minus\s+one|without\s+vocals?)\b", re.IGNORECASE),
    re.compile(r"\[[^\]]*(?:kbps|official|video|audio|lyrics|hd|4k|hq|karaoke|instrumental)[^\]]*\]", re.IGNORECASE),
    re.compile(r"\([^)]*(?:official|video|audio|lyrics|hd|4k|hq|kbps|karaoke|instrumental|feat\.?[^)]*)?\)", re.IGNORECASE),
    re.compile(r"https?://\S+|\bwww\.\S+|\.\w{2,4}$", re.IGNORECASE),
)


def parse_lrc_text(content: str) -> list[LyricLine]:
    """Parse standard .lrc text (`[mm:ss.xx] Line text`, multi-tags, and `[offset:ms]`)."""
    offset_sec = 0.0
    entries: list[tuple[float, str]] = []

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        offset_match = _OFFSET_RE.match(line)
        if offset_match:
            offset_sec = int(offset_match.group(1)) / 1000.0
            continue

        tags = list(_TIME_TAG_RE.finditer(line))
        if not tags:
            continue

        text = _TIME_TAG_RE.sub("", line).strip()
        for match in tags:
            minutes = int(match.group(1))
            seconds = int(match.group(2))
            frac_str = match.group(3)
            if not frac_str:
                frac = 0.0
            elif len(frac_str) == 1:
                frac = int(frac_str) / 10.0
            elif len(frac_str) == 2:
                frac = int(frac_str) / 100.0
            else:
                frac = int(frac_str[:3]) / 1000.0
            ts = max(0.0, minutes * 60.0 + seconds + frac - offset_sec)
            entries.append((ts, text))

    entries.sort(key=lambda item: item[0])

    lines: list[LyricLine] = []
    for idx, (ts, text) in enumerate(entries):
        end_t = entries[idx + 1][0] if idx + 1 < len(entries) else None
        lines.append(LyricLine(time=ts, text=text, end_time=end_t))
    return lines


def load_lrc_file(path: Path | None) -> list[LyricLine]:
    if path is None or not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    if has_devanagari(text):
        text = transliterate_lrc_text(text)
    return parse_lrc_text(text)


def find_local_lrc(audio_path: Path) -> Path | None:
    """Find an existing .lrc file alongside the audio file."""
    direct = audio_path.with_suffix(".lrc")
    if direct.exists():
        return direct

    stem_lower = audio_path.stem.lower()
    for suffix in ("_instrumental", "-instrumental", "_no_vocals", "-no_vocals", "_vocals", "-vocals"):
        if stem_lower.endswith(suffix):
            trimmed = audio_path.stem[: -len(suffix)]
            candidate = audio_path.with_name(f"{trimmed}.lrc")
            if candidate.exists():
                return candidate

    return None


def clean_search_text(text: str) -> str:
    """Clean filenames or noisy tags into a clean lyrics search query."""
    cleaned = text.replace("_", " ").strip()
    for pattern in _NOISE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"[\s\-|]+$", "", cleaned)
    cleaned = re.sub(r"^[\s\-|]+", "", cleaned)
    cleaned = re.sub(r"\s*-\s*", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _build_candidate_queries(
    audio_path: Path,
    title: str = "",
    artist: str = "",
    explicit_query: str | None = None,
) -> list[str]:
    candidates: list[str] = []
    if explicit_query and explicit_query.strip():
        candidates.append(explicit_query.strip())

    clean_title = clean_search_text(title) if title else ""
    primary_artist = clean_search_text(artist.split(",")[0]) if artist else ""
    clean_stem = clean_search_text(audio_path.stem)

    if clean_title and primary_artist:
        candidates.append(f"{clean_title} {primary_artist}")
    if clean_title:
        candidates.append(clean_title)
        first_part = clean_search_text(title.split("-")[0])
        if first_part and first_part.lower() != clean_title.lower():
            if primary_artist:
                candidates.append(f"{first_part} {primary_artist}")
            candidates.append(first_part)
    if clean_stem and clean_stem.lower() not in {"song", "track", "audio", "music", "output"}:
        # Avoid passing raw 11-char YouTube video IDs as search text
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", clean_stem):
            candidates.append(clean_stem)

    seen: set[str] = set()
    unique: list[str] = []
    for q in candidates:
        key = q.lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(q)
    return unique


def search_lrclib(query: str, timeout: float = 8.0) -> list[dict[str, Any]]:
    """Query the public LRCLIB search API (free, no API key required)."""
    params = urllib.parse.urlencode({"q": query})
    url = f"{LRCLIB_SEARCH_URL}?{params}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "karaoke-tui/0.2 (https://lrclib.net)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    return payload if isinstance(payload, list) else []


def search_simpmusic(
    video_id: str | None = None,
    query: str = "",
    timeout: float = 6.0,
) -> list[dict[str, Any]]:
    """Query the SimpMusic Lyrics API (`https://lyrics.simpmusic.org/api`) by videoId or search."""
    urls: list[str] = []
    if video_id and video_id.strip():
        vid = urllib.parse.quote(video_id.strip())
        urls.append(f"{SIMPMUSIC_API_BASE}/v1/{vid}")
    if query and query.strip():
        params = urllib.parse.urlencode({"q": query.strip()})
        urls.append(f"{SIMPMUSIC_API_BASE}/v1/search?{params}")

    headers = {
        "User-Agent": "SimpMusicLyrics/1.0",
        "Accept": "application/json",
    }

    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(payload, dict):
                data = payload.get("data")
                if isinstance(data, list):
                    return data
                if isinstance(data, dict):
                    return [data]
                return [payload]
            if isinstance(payload, list):
                return payload
        except Exception:
            continue
    return []


def _extract_simpmusic_texts(item: dict[str, Any]) -> tuple[str | None, str | None]:
    synced = (
        item.get("syncedLyrics")
        or item.get("synced")
        or item.get("lrc")
        or ""
    )
    plain = (
        item.get("plainLyrics")
        or item.get("plainLyric")
        or item.get("plain")
        or ""
    )
    synced_str = str(synced).strip() if synced else None
    plain_str = str(plain).strip() if plain else None
    return synced_str or None, plain_str or None


def _pick_best_match(
    results: list[dict[str, Any]],
    target_duration: float = 0.0,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Choose the best result, preferring Latin/Hinglish synced lyrics over Devanagari."""
    synced_candidates: list[tuple[int, int, float, int, str, dict[str, Any]]] = []
    plain_candidates: list[tuple[int, int, float, str, dict[str, Any]]] = []

    for item in results:
        if not isinstance(item, dict):
            continue
        dur = float(item.get("duration") or item.get("durationSeconds") or 0.0)
        dur_diff = abs(dur - target_duration) if (target_duration > 0.0 and dur > 0.0) else 0.0
        if target_duration <= 0.0 or dur <= 0.0:
            dur_bucket = 0
        elif dur_diff <= 10.0:
            dur_bucket = 0
        elif dur_diff <= 25.0:
            dur_bucket = 1
        else:
            dur_bucket = 2

        synced, plain = _extract_simpmusic_texts(item)
        if synced:
            parsed = parse_lrc_text(synced)
            non_empty = sum(1 for ln in parsed if ln.text)
            if non_empty > 0:
                is_dev = 1 if has_devanagari(synced) else 0
                tier = is_dev if dur_bucket <= 1 else (2 + is_dev)
                synced_candidates.append((tier, dur_bucket, dur_diff, -non_empty, synced, item))
                continue

        if plain:
            is_dev = 1 if has_devanagari(plain) else 0
            tier = is_dev if dur_bucket <= 1 else (2 + is_dev)
            plain_candidates.append((tier, dur_bucket, dur_diff, plain, item))

    if synced_candidates:
        synced_candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        _, _, _, _, synced_text, meta = synced_candidates[0]
        return synced_text, None, meta

    if plain_candidates:
        plain_candidates.sort(key=lambda x: (x[0], x[1], x[2]))
        _, _, _, plain_text, meta = plain_candidates[0]
        return None, plain_text, meta

    return None, None, None


def _ensure_hinglish_lrc(raw: str, cache_path: Path | None = None) -> tuple[str, bool]:
    """Transliterate Devanagari in LRC text to Hinglish and persist to `cache_path` once."""
    if not has_devanagari(raw):
        return raw, False
    converted = transliterate_lrc_text(raw)
    if cache_path is not None:
        try:
            cache_path.write_text(converted, encoding="utf-8")
        except OSError:
            pass
    return converted, True


def _cache_and_build_synced(raw_lrc: str, audio_path: Path, source_name: str) -> LyricsData | None:
    converted = transliterate_lrc_text(raw_lrc) if has_devanagari(raw_lrc) else raw_lrc.rstrip() + "\n"
    parsed = parse_lrc_text(converted)
    if not parsed:
        return None
    cache_path = audio_path.with_suffix(".lrc")
    try:
        cache_path.write_text(converted, encoding="utf-8")
    except OSError:
        cache_path = None
    return LyricsData(lines=parsed, source=source_name, path=cache_path)


def _build_plain(raw_plain: str, source_name: str) -> LyricsData | None:
    plain_lines = [devanagari_to_hinglish(ln.strip()) for ln in raw_plain.splitlines() if ln.strip()]
    if not plain_lines:
        return None
    return LyricsData(plain_lines=plain_lines, source=source_name)


def resolve_lyrics(
    audio_path: Path,
    *,
    lyrics_path: Path | None = None,
    title: str = "",
    artist: str = "",
    duration: float = 0.0,
    query: str | None = None,
    video_id: str | None = None,
    fetch_online: bool = True,
    timeout: float = 8.0,
) -> LyricsData:
    """Resolve Hinglish lyrics via: Local .lrc -> LRCLIB -> SimpMusic -> YouTube Music."""
    # 1a. Explicit --lyrics file
    if lyrics_path is not None:
        lp = Path(lyrics_path).expanduser().resolve()
        if lp.exists():
            raw = lp.read_text(encoding="utf-8", errors="replace")
            raw, _ = _ensure_hinglish_lrc(raw, cache_path=None)
            parsed = parse_lrc_text(raw)
            if parsed:
                return LyricsData(lines=parsed, source=lp.name, path=lp)
            plain_data = _build_plain(raw, lp.name)
            if plain_data:
                plain_data.path = lp
                return plain_data

    # 1b. Local sibling .lrc cache (skip if user explicitly passed --query)
    if not query:
        local = find_local_lrc(audio_path)
        if local is not None:
            raw = local.read_text(encoding="utf-8", errors="replace")
            raw, _ = _ensure_hinglish_lrc(raw, cache_path=local)
            parsed = parse_lrc_text(raw)
            if parsed:
                return LyricsData(lines=parsed, source="synced", path=local)
            plain_data = _build_plain(raw, "plain")
            if plain_data:
                plain_data.path = local
                return plain_data

    if not fetch_online:
        return LyricsData(source="none")

    queries = _build_candidate_queries(audio_path, title=title, artist=artist, explicit_query=query)
    primary_query = queries[0] if queries else clean_search_text(title or audio_path.stem)

    best_dev_synced: tuple[str, str] | None = None  # (raw_lrc, source_label)
    best_plain: tuple[str, str] | None = None       # (raw_plain, source_label)

    # 2. Provider: LRCLIB (prefer native Latin/Hinglish synced)
    for candidate_q in queries:
        try:
            results = search_lrclib(candidate_q, timeout=timeout)
        except Exception:
            continue
        if not results:
            continue

        synced_text, plain_text, _ = _pick_best_match(results, target_duration=duration)
        if synced_text:
            if not has_devanagari(synced_text):
                built = _cache_and_build_synced(synced_text, audio_path, "LRCLIB")
                if built:
                    return built
            elif best_dev_synced is None:
                best_dev_synced = (synced_text, "LRCLIB · Hinglish")
        elif plain_text and best_plain is None:
            best_plain = (plain_text, "LRCLIB · plain")

    # 3. Provider fallback: SimpMusic Lyrics API
    simp_results = search_simpmusic(video_id=video_id, query=primary_query, timeout=min(6.0, timeout))
    if simp_results:
        synced_text, plain_text, _ = _pick_best_match(simp_results, target_duration=duration)
        if synced_text:
            if not has_devanagari(synced_text):
                built = _cache_and_build_synced(synced_text, audio_path, "SimpMusic")
                if built:
                    return built
            elif best_dev_synced is None:
                best_dev_synced = (synced_text, "SimpMusic · Hinglish")
        elif plain_text and best_plain is None:
            best_plain = (plain_text, "SimpMusic · plain")

    # If we found Devanagari synced lyrics from LRCLIB or SimpMusic, transliterate & cache now
    if best_dev_synced is not None:
        raw_lrc, label = best_dev_synced
        built = _cache_and_build_synced(raw_lrc, audio_path, label)
        if built:
            return built

    # 4. Final fallback: YouTube Music native lyrics via ytmusicapi.get_lyrics()
    yt_synced, yt_plain = fetch_ytmusic_lyrics(video_id=video_id, query=primary_query)
    if yt_synced:
        label = "YTMusic · Hinglish" if has_devanagari(yt_synced) else "YTMusic"
        built = _cache_and_build_synced(yt_synced, audio_path, label)
        if built:
            return built
    if yt_plain and best_plain is None:
        best_plain = (yt_plain, "YTMusic · plain")

    if best_plain is not None:
        raw_plain, label = best_plain
        plain_data = _build_plain(raw_plain, label)
        if plain_data:
            return plain_data

    return LyricsData(source="none")


def get_lyric_window(
    lines: list[LyricLine],
    song_time: float,
    prev_count: int = 2,
    upcoming_count: int = 4,
) -> tuple[list[LyricLine], LyricLine | None, list[LyricLine]]:
    """Return `(previous_lines, current_line, upcoming_lines)` synced to `song_time`.

    Empty timestamp lines (instrumental breaks in LRC files) are preserved as `current_line`
    so pauses display cleanly, while skipped when collecting previous/upcoming preview lines.
    """
    if not lines:
        return [], None, []

    active_idx = -1
    for idx, line in enumerate(lines):
        if line.time <= song_time:
            active_idx = idx
        else:
            break

    if active_idx < 0:
        upcoming = [ln for ln in lines if ln.text][:upcoming_count]
        return [], None, upcoming

    current_line = lines[active_idx]

    prev_lines: list[LyricLine] = []
    for idx in range(active_idx - 1, -1, -1):
        if lines[idx].text:
            prev_lines.append(lines[idx])
            if len(prev_lines) >= prev_count:
                break
    prev_lines.reverse()

    upcoming = [ln for ln in lines[active_idx + 1 :] if ln.text][:upcoming_count]
    return prev_lines, current_line, upcoming
