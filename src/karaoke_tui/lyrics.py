"""Synced .lrc parser, strict title/artist/duration matching, Hinglish conversion, and sync offset cache.

Provider order:
  1. Strict local `.lrc` cache (keyed by exact `video_id` or file hash, plus manual sibling `.lrc`)
  2. LRCLIB (`https://lrclib.net/api/search`)
  3. SimpMusic Lyrics API (`https://lyrics.simpmusic.org/api`)
  4. YouTube Music native lyrics (`ytmusicapi.get_lyrics`, only when exact `video_id` is known)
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
from karaoke_tui.matching import (
    MAX_DURATION_DIFF_SECONDS,
    clean_query_text,
    extract_clean_title_artist,
    score_track_candidate,
    script_preference_tier,
)
from karaoke_tui.models import LyricLine, LyricsData
from karaoke_tui.ytmusic import fetch_ytmusic_lyrics

LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
SIMPMUSIC_API_BASE = "https://lyrics.simpmusic.org/api"

_TIME_TAG_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_OFFSET_RE = re.compile(r"^\[offset:\s*([+-]?\d+)\s*\]$", re.IGNORECASE)
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_-]")


def _sanitize_cache_key(key: str | None) -> str:
    if not key:
        return ""
    return _SAFE_KEY_RE.sub("", key.strip())[:48]


def load_lyrics_offset(cache_dir: Path | None, cache_key: str | None) -> float:
    """Load saved per-song lyrics sync offset in seconds (0.0 if none saved)."""
    safe_key = _sanitize_cache_key(cache_key)
    if cache_dir is None or not safe_key:
        return 0.0
    sync_path = cache_dir / f"{safe_key}_sync.json"
    if not sync_path.exists():
        return 0.0
    try:
        data = json.loads(sync_path.read_text(encoding="utf-8"))
        val = float(data.get("lyrics_offset_s", 0.0))
        return max(-30.0, min(30.0, round(val, 2)))
    except Exception:
        return 0.0


def save_lyrics_offset(cache_dir: Path | None, cache_key: str | None, offset_s: float) -> Path | None:
    """Persist per-song lyrics sync offset in seconds under `cache_dir/<cache_key>_sync.json`."""
    safe_key = _sanitize_cache_key(cache_key)
    if cache_dir is None or not safe_key:
        return None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        sync_path = (cache_dir / f"{safe_key}_sync.json").resolve()
        if sync_path.parent != cache_dir.resolve():
            return None
        clamped = max(-30.0, min(30.0, round(float(offset_s), 2)))
        sync_path.write_text(json.dumps({"lyrics_offset_s": clamped}), encoding="utf-8")
        return sync_path
    except OSError:
        return None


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
    """Find an existing manual `.lrc` file alongside a local audio file."""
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
    """Clean filenames or noisy YouTube/MP3 tags into a normalized lyrics search query."""
    return clean_query_text(text)


def _build_candidate_queries(
    audio_path: Path,
    title: str = "",
    artist: str = "",
    hint_query: str | None = None,
) -> tuple[list[str], str, str]:
    """Return `(queries, expected_title, expected_artist)` with karaoke/channel noise stripped."""
    clean_title, clean_artist = extract_clean_title_artist(title, artist)
    clean_hint = clean_query_text(hint_query or "")
    clean_stem = clean_query_text(audio_path.stem)

    expected_title = clean_hint or clean_title or (
        clean_stem
        if clean_stem
        and clean_stem.lower() not in {"song", "track", "audio", "music", "output"}
        and not re.fullmatch(r"[A-Za-z0-9_-]{11}", audio_path.stem)
        else ""
    )

    candidates: list[str] = []
    if clean_hint and clean_artist and clean_artist.lower() not in clean_hint.lower():
        candidates.append(f"{clean_hint} {clean_artist}")
    if clean_hint:
        candidates.append(clean_hint)
    if clean_title and clean_artist:
        candidates.append(f"{clean_title} {clean_artist}")
    if clean_title:
        candidates.append(clean_title)
        first_part = clean_query_text(title.split("-")[0])
        if first_part and first_part.lower() != clean_title.lower():
            if clean_artist:
                candidates.append(f"{first_part} {clean_artist}")
            candidates.append(first_part)
    if (
        clean_stem
        and clean_stem.lower() not in {"song", "track", "audio", "music", "output"}
        and not re.fullmatch(r"[A-Za-z0-9_-]{11}", audio_path.stem)
    ):
        candidates.append(clean_stem)

    seen: set[str] = set()
    unique: list[str] = []
    for q in candidates:
        key = q.lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(q)
    return unique, expected_title, clean_artist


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


def _extract_provider_texts(item: dict[str, Any]) -> tuple[str | None, str | None]:
    synced = item.get("syncedLyrics") or item.get("synced") or item.get("lrc") or ""
    plain = item.get("plainLyrics") or item.get("plainLyric") or item.get("plain") or ""
    synced_str = str(synced).strip() if synced else None
    plain_str = str(plain).strip() if plain else None
    return synced_str or None, plain_str or None


def _pick_best_match(
    results: list[dict[str, Any]],
    *,
    expected_title: str = "",
    expected_artist: str = "",
    raw_context_title: str = "",
    target_duration: float = 0.0,
    max_duration_diff: float = MAX_DURATION_DIFF_SECONDS,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Select the highest-confidence lyrics match using strict title + artist + <=15s duration check.

    Prefers Latin/Hinglish (tier 0) -> Devanagari (tier 1, transliterated to Hinglish) -> other scripts,
    and within the same script tier prioritizes closest track duration + highest title/artist match score.
    Returns `(None, None, None)` if no candidate passes strict validation.
    """
    # Tuple key: (script_tier, round_dur_diff, -match_score, -non_empty_lines, text, item)
    synced_candidates: list[tuple[int, float, float, int, str, dict[str, Any]]] = []
    plain_candidates: list[tuple[int, float, float, str, dict[str, Any]]] = []

    for item in results:
        if not isinstance(item, dict):
            continue

        cand_title = str(item.get("trackName") or item.get("title") or item.get("name") or "").strip()
        cand_artist = str(item.get("artistName") or item.get("artist") or "").strip()
        cand_dur = float(item.get("duration") or item.get("durationSeconds") or 0.0)

        # Enforce strict title + artist + <=15s duration gate when candidate metadata is present
        if expected_title and cand_title:
            accepted, match_score, dur_diff = score_track_candidate(
                expected_title=expected_title,
                expected_artist=expected_artist,
                expected_duration=target_duration,
                cand_title=cand_title,
                cand_artist=cand_artist,
                cand_duration=cand_dur,
                raw_context_title=raw_context_title,
                max_duration_diff=max_duration_diff,
            )
            if not accepted:
                continue
        else:
            dur_diff = abs(cand_dur - target_duration) if (target_duration > 0.0 and cand_dur > 0.0) else 0.0
            if target_duration > 0.0 and cand_dur > 0.0 and dur_diff > max_duration_diff:
                continue
            match_score = 0.5

        synced, plain = _extract_provider_texts(item)
        if synced:
            parsed = parse_lrc_text(synced)
            non_empty = sum(1 for ln in parsed if ln.text)
            if non_empty > 0:
                s_tier = script_preference_tier(synced)
                # Prefer closest duration within 3s buckets, then best title/artist match
                dur_rank = round(dur_diff / 2.0) * 2.0
                synced_candidates.append((s_tier, dur_rank, -match_score, -non_empty, synced, item))
                continue

        if plain:
            s_tier = script_preference_tier(plain)
            dur_rank = round(dur_diff / 2.0) * 2.0
            plain_candidates.append((s_tier, dur_rank, -match_score, plain, item))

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


def _resolve_cache_lrc_path(
    audio_path: Path,
    cache_dir: Path | None = None,
    cache_key: str | None = None,
) -> Path:
    """Return strict cache path keyed by `cache_key` (exact video_id or file hash)."""
    safe_key = _sanitize_cache_key(cache_key)
    if cache_dir is not None and safe_key:
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"{safe_key}.lrc"
    return audio_path.with_suffix(".lrc")


def _cache_and_build_synced(
    raw_lrc: str,
    *,
    cache_path: Path,
    source_name: str,
) -> LyricsData | None:
    converted = transliterate_lrc_text(raw_lrc) if has_devanagari(raw_lrc) else raw_lrc.rstrip() + "\n"
    parsed = parse_lrc_text(converted)
    if not parsed:
        return None
    saved_path: Path | None = cache_path
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(converted, encoding="utf-8")
    except OSError:
        saved_path = None
    return LyricsData(lines=parsed, source=source_name, path=saved_path)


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
    force_refetch: bool = False,
    video_id: str | None = None,
    cache_dir: Path | None = None,
    cache_key: str | None = None,
    fetch_online: bool = True,
    timeout: float = 8.0,
) -> LyricsData:
    """Resolve strictly matched Hinglish lyrics with per-video_id / per-hash caching."""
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

    cache_lrc_path = _resolve_cache_lrc_path(audio_path, cache_dir=cache_dir, cache_key=cache_key)

    # 1b. Strict per-song cache (or manual sibling .lrc next to local audio) unless explicitly overridden
    if not force_refetch:
        candidates_to_check: list[Path] = []
        if cache_lrc_path.exists():
            candidates_to_check.append(cache_lrc_path)
        sibling = find_local_lrc(audio_path)
        if sibling is not None and sibling not in candidates_to_check:
            candidates_to_check.append(sibling)

        for local in candidates_to_check:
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

    queries, expected_title, expected_artist = _build_candidate_queries(
        audio_path, title=title, artist=artist, hint_query=query
    )
    primary_query = queries[0] if queries else expected_title

    best_fallback_synced: tuple[int, str, str] | None = None  # (script_tier, raw_lrc, source_label)
    best_plain: tuple[int, str, str] | None = None            # (script_tier, raw_plain, source_label)

    # 2. Provider: LRCLIB (strict title + artist + <=15s duration gate; prefer Latin/Hinglish)
    for candidate_q in queries:
        try:
            results = search_lrclib(candidate_q, timeout=timeout)
        except Exception:
            continue
        if not results:
            continue

        synced_text, plain_text, _ = _pick_best_match(
            results,
            expected_title=expected_title,
            expected_artist=expected_artist,
            raw_context_title=title,
            target_duration=duration,
        )
        if synced_text:
            s_tier = script_preference_tier(synced_text)
            if s_tier == 0:
                built = _cache_and_build_synced(synced_text, cache_path=cache_lrc_path, source_name="LRCLIB")
                if built:
                    return built
            elif best_fallback_synced is None or s_tier < best_fallback_synced[0]:
                label = "LRCLIB · Hinglish" if s_tier == 1 else "LRCLIB"
                best_fallback_synced = (s_tier, synced_text, label)
        elif plain_text:
            s_tier = script_preference_tier(plain_text)
            if best_plain is None or s_tier < best_plain[0]:
                best_plain = (s_tier, plain_text, "LRCLIB · plain")

    # 3. Provider fallback: SimpMusic Lyrics API (same strict duration/title validation)
    simp_results = search_simpmusic(video_id=video_id, query=primary_query, timeout=min(6.0, timeout))
    if simp_results:
        synced_text, plain_text, _ = _pick_best_match(
            simp_results,
            expected_title=expected_title,
            expected_artist=expected_artist,
            raw_context_title=title,
            target_duration=duration,
        )
        if synced_text:
            s_tier = script_preference_tier(synced_text)
            if s_tier == 0:
                built = _cache_and_build_synced(synced_text, cache_path=cache_lrc_path, source_name="SimpMusic")
                if built:
                    return built
            elif best_fallback_synced is None or s_tier < best_fallback_synced[0]:
                label = "SimpMusic · Hinglish" if s_tier == 1 else "SimpMusic"
                best_fallback_synced = (s_tier, synced_text, label)
        elif plain_text:
            s_tier = script_preference_tier(plain_text)
            if best_plain is None or s_tier < best_plain[0]:
                best_plain = (s_tier, plain_text, "SimpMusic · plain")

    # Accept Devanagari synced match (transliterated cleanly to Hinglish) over non-Latin/plain
    if best_fallback_synced is not None and best_fallback_synced[0] <= 1:
        _, raw_lrc, label = best_fallback_synced
        built = _cache_and_build_synced(raw_lrc, cache_path=cache_lrc_path, source_name=label)
        if built:
            return built

    # 4. Final fallback: YouTube Music native lyrics (only when we have a verified video_id so it never guesses a wrong song)
    if video_id:
        yt_synced, yt_plain = fetch_ytmusic_lyrics(video_id=video_id)
        if yt_synced:
            s_tier = script_preference_tier(yt_synced)
            if s_tier <= 1:
                label = "YTMusic · Hinglish" if has_devanagari(yt_synced) else "YTMusic"
                built = _cache_and_build_synced(yt_synced, cache_path=cache_lrc_path, source_name=label)
                if built:
                    return built
        if yt_plain:
            s_tier = script_preference_tier(yt_plain)
            if best_plain is None or s_tier < best_plain[0]:
                best_plain = (s_tier, yt_plain, "YTMusic · plain")

    if best_plain is not None and best_plain[0] <= 1:
        _, raw_plain, label = best_plain
        plain_data = _build_plain(raw_plain, label)
        if plain_data:
            return plain_data

    # Refuse to load mismatched / wrong-script songs: return clean empty state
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
