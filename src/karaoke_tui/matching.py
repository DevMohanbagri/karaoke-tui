"""Strict track-title normalization, phonetic matching, and duration validation.

Shared by lyrics providers (LRCLIB, SimpMusic) and YouTube Music official-track lookup
to prevent mismatched songs, karaoke-channel pollution, and non-Latin script misfires.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

from karaoke_tui.hinglish import has_devanagari

MAX_DURATION_DIFF_SECONDS = 15.0

_BRACKET_TAG_RE = re.compile(r"[\(\[\{【][^)\]\}】]*[\)\]\}】]")
_NOISE_PHRASES_RE = re.compile(
    r"\b(?:"
    r"with\s+scrolling\s+lyrics|with\s+lyrics|scrolling\s+lyrics|lyric\s+video|lyrics\s+video|lyrics|"
    r"full\s+karaoke|video\s+karaoke|karaoke\s+version|karaoke\s+track|karaoke|"
    r"instrumental\s+version|instrumental|backing\s+track|minus\s+one|without\s+vocals?|"
    r"official\s+music\s+video|official\s+video|official\s+audio|music\s+video|full\s+song|full\s+video|"
    r"male\s+key|female\s+key|male\s+version|female\s+version|high\s+scale|low\s+scale|"
    r"original\s+scale|lower\s+key|higher\s+key|unplugged|cover|reprise|slowed|reverb|lofi|lo-fi|"
    r"hd|hq|4k|uhd|1080p|720p|320\s*kbps|128\s*kbps|"
    r"pagalnew|pagalworld|djpunjab|mr-jatt|songs\.pk|mp3skull|"
    r"t-series|sony\s+music|zee\s+music|superhit\s+music|tips\s+official|yrf|vevo|topic|"
    r"sing\s*tunes|algorhythm\s+studio|introducing"
    r")\b",
    re.IGNORECASE,
)
_URL_EXT_RE = re.compile(r"https?://\S+|\bwww\.\S+|\.(?:mp3|wav|m4a|flac|ogg|opus|webm)$", re.IGNORECASE)
_CHANNEL_WORDS_RE = re.compile(
    r"\b(?:karaoke|instrumental|studio|tunes|records|entertainment|official|channel|videos?|"
    r"superhit|lyrics|introducing|vevo|topic|music\s+india|t-series|sony\s+music|zee\s+music)\b",
    re.IGNORECASE,
)
_STOP_WORDS = frozenset(
    {"the", "and", "from", "feat", "ft", "by", "song", "audio", "video", "track", "music", "version", "full"}
)
_WORD_RE = re.compile(r"[a-z0-9]+")


def clean_query_text(text: str) -> str:
    """Strip karaoke/YouTube noise, bracketed tags, URLs, and punctuation from a title or query."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("_", " ")
    s = _URL_EXT_RE.sub(" ", s)
    s = _BRACKET_TAG_RE.sub(" ", s)
    s = _NOISE_PHRASES_RE.sub(" ", s)
    s = re.sub(r"[|]+", " ", s)
    s = re.sub(r"[/\\•·~]+", " ", s)
    s = re.sub(r"\s*[-–—:]+\s*", " ", s)
    s = re.sub(r"[^\w\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -'")
    return s


def is_channel_name(artist: str) -> bool:
    """Return True if an artist field looks like a YouTube/karaoke channel rather than a singer."""
    if not artist or not artist.strip():
        return True
    low = artist.strip().lower()
    if low in {"unknown", "unknown artist", "various artists"}:
        return True
    return bool(_CHANNEL_WORDS_RE.search(artist))


def extract_clean_title_artist(raw_title: str, raw_artist: str = "") -> tuple[str, str]:
    """Extract cleaned `(song_title, artist)` from noisy YouTube/MP3 metadata.

    Handles pipe-delimited YouTube titles like:
      "Dillagi Lyrics | Rahat Fateh Ali Khan | Huma Qureshi" -> ("Dillagi", "Rahat Fateh Ali Khan")
      "TUM HI HO - Aashiqui 2 || Karaoke with Lyrics || AlgoRhythm Studio" -> ("TUM HI HO Aashiqui 2", "")
    """
    title_in = (raw_title or "").strip()
    artist_in = (raw_artist or "").strip()

    # Split on `||` or `|` to isolate the primary song segment from actors/channel trailers
    pipe_parts = [p.strip() for p in re.split(r"\s*\|\|?\s*", title_in) if p.strip()]
    primary_title_raw = pipe_parts[0] if pipe_parts else title_in
    clean_title = clean_query_text(primary_title_raw)

    # If the first segment became empty after stripping noise, fall back to whole cleaned title
    if not clean_title:
        clean_title = clean_query_text(title_in)

    # Use raw_artist only if it isn't a karaoke/reupload channel name
    clean_artist = ""
    if artist_in and not is_channel_name(artist_in):
        clean_artist = clean_query_text(artist_in.split(",")[0])

    # If artist was a channel name, check if the 2nd pipe segment names the real singer
    # (skip obvious actor/movie credits with multiple commas)
    if not clean_artist and len(pipe_parts) >= 2:
        seg2 = pipe_parts[1]
        if "," not in seg2 and not is_channel_name(seg2):
            cand_artist = clean_query_text(seg2)
            if cand_artist and 1 <= len(cand_artist.split()) <= 5:
                clean_artist = cand_artist

    return clean_title, clean_artist


def _phonetic_norm(text: str) -> str:
    """Normalize Hinglish/Latin spelling variants (baarish/barish, tumhe/tumhain, dil lagi/dillagi)."""
    s = clean_query_text(text).lower()
    s = re.sub(r"aa+", "a", s)
    s = re.sub(r"ee+", "i", s)
    s = re.sub(r"oo+", "u", s)
    s = re.sub(r"ai", "e", s)
    s = re.sub(r"([a-z])\1+", r"\1", s)
    return s


def _tokens(text: str) -> list[str]:
    norm = _phonetic_norm(text)
    toks = [w for w in _WORD_RE.findall(norm) if len(w) >= 2 and w not in _STOP_WORDS]
    return toks or [w for w in _WORD_RE.findall(norm) if w]


def text_similarity(expected: str, candidate: str) -> float:
    """Return similarity in [0.0, 1.0] robust to Hindi/Hinglish transliteration differences."""
    if not expected or not candidate:
        return 0.0

    exp_toks = _tokens(expected)
    cand_toks = _tokens(candidate)
    if not exp_toks or not cand_toks:
        return 0.0

    # Token coverage (handles when one title has extra words like movie name or chorus line)
    exp_set = set(exp_toks)
    cand_set = set(cand_toks)
    # Soft token match: exact or shared 4-char prefix (e.g., tumh/tumhe/tumhain)
    matched_exp = 0
    for et in exp_set:
        if et in cand_set or any(
            (len(et) >= 4 and len(ct) >= 4 and (et.startswith(ct[:4]) or ct.startswith(et[:4])))
            for ct in cand_set
        ):
            matched_exp += 1
    matched_cand = 0
    for ct in cand_set:
        if ct in exp_set or any(
            (len(ct) >= 4 and len(et) >= 4 and (ct.startswith(et[:4]) or et.startswith(ct[:4])))
            for et in exp_set
        ):
            matched_cand += 1

    cov_exp = matched_exp / len(exp_set)
    cov_cand = matched_cand / len(cand_set)
    token_score = 0.65 * max(cov_exp, cov_cand) + 0.35 * min(cov_exp, cov_cand)

    # Compact character similarity (handles "dillagi" vs "dil lagi")
    s1 = "".join(exp_toks)
    s2 = "".join(cand_toks)
    seq_score = difflib.SequenceMatcher(None, s1, s2).ratio()
    if s1 and s2 and (s1 in s2 or s2 in s1):
        seq_score = max(seq_score, min(len(s1), len(s2)) / max(len(s1), len(s2)) * 0.5 + 0.5)

    return max(token_score, seq_score)


def script_preference_tier(text: str) -> int:
    """Classify lyrics script priority:
    0 = Latin / Hinglish (preferred)
    1 = Devanagari (auto-transliterated cleanly to Hinglish)
    2 = Other non-Latin scripts (e.g., Urdu/Arabic/CJK)
    """
    if not text:
        return 2
    if has_devanagari(text):
        return 1

    latin = 0
    alpha = 0
    for ch in text:
        if ch.isalpha():
            alpha += 1
            if "A" <= ch <= "Z" or "a" <= ch <= "z":
                latin += 1
    if alpha == 0:
        return 2
    return 0 if (latin / alpha) >= 0.65 else 2


def score_track_candidate(
    *,
    expected_title: str,
    expected_artist: str,
    expected_duration: float,
    cand_title: str,
    cand_artist: str,
    cand_duration: float,
    raw_context_title: str = "",
    max_duration_diff: float = MAX_DURATION_DIFF_SECONDS,
) -> tuple[bool, float, float]:
    """Validate and score a candidate track/lyrics match.

    Returns `(accepted, match_score, duration_diff)`.
    Hard-rejects candidates whose duration differs by more than `max_duration_diff` (~15s)
    or whose title + artist similarity is below confidence threshold.
    """
    dur_diff = 0.0
    if expected_duration > 0.0 and cand_duration > 0.0:
        dur_diff = abs(cand_duration - expected_duration)
        if dur_diff > max_duration_diff:
            return False, 0.0, dur_diff

    title_sim = text_similarity(expected_title, cand_title) if expected_title else 0.0
    # Also check raw_context_title (e.g., karaoke title "TUMHAIN DILLAGI ... RAHAT FATEH ALI KHAN")
    if raw_context_title:
        title_sim = max(title_sim, text_similarity(raw_context_title, cand_title) * 0.92)

    artist_sim = 0.0
    have_expected_artist = bool(expected_artist and not is_channel_name(expected_artist))
    if have_expected_artist and cand_artist:
        artist_sim = text_similarity(expected_artist, cand_artist)
    elif cand_artist and raw_context_title:
        # Check if the candidate singer's name appears inside the YouTube title
        artist_sim = text_similarity(cand_artist, raw_context_title)

    # Hard confidence floor so random songs are never loaded
    if title_sim < 0.42:
        return False, 0.0, dur_diff

    if have_expected_artist and cand_artist and artist_sim < 0.25 and title_sim < 0.72:
        return False, 0.0, dur_diff

    # Duration proximity bonus (closer duration wins ties cleanly)
    dur_bonus = max(0.0, 1.0 - (dur_diff / max(1.0, max_duration_diff))) * 0.20 if (
        expected_duration > 0.0 and cand_duration > 0.0
    ) else 0.0

    combined = (0.65 * title_sim) + (0.35 * artist_sim if (have_expected_artist or artist_sim > 0.0) else 0.0) + dur_bonus
    return True, combined, dur_diff
