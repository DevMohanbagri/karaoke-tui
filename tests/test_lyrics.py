"""Tests for .lrc parsing, Hinglish transliteration, LRCLIB ranking/caching, and lyric windowing."""

from __future__ import annotations

from pathlib import Path

from karaoke_tui import lyrics as lyrics_mod
from karaoke_tui.hinglish import devanagari_to_hinglish, has_devanagari, transliterate_lrc_text
from karaoke_tui.lyrics import (
    clean_search_text,
    find_local_lrc,
    get_lyric_window,
    load_lyrics_offset,
    parse_lrc_text,
    resolve_lyrics,
    save_lyrics_offset,
)
from karaoke_tui.matching import extract_clean_title_artist, script_preference_tier


def test_parse_lrc_and_lyric_window() -> None:
    content = """
[ti:Demo Song]
[offset:500]
[00:02.00]First line
[00:04.00]Second line
[00:05.50][00:12.50]Repeated chorus
[00:07.00]
[00:09.00]Bridge line
[00:10.50]Outro line
"""
    lines = parse_lrc_text(content)
    assert len(lines) == 7
    assert lines[0].time == 1.5

    # Active at 5.2s -> prev=["First line", "Second line"], cur="Repeated chorus", upcoming skips empty break
    prev, cur, upcoming = get_lyric_window(lines, 5.2, prev_count=2, upcoming_count=3)
    assert [p.text for p in prev] == ["First line", "Second line"]
    assert cur is not None and cur.text == "Repeated chorus"
    assert [u.text for u in upcoming] == ["Bridge line", "Outro line", "Repeated chorus"]

    # Before first lyric
    prev0, cur0, up0 = get_lyric_window(lines, 0.5, prev_count=2, upcoming_count=2)
    assert prev0 == []
    assert cur0 is None
    assert [u.text for u in up0] == ["First line", "Second line"]


def test_devanagari_to_hinglish_natural_schwa_deletion() -> None:
    assert devanagari_to_hinglish("तुम ही हो") == "tum hi ho"
    assert devanagari_to_hinglish("दिल मेरा है नासमझ कितना") == "dil mera hai nasamajh kitna"
    assert devanagari_to_hinglish("इस दर्द-ए-दिल की सिफारिश") == "is dard-e-dil ki sifarish"
    assert devanagari_to_hinglish("अब कर दे कोई यहाँ") == "ab kar de koi yahan"
    assert not has_devanagari(devanagari_to_hinglish("जो भीगा दे पूरी तरह"))

    lrc_in = "[00:01.00] तुम ही हो\n[00:04.50]\n[00:05.00] दिल मेरा है नासमझ कितना\n"
    lrc_out = transliterate_lrc_text(lrc_in)
    assert "[00:01.00] tum hi ho" in lrc_out
    assert "[00:05.00] dil mera hai nasamajh kitna" in lrc_out
    assert not has_devanagari(lrc_out)


def test_find_local_lrc(tmp_path: Path) -> None:
    lrc = tmp_path / "my_song.lrc"
    lrc.write_text("[00:01.00]Test\n", encoding="utf-8")
    inst = tmp_path / "my_song_no_vocals.wav"
    inst.write_bytes(b"")
    assert find_local_lrc(inst) == lrc


def test_clean_search_text() -> None:
    assert clean_search_text("Baarish - Yaariyan - PagalNew ") == "Baarish Yaariyan"
    assert clean_search_text("Song_Name (Official Video) [320kbps]") == "Song Name"
    assert clean_search_text("Tum Hi Ho (Male Key) [HD] Karaoke with Lyrics") == "Tum Hi Ho"

    title, artist = extract_clean_title_artist(
        "Dillagi Lyrics | Rahat Fateh Ali Khan | Huma Qureshi, Vidyut Jammwal |",
        "Superhit Music",
    )
    assert title == "Dillagi"
    assert artist == "Rahat Fateh Ali Khan"


def test_strict_duration_and_title_rejection_prevents_wrong_song(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "NTQPzvRrg5k.m4a"
    audio.write_bytes(b"fake")

    monkeypatch.setattr(lyrics_mod, "search_simpmusic", lambda **kwargs: [])
    monkeypatch.setattr(lyrics_mod, "fetch_ytmusic_lyrics", lambda **kwargs: (None, None))

    # Candidate 1: 15-minute Urdu Qawwali (>15s off -> MUST reject)
    # Candidate 2: Completely wrong song matching duration (low title sim -> MUST reject)
    # Candidate 3: Exact 300s Hinglish Dillagi (MUST accept)
    monkeypatch.setattr(
        lyrics_mod,
        "search_lrclib",
        lambda q, timeout=8.0: [
            {
                "trackName": "Tumhe Dillagi",
                "artistName": "Nusrat Fateh Ali Khan",
                "duration": 910.0,
                "syncedLyrics": "[00:53.15] تمہیں دل لگی بھول جانی پڑے گی\n",
            },
            {
                "trackName": "Completely Unrelated Song",
                "artistName": "Random Artist",
                "duration": 300.0,
                "syncedLyrics": "[00:05.00] Wrong lyrics here\n",
            },
            {
                "trackName": "Dillagi",
                "artistName": "Rahat Fateh Ali Khan",
                "duration": 299.0,
                "syncedLyrics": "[00:27.90] Tumhe Dillagi Bhool Jani Padegi\n",
            },
        ],
    )

    res = resolve_lyrics(
        audio,
        title="TUMHAIN DILLAGI BHOOL JAANI KARAOKE RAHAT FATEH ALI KHAN || Huma Qureshi",
        artist="Mahmood Babar Introducing Video Karaoke",
        duration=300.0,
        query="dillagi lyrics",
        cache_dir=tmp_path,
        cache_key="NTQPzvRrg5k",
    )
    assert res.has_synced
    assert res.lines[0].text == "Tumhe Dillagi Bhool Jani Padegi"
    assert (tmp_path / "NTQPzvRrg5k.lrc").exists()
    assert script_preference_tier("تمہیں دل لگی") == 2

    # When ONLY mismatched candidates exist -> return clean empty state (never a random song!)
    audio2 = tmp_path / "nomatch1234.m4a"
    audio2.write_bytes(b"fake")
    monkeypatch.setattr(
        lyrics_mod,
        "search_lrclib",
        lambda q, timeout=8.0: [
            {
                "trackName": "Totally Different Track",
                "artistName": "Other Singer",
                "duration": 240.0,
                "syncedLyrics": "[00:01.00] Wrong song\n",
            }
        ],
    )
    none_res = resolve_lyrics(
        audio2,
        title="My Rare Song",
        artist="My Artist",
        duration=240.0,
        cache_dir=tmp_path,
        cache_key="nomatch1234",
    )
    assert not none_res.has_synced
    assert not none_res.has_plain
    assert none_res.source == "none"


def test_per_song_lyrics_sync_offset_persistence(tmp_path: Path) -> None:
    assert load_lyrics_offset(tmp_path, "vid_abc123") == 0.0
    saved = save_lyrics_offset(tmp_path, "vid_abc123", -1.5)
    assert saved is not None and saved.exists()
    assert load_lyrics_offset(tmp_path, "vid_abc123") == -1.5
    # Different song key stays completely isolated
    assert load_lyrics_offset(tmp_path, "vid_other9") == 0.0


def test_lrclib_prefers_latin_over_devanagari(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "baarish.mp3"
    audio.write_bytes(b"fake")

    def fake_search(query: str, timeout: float = 8.0):
        return [
            {
                "trackName": "Baarish",
                "duration": 375.0,
                "syncedLyrics": "[00:00.69] यारियां वे\n[00:08.18] यारियां\n[00:14.00] दिल मेरा है\n",
            },
            {
                "trackName": "Baarish",
                "duration": 375.0,
                "syncedLyrics": "[00:00.04]Yaariyan ve yaariyan\n[00:14.00]Dil mera hai nasamajh\n",
            },
        ]

    monkeypatch.setattr(lyrics_mod, "search_lrclib", fake_search)
    res = resolve_lyrics(audio, title="Baarish", artist="Mohammed Irfan", duration=375.0)
    assert res.has_synced
    assert res.lines[0].text == "Yaariyan ve yaariyan"
    assert not has_devanagari((tmp_path / "baarish.lrc").read_text(encoding="utf-8"))


def test_lrclib_transliterates_devanagari_when_only_option_and_caches(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "hindi_only.mp3"
    audio.write_bytes(b"fake")

    calls: list[str] = []

    def fake_search(query: str, timeout: float = 8.0):
        calls.append(query)
        return [
            {
                "trackName": "Tum Hi Ho",
                "duration": 260.0,
                "syncedLyrics": "[00:01.00] तुम ही हो\n[00:05.00] अब तुम ही हो\n",
            }
        ]

    monkeypatch.setattr(lyrics_mod, "search_lrclib", fake_search)

    first = resolve_lyrics(audio, title="Tum Hi Ho", duration=260.0)
    assert first.has_synced
    assert first.lines[0].text == "tum hi ho"
    assert first.lines[1].text == "ab tum hi ho"
    cached_text = (tmp_path / "hindi_only.lrc").read_text(encoding="utf-8")
    assert not has_devanagari(cached_text)
    assert "tum hi ho" in cached_text

    # Second call uses cached Hinglish .lrc without hitting LRCLIB again
    calls_before_cache_hit = len(calls)
    second = resolve_lyrics(audio, title="Tum Hi Ho", duration=260.0)
    assert second.has_synced
    assert second.lines[0].text == "tum hi ho"
    assert len(calls) == calls_before_cache_hit


def test_lrclib_plain_and_offline_fallbacks(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "plain_only.mp3"
    audio.write_bytes(b"fake")

    monkeypatch.setattr(lyrics_mod, "search_simpmusic", lambda **kwargs: [])
    monkeypatch.setattr(lyrics_mod, "fetch_ytmusic_lyrics", lambda **kwargs: (None, None))
    monkeypatch.setattr(
        lyrics_mod,
        "search_lrclib",
        lambda q, timeout=8.0: [{"trackName": "Plain", "plainLyrics": "तुम ही हो\nदिल मेरा\n"}],
    )
    res = resolve_lyrics(audio, title="Plain", duration=120.0)
    assert not res.has_synced
    assert res.has_plain
    assert res.plain_lines == ["tum hi ho", "dil mera"]

    def failing_search(q: str, timeout: float = 8.0):
        raise OSError("network offline")

    monkeypatch.setattr(lyrics_mod, "search_lrclib", failing_search)
    none_res = resolve_lyrics(audio, title="Offline", duration=120.0)
    assert not none_res.has_synced
    assert not none_res.has_plain
    assert none_res.source == "none"


def test_lyrics_provider_chain_simpmusic_and_ytmusic_fallbacks(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "chain_test.mp3"
    audio.write_bytes(b"fake")

    # 1. LRCLIB empty -> SimpMusic returns synced Devanagari -> transliterated & cached!
    monkeypatch.setattr(lyrics_mod, "search_lrclib", lambda q, timeout=8.0: [])
    monkeypatch.setattr(
        lyrics_mod,
        "search_simpmusic",
        lambda **kwargs: [{"syncedLyrics": "[00:02.00] तुम ही हो\n[00:06.00] अब तुम ही हो\n"}],
    )
    monkeypatch.setattr(lyrics_mod, "fetch_ytmusic_lyrics", lambda **kwargs: (None, None))

    res_simp = resolve_lyrics(audio, title="Tum Hi Ho", video_id="fsiPzT50ZiM")
    assert res_simp.has_synced
    assert res_simp.lines[0].text == "tum hi ho"
    assert "SimpMusic" in res_simp.source
    assert (tmp_path / "chain_test.lrc").exists()

    # 2. LRCLIB & SimpMusic empty -> YouTube Music native lyrics fallback (transliterated to Hinglish)
    audio2 = tmp_path / "yt_fallback.mp3"
    audio2.write_bytes(b"fake")
    monkeypatch.setattr(lyrics_mod, "search_simpmusic", lambda **kwargs: [])
    monkeypatch.setattr(
        lyrics_mod,
        "fetch_ytmusic_lyrics",
        lambda **kwargs: (None, "हम तेरे बिन अब रह नहीं सकते\nतेरे बिन क्या वजूद मेरा"),
    )

    res_yt = resolve_lyrics(audio2, title="Tum Hi Ho", video_id="fsiPzT50ZiM")
    assert not res_yt.has_synced
    assert res_yt.has_plain
    assert "YTMusic" in res_yt.source
    assert not has_devanagari("\n".join(res_yt.plain_lines))
    assert "ham tere bin" in res_yt.plain_lines[0]
