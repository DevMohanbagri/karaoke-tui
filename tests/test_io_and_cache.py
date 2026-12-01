"""Tests for audio I/O, decoupled playback engine, and Rich UI rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from karaoke_tui import cli as cli_mod
from karaoke_tui import ytmusic as yt_mod
from karaoke_tui.audio.engine import AudioEngine
from karaoke_tui.audio.io import get_tempo_stretched_path, load_audio
from karaoke_tui.audio.separator import prepare_song_assets
from karaoke_tui.lyrics import parse_lrc_text
from karaoke_tui.models import LivePitch, LyricsData, ReferencePitch
from karaoke_tui.ui import TrailPoint, _render_vocal_hud, render_frame
from karaoke_tui.ytmusic import (
    YTMusicTrack,
    _extract_video_id,
    find_matching_official_track,
    sanitize_video_id,
)


def test_load_audio_resamples_to_native_rate(tmp_path: Path) -> None:
    sr_in = 44100
    t = np.arange(sr_in, dtype=np.float64) / sr_in
    sig = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav = tmp_path / "tone.wav"
    sf.write(str(wav), sig, sr_in)

    stereo, sr_out = load_audio(wav, target_sr=48000, mono=False)
    assert sr_out == 48000
    assert stereo.ndim == 2 and stereo.shape[1] == 2
    assert abs(len(stereo) - 48000) <= 4


def test_tempo_stretch_scales_duration(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(int(1.0 * sr), dtype=np.float64) / sr
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    src = tmp_path / "a4.wav"
    sf.write(str(src), tone, sr)

    stretched = get_tempo_stretched_path(src, speed=0.8, cache_dir=tmp_path / "cache", stem_label="backing")
    assert stretched.exists()
    y, out_sr = load_audio(stretched, target_sr=sr, mono=True)
    assert abs((len(y) / out_sr) - 1.25) < 0.08


def test_decoupled_output_callback_has_no_mic_feedback_and_tracks_clock() -> None:
    sr = 48000
    audio = np.ones((sr * 2, 2), dtype=np.float32) * 0.5
    engine = AudioEngine(
        playback_audio=audio,
        output_sr=sr,
        song_title="Test Track",
        enable_mic=False,
        blocksize=4096,
        headless=True,
    )
    engine._playing = True

    out = np.zeros((4096, 2), dtype=np.float32)
    engine._output_callback(out, 4096, None, None)
    assert np.allclose(out, 0.5)
    assert abs(engine._pos - 4096) == 0

    snap = engine.snapshot()
    assert snap.playing is True
    assert snap.mic_active is False
    assert snap.song_time >= 4096 / sr

    lyrics = LyricsData(lines=parse_lrc_text("[00:00.00]Hello\n[00:02.00]World\n"), source="test")
    frame = render_frame(snap, lyrics, "Test Track")
    assert frame is not None


def test_prepare_assets_without_separation(tmp_path: Path) -> None:
    sr = 44100
    src = tmp_path / "demo.wav"
    sf.write(str(src), np.zeros(sr, dtype=np.float32), sr)

    assets = prepare_song_assets(source_path=src, separate=False, cache_root=tmp_path / "cache")
    assert assets.backing_path == src.resolve()
    assert assets.vocals_path is None


def test_voice_only_and_localized_phrase_scoring() -> None:
    sr = 44100
    audio = np.zeros((sr * 20, 2), dtype=np.float32)
    # Reference vocal active at t=1.0..3.0 (MIDI 64) and t=10.0..12.0 (MIDI 69); silent elsewhere (instrumental)
    times = [round(i * 0.1, 2) for i in range(200)]
    midi = [64.0 if 1.0 <= t <= 3.0 else (69.0 if 10.0 <= t <= 12.0 else 0.0) for t in times]
    voiced = [m > 0.0 for m in midi]
    ref = ReferencePitch(duration=20.0, times=times, midi=midi, voiced=voiced)

    engine = AudioEngine(
        playback_audio=audio,
        output_sr=sr,
        reference=ref,
        song_title="Test",
        enable_mic=False,
        phrase_window_s=5.5,
        headless=True,
    )
    engine._playing = True

    # 1. Instrumental intro (t=0.5s): even a loud voiced mic frame must be ignored
    bleed = LivePitch(0.5, 440.0, 69.0, "A4", 0.0, voiced=True, rms=0.05, confidence=0.95)
    engine._record_pitch_frame(bleed, song_time=0.5, playing=True)
    assert engine._scored_frames == 0

    # 2. Active vocal section (t=1.5s), but quiet speaker bleed / low confidence -> ignored
    low_rms = LivePitch(1.5, 329.6, 64.0, "E4", 0.0, voiced=True, rms=0.005, confidence=0.95)
    low_conf = LivePitch(1.6, 329.6, 64.0, "E4", 0.0, voiced=True, rms=0.05, confidence=0.50)
    silent = LivePitch(1.7, 0.0, 0.0, "--", 0.0, voiced=False, rms=0.0, confidence=0.0)
    engine._record_pitch_frame(low_rms, song_time=1.5, playing=True)
    engine._record_pitch_frame(low_conf, song_time=1.6, playing=True)
    engine._record_pitch_frame(silent, song_time=1.7, playing=True)
    assert engine._scored_frames == 0

    # 3. Phrase 1 (t=2.0..2.2s): sing off-key (MIDI 66 vs target 64 -> 200c off -> 0% phrase score)
    off_key = LivePitch(2.0, 370.0, 66.0, "F#4", 0.0, voiced=True, rms=0.06, confidence=0.92)
    engine._record_pitch_frame(off_key, song_time=2.0, playing=True)
    engine._record_pitch_frame(off_key, song_time=2.2, playing=True)
    engine._pos = int(2.2 * sr)
    snap1 = engine.snapshot()
    assert snap1.vocal_active is True
    assert snap1.phrase_accuracy_pct == 0.0

    # 4. Instrumental interlude (t=5.0s): vocal_active is False, holds last phrase score without penalizing
    engine._pos = int(5.0 * sr)
    snap_inst = engine.snapshot()
    assert snap_inst.vocal_active is False
    assert snap_inst.phrase_accuracy_pct == 0.0
    assert engine._scored_frames == 2

    # 5. Phrase 2 (t=10.5..10.7s, >5.5s later): sing on-key (MIDI 69 vs target 69)
    # Localized phrase accuracy should jump to 100%, while overall session accuracy is 50% (2/4)!
    on_key = LivePitch(10.5, 440.0, 69.0, "A4", 0.0, voiced=True, rms=0.06, confidence=0.95)
    engine._record_pitch_frame(on_key, song_time=10.5, playing=True)
    engine._record_pitch_frame(on_key, song_time=10.7, playing=True)
    engine._pos = int(10.7 * sr)
    snap2 = engine.snapshot()
    assert snap2.vocal_active is True
    assert snap2.phrase_accuracy_pct == 100.0
    assert snap2.session_accuracy_pct == 50.0

    summary = engine.build_summary()
    assert summary.scored_frames == 4
    assert summary.hit_frames == 2
    assert summary.accuracy_pct == 50.0


def test_video_id_sanitization_and_extraction() -> None:
    import pytest

    assert sanitize_video_id("fsiPzT50ZiM") == "fsiPzT50ZiM"
    for bad in ("../etc/passwd", "abc/def", "a;rm -rf /", "", "short"):
        with pytest.raises(ValueError):
            sanitize_video_id(bad)

    assert _extract_video_id({"videoId": "fsiPzT50ZiM"}) == "fsiPzT50ZiM"
    assert _extract_video_id({"id": "8NHEzsVLIUI"}) == "8NHEzsVLIUI"
    assert _extract_video_id({"playlistItemData": {"videoId": "NTQPzvRrg5k"}}) == "NTQPzvRrg5k"
    assert _extract_video_id({"videoId": "../bad"}) == ""


def test_k_toggle_picker_switches_to_official_and_selects(monkeypatch) -> None:
    karaoke_list = [YTMusicTrack("8NHEzsVLIUI", "Tum Hi Ho Karaoke", "Studio", 262, "4:22", True)]
    official_list = [YTMusicTrack("fsiPzT50ZiM", "Tum Hi Ho", "Arijit Singh", 262, "4:22", False)]

    def fake_search(query: str, *, karaoke_mode: bool = False, limit: int = 8):
        return karaoke_list if karaoke_mode else official_list

    inputs = iter(["k", "1"])
    monkeypatch.setattr(cli_mod, "search_ytmusic", fake_search)
    monkeypatch.setattr(cli_mod.Prompt, "ask", lambda *args, **kwargs: next(inputs))

    picked = cli_mod._interactive_ytmusic_picker("tum hi ho", karaoke_mode=True)
    assert picked is not None
    track, base_q = picked
    assert track.video_id == "fsiPzT50ZiM"
    assert track.is_karaoke is False
    assert base_q == "tum hi ho"


def test_pitch_highway_frame_renders_with_notes_and_trail() -> None:
    times = [round(i * 0.1, 2) for i in range(120)]
    midi = [64.0 if 1.0 <= t <= 3.0 else (67.0 if 3.2 <= t <= 5.5 else 0.0) for t in times]
    ref = ReferencePitch(duration=12.0, times=times, midi=midi, voiced=[m > 0.0 for m in midi])
    lyrics = LyricsData(lines=parse_lrc_text("[00:01.00]Test line one\n[00:04.00]Test line two\n"), source="test")
    engine = AudioEngine(np.zeros((44100 * 12, 2), dtype=np.float32), 44100, reference=ref, lyrics=lyrics, enable_mic=False, headless=True)
    engine._pos = int(2.5 * 44100)
    engine._playing = True
    snap = engine.snapshot()
    trail = [TrailPoint(2.1, 64.0, "#34d399"), TrailPoint(2.3, 64.2, "#34d399"), TrailPoint(2.5, 64.0, "#34d399")]

    layout = render_frame(snap, lyrics, "Demo", reference=ref, trail=trail, center_midi=65.0, term_width=100, term_height=32)
    assert layout is not None

    # Verify UI displays "Accuracy:" instead of "Phrase:"
    from rich.console import Console

    con = Console(width=100, record=True)
    snap_acc = engine.snapshot()
    snap_acc.phrase_accuracy_pct = 86.0
    con.print(_render_vocal_hud(snap_acc, lyrics, reference=ref, trail=trail, center_midi=65.0, term_width=100, hud_height=10))
    rendered = con.export_text()
    assert "Accuracy:" in rendered
    assert "Phrase:" not in rendered


def test_find_matching_official_track_picks_closest_duration(monkeypatch) -> None:
    fake_results = [
        YTMusicTrack("karaoke1234", "Tum Hi Ho Karaoke Instrumental", "Studio", 262, "4:22", False),
        YTMusicTrack("longver1234", "Tum Hi Ho (Extended)", "Arijit Singh", 350, "5:50", False),
        YTMusicTrack("fsiPzT50ZiM", "Tum Hi Ho", "Arijit Singh", 262, "4:22", False),
    ]
    monkeypatch.setattr(yt_mod, "search_ytmusic", lambda q, karaoke_mode=False, limit=6: fake_results)
    match = find_matching_official_track("Tum Hi Ho Karaoke", target_duration=262.0, exclude_video_id="8NHEzsVLIUI")
    assert match is not None
    assert match.video_id == "fsiPzT50ZiM"
