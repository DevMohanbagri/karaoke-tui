"""Tests for audio I/O, decoupled playback engine, and Rich UI rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from karaoke_tui import cli as cli_mod
from karaoke_tui.audio.engine import AudioEngine
from karaoke_tui.audio.io import get_tempo_stretched_path, load_audio
from karaoke_tui.audio.separator import prepare_song_assets
from karaoke_tui.lyrics import parse_lrc_text
from karaoke_tui.models import (
    LivePitch,
    LyricsData,
    ReferencePitch,
    midi_to_hz,
)
from karaoke_tui.ui import TrailPoint, _render_vocal_hud, render_frame
from karaoke_tui.ytmusic import (
    YTMusicTrack,
    _extract_video_id,
    get_track_cache_dir,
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
    # Reference vocal active at t=1.0..3.0 (moving phrase C4->G4->C4) and t=10.0..12.0 (A4->C5); silent elsewhere
    times = [round(i * 0.1, 2) for i in range(200)]
    midi = []
    for t in times:
        if 1.0 <= t < 1.8:
            midi.append(60.0)
        elif 1.8 <= t < 2.4:
            midi.append(67.0)
        elif 2.4 <= t <= 3.0:
            midi.append(60.0)
        elif 10.0 <= t < 11.0:
            midi.append(69.0)
        elif 11.0 <= t <= 12.0:
            midi.append(72.0)
        else:
            midi.append(0.0)
    voiced = [m > 0.0 for m in midi]
    ref = ReferencePitch(duration=20.0, times=times, midi=midi, voiced=voiced)

    engine = AudioEngine(
        playback_audio=audio,
        output_sr=sr,
        reference=ref,
        song_title="Test",
        enable_mic=False,
        phrase_window_s=5.0,
        headless=True,
    )
    engine._playing = True

    # 1. Instrumental intro (t=0.5s): even a loud voiced mic frame must be ignored
    bleed = LivePitch(0.5, 440.0, 69.0, "A4", 0.0, voiced=True, rms=0.05, confidence=0.95)
    engine._record_pitch_frame(bleed, song_time=0.5, playing=True)
    assert engine._scored_frames == 0

    # 2. Active vocal section (t=1.5s), but quiet speaker bleed / low confidence -> ignored
    low_rms = LivePitch(1.5, midi_to_hz(60.0), 60.0, "C4", 0.0, voiced=True, rms=0.005, confidence=0.95)
    low_conf = LivePitch(1.6, midi_to_hz(60.0), 60.0, "C4", 0.0, voiced=True, rms=0.05, confidence=0.50)
    silent = LivePitch(1.7, 0.0, 0.0, "--", 0.0, voiced=False, rms=0.0, confidence=0.0)
    engine._record_pitch_frame(low_rms, song_time=1.5, playing=True)
    engine._record_pitch_frame(low_conf, song_time=1.6, playing=True)
    engine._record_pitch_frame(silent, song_time=1.7, playing=True)
    assert engine._scored_frames == 0

    # 3. Phrase 1 (t=1.2..2.8s): sing wrong/inverted notes -> low phrase accuracy
    wrong_seq = [(1.2, 60.0), (1.4, 60.0), (1.6, 60.0), (2.0, 55.0), (2.2, 55.0), (2.6, 70.0), (2.8, 70.0)]
    for t_s, m_s in wrong_seq:
        sample = LivePitch(t_s, midi_to_hz(m_s), m_s, "C4", 0.0, voiced=True, rms=0.06, confidence=0.92)
        engine._record_pitch_frame(sample, song_time=t_s, playing=True)
    engine._pos = int(2.8 * sr)
    snap1 = engine.snapshot()
    assert snap1.vocal_active is True
    assert snap1.phrase_accuracy_pct is not None
    assert snap1.phrase_accuracy_pct < 65.0
    held_phrase1 = snap1.phrase_accuracy_pct

    # 4. Instrumental interlude (t=5.5s): vocal_active is False, holds last phrase score without penalizing
    engine._pos = int(5.5 * sr)
    snap_inst = engine.snapshot()
    assert snap_inst.vocal_active is False
    assert snap_inst.phrase_accuracy_pct == held_phrase1
    assert engine._scored_frames == len(wrong_seq)

    # 5. Phrase 2 (t=10.2..11.8s, >5s later): sing exact melody 4 semitones lower -> ~95-100% localized phrase score!
    good_seq = [
        (10.2, 65.0),
        (10.4, 65.0),
        (10.6, 65.0),
        (10.8, 65.0),
        (11.2, 68.0),
        (11.4, 68.0),
        (11.6, 68.0),
        (11.8, 68.0),
    ]
    for t_s, m_s in good_seq:
        sample = LivePitch(t_s, midi_to_hz(m_s), m_s, "F4", 0.0, voiced=True, rms=0.02, confidence=0.85)
        engine._record_pitch_frame(sample, song_time=t_s, playing=True)
    engine._pos = int(11.8 * sr)
    snap2 = engine.snapshot()
    assert snap2.vocal_active is True
    assert (snap2.phrase_accuracy_pct or 0.0) >= 95.0

    summary = engine.build_summary()
    assert summary.scored_frames == len(wrong_seq) + len(good_seq)
    assert 50.0 < summary.accuracy_pct < 98.0


def test_reference_mode_toggle_preserves_timestamp_and_pauses_scoring() -> None:
    from rich.console import Console

    sr = 48000
    inst_audio = np.full((sr * 10, 2), 0.25, dtype=np.float32)
    orig_audio = np.full((sr * 10, 2), 0.75, dtype=np.float32)
    times = [round(i * 0.1, 2) for i in range(100)]
    midi = [69.0 for _ in times]
    ref = ReferencePitch(duration=10.0, times=times, midi=midi, voiced=[True] * len(times))
    lyrics = LyricsData(lines=parse_lrc_text("[00:00.00]Line one\n[00:05.00]Line two\n"), source="test")

    engine = AudioEngine(
        playback_audio=inst_audio,
        reference_audio=orig_audio,
        output_sr=sr,
        reference=ref,
        lyrics=lyrics,
        song_title="Ref Test",
        enable_mic=False,
        blocksize=4096,
        headless=True,
    )
    engine._playing = True

    # Play 1 block in Karaoke Mode -> instrumental buffer (0.25)
    out = np.zeros((4096, 2), dtype=np.float32)
    engine._output_callback(out, 4096, None, None)
    assert np.allclose(out, 0.25)
    assert engine._pos == 4096

    # Record 1 voiced frame in Karaoke Mode -> counted
    on_key = LivePitch(1.0, 440.0, 69.0, "A4", 0.0, voiced=True, rms=0.05, confidence=0.95)
    engine._record_pitch_frame(on_key, song_time=1.0, playing=True)
    assert engine._scored_frames == 1

    # Pause, toggle [V] into Reference Mode -> exact timestamp preserved & playing stays False
    assert engine.toggle_pause() is False
    saved_pos = engine._pos
    assert engine.toggle_reference_mode() is True
    assert engine._pos == saved_pos
    assert engine._playing is False

    # Resume in Reference Mode -> plays original vocals buffer (0.75) from exact saved_pos
    assert engine.toggle_pause() is True
    engine._output_callback(out, 4096, None, None)
    assert np.allclose(out, 0.75)
    assert engine._pos == saved_pos + 4096

    # Pitch frames during Reference Mode MUST NOT be recorded or change accuracy
    off_key = LivePitch(2.0, midi_to_hz(62.0), 62.0, "D4", 0.0, voiced=True, rms=0.08, confidence=0.95)
    engine._record_pitch_frame(off_key, song_time=2.0, playing=True)
    engine._record_pitch_frame(off_key, song_time=2.2, playing=True)
    assert engine._scored_frames == 1
    assert engine.build_summary().scored_frames == 1
    assert abs(engine.build_summary().accuracy_pct - 100.0) < 1e-6

    # Check HUD reflects Reference Mode & [V] Karaoke hint
    con = Console(width=110, record=True)
    snap_ref = engine.snapshot()
    assert snap_ref.reference_mode is True
    assert snap_ref.has_reference_audio is True
    con.print(_render_vocal_hud(snap_ref, lyrics, reference=ref, term_width=110, hud_height=10))
    ref_text = con.export_text()
    assert "Reference Mode (Scoring Paused)" in ref_text
    assert "Accuracy: --" in ref_text
    assert "[V] Karaoke" in ref_text

    # Toggle back to Karaoke Mode -> swaps cleanly back to instrumental at exact timestamp & resumes scoring
    pos_before_back = engine._pos
    assert engine.toggle_reference_mode() is False
    assert engine._pos == pos_before_back
    engine._output_callback(out, 4096, None, None)
    assert np.allclose(out, 0.25)
    assert engine._pos == pos_before_back + 4096

    engine._record_pitch_frame(on_key, song_time=3.0, playing=True)
    assert engine._scored_frames == 2

    con2 = Console(width=110, record=True)
    snap_kar = engine.snapshot()
    assert snap_kar.reference_mode is False
    con2.print(_render_vocal_hud(snap_kar, lyrics, reference=ref, term_width=110, hud_height=10))
    kar_text = con2.export_text()
    assert "[V] Vocals" in kar_text
    assert "100%" in kar_text


def test_video_id_sanitization_and_extraction(tmp_path: Path) -> None:
    import pytest

    assert sanitize_video_id("fsiPzT50ZiM") == "fsiPzT50ZiM"
    for bad in ("../etc/passwd", "abc/def", "a;rm -rf /", "", "short"):
        with pytest.raises(ValueError):
            sanitize_video_id(bad)

    assert _extract_video_id({"videoId": "fsiPzT50ZiM"}) == "fsiPzT50ZiM"
    assert _extract_video_id({"id": "8NHEzsVLIUI"}) == "8NHEzsVLIUI"
    assert _extract_video_id({"playlistItemData": {"videoId": "NTQPzvRrg5k"}}) == "NTQPzvRrg5k"
    assert _extract_video_id({"videoId": "../bad"}) == ""

    tdir = get_track_cache_dir("fsiPzT50ZiM", cache_root=tmp_path, create=True)
    assert tdir == (tmp_path / "fsiPzT50ZiM").resolve()


def test_official_only_picker_selects_track(monkeypatch) -> None:
    official_list = [
        YTMusicTrack("fsiPzT50ZiM", "Tum Hi Ho", "Arijit Singh", 262, "4:22"),
        YTMusicTrack("Gplxsk25GtY", "Dillagi", "Rahat Fateh Ali Khan", 300, "5:00"),
    ]

    monkeypatch.setattr(cli_mod, "search_ytmusic", lambda query, *, limit=8: official_list)
    inputs = iter(["2"])
    monkeypatch.setattr(cli_mod.Prompt, "ask", lambda *args, **kwargs: next(inputs))

    picked = cli_mod._interactive_ytmusic_picker("dillagi")
    assert picked is not None
    assert picked.video_id == "Gplxsk25GtY"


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

    from rich.console import Console

    con = Console(width=100, record=True)
    snap_acc = engine.snapshot()
    snap_acc.phrase_accuracy_pct = 86.0
    con.print(_render_vocal_hud(snap_acc, lyrics, reference=ref, trail=trail, center_midi=65.0, term_width=100, hud_height=10))
    rendered = con.export_text()
    assert "Accuracy:" in rendered
    assert "Phrase:" not in rendered
