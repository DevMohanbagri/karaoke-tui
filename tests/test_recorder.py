"""Tests for non-blocking vocal + backing recording, auto-pause/resume, FFmpeg mixing, and HUD badges."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from rich.console import Console

from karaoke_tui.audio.engine import AudioEngine
from karaoke_tui.audio.io import load_audio
from karaoke_tui.audio.recorder import sanitize_recording_name
from karaoke_tui.lyrics import parse_lrc_text
from karaoke_tui.models import LyricsData
from karaoke_tui.ui import _render_vocal_hud, print_summary


def _dominant_power_near(mono: np.ndarray, sr: int, freq_hz: float, bw_hz: float = 25.0) -> float:
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    mask = (freqs >= freq_hz - bw_hz) & (freqs <= freq_hz + bw_hz)
    return float(np.max(spec[mask])) if np.any(mask) else 0.0


def test_sanitize_recording_name() -> None:
    assert sanitize_recording_name("Tum Hi Ho (Aashiqui 2) / Official") == "Tum_Hi_Ho_Aashiqui_2_Official"
    assert sanitize_recording_name("  Dillagi - Rahat  ") == "Dillagi_Rahat"
    assert sanitize_recording_name("///") == "recording"


def test_recording_auto_pause_resume_skips_chatter_and_mixes_mp3(tmp_path: Path) -> None:
    sr = 48000
    t_full = np.arange(sr * 5, dtype=np.float64) / sr
    # Backing track: stereo 220 Hz sine wave
    backing = np.column_stack([
        0.35 * np.sin(2.0 * np.pi * 220.0 * t_full),
        0.35 * np.sin(2.0 * np.pi * 220.0 * t_full),
    ]).astype(np.float32)

    rec_dir = tmp_path / "karaoke-recordings"
    engine = AudioEngine(
        playback_audio=backing,
        output_sr=sr,
        song_title="Dillagi (Live)",
        enable_mic=False,
        blocksize=4096,
        headless=True,
        recordings_dir=rec_dir,
    )
    engine._playing = True

    # Start recording at t=0.5s while playing
    engine._pos = int(0.5 * sr)
    assert engine.toggle_recording() == "recording"
    assert engine.snapshot().recording_state == "recording"

    # Segment 1: 1.0s of active playback + 440 Hz mic voice
    n_seg = sr
    t_seg = np.arange(n_seg, dtype=np.float64) / sr
    mic_seg1 = (0.18 * np.sin(2.0 * np.pi * 440.0 * t_seg)).astype(np.float32)
    for start in range(0, n_seg, 2048):
        engine._input_callback(mic_seg1[start : start + 2048], 2048, None, None)
    engine._pos += n_seg  # now at t=1.5s

    # Pause playback -> recording must auto-pause and IGNORE 1000 Hz chatter
    assert engine.toggle_pause() is False
    assert engine.snapshot().recording_state == "paused"
    chatter = (0.45 * np.sin(2.0 * np.pi * 1000.0 * t_seg)).astype(np.float32)
    for start in range(0, n_seg, 2048):
        engine._input_callback(chatter[start : start + 2048], 2048, None, None)

    # Resume playback -> recording auto-resumes seamlessly at exact sample t=1.5s
    assert engine.toggle_pause() is True
    assert engine.snapshot().recording_state == "recording"

    # Segment 2: 1.0s of active playback + 660 Hz mic voice
    mic_seg2 = (0.18 * np.sin(2.0 * np.pi * 660.0 * t_seg)).astype(np.float32)
    for start in range(0, n_seg, 2048):
        engine._input_callback(mic_seg2[start : start + 2048], 2048, None, None)
    engine._pos += n_seg  # now at t=2.5s

    # Finalize recording (simulates song finish / quit while recording)
    saved = engine.finalize_recordings()
    assert len(saved) == 1
    out_file = saved[0]
    assert out_file.exists()
    assert out_file.parent == rec_dir
    assert re.match(r"^Dillagi_Live_\d{8}_\d{6}\.(mp3|wav)$", out_file.name)

    # Verify mixed audio duration (~2.0s, NOT 3.0s) and spectral alignment
    mixed_mono, mix_sr = load_audio(out_file, target_sr=sr, mono=True)
    dur = len(mixed_mono) / float(mix_sr)
    assert abs(dur - 2.0) < 0.12, f"Expected ~2.0s mixed audio, got {dur:.3f}s"

    first_half = mixed_mono[int(0.15 * mix_sr) : int(0.85 * mix_sr)]
    second_half = mixed_mono[int(1.15 * mix_sr) : int(1.85 * mix_sr)]

    # Backing (220 Hz) present in both halves; 440 Hz only in first half; 660 Hz only in second half
    assert _dominant_power_near(first_half, mix_sr, 220.0) > 200.0
    assert _dominant_power_near(first_half, mix_sr, 440.0) > 200.0
    assert _dominant_power_near(second_half, mix_sr, 220.0) > 200.0
    assert _dominant_power_near(second_half, mix_sr, 660.0) > 200.0

    # Paused chatter (1000 Hz) must NOT appear anywhere in the final mix
    chatter_p1 = _dominant_power_near(first_half, mix_sr, 1000.0)
    chatter_p2 = _dominant_power_near(second_half, mix_sr, 1000.0)
    sig_p1 = _dominant_power_near(first_half, mix_sr, 440.0)
    assert chatter_p1 < sig_p1 * 0.05
    assert chatter_p2 < sig_p1 * 0.05

    # Summary includes saved recording path and prints cleanly
    summary = engine.build_summary()
    assert summary.saved_recordings == [out_file]
    con = Console(width=120, record=True)
    print_summary(con, summary)
    summary_text = con.export_text()
    assert "Recording" in summary_text
    assert out_file.name in summary_text


def test_recording_hud_badges_and_toggle_while_paused(tmp_path: Path) -> None:
    sr = 48000
    backing = np.zeros((sr * 4, 2), dtype=np.float32)
    lyrics = LyricsData(lines=parse_lrc_text("[00:00.00]Hello world\n"), source="test")
    engine = AudioEngine(
        playback_audio=backing,
        output_sr=sr,
        lyrics=lyrics,
        song_title="Badge Test",
        enable_mic=False,
        headless=True,
        recordings_dir=tmp_path,
    )

    # Idle: shows [R] Record and no REC badge
    con_idle = Console(width=110, record=True)
    con_idle.print(_render_vocal_hud(engine.snapshot(), lyrics, term_width=110, hud_height=10))
    txt_idle = con_idle.export_text()
    assert "[R] Record" in txt_idle
    assert "● REC" not in txt_idle
    assert "⏸ REC" not in txt_idle

    # Toggle [R] while paused -> arms in paused state (⏸ REC)
    assert engine._playing is False
    assert engine.toggle_recording() == "paused"
    con_paused = Console(width=110, record=True)
    con_paused.print(_render_vocal_hud(engine.snapshot(), lyrics, term_width=110, hud_height=10))
    txt_paused = con_paused.export_text()
    assert "⏸ REC" in txt_paused
    assert "[R] Stop Rec" in txt_paused

    # Resume playback -> switches to active recording (● REC)
    engine.toggle_pause()
    con_rec = Console(width=110, record=True)
    con_rec.print(_render_vocal_hud(engine.snapshot(), lyrics, term_width=110, hud_height=10))
    txt_rec = con_rec.export_text()
    assert "● REC" in txt_rec
    assert "[R] Stop Rec" in txt_rec

    # Stop recording without advancing playback -> cleanly discarded (no empty file created)
    assert engine.toggle_recording() == "off"
    assert engine.finalize_recordings() == []
    assert list(tmp_path.iterdir()) == []
