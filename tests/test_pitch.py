"""Tests for lightweight NumPy downsampled YIN pitch detection and reference extraction."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import soundfile as sf

from karaoke_tui.audio.pitch import (
    FastYinDetector,
    extract_reference_pitch,
    load_cached_reference_pitch,
)
from karaoke_tui.models import midi_to_hz


def _synth_voice_tone(freq_hz: float, duration_s: float, sr: int = 48000) -> np.ndarray:
    t = np.arange(int(duration_s * sr), dtype=np.float64) / sr
    sig = (
        0.65 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
        + 0.10 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t)
    )
    return (sig * 0.45).astype(np.float32)


def test_fast_yin_accuracy_and_low_cpu() -> None:
    sr = 48000
    detector = FastYinDetector(sample_rate=sr, smooth_window=1)
    for expected_hz, expected_note in [
        (110.0, "A2"),
        (261.6256, "C4"),
        (440.0, "A4"),
        (783.9909, "G5"),
    ]:
        tone = _synth_voice_tone(expected_hz, 0.08, sr=sr)
        frame = tone[: detector.input_frame_size]

        t0 = time.perf_counter()
        sample = detector.process(frame, song_time=1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert sample.voiced is True
        assert sample.note_name == expected_note
        cents_err = abs(1200.0 * np.log2(sample.freq_hz / expected_hz))
        assert cents_err < 8.0, f"Expected <8c error for {expected_note}, got {cents_err:.2f}c"
        assert elapsed_ms < 10.0


def test_fast_yin_silence_gate() -> None:
    detector = FastYinDetector(sample_rate=48000)
    quiet = np.random.default_rng(42).normal(0.0, 0.0005, detector.input_frame_size).astype(np.float32)
    sample = detector.process(quiet, song_time=0.5)
    assert sample.voiced is False
    assert sample.freq_hz == 0.0
    assert sample.note_name == "--"


def test_offline_reference_pitch_extraction_and_cache(tmp_path: Path) -> None:
    sr = 22050
    silence = np.zeros(int(0.20 * sr), dtype=np.float32)
    chunks = [
        silence,
        _synth_voice_tone(midi_to_hz(60), 0.45, sr=sr),
        silence,
        _synth_voice_tone(midi_to_hz(67), 0.45, sr=sr),
        silence,
    ]
    wav_path = tmp_path / "vocals.wav"
    sf.write(str(wav_path), np.concatenate(chunks), sr)

    cache_dir = tmp_path / "cache"
    ref = extract_reference_pitch(wav_path, cache_dir=cache_dir, song_id="demo123")
    assert ref is not None
    assert (cache_dir / "demo123_ref_pitch.json").exists()

    mid_c4 = ref.target_midi_at(0.42)
    mid_g4 = ref.target_midi_at(1.05)
    assert mid_c4 is not None and abs(mid_c4 - 60.0) < 0.6
    assert mid_g4 is not None and abs(mid_g4 - 67.0) < 0.6

    # Reload from `<song_id>_ref_pitch.json` cache directly
    ref2 = load_cached_reference_pitch(cache_dir, song_id="demo123")
    assert ref2 is not None
    assert len(ref2.times) == len(ref.times)
