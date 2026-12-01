"""Ultra-lightweight NumPy downsampled YIN pitch detector (no librosa required)."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from karaoke_tui.audio.io import load_audio
from karaoke_tui.models import (
    LivePitch,
    ReferencePitch,
    hz_to_midi,
    midi_to_hz,
    midi_to_note_and_cents,
)

ProgressCallback = Callable[[str], None]


class FastYinDetector:
    """Fast, low-CPU NumPy FFT-YIN pitch detector on downsampled audio chunks."""

    def __init__(
        self,
        sample_rate: int = 48000,
        target_rate: int = 12000,
        window_seconds: float = 0.064,
        fmin: float = 80.0,
        fmax: float = 950.0,
        yin_threshold: float = 0.22,
        rms_threshold: float = 0.008,
        min_confidence: float = 0.62,
        smooth_window: int = 3,
    ) -> None:
        self.input_sr = int(sample_rate)
        self.decimate = max(1, int(round(self.input_sr / float(target_rate))))
        self.work_sr = self.input_sr / float(self.decimate)

        ds_len = max(512, int(round(window_seconds * self.work_sr)))
        if ds_len % 2 != 0:
            ds_len += 1
        self.ds_len = ds_len
        self.half_len = ds_len // 2
        self.input_frame_size = ds_len * self.decimate

        self.fmin = fmin
        self.fmax = fmax
        self.yin_threshold = yin_threshold
        self.rms_threshold = rms_threshold
        self.min_confidence = min_confidence

        self.tau_min = max(2, int(self.work_sr / fmax))
        self.tau_max = min(self.half_len - 2, int(self.work_sr / fmin))
        self._fft_len = 1 << (ds_len * 2 - 1).bit_length()
        self._taus = np.arange(1, self.half_len, dtype=np.float64)
        self._recent_midi: deque[float] = deque(maxlen=max(1, smooth_window))

    def reset(self) -> None:
        self._recent_midi.clear()

    def _downsample(self, frame: np.ndarray) -> np.ndarray:
        x = np.asarray(frame, dtype=np.float32)
        if x.ndim > 1:
            x = np.mean(x, axis=1)
        need = self.input_frame_size
        if len(x) < need:
            x = np.pad(x, (need - len(x), 0))
        elif len(x) > need:
            x = x[-need:]
        if self.decimate > 1:
            return x.reshape(self.ds_len, self.decimate).mean(axis=1)
        return x

    def detect_frequency(self, frame: np.ndarray) -> tuple[float, float, float]:
        """Return `(freq_hz, rms, confidence)` for a mono audio frame (0.0 if unvoiced/noisy)."""
        x = self._downsample(frame)
        x = x - float(np.mean(x))
        rms = float(np.sqrt(np.mean(x * x)))
        if rms < self.rms_threshold:
            self._recent_midi.clear()
            return 0.0, rms, 0.0

        w = self.half_len
        x64 = x.astype(np.float64, copy=False)
        x_w = x64[:w]

        sq = np.empty(self.ds_len + 1, dtype=np.float64)
        sq[0] = 0.0
        np.cumsum(x64 * x64, out=sq[1:])
        e0 = sq[w]
        e_tau = sq[w : w + w] - sq[:w]

        f_xw = np.fft.rfft(x_w, n=self._fft_len)
        f_x = np.fft.rfft(x64, n=self._fft_len)
        corr = np.fft.irfft(np.conj(f_xw) * f_x, n=self._fft_len)[:w]

        diff = np.maximum(0.0, e0 + e_tau - 2.0 * corr)
        diff[0] = 0.0

        cmndf = np.ones(w, dtype=np.float64)
        running_sum = np.cumsum(diff[1:])
        with np.errstate(divide="ignore", invalid="ignore"):
            cmndf[1:] = np.where(running_sum > 1e-12, diff[1:] * self._taus / running_sum, 1.0)

        search = cmndf[self.tau_min : self.tau_max]
        if search.size == 0:
            return 0.0, rms, 0.0

        below = np.flatnonzero(search < self.yin_threshold)
        if below.size > 0:
            idx = int(below[0]) + self.tau_min
            while idx + 1 < self.tau_max and cmndf[idx + 1] < cmndf[idx]:
                idx += 1
        else:
            idx = int(np.argmin(search)) + self.tau_min

        confidence = float(max(0.0, min(1.0, 1.0 - cmndf[idx])))
        if confidence < self.min_confidence:
            self._recent_midi.clear()
            return 0.0, rms, confidence

        tau_refined = float(idx)
        if 1 <= idx < w - 1:
            s0, s1, s2 = cmndf[idx - 1], cmndf[idx], cmndf[idx + 1]
            denom = s0 - 2.0 * s1 + s2
            if abs(denom) > 1e-12:
                delta = 0.5 * (s0 - s2) / denom
                if -1.0 <= delta <= 1.0:
                    tau_refined = idx + delta

        freq_hz = self.work_sr / tau_refined
        if not (self.fmin <= freq_hz <= self.fmax):
            return 0.0, rms, confidence
        return float(freq_hz), rms, confidence

    def process(self, frame: np.ndarray, song_time: float) -> LivePitch:
        freq_hz, rms, confidence = self.detect_frequency(frame)
        if freq_hz <= 0.0:
            return LivePitch(
                song_time=song_time,
                freq_hz=0.0,
                midi=0.0,
                note_name="--",
                cents=0.0,
                voiced=False,
                rms=rms,
                confidence=confidence,
            )

        raw_midi = hz_to_midi(freq_hz)
        self._recent_midi.append(raw_midi)
        smoothed_midi = float(np.median(self._recent_midi))
        smoothed_hz = midi_to_hz(smoothed_midi)
        note_name, cents = midi_to_note_and_cents(smoothed_midi)
        return LivePitch(
            song_time=song_time,
            freq_hz=smoothed_hz,
            midi=smoothed_midi,
            note_name=note_name,
            cents=cents,
            voiced=True,
            rms=rms,
            confidence=confidence,
        )


def _isolate_vocal_band(y: np.ndarray, sr: int) -> np.ndarray:
    """Bandpass filter center-channel mono audio to the human vocal range (80–1100 Hz)."""
    nyq = 0.5 * sr
    low = max(0.005, 80.0 / nyq)
    high = min(0.95, 1100.0 / nyq)
    if low >= high or len(y) < 32:
        return y
    sos = butter(4, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, y.astype(np.float64)).astype(np.float32)


def _ref_pitch_cache_candidates(
    cache_dir: Path,
    *,
    song_id: str | None = None,
    is_full_mix: bool = False,
) -> tuple[Path, list[Path]]:
    """Return `(primary_write_path, read_candidates)` for cached reference pitch JSON."""
    safe_id = "".join(ch for ch in (song_id or "") if ch.isalnum() or ch in ("_", "-"))[:32]
    legacy_name = "reference_pitch_mix.json" if is_full_mix else "reference_pitch.json"
    if safe_id:
        primary = cache_dir / f"{safe_id}_ref_pitch.json"
        return primary, [primary, cache_dir / legacy_name]
    primary = cache_dir / legacy_name
    return primary, [primary]


def load_cached_reference_pitch(
    cache_dir: Path | None,
    *,
    song_id: str | None = None,
    is_full_mix: bool = False,
) -> ReferencePitch | None:
    """Load an already-cached `<song_id>_ref_pitch.json` (or legacy cache) if present."""
    if cache_dir is None or not cache_dir.exists():
        return None
    _, candidates = _ref_pitch_cache_candidates(cache_dir, song_id=song_id, is_full_mix=is_full_mix)
    for path in candidates:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                ref = ReferencePitch.from_dict(data)
                if any(ref.voiced):
                    return ref
            except Exception:
                continue
    return None


def extract_reference_pitch(
    vocals_path: Path | None,
    cache_dir: Path | None = None,
    *,
    song_id: str | None = None,
    is_full_mix: bool = False,
    on_progress: ProgressCallback | None = None,
) -> ReferencePitch | None:
    """Load cached reference pitch or extract a lightweight contour from a vocal stem or full song.

    Caches output as `<song_id>_ref_pitch.json` (when `song_id` is given) so it only runs once.
    Returns `None` if no vocal audio is provided or if the track appears to be instrumental-only
    (allowing the HUD to switch cleanly into Tuner / Free-Sing Mode).
    """
    if vocals_path is None or not vocals_path.exists():
        return None

    cache_file: Path | None = None
    if cache_dir is not None:
        cache_file, read_candidates = _ref_pitch_cache_candidates(
            cache_dir, song_id=song_id, is_full_mix=is_full_mix
        )
        for existing in read_candidates:
            if existing.exists():
                try:
                    if on_progress:
                        on_progress("Loading cached reference pitch...")
                    data = json.loads(existing.read_text(encoding="utf-8"))
                    ref = ReferencePitch.from_dict(data)
                    if any(ref.voiced):
                        return ref
                    return None
                except Exception:
                    pass

    if on_progress:
        label = "Extracting target pitch from song..." if is_full_mix else "Extracting target vocal pitch..."
        on_progress(label)

    sr = 12000
    # load_audio(..., mono=True) computes center-channel (L + R) / 2
    y, sr = load_audio(vocals_path, target_sr=sr, mono=True)
    duration = len(y) / float(sr)

    if is_full_mix:
        y = _isolate_vocal_band(y, sr)

    detector = FastYinDetector(
        sample_rate=sr,
        target_rate=sr,
        window_seconds=0.064,
        fmin=85.0 if is_full_mix else 80.0,
        fmax=1050.0 if is_full_mix else 950.0,
        rms_threshold=0.008,
        min_confidence=0.80 if is_full_mix else 0.72,
        smooth_window=3,
    )
    frame_len = detector.input_frame_size
    hop = int(sr * 0.05)

    times: list[float] = []
    midis: list[float] = []
    voiced: list[bool] = []

    if len(y) >= frame_len:
        peak_rms = float(np.percentile(np.abs(y), 98)) * 0.7
        detector.rms_threshold = max(0.006, peak_rms * (0.14 if is_full_mix else 0.08))

        for start in range(0, len(y) - frame_len + 1, hop):
            t = (start + frame_len * 0.5) / float(sr)
            freq, _, _ = detector.detect_frequency(y[start : start + frame_len])
            times.append(round(t, 3))
            if freq > 0.0:
                midis.append(round(hz_to_midi(freq), 2))
                voiced.append(True)
            else:
                midis.append(0.0)
                voiced.append(False)

    voiced_count = sum(voiced)
    voiced_ratio = (voiced_count / len(voiced)) if voiced else 0.0

    # If extracting from a full mix and very few vocal-like frames are found,
    # treat as instrumental-only so the HUD enters clean Tuner / Free-Sing Mode.
    if is_full_mix and voiced_ratio < 0.08:
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(ReferencePitch(duration=round(duration, 3), times=[], midi=[], voiced=[]).to_dict()),
                encoding="utf-8",
            )
        return None

    ref = ReferencePitch(duration=round(duration, 3), times=times, midi=midis, voiced=voiced)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(ref.to_dict()), encoding="utf-8")
    return ref if voiced_count > 0 else None
