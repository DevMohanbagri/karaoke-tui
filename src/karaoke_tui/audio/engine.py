"""Decoupled, jitter-free audio playback and read-only microphone pitch engine.

Architecture:
- Playback uses a dedicated `sounddevice.OutputStream` at the output device's native
  sample rate with a large buffer (`blocksize=4096`, `latency="high"`) reading from a
  pre-mixed contiguous float32 buffer with zero allocations in the audio callback.
- Microphone capture uses a completely separate read-only `sounddevice.InputStream`
  at the input device's native sample rate and is NEVER routed to the speakers.
- Pitch detection runs on a background thread at ~18 Hz on downsampled mic chunks.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sounddevice as sd

from karaoke_tui.audio.io import (
    load_audio,
    resolve_input_sample_rate,
    resolve_output_sample_rate,
)
from karaoke_tui.audio.pitch import FastYinDetector
from karaoke_tui.models import (
    LivePitch,
    LyricsData,
    ReferencePitch,
    SessionSummary,
    pitch_diff_cents,
)


@dataclass(slots=True)
class EngineSnapshot:
    song_time: float
    duration: float
    playing: bool
    finished: bool
    mic_active: bool
    xruns: int
    latest_pitch: LivePitch | None
    target_midi: float | None
    accuracy_pct: float
    scored_frames: int
    vocal_active: bool = True
    phrase_accuracy_pct: float | None = None
    session_accuracy_pct: float = 0.0


class AudioEngine:
    """Jitter-free backing playback + decoupled ~18 Hz read-only mic pitch tracker."""

    def __init__(
        self,
        playback_audio: np.ndarray,
        output_sr: int,
        reference: ReferencePitch | None = None,
        lyrics: LyricsData | None = None,
        song_title: str = "Song",
        output_device: int | str | None = None,
        input_device: int | str | None = None,
        enable_mic: bool = True,
        blocksize: int = 4096,
        pitch_hz: float = 18.0,
        phrase_window_s: float = 5.5,
        headless: bool = False,
    ) -> None:
        buf = np.asarray(playback_audio, dtype=np.float32)
        if buf.ndim == 1:
            buf = np.column_stack([buf, buf])
        elif buf.shape[1] > 2:
            buf = buf[:, :2]

        # Pre-limit once so the real-time output callback does pure memcpy only
        peak = float(np.max(np.abs(buf))) if buf.size else 0.0
        if peak > 0.95:
            buf = buf * (0.95 / peak)
        self._mix = np.ascontiguousarray(buf, dtype=np.float32)

        self.output_sr = int(output_sr)
        self.total_samples = len(self._mix)
        self.duration = self.total_samples / float(self.output_sr) if self.output_sr else 0.0
        self.reference = reference
        self.lyrics = lyrics
        self.song_title = song_title
        self.output_device = output_device
        self.input_device = input_device
        self.enable_mic = enable_mic
        self.blocksize = max(2048, int(blocksize))
        self.pitch_interval = 1.0 / max(10.0, min(25.0, float(pitch_hz)))
        self.phrase_window_s = max(2.0, float(phrase_window_s))
        self.headless = headless

        # Playback state (tiny lock for cursor/play flag only)
        self._lock = threading.Lock()
        self._pos = 0
        self._playing = False
        self._finished = False
        self._last_cb_mono = 0.0
        self._max_time_reached = 0.0
        self._xruns = 0

        # Decoupled read-only mic buffer + pitch worker state
        self.input_sr = resolve_input_sample_rate(input_device) if (enable_mic and not headless) else 48000
        self._detector = FastYinDetector(sample_rate=self.input_sr)
        self._mic_lock = threading.Lock()
        self._mic_ring = np.zeros(self._detector.input_frame_size, dtype=np.float32)
        self._mic_active = False

        # Voice-only & localized rolling phrase accuracy state
        self._stats_lock = threading.Lock()
        self._latest_pitch: LivePitch | None = None
        self._latest_target_midi: float | None = None
        self._vocal_active = True
        self._scored_frames = 0
        self._hit_frames = 0
        self._voiced_frames = 0
        self._cents_errors: list[float] = []
        self._phrase_window: deque[tuple[float, bool]] = deque()
        self._last_phrase_acc: float | None = None

        self._out_stream: sd.OutputStream | None = None
        self._in_stream: sd.InputStream | None = None
        self._stop_event = threading.Event()
        self._pitch_thread: threading.Thread | None = None
        self._headless_thread: threading.Thread | None = None

    @classmethod
    def from_files(
        cls,
        backing_path: Path,
        vocals_path: Path | None = None,
        guide_gain: float = 0.0,
        backing_gain: float = 0.90,
        reference: ReferencePitch | None = None,
        lyrics: LyricsData | None = None,
        song_title: str = "Song",
        output_device: int | str | None = None,
        input_device: int | str | None = None,
        enable_mic: bool = True,
        blocksize: int = 4096,
        headless: bool = False,
    ) -> AudioEngine:
        out_sr = 44100 if headless else resolve_output_sample_rate(output_device)
        mix, sr = load_audio(backing_path, target_sr=out_sr, mono=False)
        mix = mix * float(backing_gain)

        if vocals_path is not None and vocals_path.exists() and guide_gain > 0.001:
            vox, _ = load_audio(vocals_path, target_sr=sr, mono=False)
            n = min(len(mix), len(vox))
            mix[:n] += vox[:n] * float(guide_gain)

        return cls(
            playback_audio=mix,
            output_sr=sr,
            reference=reference,
            lyrics=lyrics,
            song_title=song_title,
            output_device=output_device,
            input_device=input_device,
            enable_mic=enable_mic,
            blocksize=blocksize,
            headless=headless,
        )

    def start(self, auto_play: bool = True) -> None:
        self._stop_event.clear()
        with self._lock:
            self._playing = auto_play
            self._finished = False
            self._last_cb_mono = time.monotonic()

        if self.headless:
            self._headless_thread = threading.Thread(
                target=self._headless_clock_loop, name="karaoke-clock", daemon=True
            )
            self._headless_thread.start()
            return

        # 1. Start dedicated playback-only OutputStream with large jitter-free buffer
        self._out_stream = sd.OutputStream(
            samplerate=self.output_sr,
            blocksize=self.blocksize,
            device=self.output_device,
            channels=2,
            dtype="float32",
            latency="high",
            callback=self._output_callback,
        )
        self._out_stream.start()

        # 2. Start completely separate, read-only mic InputStream (never routed to speakers)
        if self.enable_mic:
            try:
                self._in_stream = sd.InputStream(
                    samplerate=self.input_sr,
                    blocksize=2048,
                    device=self.input_device,
                    channels=1,
                    dtype="float32",
                    latency="high",
                    callback=self._input_callback,
                )
                self._in_stream.start()
                self._mic_active = True
                self._pitch_thread = threading.Thread(
                    target=self._pitch_worker_loop, name="karaoke-pitch", daemon=True
                )
                self._pitch_thread.start()
            except Exception:
                # Never crash playback if no microphone is available
                self._mic_active = False
                self._in_stream = None

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._playing = False

        if self._out_stream is not None:
            try:
                self._out_stream.stop()
                self._out_stream.close()
            except Exception:
                pass
            self._out_stream = None

        if self._in_stream is not None:
            try:
                self._in_stream.stop()
                self._in_stream.close()
            except Exception:
                pass
            self._in_stream = None

        if self._pitch_thread is not None and self._pitch_thread.is_alive():
            self._pitch_thread.join(timeout=1.0)
        if self._headless_thread is not None and self._headless_thread.is_alive():
            self._headless_thread.join(timeout=1.0)

    def toggle_pause(self) -> bool:
        with self._lock:
            if self._finished:
                self._pos = 0
                self._finished = False
                self._playing = True
            else:
                self._playing = not self._playing
            self._last_cb_mono = time.monotonic()
            return self._playing

    def seek(self, seconds: float) -> float:
        with self._lock:
            clamped = max(0.0, min(self.duration, float(seconds)))
            self._pos = int(clamped * self.output_sr)
            self._finished = False
            self._last_cb_mono = time.monotonic()
            self._detector.reset()
            new_t = self._pos / float(self.output_sr)
        with self._stats_lock:
            self._phrase_window.clear()
        return new_t

    def seek_relative(self, delta_seconds: float) -> float:
        return self.seek(self.song_time + delta_seconds)

    def _is_vocal_section(self, song_time: float, target_midi: float | None) -> bool:
        """Return True only during active vocal sections (skips instrumental intros/breaks/outros)."""
        if target_midi is not None:
            return True
        if self.reference is not None and bool(self.reference.times):
            # Reference vocal stem exists and is silent right now -> instrumental section
            return False

        # No vocal stem (e.g., direct karaoke track): fall back to synced lyrics timing
        if self.lyrics is not None and self.lyrics.has_synced:
            active_line = None
            for line in self.lyrics.lines:
                if line.time <= song_time:
                    active_line = line
                else:
                    break
            if active_line is None or not active_line.text.strip():
                return False
            # Cap trailing silence after a line if there is a long interlude or outro
            elapsed_in_line = song_time - active_line.time
            if active_line.end_time is None:
                return elapsed_in_line <= 10.0
            span = active_line.end_time - active_line.time
            if span > 12.0 and elapsed_in_line > 10.0:
                return False
            return True

        return True

    def _record_pitch_frame(self, sample: LivePitch, song_time: float, playing: bool) -> None:
        """Score a live pitch frame using strict voice-only gating and a rolling ~5.5s phrase window."""
        target = self.reference.target_midi_at(song_time) if self.reference is not None else None
        vocal_active = self._is_vocal_section(song_time, target)

        is_human_voice = (
            sample.voiced
            and sample.rms >= self._detector.rms_threshold
            and sample.confidence >= self._detector.min_confidence
        )

        with self._stats_lock:
            self._latest_pitch = sample
            self._latest_target_midi = target
            self._vocal_active = vocal_active

            # Prune rolling phrase window entries outside [song_time - phrase_window_s, song_time]
            while self._phrase_window and (
                self._phrase_window[0][0] > song_time + 0.5
                or (song_time - self._phrase_window[0][0]) > self.phrase_window_s
            ):
                self._phrase_window.popleft()

            # Dual-gate: score ONLY when vocals are active AND a real human voice is detected
            if playing and vocal_active and is_human_voice:
                self._voiced_frames += 1
                self._scored_frames += 1

                if target is not None:
                    err = pitch_diff_cents(sample.midi, target, octave_agnostic=True)
                    is_hit = abs(err) <= 50.0
                else:
                    err = sample.cents
                    is_hit = abs(err) <= 35.0

                self._cents_errors.append(err)
                if is_hit:
                    self._hit_frames += 1

                self._phrase_window.append((song_time, is_hit))
                hits_in_window = sum(1 for _, hit in self._phrase_window if hit)
                self._last_phrase_acc = 100.0 * hits_in_window / len(self._phrase_window)

    @property
    def song_time(self) -> float:
        """Exact playback clock derived from the hardware audio sample cursor."""
        with self._lock:
            base = self._pos / float(self.output_sr) if self.output_sr else 0.0
            if not self._playing or self._finished:
                return base
            # Smoothly interpolate within a single audio block without drift
            max_interp = self.blocksize / float(self.output_sr)
            dt = max(0.0, min(max_interp, time.monotonic() - self._last_cb_mono))
            return min(self.duration, base + dt)

    def snapshot(self) -> EngineSnapshot:
        t = self.song_time
        with self._lock:
            playing = self._playing
            finished = self._finished
            xruns = self._xruns
            if t > self._max_time_reached:
                self._max_time_reached = t

        target_now = self.reference.target_midi_at(t) if self.reference is not None else None
        vocal_active = self._is_vocal_section(t, target_now)

        with self._stats_lock:
            pitch = self._latest_pitch
            scored = self._scored_frames
            hits = self._hit_frames
            if self._phrase_window:
                w_hits = sum(1 for _, h in self._phrase_window if h)
                phrase_acc: float | None = 100.0 * w_hits / len(self._phrase_window)
            else:
                phrase_acc = self._last_phrase_acc

        session_acc = (100.0 * hits / scored) if scored > 0 else 0.0
        return EngineSnapshot(
            song_time=t,
            duration=self.duration,
            playing=playing,
            finished=finished,
            mic_active=self._mic_active,
            xruns=xruns,
            latest_pitch=pitch,
            target_midi=target_now,
            accuracy_pct=phrase_acc if phrase_acc is not None else 0.0,
            scored_frames=scored,
            vocal_active=vocal_active,
            phrase_accuracy_pct=phrase_acc,
            session_accuracy_pct=session_acc,
        )

    def build_summary(self) -> SessionSummary:
        with self._lock:
            played = max(self._max_time_reached, self._pos / float(self.output_sr) if self.output_sr else 0.0)
        with self._stats_lock:
            scored = self._scored_frames
            hits = self._hit_frames
            voiced = self._voiced_frames
            errors = list(self._cents_errors)

        acc = (100.0 * hits / scored) if scored > 0 else 0.0
        avg_off = float(np.mean(errors)) if errors else 0.0

        if scored == 0:
            grade = "--"
        elif acc >= 92.0:
            grade = "S"
        elif acc >= 82.0:
            grade = "A"
        elif acc >= 70.0:
            grade = "B"
        elif acc >= 55.0:
            grade = "C"
        else:
            grade = "D"

        return SessionSummary(
            song_title=self.song_title,
            duration_played=min(played, self.duration),
            total_duration=self.duration,
            scored_frames=scored,
            hit_frames=hits,
            voiced_frames=voiced,
            accuracy_pct=acc,
            avg_cents_offset=avg_off,
            grade=grade,
            has_reference=self.reference is not None and bool(self.reference.times),
        )

    def _output_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time_info,
        status: sd.CallbackFlags,
    ) -> None:
        """Pure memcpy playback callback: zero allocations, zero mic work, zero jitter."""
        if status:
            self._xruns += 1

        with self._lock:
            playing = self._playing
            pos = self._pos

        if not playing or pos >= self.total_samples:
            outdata.fill(0.0)
            return

        avail = self.total_samples - pos
        if avail >= frames:
            outdata[:] = self._mix[pos : pos + frames]
            new_pos = pos + frames
            finished_now = new_pos >= self.total_samples
        else:
            outdata[:avail] = self._mix[pos : pos + avail]
            outdata[avail:] = 0.0
            new_pos = self.total_samples
            finished_now = True

        with self._lock:
            self._pos = new_pos
            self._last_cb_mono = time.monotonic()
            if finished_now:
                self._playing = False
                self._finished = True

    def _input_callback(
        self,
        indata: np.ndarray,
        frames: int,
        _time_info,
        _status: sd.CallbackFlags,
    ) -> None:
        """Read-only mic callback: updates ring buffer only, never touches output."""
        mic = indata[:, 0] if indata.ndim > 1 else indata
        n = len(mic)
        ring_len = len(self._mic_ring)
        with self._mic_lock:
            if n >= ring_len:
                self._mic_ring[:] = mic[-ring_len:]
            else:
                self._mic_ring[:-n] = self._mic_ring[n:]
                self._mic_ring[-n:] = mic

    def _pitch_worker_loop(self) -> None:
        """Low-CPU (~18 Hz) pitch detection thread completely decoupled from playback."""
        while not self._stop_event.wait(self.pitch_interval):
            with self._mic_lock:
                chunk = self._mic_ring.copy()

            t = self.song_time
            sample = self._detector.process(chunk, song_time=t)
            with self._lock:
                playing = self._playing
            self._record_pitch_frame(sample, song_time=t, playing=playing)

    def _headless_clock_loop(self) -> None:
        step = 0.05
        while not self._stop_event.wait(step):
            with self._lock:
                if self._playing and not self._finished:
                    self._pos += int(step * self.output_sr)
                    self._last_cb_mono = time.monotonic()
                    if self._pos >= self.total_samples:
                        self._pos = self.total_samples
                        self._playing = False
                        self._finished = True
