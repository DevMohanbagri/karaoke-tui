"""Lightweight non-blocking vocal + backing track recorder with FFmpeg mixing.

Architecture:
- The real-time microphone callback (`_input_callback`) performs ONLY a lock-free
  `SimpleQueue.put_nowait((seg_id, mic.copy()))` when a recording segment is active.
- A lightweight background writer thread streams mic chunks to a temporary WAV file
  so memory stays flat even during long songs.
- Playback pause/resume, seek, and track switches open/close exact playback-sample
  segments (`start_sample..end_sample`), keeping vocals and backing 100% sample-aligned
  across pauses without recording silence or chatter while paused.
- When recording stops or the song finishes, FFmpeg mixes the aligned mic vocals and
  backing segments into `~/karaoke-recordings/<song>_<YYYYMMDD_HHMMSS>.mp3` and cleans
  up all temporary files.
"""

from __future__ import annotations

import queue
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from karaoke_tui.audio.io import ensure_ffmpeg


def get_recordings_dir(create: bool = True) -> Path:
    """Return `~/karaoke-recordings`, creating it when requested."""
    path = Path.home() / "karaoke-recordings"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_recording_name(song_title: str) -> str:
    """Convert a song title into a clean, filesystem-safe filename prefix."""
    ascii_clean = re.sub(r"[^A-Za-z0-9\s_-]", "", song_title or "")
    ascii_clean = re.sub(r"[-\s]+", "_", ascii_clean).strip("_")
    if ascii_clean:
        return ascii_clean[:64]
    uni_clean = re.sub(r"[^\w\s-]", "", song_title or "")
    uni_clean = re.sub(r"[-\s]+", "_", uni_clean).strip("_")
    return (uni_clean[:64] or "recording")


@dataclass
class _RecordedSegment:
    seg_id: int
    start_sample: int
    end_sample: int
    reference_mode: bool


def _apply_edge_fade(audio: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply a tiny linear fade-in/out at segment boundaries to prevent splice clicks."""
    n = len(audio)
    fade = min(fade_samples, n // 4)
    if fade <= 1:
        return audio
    out = audio.copy()
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    if out.ndim == 2:
        out[:fade] *= ramp[:, None]
        out[-fade:] *= ramp[::-1, None]
    else:
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def mix_vocals_and_backing_ffmpeg(
    backing_wav: Path,
    mic_wav: Path,
    output_path: Path,
    *,
    output_sr: int,
) -> Path:
    """Mix backing track + mic vocals with balanced vocal presence via FFmpeg.

    Writes atomically to `output_path` (.mp3 via `libmp3lame`, falling back to `.wav`
    if MP3 encoding is unavailable).
    """
    ffmpeg = ensure_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Balance levels: keep backing clear at 0.72, clean mic rumble (<85 Hz), gently
    # level singing dynamics without pumping silence, and center mono mic in stereo.
    filter_complex = (
        f"[0:a]volume=0.72[bg];"
        f"[1:a]aresample={int(output_sr)},highpass=f=85,"
        f"acompressor=threshold=-20dB:ratio=3:attack=10:release=120:makeup=6dB,"
        f"volume=1.35,pan=stereo|c0=c0|c1=c0[vox];"
        f"[bg][vox]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95[out]"
    )

    tmp_mp3 = output_path.with_name(f".{output_path.name}.tmp.mp3")
    cmd_mp3 = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(backing_wav),
        "-i",
        str(mic_wav),
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        "-c:a",
        "libmp3lame",
        "-q:a",
        "2",
        str(tmp_mp3),
    ]
    proc = subprocess.run(cmd_mp3, capture_output=True, text=True, timeout=180)
    if proc.returncode == 0 and tmp_mp3.exists() and tmp_mp3.stat().st_size > 0:
        tmp_mp3.replace(output_path)
        return output_path
    tmp_mp3.unlink(missing_ok=True)

    # Graceful WAV fallback if libmp3lame is missing in FFmpeg
    wav_out = output_path.with_suffix(".wav")
    tmp_wav = wav_out.with_name(f".{wav_out.name}.tmp.wav")
    cmd_wav = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(backing_wav),
        "-i",
        str(mic_wav),
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        "-c:a",
        "pcm_s16le",
        str(tmp_wav),
    ]
    proc_wav = subprocess.run(cmd_wav, capture_output=True, text=True, timeout=180)
    if proc_wav.returncode != 0 or not tmp_wav.exists():
        tmp_wav.unlink(missing_ok=True)
        err = proc.stderr.strip() or proc_wav.stderr.strip()
        raise RuntimeError(f"FFmpeg recording mix failed: {err}")
    tmp_wav.replace(wav_out)
    return wav_out


class _ActiveRecordingTake:
    """One armed recording take backed by a lock-free queue and streaming temp WAV."""

    def __init__(self, *, input_sr: int, output_sr: int) -> None:
        self.input_sr = int(input_sr)
        self.output_sr = int(output_sr)
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="karaoke_rec_")
        self._raw_mic_path = Path(self._tmp_dir.name) / "mic_raw.wav"
        self._wav_file = sf.SoundFile(
            str(self._raw_mic_path),
            mode="w",
            samplerate=self.input_sr,
            channels=1,
            subtype="FLOAT",
        )
        self._queue: queue.SimpleQueue[tuple[int, np.ndarray] | None] = queue.SimpleQueue()
        self._mic_spans: dict[int, list[tuple[int, int]]] = {}
        self._mic_cursor = 0
        self._closed = False

        self.segments: list[_RecordedSegment] = []
        self._open_segment: _RecordedSegment | None = None
        self._next_seg_id = 0
        self.active_seg_id: int | None = None

        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="karaoke-rec-writer", daemon=True
        )
        self._writer_thread.start()

    def _writer_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                seg_id, chunk = item
                if chunk.size == 0:
                    continue
                self._wav_file.write(chunk)
                start = self._mic_cursor
                end = start + len(chunk)
                self._mic_cursor = end
                self._mic_spans.setdefault(seg_id, []).append((start, end))
        finally:
            try:
                self._wav_file.flush()
                self._wav_file.close()
            except Exception:
                pass

    def open_segment(self, start_sample: int, reference_mode: bool) -> None:
        if self._open_segment is not None:
            return
        seg_id = self._next_seg_id
        self._next_seg_id += 1
        self._open_segment = _RecordedSegment(
            seg_id=seg_id,
            start_sample=max(0, int(start_sample)),
            end_sample=max(0, int(start_sample)),
            reference_mode=bool(reference_mode),
        )
        self.active_seg_id = seg_id

    def close_segment(self, end_sample: int) -> None:
        seg = self._open_segment
        if seg is None:
            self.active_seg_id = None
            return
        self.active_seg_id = None
        seg.end_sample = max(seg.start_sample, int(end_sample))
        if seg.end_sample > seg.start_sample:
            self.segments.append(seg)
        self._open_segment = None

    def push_mic_chunk(self, seg_id: int, chunk: np.ndarray) -> None:
        """Non-blocking real-time callback hook (~2 µs, zero disk I/O)."""
        if self._closed:
            return
        self._queue.put_nowait((seg_id, np.array(chunk, dtype=np.float32, copy=True)))

    def finish_capture(self, end_sample: int) -> bool:
        """Close any active segment and flush queued mic audio to disk. Returns True if non-empty."""
        self.close_segment(end_sample)
        if not self._closed:
            self._closed = True
            self._queue.put_nowait(None)
        if self._writer_thread.is_alive():
            self._writer_thread.join(timeout=5.0)
        return any(seg.end_sample > seg.start_sample for seg in self.segments)

    def mix_and_save(
        self,
        *,
        song_title: str,
        inst_mix: np.ndarray,
        ref_mix: np.ndarray | None,
        recordings_dir: Path | None = None,
    ) -> Path | None:
        """Stitch aligned backing + mic segments, mix via FFmpeg, and clean up all temp files."""
        try:
            valid_segs = [s for s in self.segments if s.end_sample > s.start_sample]
            if not valid_segs:
                return None

            total_samples = len(inst_mix)
            if total_samples == 0:
                return None

            raw_mic = (
                sf.read(str(self._raw_mic_path), dtype="float32", always_2d=False)[0]
                if self._raw_mic_path.exists() and self._raw_mic_path.stat().st_size > 0
                else np.zeros(0, dtype=np.float32)
            )
            if raw_mic.ndim > 1:
                raw_mic = raw_mic[:, 0]

            backing_parts: list[np.ndarray] = []
            mic_parts: list[np.ndarray] = []
            multi = len(valid_segs) > 1
            fade_out_n = int(round(0.005 * self.output_sr))
            fade_mic_n = int(round(0.005 * self.input_sr))

            for seg in valid_segs:
                s0 = max(0, min(total_samples, seg.start_sample))
                s1 = max(s0, min(total_samples, seg.end_sample))
                n_out = s1 - s0
                if n_out <= 0:
                    continue

                src_buf = ref_mix if (seg.reference_mode and ref_mix is not None) else inst_mix
                bg_slice = src_buf[s0:s1]

                # Gather mic samples captured during this exact segment
                spans = self._mic_spans.get(seg.seg_id, [])
                if spans and raw_mic.size > 0:
                    mic_seg = np.concatenate([raw_mic[a:b] for a, b in spans if b > a])
                else:
                    mic_seg = np.zeros(0, dtype=np.float32)

                # Align mic segment length to the exact duration of this backing segment
                # so pause/resume boundaries never accumulate drift.
                target_mic_n = max(1, int(round((n_out / float(self.output_sr)) * self.input_sr)))
                if len(mic_seg) > target_mic_n:
                    mic_seg = mic_seg[:target_mic_n]
                elif len(mic_seg) < target_mic_n:
                    padded = np.zeros(target_mic_n, dtype=np.float32)
                    if len(mic_seg) > 0:
                        padded[: len(mic_seg)] = mic_seg
                    mic_seg = padded

                if multi:
                    bg_slice = _apply_edge_fade(bg_slice, fade_out_n)
                    mic_seg = _apply_edge_fade(mic_seg, fade_mic_n)

                backing_parts.append(bg_slice)
                mic_parts.append(mic_seg)

            if not backing_parts:
                return None

            tmp_root = Path(self._tmp_dir.name)
            backing_wav = tmp_root / "backing_aligned.wav"
            mic_wav = tmp_root / "mic_aligned.wav"
            sf.write(str(backing_wav), np.concatenate(backing_parts, axis=0), self.output_sr, subtype="FLOAT")
            sf.write(str(mic_wav), np.concatenate(mic_parts, axis=0), self.input_sr, subtype="FLOAT")

            out_dir = recordings_dir if recordings_dir is not None else get_recordings_dir(create=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = sanitize_recording_name(song_title)
            out_path = out_dir / f"{safe_name}_{stamp}.mp3"
            # Avoid overwriting if two takes finish within the same second
            idx = 2
            while out_path.exists() or out_path.with_suffix(".wav").exists():
                out_path = out_dir / f"{safe_name}_{stamp}_{idx}.mp3"
                idx += 1

            return mix_vocals_and_backing_ffmpeg(
                backing_wav,
                mic_wav,
                out_path,
                output_sr=self.output_sr,
            )
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        try:
            self._tmp_dir.cleanup()
        except Exception:
            pass


class SessionRecorder:
    """Manages `[R]` recording lifecycle, auto-pause/resume, and background FFmpeg export."""

    def __init__(
        self,
        *,
        song_title: str,
        output_sr: int,
        input_sr: int,
        inst_mix: np.ndarray,
        ref_mix: np.ndarray | None = None,
        recordings_dir: Path | None = None,
    ) -> None:
        self.song_title = song_title
        self.output_sr = int(output_sr)
        self.input_sr = int(input_sr)
        self._inst_mix = inst_mix
        self._ref_mix = ref_mix
        self._recordings_dir = recordings_dir

        self._lock = threading.Lock()
        self._take: _ActiveRecordingTake | None = None
        self._armed = False
        self._pending_threads: list[threading.Thread] = []
        self._saved_paths: list[Path] = []
        self._last_error: str | None = None
        self._last_notice: str = ""
        self._notice_seq = 0

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._armed

    def recording_state(self, playing: bool) -> str:
        """Return `'off'`, `'recording'`, or `'paused'` for HUD indicator."""
        with self._lock:
            if not self._armed:
                return "off"
            return "recording" if playing else "paused"

    @property
    def saved_recordings(self) -> list[Path]:
        with self._lock:
            return list(self._saved_paths)

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def notice_info(self) -> tuple[int, str]:
        with self._lock:
            return self._notice_seq, self._last_notice

    def _set_notice(self, message: str) -> None:
        with self._lock:
            self._notice_seq += 1
            self._last_notice = message

    def push_mic_chunk_nonblocking(self, mic_mono: np.ndarray) -> None:
        """Called directly from `_input_callback`: lock-free fast path when idle or recording."""
        take = self._take
        if take is None:
            return
        seg_id = take.active_seg_id
        if seg_id is None:
            return
        take.push_mic_chunk(seg_id, mic_mono)

    def start(self, *, pos_sample: int, playing: bool, reference_mode: bool) -> bool:
        with self._lock:
            if self._armed:
                return True
            take = _ActiveRecordingTake(input_sr=self.input_sr, output_sr=self.output_sr)
            if playing:
                take.open_segment(pos_sample, reference_mode)
            self._take = take
            self._armed = True
            self._last_error = None
        return True

    def on_pause(self, pos_sample: int) -> None:
        with self._lock:
            if self._take is not None:
                self._take.close_segment(pos_sample)

    def on_resume(self, pos_sample: int, reference_mode: bool) -> None:
        with self._lock:
            if self._armed and self._take is not None:
                self._take.open_segment(pos_sample, reference_mode)

    def on_seek(self, *, old_pos: int, new_pos: int, playing: bool, reference_mode: bool) -> None:
        with self._lock:
            if self._armed and self._take is not None:
                self._take.close_segment(old_pos)
                if playing:
                    self._take.open_segment(new_pos, reference_mode)

    def on_reference_mode_change(self, *, pos_sample: int, playing: bool, reference_mode: bool) -> None:
        with self._lock:
            if self._armed and self._take is not None and playing:
                self._take.close_segment(pos_sample)
                self._take.open_segment(pos_sample, reference_mode)

    def stop(self, *, pos_sample: int, blocking: bool = False) -> Path | None:
        """Stop current recording take and mix/save it (async by default to avoid UI stutter)."""
        with self._lock:
            take = self._take
            self._take = None
            self._armed = False

        if take is None:
            return None

        has_audio = take.finish_capture(pos_sample)
        if not has_audio:
            take.cleanup()
            self._set_notice("Recording discarded (no playback captured)")
            return None

        if blocking:
            return self._export_take(take)

        self._set_notice("Saving recording...")
        worker = threading.Thread(
            target=self._export_take,
            args=(take,),
            name="karaoke-rec-mix",
            daemon=True,
        )
        with self._lock:
            self._pending_threads.append(worker)
        worker.start()
        return None

    def _export_take(self, take: _ActiveRecordingTake) -> Path | None:
        try:
            saved = take.mix_and_save(
                song_title=self.song_title,
                inst_mix=self._inst_mix,
                ref_mix=self._ref_mix,
                recordings_dir=self._recordings_dir,
            )
            if saved is not None:
                with self._lock:
                    self._saved_paths.append(saved)
                self._set_notice(f"Saved: ~/karaoke-recordings/{saved.name}")
            return saved
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            self._set_notice(f"Recording save failed: {exc}")
            return None

    def finalize_all(self, *, pos_sample: int) -> list[Path]:
        """Stop any in-progress recording and wait for all pending FFmpeg mixes to finish."""
        if self.armed:
            self.stop(pos_sample=pos_sample, blocking=True)

        with self._lock:
            threads = list(self._pending_threads)
            self._pending_threads.clear()

        for t in threads:
            if t.is_alive():
                t.join(timeout=60.0)

        return self.saved_recordings
