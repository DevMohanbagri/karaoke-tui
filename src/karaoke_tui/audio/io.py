"""Lightweight audio I/O, device sample-rate probing, resampling, and metadata reading."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

APP_NAME = "karaoke-tui"


def get_cache_dir(create: bool = True) -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    path = base / APP_NAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_songs_cache_dir() -> Path:
    path = get_cache_dir(create=True) / "songs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_cache_dir() -> Path:
    path = get_cache_dir(create=True) / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def compute_file_hash(path: Path, extra_salt: str = "") -> str:
    """Compute a stable SHA-256 content hash (16 hex chars) for stem caching."""
    h = hashlib.sha256()
    if extra_salt:
        h.update(extra_salt.encode("utf-8"))
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:16]


def ensure_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install ffmpeg to decode compressed audio or change speed."
        )
    return ffmpeg


def probe_audio_metadata(path: Path) -> dict[str, Any]:
    """Read title, artist, album, and duration via ffprobe (best-effort, never raises)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.exists():
        return {}
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0 or not proc.stdout:
            return {}
        data = json.loads(proc.stdout)
        fmt = data.get("format", {}) or {}
        raw_tags = fmt.get("tags", {}) or {}
        tags = {str(k).lower(): str(v).strip() for k, v in raw_tags.items() if v}
        duration = 0.0
        try:
            duration = float(fmt.get("duration", 0.0))
        except (TypeError, ValueError):
            pass
        return {
            "title": tags.get("title", ""),
            "artist": tags.get("artist", "") or tags.get("album_artist", ""),
            "album": tags.get("album", ""),
            "duration": duration,
        }
    except Exception:
        return {}


def resolve_output_sample_rate(output_device: int | str | None = None, fallback: int = 44100) -> int:
    """Return the output device's native sample rate to avoid resampling crackles."""
    try:
        info = sd.query_devices(output_device, "output")
        sr = int(round(float(info["default_samplerate"])))
        if 22050 <= sr <= 96000:
            return sr
    except Exception:
        pass
    return fallback


def resolve_input_sample_rate(input_device: int | str | None = None, fallback: int = 48000) -> int:
    """Return the input device's native sample rate."""
    try:
        info = sd.query_devices(input_device, "input")
        sr = int(round(float(info["default_samplerate"])))
        if 16000 <= sr <= 96000:
            return sr
    except Exception:
        pass
    return fallback


def _decode_with_ffmpeg(path: Path, target_sr: int, mono: bool) -> np.ndarray:
    ffmpeg = ensure_ffmpeg()
    channels = 1 if mono else 2
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-ar",
            str(target_sr),
            "-ac",
            str(channels),
            "-f",
            "wav",
            "-acodec",
            "pcm_f32le",
            tmp.name,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed decoding {path}: {proc.stderr.strip()}")
        audio, _ = sf.read(tmp.name, dtype="float32", always_2d=not mono)
        return np.asarray(audio, dtype=np.float32)


def load_audio(path: Path, target_sr: int = 44100, mono: bool = False) -> tuple[np.ndarray, int]:
    """Load an audio file as contiguous float32 matched to `target_sr`.

    Returns `(n_samples,)` if `mono=True`, else `(n_samples, 2)` stereo.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        audio = np.asarray(data, dtype=np.float32)
    except Exception:
        decoded = _decode_with_ffmpeg(path, target_sr=target_sr, mono=mono)
        if mono:
            return np.ascontiguousarray(decoded.reshape(-1), dtype=np.float32), target_sr
        if decoded.ndim == 1:
            decoded = np.column_stack([decoded, decoded])
        return np.ascontiguousarray(decoded, dtype=np.float32), target_sr

    if mono:
        audio = np.mean(audio, axis=1)
    else:
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]

    if sr != target_sr:
        gcd = int(np.gcd(sr, target_sr))
        up = target_sr // gcd
        down = sr // gcd
        if mono:
            audio = resample_poly(audio, up, down).astype(np.float32)
        else:
            left = resample_poly(audio[:, 0], up, down)
            right = resample_poly(audio[:, 1], up, down)
            audio = np.column_stack([left, right]).astype(np.float32)
        sr = target_sr

    return np.ascontiguousarray(audio, dtype=np.float32), sr


def get_tempo_stretched_path(
    audio_path: Path,
    speed: float,
    cache_dir: Path,
    stem_label: str,
) -> Path:
    """Return a cached pitch-preserving time-stretched WAV for speed in [0.5, 1.25]."""
    speed = round(float(speed), 2)
    if abs(speed - 1.0) < 1e-3:
        return audio_path
    if not (0.5 <= speed <= 1.25):
        raise ValueError(f"Unsupported playback speed {speed}; expected 0.5..1.25")

    tempo_dir = cache_dir / "tempo"
    tempo_dir.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_-]", "_", stem_label)[:48] or "audio"
    speed_tag = f"{int(round(speed * 100)):03d}"
    out_path = tempo_dir / f"{safe_label}_{speed_tag}.wav"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    ffmpeg = ensure_ffmpeg()
    tmp_path = tempo_dir / f".{safe_label}_{speed_tag}.tmp.wav"
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-filter:a",
        f"atempo={speed:.4f}",
        "-acodec",
        "pcm_s16le",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg atempo failed: {proc.stderr.strip()}")
    tmp_path.replace(out_path)
    return out_path
