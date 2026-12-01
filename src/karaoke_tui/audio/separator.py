"""Lightweight cached stem resolver with optional audio-separator vocal isolation."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from karaoke_tui.audio.io import (
    compute_file_hash,
    ensure_ffmpeg,
    get_models_cache_dir,
    get_songs_cache_dir,
    probe_audio_metadata,
)
from karaoke_tui.models import SongAssets

ProgressCallback = Callable[[str], None]
DEFAULT_CPU_ONNX_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"
_SNDFILE_NATIVE_EXTS = frozenset({".wav", ".flac", ".ogg", ".mp3"})


def _is_torch_cuda_usable() -> bool:
    """Return True only when PyTorch CUDA can execute kernels on the active GPU."""
    try:
        import torch
    except Exception:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        probe = torch.zeros(1, device="cuda")
        _ = (probe + 1).item()
        return True
    except Exception:
        return False


def _has_audio_separator() -> bool:
    return importlib.util.find_spec("audio_separator") is not None


def _separate_vocals(
    input_path: Path,
    cache_dir: Path,
    on_progress: ProgressCallback | None = None,
) -> tuple[Path, Path]:
    vocals_out = cache_dir / "vocals.wav"
    inst_out = cache_dir / "no_vocals.wav"

    from audio_separator.separator import Separator

    model_dir = get_models_cache_dir()
    cuda_usable = _is_torch_cuda_usable()
    with tempfile.TemporaryDirectory(prefix="karaoke_sep_") as tmp:
        tmp_dir = Path(tmp)
        sep_input = input_path
        # librosa 1.0+ removed audioread fallback, so soundfile fails on .m4a/.webm/.opus;
        # transcode unsupported containers to a temp WAV via ffmpeg before separating.
        if input_path.suffix.lower() not in _SNDFILE_NATIVE_EXTS:
            if on_progress:
                on_progress("Decoding audio to WAV for vocal separation...")
            ffmpeg = ensure_ffmpeg()
            decoded_wav = tmp_dir / "input_decoded.wav"
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(input_path),
                    "-acodec",
                    "pcm_s16le",
                    str(decoded_wav),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0 or not decoded_wav.exists():
                raise RuntimeError(f"ffmpeg failed preparing {input_path.name}: {proc.stderr.strip()}")
            sep_input = decoded_wav

        if on_progress:
            mode = "CUDA" if cuda_usable else "CPU ONNX"
            on_progress(f"Separating vocals ({mode}, cached after first run)...")

        sep = Separator(
            model_file_dir=str(model_dir),
            output_dir=str(tmp_dir),
            output_format="WAV",
        )
        if not cuda_usable:
            sep.torch_device = sep.torch_device_cpu
            sep.onnx_execution_provider = ["CPUExecutionProvider"]
            sep.load_model(model_filename=DEFAULT_CPU_ONNX_MODEL)
        else:
            sep.load_model()

        output_files = [
            Path(tmp_dir / f) if not Path(f).is_absolute() else Path(f)
            for f in sep.separate(str(sep_input))
        ]

        vocals_src: Path | None = None
        inst_src: Path | None = None
        for f in output_files:
            lower = f.name.lower()
            if "vocal" in lower and "instrumental" not in lower and "no_vocal" not in lower:
                vocals_src = f
            elif "instrumental" in lower or "no_vocal" in lower or "karaoke" in lower:
                inst_src = f

        if vocals_src is None or inst_src is None:
            raise RuntimeError(
                f"Could not locate vocal/instrumental stems in separator output: {[f.name for f in output_files]}"
            )

        shutil.copy2(vocals_src, vocals_out)
        shutil.copy2(inst_src, inst_out)
        return vocals_out, inst_out


def prepare_song_assets(
    source_path: Path | None = None,
    instrumental_path: Path | None = None,
    vocals_path: Path | None = None,
    separate: bool = True,
    cache_root: Path | None = None,
    on_progress: ProgressCallback | None = None,
) -> SongAssets:
    """Resolve backing track (+ optional vocal stem) and cache directory for a song."""
    cache_base = cache_root or get_songs_cache_dir()
    cache_base.mkdir(parents=True, exist_ok=True)

    # Case 1: Pre-separated backing track provided directly
    if instrumental_path is not None:
        inst_p = Path(instrumental_path).expanduser().resolve()
        if not inst_p.exists():
            raise FileNotFoundError(f"Instrumental track not found: {inst_p}")

        vox_p: Path | None = None
        if vocals_path is not None:
            vox_p = Path(vocals_path).expanduser().resolve()
            if not vox_p.exists():
                raise FileNotFoundError(f"Vocal stem not found: {vox_p}")

        song_id = compute_file_hash(inst_p, extra_salt=vox_p.name if vox_p else "")
        song_cache = cache_base / song_id
        song_cache.mkdir(parents=True, exist_ok=True)

        meta = probe_audio_metadata(inst_p)
        title = meta.get("title") or inst_p.stem
        for suffix in ("_instrumental", "-instrumental", "_no_vocals", "-no_vocals", "_backing"):
            if title.lower().endswith(suffix):
                title = title[: -len(suffix)]
                break

        return SongAssets(
            song_id=song_id,
            title=title or inst_p.stem,
            artist=meta.get("artist", ""),
            source_path=inst_p,
            backing_path=inst_p,
            vocals_path=vox_p,
            cache_dir=song_cache,
            duration=float(meta.get("duration", 0.0)),
        )

    # Case 2: Single audio file
    if source_path is None:
        raise ValueError("Provide a song file (e.g. `karaoke song.mp3`) or `--instrumental`.")

    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    song_id = compute_file_hash(src)
    song_cache = cache_base / song_id
    song_cache.mkdir(parents=True, exist_ok=True)

    meta = probe_audio_metadata(src)
    title = meta.get("title") or src.stem
    artist = meta.get("artist", "")
    duration = float(meta.get("duration", 0.0))

    vocals_cached = song_cache / "vocals.wav"
    inst_cached = song_cache / "no_vocals.wav"

    backing_path = src
    resolved_vocals: Path | None = None

    if vocals_cached.exists() and inst_cached.exists():
        if on_progress:
            on_progress("Using cached instrumental & vocal stems...")
        backing_path = inst_cached
        resolved_vocals = vocals_cached
    elif separate and _has_audio_separator():
        resolved_vocals, backing_path = _separate_vocals(src, song_cache, on_progress=on_progress)
    else:
        if on_progress:
            on_progress("Playing audio directly (no vocal separation)...")

    return SongAssets(
        song_id=song_id,
        title=title,
        artist=artist,
        source_path=src,
        backing_path=backing_path,
        vocals_path=resolved_vocals,
        cache_dir=song_cache,
        duration=duration,
    )
