"""Instant lightweight FFmpeg center-channel vocal removal with per-song stem caching."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from karaoke_tui.audio.io import (
    compute_file_hash,
    ensure_ffmpeg,
    get_songs_cache_dir,
    probe_audio_metadata,
)
from karaoke_tui.models import SongAssets

ProgressCallback = Callable[[str], None]

# Bass-preserving Mid/Side center-channel vocal cancellation (~1s for a full song):
# - Keeps low-end bass & kick drum intact below 180 Hz
# - Cancels centered lead vocals (L+R mid channel) above 180 Hz while preserving stereo instruments
_VOCAL_CANCEL_FILTER = (
    "[0:a]asplit=2[low][hi];"
    "[low]lowpass=f=180:poles=2[bass];"
    "[hi]highpass=f=180:poles=2,stereotools=mlev=0.04:slev=1.35:softclip=true[novox];"
    "[bass][novox]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[out]"
)


def _remove_vocals_ffmpeg(
    input_path: Path,
    cache_dir: Path,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Create a cached bass-preserving vocal-canceled `instrumental.wav` in ~1 second via FFmpeg."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    inst_out = cache_dir / "instrumental.wav"
    if inst_out.exists() and inst_out.stat().st_size > 0:
        return inst_out

    if on_progress:
        on_progress("Removing vocals (cached after first run)...")

    ffmpeg = ensure_ffmpeg()
    tmp_inst = cache_dir / ".instrumental.tmp.wav"
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-filter_complex",
        _VOCAL_CANCEL_FILTER,
        "-map",
        "[out]",
        "-ac",
        "2",
        "-acodec",
        "pcm_s16le",
        str(tmp_inst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 or not tmp_inst.exists():
        tmp_inst.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg vocal removal failed for {input_path.name}: {proc.stderr.strip()}")

    tmp_inst.replace(inst_out)
    return inst_out


def _find_cached_stems(cache_dir: Path) -> tuple[Path | None, Path] | None:
    """Return `(optional_vocals_path, instrumental_path)` if a cached instrumental exists."""
    vox = cache_dir / "vocals.wav"
    vox_path = vox if (vox.exists() and vox.stat().st_size > 0) else None
    for inst_name in ("instrumental.wav", "no_vocals.wav"):
        inst = cache_dir / inst_name
        if inst.exists() and inst.stat().st_size > 0:
            return vox_path, inst
    return None


def prepare_song_assets(
    source_path: Path | None = None,
    instrumental_path: Path | None = None,
    vocals_path: Path | None = None,
    separate: bool = True,
    cache_root: Path | None = None,
    cache_dir_override: Path | None = None,
    song_id_override: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> SongAssets:
    """Resolve or generate a fast cached `instrumental.wav` backing track for a song."""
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

        song_id = song_id_override or compute_file_hash(inst_p, extra_salt=vox_p.name if vox_p else "")
        song_cache = cache_dir_override or (cache_base / song_id)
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

    # Case 2: Full song audio file (YouTube Music official track or local file)
    if source_path is None:
        raise ValueError("Provide a song file (e.g. `karaoke song.mp3`) or `--instrumental`.")

    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    song_id = song_id_override or compute_file_hash(src)
    song_cache = cache_dir_override or (cache_base / song_id)
    song_cache.mkdir(parents=True, exist_ok=True)

    meta = probe_audio_metadata(src)
    title = meta.get("title") or src.stem
    artist = meta.get("artist", "")
    duration = float(meta.get("duration", 0.0))

    backing_path = src
    resolved_vocals: Path | None = None

    cached = _find_cached_stems(song_cache)
    if cached is not None:
        if on_progress:
            on_progress("Using cached instrumental track...")
        resolved_vocals, backing_path = cached
    elif separate:
        backing_path = _remove_vocals_ffmpeg(src, song_cache, on_progress=on_progress)
    elif on_progress:
        on_progress("Playing audio directly (no vocal removal)...")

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
