"""Streamlined CLI for official YouTube Music search and local songs with ONNX vocal removal."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.box import ROUNDED
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from karaoke_tui.ytmusic import (
    YTMusicTrack,
    download_track,
    get_track_cache_dir,
    search_ytmusic,
)

app = typer.Typer(
    name="karaoke",
    help="Lightweight terminal karaoke with jitter-free audio, instant FFmpeg vocal removal, Hinglish subtitles, and YouTube Music search.",
    add_completion=False,
)
console = Console()


def _parse_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def _launch_session(
    *,
    song: Path | None = None,
    instrumental: Path | None = None,
    vocals: Path | None = None,
    reference_track: Path | None = None,
    lyrics: Path | None = None,
    query: str | None = None,
    explicit_query: bool = False,
    title_override: str | None = None,
    artist_override: str | None = None,
    duration_override: float = 0.0,
    video_id: str | None = None,
    speed: float = 1.0,
    guide: float = 0.0,
    separate: bool = True,
    mic: bool = True,
    fetch_lyrics: bool = True,
    blocksize: int = 4096,
    output_device: int | str | None = None,
    input_device: int | str | None = None,
) -> None:
    # Lazy-import audio/DSP modules so `karaoke --help` and `karaoke search` start instantaneously
    from karaoke_tui.audio.engine import AudioEngine
    from karaoke_tui.audio.io import get_tempo_stretched_path
    from karaoke_tui.audio.pitch import extract_reference_pitch
    from karaoke_tui.audio.separator import prepare_song_assets
    from karaoke_tui.lyrics import load_lyrics_offset, resolve_lyrics, save_lyrics_offset
    from karaoke_tui.ui import run_karaoke_ui

    try:
        # Per-song cache dir: `~/.cache/karaoke/<video_id>/` for YouTube Music tracks
        yt_track_dir = get_track_cache_dir(video_id, create=True) if video_id else None

        with console.status("[bold cyan]Preparing song...[/]") as status:
            assets = prepare_song_assets(
                source_path=song,
                instrumental_path=instrumental,
                vocals_path=vocals,
                separate=separate,
                cache_dir_override=yt_track_dir,
                song_id_override=video_id,
                on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
            )

            display_title = title_override or assets.title
            display_artist = artist_override or assets.artist
            effective_duration = assets.duration if assets.duration > 0.0 else float(duration_override or 0.0)
            song_cache_dir = assets.cache_dir
            song_cache_key = video_id or assets.song_id

            status.update("[bold cyan]Fetching synced Hinglish lyrics...[/]")
            lyrics_data = resolve_lyrics(
                assets.source_path,
                lyrics_path=lyrics,
                title=display_title,
                artist=display_artist,
                duration=effective_duration,
                query=query,
                force_refetch=explicit_query,
                video_id=video_id,
                cache_dir=song_cache_dir,
                cache_key=song_cache_key,
                fetch_online=fetch_lyrics,
            )

            # Extract target pitch contour (~1s, cached in `<id>_ref_pitch.json`)
            if reference_track is not None:
                ref_p = Path(reference_track).expanduser().resolve()
                if not ref_p.exists():
                    raise FileNotFoundError(f"Reference vocal/song file not found: {ref_p}")
                reference = extract_reference_pitch(
                    ref_p,
                    cache_dir=song_cache_dir,
                    song_id=song_cache_key,
                    is_full_mix=True,
                    on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
                )
            elif assets.vocals_path is not None:
                reference = extract_reference_pitch(
                    assets.vocals_path,
                    cache_dir=song_cache_dir,
                    song_id=song_cache_key,
                    is_full_mix=False,
                    on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
                )
            elif instrumental is not None:
                reference = None
            else:
                reference = extract_reference_pitch(
                    assets.source_path,
                    cache_dir=song_cache_dir,
                    song_id=song_cache_key,
                    is_full_mix=True,
                    on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
                )

            backing_play = assets.backing_path
            vocals_play = assets.vocals_path
            original_play: Path | None = None
            if assets.source_path.resolve() != assets.backing_path.resolve():
                original_play = assets.source_path
            elif reference_track is not None:
                ref_p = Path(reference_track).expanduser().resolve()
                if ref_p.exists() and ref_p != assets.backing_path.resolve():
                    original_play = ref_p

            if abs(speed - 1.0) >= 0.01:
                status.update(f"[bold cyan]Preparing {speed:.2f}x playback track...[/]")
                backing_play = get_tempo_stretched_path(
                    assets.backing_path, speed, assets.cache_dir, "instrumental"
                )
                if original_play is not None:
                    original_play = get_tempo_stretched_path(
                        original_play, speed, assets.cache_dir, "original"
                    )
                if vocals_play is not None and guide > 0.001:
                    vocals_play = get_tempo_stretched_path(
                        vocals_play, speed, assets.cache_dir, "vocals"
                    )
                if reference is not None:
                    reference = reference.scaled(speed)
                lyrics_data = lyrics_data.scaled(speed)

            initial_offset = load_lyrics_offset(song_cache_dir, song_cache_key)

            status.update("[bold cyan]Loading audio buffer at native output sample rate...[/]")
            engine = AudioEngine.from_files(
                backing_path=backing_play,
                vocals_path=vocals_play,
                original_path=original_play,
                guide_gain=guide,
                reference=reference,
                lyrics=lyrics_data,
                song_title=display_title,
                output_device=output_device,
                input_device=input_device,
                enable_mic=mic,
                blocksize=blocksize,
            )
    except Exception as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    run_karaoke_ui(
        engine=engine,
        lyrics=lyrics_data,
        song_title=display_title,
        speed=speed,
        has_target=(reference is not None),
        initial_lyrics_offset=initial_offset,
        on_offset_change=lambda off: save_lyrics_offset(song_cache_dir, song_cache_key, off),
        console=console,
    )


def _interactive_ytmusic_picker(
    initial_query: str,
    limit: int = 8,
) -> YTMusicTrack | None:
    """Search YouTube Music for official songs and show a clean numbered picker."""
    query = initial_query.strip()
    while True:
        tracks: list[YTMusicTrack] = []
        try:
            with console.status(f"[bold cyan]Searching YouTube Music for '{query}'...[/]"):
                tracks = search_ytmusic(query, limit=limit)
        except Exception as exc:
            console.print(f"[bold red]Search error:[/] {exc}")

        if not tracks:
            console.print(f"[yellow]No official songs found on YouTube Music for '{query}'.[/]")
            try:
                choice = Prompt.ask(
                    "Enter a new search query (or [bold]q[/] to quit)",
                    default="q",
                ).strip()
            except (KeyboardInterrupt, EOFError):
                return None
            if choice.lower() == "q" or not choice:
                return None
            query = choice
            continue

        table = Table(
            title="YouTube Music · Official Songs",
            box=ROUNDED,
            border_style="#38bdf8",
            header_style="bold #38bdf8",
        )
        table.add_column("#", justify="right", style="bold #fbbf24", width=3)
        table.add_column("Title", style="bold #f8fafc", overflow="fold")
        table.add_column("Artist", style="#94a3b8", overflow="fold")
        table.add_column("Duration", justify="right", style="#34d399", no_wrap=True)

        for idx, tr in enumerate(tracks, start=1):
            table.add_row(str(idx), tr.title, tr.artist, tr.duration_text)

        console.print()
        console.print(table)
        console.print(
            f"[dim]Pick [bold #fbbf24]1-{len(tracks)}[/] to play  ·  "
            f"[bold #38bdf8]s[/] new search  ·  [bold #38bdf8]q[/] quit[/]"
        )

        while True:
            try:
                ans = Prompt.ask("Selection", default="1").strip()
            except (KeyboardInterrupt, EOFError):
                return None
            low = ans.lower()
            if low == "q":
                return None
            if low == "s":
                try:
                    new_q = Prompt.ask("Search YouTube Music").strip()
                except (KeyboardInterrupt, EOFError):
                    return None
                if new_q:
                    query = new_q
                break
            if ans.isdigit():
                idx = int(ans)
                if 1 <= idx <= len(tracks):
                    selected = tracks[idx - 1]
                    if not selected.video_id:
                        console.print("[yellow]Selected track has no playable video ID. Please choose another.[/]")
                        continue
                    return selected

            console.print(f"[yellow]Please enter 1-{len(tracks)}, s, or q.[/]")


def _run_search_and_play(
    query: str,
    *,
    speed: float = 1.0,
    guide: float = 0.0,
    separate: bool = True,
    mic: bool = True,
    fetch_lyrics: bool = True,
    blocksize: int = 4096,
    output_device: str | None = None,
    input_device: str | None = None,
) -> None:
    cur_query = query
    while True:
        track = _interactive_ytmusic_picker(cur_query)
        if track is None:
            return

        try:
            with console.status(f"[bold cyan]Fetching audio for {track.title}...[/]") as status:
                audio_path = download_track(
                    track,
                    on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
                )
            break
        except Exception as exc:
            console.print(f"[bold red]Could not play '{track.title}':[/] {exc}")
            console.print("[dim]Try another track from the list or press [bold]s[/] for a new search.[/]")
            continue

    _launch_session(
        song=audio_path,
        explicit_query=False,
        title_override=track.title,
        artist_override=track.artist,
        duration_override=float(track.duration_seconds),
        video_id=track.video_id,
        speed=speed,
        guide=guide,
        separate=separate,
        mic=mic,
        fetch_lyrics=fetch_lyrics,
        blocksize=blocksize,
        output_device=_parse_device(output_device),
        input_device=_parse_device(input_device),
    )


@app.command("play")
def play_cmd(
    song: Annotated[
        Optional[Path],
        typer.Argument(help="Local audio file (.mp3, .wav, .flac, .m4a). Omit to search YouTube Music."),
    ] = None,
    instrumental: Annotated[
        Optional[Path],
        typer.Option("--instrumental", "-i", help="Pre-separated instrumental/backing track."),
    ] = None,
    vocals: Annotated[
        Optional[Path],
        typer.Option("--vocals", "-v", help="Optional pre-separated vocal stem for reference pitch/guide."),
    ] = None,
    reference: Annotated[
        Optional[Path],
        typer.Option("--reference", "-r", help="Optional reference vocal or full-song audio for target pitch alongside --instrumental."),
    ] = None,
    lyrics: Annotated[
        Optional[Path],
        typer.Option("--lyrics", "-l", help="Local .lrc lyrics file (auto-detected or fetched if omitted)."),
    ] = None,
    query: Annotated[
        Optional[str],
        typer.Option("--query", "-q", help="Song name/artist override for lyrics search."),
    ] = None,
    speed: Annotated[
        float,
        typer.Option("--speed", "-s", min=0.75, max=1.0, help="Pitch-preserving playback speed (0.75 to 1.0)."),
    ] = 1.0,
    guide: Annotated[
        float,
        typer.Option("--guide", min=0.0, max=1.0, help="Optional guide vocal mix level (0.0 = pure instrumental)."),
    ] = 0.0,
    separate: Annotated[
        bool,
        typer.Option("--separate/--no-separate", help="Remove centered vocals via fast FFmpeg filter (cached)."),
    ] = True,
    mic: Annotated[
        bool,
        typer.Option("--mic/--no-mic", help="Enable read-only microphone pitch indicator (never routed to speakers)."),
    ] = True,
    fetch_lyrics: Annotated[
        bool,
        typer.Option("--fetch-lyrics/--no-fetch-lyrics", help="Auto-fetch synced lyrics if no local .lrc exists."),
    ] = True,
    blocksize: Annotated[
        int,
        typer.Option("--blocksize", min=2048, max=8192, help="Output audio buffer blocksize (2048 or 4096)."),
    ] = 4096,
    output_device: Annotated[
        Optional[str],
        typer.Option("--output-device", help="Output audio device index or name."),
    ] = None,
    input_device: Annotated[
        Optional[str],
        typer.Option("--input-device", help="Input microphone device index or name."),
    ] = None,
) -> None:
    """Play a local song file (with ONNX vocal removal), or search YouTube Music if omitted."""
    if song is None and instrumental is None:
        try:
            raw = Prompt.ask("[bold #38bdf8]Search YouTube Music[/] (or enter local audio file path)").strip()
        except (KeyboardInterrupt, EOFError):
            return
        if not raw:
            return
        maybe_path = Path(raw).expanduser()
        if maybe_path.exists() and maybe_path.is_file():
            song = maybe_path
        else:
            _run_search_and_play(
                raw,
                speed=speed,
                guide=guide,
                separate=separate,
                mic=mic,
                fetch_lyrics=fetch_lyrics,
                blocksize=blocksize,
                output_device=output_device,
                input_device=input_device,
            )
            return

    _launch_session(
        song=song,
        instrumental=instrumental,
        vocals=vocals,
        reference_track=reference,
        lyrics=lyrics,
        query=query,
        explicit_query=bool(query),
        speed=speed,
        guide=guide,
        separate=separate,
        mic=mic,
        fetch_lyrics=fetch_lyrics,
        blocksize=blocksize,
        output_device=_parse_device(output_device),
        input_device=_parse_device(input_device),
    )


@app.command("search")
def search_cmd(
    query: Annotated[
        Optional[str],
        typer.Argument(help='Official song query on YouTube Music (e.g. "tum hi ho").'),
    ] = None,
    speed: Annotated[
        float,
        typer.Option("--speed", "-s", min=0.75, max=1.0, help="Pitch-preserving playback speed (0.75 to 1.0)."),
    ] = 1.0,
    guide: Annotated[
        float,
        typer.Option("--guide", min=0.0, max=1.0, help="Optional guide vocal mix level (0.0 = pure instrumental)."),
    ] = 0.0,
    separate: Annotated[
        bool,
        typer.Option("--separate/--no-separate", help="Remove centered vocals via fast FFmpeg filter (cached)."),
    ] = True,
    mic: Annotated[
        bool,
        typer.Option("--mic/--no-mic", help="Enable read-only microphone pitch indicator."),
    ] = True,
    fetch_lyrics: Annotated[
        bool,
        typer.Option("--fetch-lyrics/--no-fetch-lyrics", help="Auto-fetch synced lyrics."),
    ] = True,
    blocksize: Annotated[
        int,
        typer.Option("--blocksize", min=2048, max=8192, help="Output audio buffer blocksize (2048 or 4096)."),
    ] = 4096,
    output_device: Annotated[
        Optional[str],
        typer.Option("--output-device", help="Output audio device index or name."),
    ] = None,
    input_device: Annotated[
        Optional[str],
        typer.Option("--input-device", help="Input microphone device index or name."),
    ] = None,
) -> None:
    """Search official songs on YouTube Music, remove vocals via FFmpeg (~1s, cached), and sing."""
    q = (query or "").strip()
    if not q:
        try:
            q = Prompt.ask("[bold #38bdf8]Search YouTube Music[/]").strip()
        except (KeyboardInterrupt, EOFError):
            return
    if not q:
        return

    _run_search_and_play(
        q,
        speed=speed,
        guide=guide,
        separate=separate,
        mic=mic,
        fetch_lyrics=fetch_lyrics,
        blocksize=blocksize,
        output_device=output_device,
        input_device=input_device,
    )


def main() -> None:
    # Support clean invocations:
    #   karaoke                      -> interactive YouTube Music search / local file prompt
    #   karaoke song.mp3 [opts]      -> play local file directly
    #   karaoke sing song.mp3 [opts] -> legacy alias -> play local file
    #   karaoke search "tum hi ho"   -> official YouTube Music search mode
    args = sys.argv[1:]
    if not args:
        sys.argv.insert(1, "play")
    elif args[0] == "sing" and not Path("sing").exists():
        sys.argv[1] = "play"
    elif args[0] not in ("play", "search", "--help", "-h"):
        sys.argv.insert(1, "play")
    app()


if __name__ == "__main__":
    main()
