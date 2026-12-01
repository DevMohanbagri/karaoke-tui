"""Streamlined CLI for local audio files and built-in YouTube Music search."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.box import ROUNDED
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from karaoke_tui.audio.engine import AudioEngine
from karaoke_tui.audio.io import get_tempo_stretched_path
from karaoke_tui.audio.pitch import extract_reference_pitch, load_cached_reference_pitch
from karaoke_tui.audio.separator import prepare_song_assets
from karaoke_tui.lyrics import resolve_lyrics
from karaoke_tui.ui import run_karaoke_ui
from karaoke_tui.ytmusic import (
    YTMusicTrack,
    download_track,
    find_matching_official_track,
    search_ytmusic,
)

app = typer.Typer(
    name="karaoke",
    help="Lightweight terminal karaoke with jitter-free audio, Hinglish synced subtitles, and YouTube Music search.",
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


def _looks_instrumental_only(title: str, path: Path | None = None) -> bool:
    hay = f"{title} {path.stem if path else ''}".lower()
    return any(tok in hay for tok in ("karaoke", "instrumental", "minus one", "backing track", "no_vocals", "no vocals"))


def _launch_session(
    *,
    song: Path | None = None,
    instrumental: Path | None = None,
    vocals: Path | None = None,
    reference_track: Path | None = None,
    lyrics: Path | None = None,
    query: str | None = None,
    title_override: str | None = None,
    artist_override: str | None = None,
    video_id: str | None = None,
    source_video_id: str | None = None,
    is_karaoke_track: bool = False,
    speed: float = 1.0,
    guide: float = 0.0,
    separate: bool = True,
    mic: bool = True,
    fetch_lyrics: bool = True,
    blocksize: int = 4096,
    output_device: int | str | None = None,
    input_device: int | str | None = None,
) -> None:
    ref_loading: threading.Event | None = None
    bg_ref_query: str | None = None
    try:
        with console.status("[bold cyan]Preparing song...[/]") as status:
            assets = prepare_song_assets(
                source_path=song,
                instrumental_path=instrumental,
                vocals_path=vocals,
                separate=separate,
                on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
            )
            display_title = title_override or assets.title
            display_artist = artist_override or assets.artist

            status.update("[bold cyan]Fetching synced Hinglish lyrics...[/]")
            lyrics_data = resolve_lyrics(
                assets.source_path,
                lyrics_path=lyrics,
                title=display_title,
                artist=display_artist,
                duration=assets.duration,
                query=query,
                video_id=video_id,
                fetch_online=fetch_lyrics,
            )

            # Target pitch extraction:
            # 1) Explicit --reference vocal/full track (e.g., alongside a local --instrumental file)
            # 2) Isolated vocal stem (separated or --vocals) -> highest accuracy target contour
            # 3) Already-cached `<song_id>_ref_pitch.json` (instant load for previously analyzed karaoke tracks)
            # 4) YouTube Music karaoke/instrumental track -> fetch matching official vocal track in background
            # 5) Local instrumental without --vocals/--reference -> Tuner / Free-Sing Mode
            # 6) Full song without separation -> lightweight vocal-band extraction
            if reference_track is not None:
                ref_p = Path(reference_track).expanduser().resolve()
                if not ref_p.exists():
                    raise FileNotFoundError(f"Reference vocal/song file not found: {ref_p}")
                reference = extract_reference_pitch(
                    ref_p,
                    cache_dir=assets.cache_dir,
                    song_id=assets.song_id,
                    is_full_mix=True,
                    on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
                )
            elif assets.vocals_path is not None:
                reference = extract_reference_pitch(
                    assets.vocals_path,
                    cache_dir=assets.cache_dir,
                    song_id=assets.song_id,
                    is_full_mix=False,
                    on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
                )
            else:
                cached_ref = load_cached_reference_pitch(
                    assets.cache_dir, song_id=assets.song_id, is_full_mix=True
                )
                if cached_ref is not None:
                    reference = cached_ref
                elif is_karaoke_track and _looks_instrumental_only(display_title, assets.source_path):
                    reference = None
                    bg_ref_query = query or display_title
                elif instrumental is not None:
                    reference = None
                else:
                    reference = extract_reference_pitch(
                        assets.source_path,
                        cache_dir=assets.cache_dir,
                        song_id=assets.song_id,
                        is_full_mix=True,
                        on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
                    )

            backing_play = assets.backing_path
            vocals_play = assets.vocals_path
            if abs(speed - 1.0) >= 0.01:
                status.update(f"[bold cyan]Preparing {speed:.2f}x playback track...[/]")
                backing_play = get_tempo_stretched_path(
                    assets.backing_path, speed, assets.cache_dir, "no_vocals"
                )
                if vocals_play is not None and guide > 0.001:
                    vocals_play = get_tempo_stretched_path(
                        vocals_play, speed, assets.cache_dir, "vocals"
                    )
                if reference is not None:
                    reference = reference.scaled(speed)
                lyrics_data = lyrics_data.scaled(speed)

            status.update("[bold cyan]Loading audio buffer at native output sample rate...[/]")
            engine = AudioEngine.from_files(
                backing_path=backing_play,
                vocals_path=vocals_play,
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

    # For YouTube Music karaoke/instrumental tracks without a cached pitch contour yet,
    # fetch the matching official vocal track in a lightweight daemon thread and hot-attach it.
    if bg_ref_query is not None and engine.reference is None:
        ref_loading = threading.Event()
        ref_loading.set()
        cancel_bg = threading.Event()

        def _bg_fetch_official_pitch() -> None:
            try:
                official = find_matching_official_track(
                    bg_ref_query,
                    target_duration=assets.duration,
                    exclude_video_id=source_video_id or "",
                )
                if official is None or cancel_bg.is_set():
                    return
                official_audio = download_track(official)
                if cancel_bg.is_set():
                    return
                extracted = extract_reference_pitch(
                    official_audio,
                    cache_dir=assets.cache_dir,
                    song_id=assets.song_id,
                    is_full_mix=True,
                )
                if extracted is not None and not cancel_bg.is_set():
                    if abs(speed - 1.0) >= 0.01:
                        extracted = extracted.scaled(speed)
                    engine.reference = extracted
            except Exception:
                pass
            finally:
                ref_loading.clear()

        threading.Thread(target=_bg_fetch_official_pitch, name="karaoke-ref-pitch", daemon=True).start()
    else:
        cancel_bg = None

    try:
        run_karaoke_ui(
            engine=engine,
            lyrics=lyrics_data,
            song_title=display_title,
            speed=speed,
            has_target=None if bg_ref_query is not None else (reference is not None),
            ref_loading=ref_loading,
            console=console,
        )
    finally:
        if cancel_bg is not None:
            cancel_bg.set()


def _interactive_ytmusic_picker(
    initial_query: str,
    karaoke_mode: bool = False,
    limit: int = 8,
) -> tuple[YTMusicTrack, str] | None:
    """Search YouTube Music, show a clean numbered table, and allow toggling karaoke mode."""
    query = initial_query.strip()
    while True:
        mode_label = "Karaoke Instrumental" if karaoke_mode else "Official Track"
        tracks: list[YTMusicTrack] = []
        try:
            with console.status(f"[bold cyan]Searching YouTube Music ({mode_label}) for '{query}'...[/]"):
                tracks = search_ytmusic(query, karaoke_mode=karaoke_mode, limit=limit)
        except Exception as exc:
            console.print(f"[bold red]Search error:[/] {exc}")

        if not tracks:
            console.print(f"[yellow]No playable YouTube Music results found for '{query}' ({mode_label}).[/]")
            try:
                choice = Prompt.ask(
                    "Enter a new search query ([bold]k[/] toggle mode, [bold]q[/] quit)",
                    default="q",
                ).strip()
            except (KeyboardInterrupt, EOFError):
                return None
            low = choice.lower()
            if low == "q" or not choice:
                return None
            if low == "k":
                karaoke_mode = not karaoke_mode
                continue
            query = choice
            continue

        table = Table(
            title=f"YouTube Music · {mode_label}",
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
        toggle_target = "official tracks" if karaoke_mode else "karaoke instrumentals"
        console.print(
            f"[dim]Pick [bold #fbbf24]1-{len(tracks)}[/] to play  ·  "
            f"[bold #38bdf8]k[/] switch to {toggle_target}  ·  "
            f"[bold #38bdf8]s[/] new search  ·  [bold #38bdf8]q[/] quit[/]"
        )

        # Prompt loop for the current table without re-fetching unless user switches mode/query
        while True:
            try:
                ans = Prompt.ask("Selection", default="1").strip()
            except (KeyboardInterrupt, EOFError):
                return None
            low = ans.lower()
            if low == "q":
                return None
            if low == "k":
                karaoke_mode = not karaoke_mode
                break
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
                    return selected, query

            console.print(f"[yellow]Please enter 1-{len(tracks)}, k, s, or q.[/]")


def _run_search_and_play(
    query: str,
    *,
    karaoke: bool = False,
    speed: float = 1.0,
    guide: float = 0.0,
    separate: bool | None = None,
    mic: bool = True,
    fetch_lyrics: bool = True,
    blocksize: int = 4096,
    output_device: str | None = None,
    input_device: str | None = None,
) -> None:
    cur_query = query
    cur_karaoke = karaoke

    while True:
        picked = _interactive_ytmusic_picker(cur_query, karaoke_mode=cur_karaoke)
        if picked is None:
            return

        track, base_query = picked
        cur_query = base_query
        cur_karaoke = track.is_karaoke

        try:
            with console.status(f"[bold cyan]Fetching audio for {track.title}...[/]") as status:
                audio_path = download_track(
                    track,
                    on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/]"),
                )
            break
        except Exception as exc:
            console.print(f"[bold red]Could not play '{track.title}':[/] {exc}")
            console.print("[dim]Try another track from the list or switch mode with [bold]k[/].[/]")
            continue

    # Play YouTube downloads immediately by default (with fast vocal-band target pitch for official tracks).
    # Pass --separate explicitly if you want full offline vocal stem separation on official tracks.
    use_separate = False if separate is None else separate
    lyrics_query = base_query if track.is_karaoke else None
    lyrics_vid = None if track.is_karaoke else track.video_id

    _launch_session(
        song=audio_path,
        query=lyrics_query,
        title_override=track.title,
        artist_override=track.artist,
        video_id=lyrics_vid,
        source_video_id=track.video_id,
        is_karaoke_track=track.is_karaoke,
        speed=speed,
        guide=guide,
        separate=use_separate,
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
        typer.Option("--reference", "-r", help="Optional reference vocal or full-song audio to extract target pitch from alongside --instrumental."),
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
        typer.Option("--guide", min=0.0, max=1.0, help="Optional guide vocal mix level (0.0 = pure backing)."),
    ] = 0.0,
    separate: Annotated[
        bool,
        typer.Option("--separate/--no-separate", help="Use cached/auto vocal separation when available."),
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
    """Play a local song file, or start an interactive YouTube Music search if no file is given."""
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
            try:
                want_karaoke = Prompt.ask(
                    "Mode: [bold #38bdf8]k[/] karaoke instrumental (instant) or [bold #38bdf8]o[/] official track",
                    choices=["k", "o"],
                    default="k",
                )
            except (KeyboardInterrupt, EOFError):
                return
            _run_search_and_play(
                raw,
                karaoke=(want_karaoke == "k"),
                speed=speed,
                guide=guide,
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
        typer.Argument(help='Song query to search on YouTube Music (e.g. "tum hi ho").'),
    ] = None,
    karaoke: Annotated[
        bool,
        typer.Option("--karaoke", "-k", help='Append "karaoke instrumental" to play immediately without stem separation.'),
    ] = False,
    speed: Annotated[
        float,
        typer.Option("--speed", "-s", min=0.75, max=1.0, help="Pitch-preserving playback speed (0.75 to 1.0)."),
    ] = 1.0,
    guide: Annotated[
        float,
        typer.Option("--guide", min=0.0, max=1.0, help="Optional guide vocal mix level (0.0 = pure backing)."),
    ] = 0.0,
    separate: Annotated[
        Optional[bool],
        typer.Option("--separate/--no-separate", help="Override vocal separation (off by default for --karaoke)."),
    ] = None,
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
    """Search YouTube Music (no API key needed), cache audio locally, and sing with synced lyrics."""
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
        karaoke=karaoke,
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
    #   karaoke search "tum hi ho"   -> YouTube Music search mode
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
