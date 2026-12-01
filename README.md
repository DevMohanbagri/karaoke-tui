# karaoke-tui

An ultra-lightweight terminal karaoke player with jitter-free audio playback, Hinglish synced subtitles, built-in YouTube Music search, and a real-time scrolling pitch highway.

## Features

- **Zero-Jitter Decoupled Audio:** Dedicated `sounddevice.OutputStream` (`blocksize=4096`, `latency="high"`) resampled to your output device's native sample rate, completely isolated from the UI and microphone.
- **Zero Mic Feedback:** Microphone input runs on a separate read-only `sounddevice.InputStream` and is **never** routed to your speakers.
- **Scrolling Pitch Highway (16 FPS):** Vertical musical-note axis (`C5`–`C4`), scrolling target vocal note bars (`████`), live color-coded sung pitch trail (green = on pitch, yellow = slightly sharp/flat, red = off-key), `"When to Sing"` countdown cues, live mic-level meter, and localized rolling accuracy (`Accuracy: XX%`). Automatically extracts the original singer's target pitch in the background for YouTube karaoke tracks (and caches `<song_id>_ref_pitch.json`), falling back cleanly to **Tuner / Free-Sing Mode** when unavailable.
- **Built-in YouTube Music Search (No API Key):** Search songs directly with `ytmusicapi`, toggle between **Karaoke Instrumental** (instant play) and **Official Track** modes with `k`, and cache audio locally in `~/.cache/karaoke/` via `yt-dlp`.
- **Multi-Source Hinglish Subtitles:** Resolves synced `.lrc` lyrics in order: local `.lrc` cache → **LRCLIB** → **SimpMusic Lyrics API** → **YouTube Music native lyrics**. Prefers Latin/Hinglish synced results and automatically transliterates Devanagari lyrics into readable ASCII Hinglish.

## Requirements

- Python `3.12` or `3.13`
- [`uv`](https://docs.astral.sh/uv/) package manager
- `ffmpeg` on `PATH` (for decoding `.mp3`/`.m4a`/`.webm` and pitch-preserving tempo slowdown)

## Installation

```bash
git clone https://github.com/DevMohanbagri/karaoke-ui.git
cd karaoke-ui
uv sync

# Optional: enable offline vocal separation for local songs
uv sync --extra separate
```

## Usage

```bash
# Interactive mode (search YouTube Music or enter a local audio file path)
uv run karaoke

# Search YouTube Music directly (press 'k' in the picker to toggle Official vs. Karaoke Instrumental)
uv run karaoke search "tum hi ho"
uv run karaoke search "tum hi ho" --karaoke

# Play a local audio file (auto-fetches & caches synced Hinglish lyrics)
uv run karaoke path/to/song.mp3

# Pitch-preserving tempo slowdown
uv run karaoke path/to/song.mp3 --speed 0.85

# Override lyrics search query or pass a local .lrc / reference vocal track
uv run karaoke path/to/song.mp3 --query "Baarish Yaariyan"
uv run karaoke --instrumental backing.wav --reference original.mp3 --lyrics song.lrc

# Playback + synced lyrics only (no microphone)
uv run karaoke path/to/song.mp3 --no-mic
```

## Controls

| Key | Action |
| --- | --- |
| `Space` | Play / Pause |
| `←` / `→` (or `A` / `D`) | Seek `-5s` / `+5s` |
| `Q` | Quit and show session accuracy summary |

## Disclaimer

This project is intended for **personal, non-commercial use and vocal practice only**. It integrates with third-party services and tools (`ytmusicapi`, `yt-dlp`, LRCLIB, SimpMusic Lyrics API) and does not bundle copyrighted audio or lyrics. You are responsible for complying with the Terms of Service and applicable copyright laws of any third-party platform you access.

## License

MIT — see [LICENSE](LICENSE).
