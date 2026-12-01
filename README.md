# karaoke-tui

A lightweight terminal karaoke studio with built-in YouTube Music search, instant FFmpeg vocal removal, synced Hinglish lyrics, a real-time scrolling pitch highway, lenient hybrid accuracy scoring, Reference Mode, and vocal + music recording.

## Features

- **YouTube Music Search (No API Key Required):** Search and stream official studio tracks directly from your terminal via `ytmusicapi` and `yt-dlp`, with local caching per track.
- **Local File Playback:** Sing along to any local audio file (`.mp3`, `.wav`, `.flac`, `.m4a`, etc.) with optional pitch-preserving tempo control (`--speed 0.75`–`1.0`).
- **Instant FFmpeg Vocal Removal (~1–2s):** Removes centered vocals on the fly using a fast, bass-preserving FFmpeg Mid/Side filtergraph (`instrumental.wav` cached per song)—zero PyTorch/ONNX bloat.
- **Synced Lyrics & Automatic Hinglish Transliteration:** Fetches strictly matched synced `.lrc` lyrics (local `.lrc` → **LRCLIB** → **SimpMusic** → **YouTube Music**) using title, artist, and duration checks, preferring Latin/Hinglish and automatically transliterating Devanagari. Per-song timing nudges (`[` / `]`) are saved automatically.
- **Scrolling Pitch Highway (16 FPS):** Rich Live TUI featuring a dynamic vertical note axis (`C5`–`C4`), scrolling target vocal note bars (`████`), live color-coded sung pitch trail, `"When to Sing"` countdown cues, and a live microphone level meter.
- **Lenient Hybrid Accuracy Scoring:** Rewards musical singing rather than rigid robotic pitch:
  - **Auto-key / range shift:** Dynamically adapts to your comfortable vocal range (rolling median offset clamped to `±12` semitones).
  - **Time-forgiving window (`±250ms`):** Forgives mic latency, natural phrasing, and vocal glides.
  - **50% pitch closeness + 50% melodic contour:** Balances range-adapted note accuracy with melodic movement matching (`~200ms` step).
  - **20% trimmed mean:** Drops the lowest 20% of frames (breaths, consonants, tracker glitches) across both the rolling 5-second HUD and end-of-song summary, while ignoring instrumental sections.
- **Reference Mode (`[V]`):** Seamlessly swap to the original track with the singer's vocals at the exact same timestamp (zero audio glitch or restart) while pausing accuracy scoring; toggle `[V]` again to return to Karaoke Mode.
- **Vocal + Music Recording (`[R]`):** Non-blocking mic + backing track recording that auto-pauses and resumes with `[Space]`, mixes balanced vocals + music via FFmpeg, and saves clean MP3s to `~/karaoke-recordings/`.

## How It Works

1. **Decoupled Audio & Instant FFmpeg Pipeline:** Playback runs on a dedicated `sounddevice.OutputStream` (`blocksize=4096`, `latency="high"`) at your output device's native sample rate using pure `memcpy` over pre-limited buffers. Microphone capture runs on a separate read-only `sounddevice.InputStream` and is **never** routed to speakers. Official songs are stripped of centered vocals above 180 Hz via FFmpeg while keeping bass intact, and cached under `~/.cache/karaoke/<video_id>/` (or `~/.cache/karaoke-tui/songs/<hash>/` for local files).
2. **Lyrics Sync & Caching:** Queries are normalized to strip YouTube/karaoke noise, candidates are strictly filtered by title, artist, and duration (`≤15s` tolerance), and matched synced `.lrc` files plus manual `[` / `]` sync offsets are cached locally per song.
3. **Hybrid Pitch Analyzer & Recorder:** Target vocal pitch contours are extracted once in ~1s from the original track's center vocal band (`80–1100 Hz`) and cached as JSON. Live singing is analyzed on a background thread at ~18 Hz via downsampled YIN pitch detection, scored by the hybrid engine, and—when `[R]` is active—queued lock-free to a temporary WAV and mixed with exact playback-aligned backing segments via FFmpeg.

## Requirements

- Python `3.12` or `3.13`
- `ffmpeg` on `PATH` (for decoding, instant vocal removal, tempo scaling, and recording mixes)
- [`uv`](https://docs.astral.sh/uv/) or [`pipx`](https://pipx.pypa.io/) (recommended for global CLI install)

## Installation

Install globally with one command so `karaoke` is available from any directory:

```bash
# With uv (recommended)
uv tool install git+https://github.com/DevMohanbagri/karaoke-tui.git

# Or with pipx
pipx install git+https://github.com/DevMohanbagri/karaoke-tui.git
```

For local development (editable install):

```bash
git clone https://github.com/DevMohanbagri/karaoke-tui.git
cd karaoke-tui
uv tool install --editable .
```

## Usage

```bash
# Interactive mode (search YouTube Music or enter a local audio path)
karaoke

# Search official YouTube Music tracks directly
karaoke search "tum hi ho"

# Play a local audio file (removes vocals via FFmpeg & fetches synced lyrics)
karaoke play path/to/song.mp3

# Pitch-preserving tempo slowdown for vocal practice
karaoke play path/to/song.mp3 --speed 0.85

# Override lyrics query, supply custom .lrc / reference track, or disable mic
karaoke play path/to/song.mp3 --query "Baarish Yaariyan"
karaoke play --instrumental backing.wav --reference original.mp3 --lyrics song.lrc
karaoke play path/to/song.mp3 --no-mic
```

Recordings toggled with `[R]` are automatically mixed and saved to:

```text
~/karaoke-recordings/<song_name>_<YYYYMMDD_HHMMSS>.mp3
```

## Keybinds

| Key | Action |
| --- | --- |
| `Space` | Play / Pause (auto-pauses and resumes `[R]` recording) |
| `V` | Toggle Reference Mode (hear original vocals at exact timestamp; scoring paused) |
| `R` | Start / Stop vocal + backing recording (saved to `~/karaoke-recordings/`) |
| `←` / `→` (or `A` / `D`) | Seek `-5s` / `+5s` |
| `[` / `]` | Shift lyrics sync `-0.5s` earlier / `+0.5s` later (saved per song) |
| `Q` | Quit, finalize any active recording, and show session summary |

## Disclaimer

This project is intended for **personal, non-commercial use and vocal practice only**. It integrates with third-party tools and services (`yt-dlp`, `ytmusicapi`, LRCLIB, SimpMusic Lyrics API) and does not bundle copyrighted audio or lyrics. You are responsible for complying with the Terms of Service and applicable copyright laws of any third-party platform you access.

## License

MIT — see [LICENSE](LICENSE).
