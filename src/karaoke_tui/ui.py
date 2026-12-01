"""Sleek, responsive 16 FPS Rich Live karaoke UI and end-of-song summary."""

from __future__ import annotations

import bisect
import math
import os
import select
import sys
import termios
import textwrap
import threading
import time
import tty
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from rich.align import Align
from rich.box import ROUNDED
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from karaoke_tui.audio.engine import AudioEngine, EngineSnapshot
from karaoke_tui.lyrics import get_lyric_window
from karaoke_tui.models import (
    LyricsData,
    ReferencePitch,
    SessionSummary,
    midi_to_note_name,
    pitch_diff_cents,
)

UI_FPS = 16

# Cohesive neon-dark palette
_C_CYAN = "#38bdf8"
_C_GOLD = "#fbbf24"
_C_VIOLET = "#c084fc"
_C_GREEN = "#34d399"
_C_ROSE = "#f43f5e"
_C_WHITE = "#f8fafc"
_C_UP1 = "#e2e8f0"
_C_UP2 = "#94a3b8"
_C_UP3 = "#64748b"
_C_UP4 = "#475569"
_C_BORDER_DIM = "#334155"


def _fmt_time(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


@contextmanager
def _raw_keyboard() -> Iterator[int | None]:
    """Put stdin into cbreak mode for non-blocking single-key reads (no-op if not a TTY)."""
    if not sys.stdin.isatty():
        yield None
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _poll_key(fd: int | None) -> str | None:
    if fd is None:
        return None
    ready, _, _ = select.select([fd], [], [], 0.0)
    if not ready:
        return None
    ch = os.read(fd, 1)
    if not ch:
        return None
    if ch == b"\x1b":
        if select.select([fd], [], [], 0.01)[0]:
            seq = os.read(fd, 2)
            if seq == b"[C":
                return "RIGHT"
            if seq == b"[D":
                return "LEFT"
        return "ESC"
    return ch.decode("utf-8", errors="ignore")


def _build_progress_bar(song_time: float, duration: float, width: int) -> Text:
    width = max(16, width)
    ratio = max(0.0, min(1.0, song_time / duration)) if duration > 0 else 0.0
    filled = int(round(ratio * width))
    bar = Text()
    if filled > 0:
        bar.append("━" * filled, style=f"bold {_C_CYAN}")
    if filled < width:
        bar.append("●", style=f"bold {_C_GOLD}")
        rem = width - filled - 1
        if rem > 0:
            bar.append("─" * rem, style=_C_BORDER_DIM)
    return bar


def _build_tuning_bar(cents: float, voiced: bool, side_width: int = 6) -> Text:
    """Render an intuitive horizontal pitch guide: LOW ◄──────[ ● ]──────► HIGH."""
    t = Text()
    t.append("LOW ", style=_C_UP3)
    t.append("◄", style=_C_BORDER_DIM)

    if not voiced:
        t.append("─" * side_width, style=_C_BORDER_DIM)
        t.append("[", style=_C_UP3)
        t.append(" │ ", style=_C_UP4)
        t.append("]", style=_C_UP3)
        t.append("─" * side_width, style=_C_BORDER_DIM)
    else:
        abs_c = abs(cents)
        if abs_c <= 25.0:
            dot_style = f"bold {_C_GREEN}"
            t.append("─" * side_width, style=_C_BORDER_DIM)
            t.append("[", style=_C_GREEN)
            t.append(" ● ", style=dot_style)
            t.append("]", style=_C_GREEN)
            t.append("─" * side_width, style=_C_BORDER_DIM)
        else:
            dot_style = f"bold {_C_GOLD}" if abs_c <= 55.0 else f"bold {_C_ROSE}"
            clamped = max(-100.0, min(100.0, cents))
            # Map [-100, -25] onto left side [0 .. side_width-1] and [+25, +100] onto right side
            if clamped < 0.0:
                norm = (abs(clamped) - 25.0) / 75.0
                offset_from_center = min(side_width - 1, int(round(norm * (side_width - 1))))
                dot_idx = (side_width - 1) - offset_from_center
                for i in range(side_width):
                    t.append("●" if i == dot_idx else "─", style=dot_style if i == dot_idx else _C_BORDER_DIM)
                t.append("[", style=_C_UP3)
                t.append(" │ ", style=_C_UP4)
                t.append("]", style=_C_UP3)
                t.append("─" * side_width, style=_C_BORDER_DIM)
            else:
                norm = (clamped - 25.0) / 75.0
                dot_idx = min(side_width - 1, int(round(norm * (side_width - 1))))
                t.append("─" * side_width, style=_C_BORDER_DIM)
                t.append("[", style=_C_UP3)
                t.append(" │ ", style=_C_UP4)
                t.append("]", style=_C_UP3)
                for i in range(side_width):
                    t.append("●" if i == dot_idx else "─", style=dot_style if i == dot_idx else _C_BORDER_DIM)

    t.append("►", style=_C_BORDER_DIM)
    t.append(" HIGH", style=_C_UP3)
    return t


def _build_pitch_action(cents: float, voiced: bool, compact: bool = False) -> Text:
    """Return a clean 2-word color-coded pitch action cue (no raw cents clutter)."""
    if not voiced:
        return Text("Listening...", style=_C_UP4)

    abs_c = abs(cents)
    if abs_c <= 25.0:
        return Text("✓ On Pitch", style=f"bold {_C_GREEN}")
    if abs_c <= 55.0:
        if cents < 0.0:
            return Text("▲ Higher" if compact else "▲ Slightly Higher", style=f"bold {_C_GOLD}")
        return Text("▼ Lower" if compact else "▼ Slightly Lower", style=f"bold {_C_GOLD}")
    if cents < 0.0:
        return Text("▲▲ Higher" if compact else "▲▲ Sing Higher", style=f"bold {_C_ROSE}")
    return Text("▼▼ Lower" if compact else "▼▼ Sing Lower", style=f"bold {_C_ROSE}")


def _build_mic_meter(rms: float, mic_active: bool) -> Text:
    """Render a tiny 4-bar live microphone level indicator: Mic: ▂▄▆█."""
    t = Text()
    t.append("Mic: ", style=_C_UP3)
    if not mic_active:
        t.append("off", style=_C_UP4)
        return t

    bars = ("▂", "▄", "▆", "█")
    thresholds = (0.008, 0.020, 0.050, 0.110)
    styles = (_C_GREEN, _C_GREEN, _C_GOLD, _C_ROSE)
    for glyph, thresh, style in zip(bars, thresholds, styles):
        if rms >= thresh:
            t.append(glyph, style=f"bold {style}")
        else:
            t.append("▁", style=_C_BORDER_DIM)
    return t


def _build_sing_cue(
    lyrics: LyricsData,
    song_time: float,
    vocal_active: bool,
    has_target: bool,
    loading_target: bool = False,
    ref_not_found: bool = False,
) -> tuple[Text, bool]:
    """Return `(cue_text, is_singing_now)` using synced .lrc timestamps & vocal state."""
    if has_target:
        mode_tag = ""
    elif loading_target:
        mode_tag = "  ·  Loading target pitch..."
    elif ref_not_found:
        mode_tag = "  ·  No matching reference pitch (Tuner)"
    else:
        mode_tag = "  ·  Tuner Mode"

    if lyrics.has_synced:
        cur_line = None
        next_vocal = None
        for line in lyrics.lines:
            if line.time <= song_time:
                cur_line = line
            else:
                if line.text.strip():
                    next_vocal = line
                    break

        in_gap = (
            cur_line is None
            or not cur_line.text.strip()
            or (
                not vocal_active
                and next_vocal is not None
                and (next_vocal.time - song_time) > 2.0
            )
        )

        if in_gap:
            cue = Text()
            if next_vocal is not None:
                secs_left = max(0.0, next_vocal.time - song_time)
                sec_int = max(1, int(math.ceil(secs_left)))
                if secs_left > 2.0:
                    # Live visual countdown with 3-dot progress cue
                    if secs_left > 6.0:
                        dots = "[○ ○ ○]"
                    elif secs_left > 4.0:
                        dots = "[● ○ ○]"
                    else:
                        dots = "[● ● ○]"
                    cue.append("♪ Instrumental  •  ", style=f"bold {_C_CYAN}")
                    cue.append(f"Next line in {sec_int}s  ", style=_C_UP1)
                    cue.append(dots, style=f"bold {_C_GOLD}")
                else:
                    cue.append("♪ Get Ready  •  ", style=f"bold {_C_GOLD}")
                    cue.append(f"Next line in {sec_int}s  ", style=_C_WHITE)
                    cue.append("[● ● ●]", style=f"bold {_C_GREEN}")
            else:
                cue.append("♪ Instrumental / Outro", style=f"bold {_C_CYAN}")
            if mode_tag:
                cue.append(mode_tag, style=_C_UP3)
            return cue, False

        cue = Text()
        cue.append("▶ SING", style=f"bold {_C_GREEN}")
        if mode_tag:
            cue.append(mode_tag, style=_C_UP3)
        return cue, True

    # Fallback when no synced lyrics exist: rely on reference vocal activity
    if not vocal_active and has_target:
        return Text("♪ Instrumental", style=f"bold {_C_CYAN}"), False

    cue = Text()
    cue.append("▶ SING", style=f"bold {_C_GREEN}")
    if mode_tag:
        cue.append(mode_tag, style=_C_UP3)
    return cue, True


def _wrap_centered(text: str, style: str, max_width: int, prefix: str = "", prefix_style: str = "") -> list[Align]:
    """Wrap a lyric line cleanly so long lines never clip, returning centered Rich renderables."""
    eff_width = max(20, max_width - len(prefix))
    wrapped = textwrap.wrap(text.strip(), width=eff_width) or [text.strip()]
    out: list[Align] = []
    for idx, segment in enumerate(wrapped):
        t = Text()
        if idx == 0 and prefix:
            t.append(prefix, style=prefix_style or style)
        t.append(segment, style=style)
        out.append(Align.center(t))
    return out


def _render_header(
    snap: EngineSnapshot,
    song_title: str,
    speed: float,
    term_width: int,
) -> Panel:
    if snap.playing:
        status_txt = Text("▶ Playing", style=f"bold {_C_GREEN}")
    elif snap.finished:
        status_txt = Text("✓ Finished", style=f"bold {_C_CYAN}")
    else:
        status_txt = Text("⏸ Paused", style=f"bold {_C_GOLD}")

    left = Text()
    left.append(song_title, style=f"bold {_C_WHITE}")
    if abs(speed - 1.0) >= 0.01:
        left.append(f"  {speed:.2f}x", style=f"bold {_C_VIOLET}")

    right = Text()
    right.append_text(status_txt)
    right.append("   ", style=_C_UP4)
    right.append(_fmt_time(snap.song_time), style=f"bold {_C_CYAN}")
    right.append(" / ", style=_C_UP3)
    right.append(_fmt_time(snap.duration), style=_C_UP2)

    top_row = Table.grid(expand=True)
    top_row.add_column(justify="left", ratio=1, overflow="ellipsis")
    top_row.add_column(justify="right", no_wrap=True)
    top_row.add_row(left, right)

    bar_width = max(20, term_width - 6)
    progress_bar = _build_progress_bar(snap.song_time, snap.duration, width=bar_width)

    return Panel(
        Group(top_row, progress_bar),
        border_style=_C_BORDER_DIM,
        box=ROUNDED,
        padding=(0, 2),
    )


def _render_lyrics_stage(
    lyrics: LyricsData,
    song_time: float,
    duration: float,
    term_width: int,
    stage_height: int,
) -> Panel:
    inner_h = max(5, stage_height - 4)
    wrap_width = max(24, term_width - 12)

    # Adapt visible context smoothly to terminal height
    if inner_h >= 13:
        prev_count, up_count, breathing = 2, 4, True
    elif inner_h >= 9:
        prev_count, up_count, breathing = 1, 3, True
    else:
        prev_count, up_count, breathing = 1, 2, False

    rows: list[Align | Text] = []

    if lyrics.has_synced:
        prev_lines, cur_line, upcoming = get_lyric_window(
            lyrics.lines,
            song_time,
            prev_count=prev_count,
            upcoming_count=up_count,
        )

        # Previous lines above (dimmed progressive fade)
        prev_styles = [_C_UP4, _C_UP3] if prev_count == 2 else [_C_UP3]
        pad_prev = prev_count - len(prev_lines)
        for _ in range(pad_prev):
            rows.append(Text(""))
        for idx, pl in enumerate(prev_lines):
            style = prev_styles[min(idx + pad_prev, len(prev_styles) - 1)]
            rows.extend(_wrap_centered(pl.text, style=style, max_width=wrap_width))

        if breathing:
            rows.append(Text(""))

        # Active current line (bold neon accent + subtle ▶ marker)
        if cur_line and cur_line.text:
            rows.extend(
                _wrap_centered(
                    cur_line.text,
                    style=f"bold {_C_CYAN}",
                    max_width=wrap_width,
                    prefix="▶  ",
                    prefix_style=f"bold {_C_GOLD}",
                )
            )
        else:
            rows.append(Align.center(Text("♪   ·   ·   ·   ♪", style=f"bold {_C_CYAN}")))

        if breathing:
            rows.append(Text(""))

        # Upcoming lines below (smooth fade from bright light-gray -> muted)
        up_styles = (_C_UP1, _C_UP2, _C_UP3, _C_UP4)
        for idx in range(up_count):
            if idx < len(upcoming):
                rows.extend(_wrap_centered(upcoming[idx].text, style=up_styles[idx], max_width=wrap_width))
            else:
                rows.append(Text(""))

    elif lyrics.has_plain:
        lines = lyrics.plain_lines
        ratio = max(0.0, min(0.999, song_time / duration)) if duration > 0 else 0.0
        cur_idx = min(len(lines) - 1, int(ratio * len(lines)))

        prev_slice = lines[max(0, cur_idx - prev_count) : cur_idx]
        prev_styles = [_C_UP4, _C_UP3] if prev_count == 2 else [_C_UP3]
        for idx, text in enumerate(prev_slice):
            rows.extend(_wrap_centered(text, style=prev_styles[-len(prev_slice) + idx], max_width=wrap_width))

        if breathing:
            rows.append(Text(""))

        rows.extend(
            _wrap_centered(
                lines[cur_idx],
                style=f"bold {_C_CYAN}",
                max_width=wrap_width,
                prefix="▶  ",
                prefix_style=f"bold {_C_GOLD}",
            )
        )

        if breathing:
            rows.append(Text(""))

        up_styles = (_C_UP1, _C_UP2, _C_UP3, _C_UP4)
        for offset in range(1, up_count + 1):
            if cur_idx + offset < len(lines):
                rows.extend(_wrap_centered(lines[cur_idx + offset], style=up_styles[offset - 1], max_width=wrap_width))
            else:
                rows.append(Text(""))
    else:
        rows.append(Align.center(Text("No matching lyrics found", style=f"bold {_C_GOLD}")))
        rows.append(Text(""))
        rows.append(
            Align.center(
                Text('Pass --query "Song Artist" or place a .lrc file next to the song', style=_C_UP3)
            )
        )

    centered = Align(Group(*rows), align="center", vertical="middle")
    return Panel(
        centered,
        border_style=_C_CYAN,
        box=ROUNDED,
        padding=(1, 3),
        expand=True,
    )


@dataclass(slots=True)
class TrailPoint:
    song_time: float
    midi: float
    color: str


def _judgement_color(cents: float) -> str:
    abs_c = abs(cents)
    if abs_c <= 25.0:
        return _C_GREEN
    if abs_c <= 55.0:
        return _C_GOLD
    return _C_ROSE


def _fold_midi_near(midi: float, center_midi: float) -> float:
    """Fold `midi` by whole octaves so it stays closest to `center_midi`."""
    diff = midi - center_midi
    shifts = round(diff / 12.0)
    return midi - shifts * 12.0


def _compute_highway_center(
    reference: ReferencePitch | None,
    song_time: float,
    trail: deque[TrailPoint] | list[TrailPoint] | None,
    prev_center: float,
) -> float:
    """Smoothly center the vertical note axis around upcoming vocal notes (or live voice in Tuner mode)."""
    vals: list[float] = []
    if reference is not None and reference.times:
        lo = bisect.bisect_left(reference.times, song_time - 0.8)
        hi = bisect.bisect_right(reference.times, song_time + 4.5)
        vals = [reference.midi[i] for i in range(lo, hi) if reference.voiced[i] and reference.midi[i] > 0.0]

    if not vals and trail:
        vals = [pt.midi for pt in list(trail)[-20:] if pt.midi > 0.0]

    if not vals:
        return prev_center

    vals.sort()
    target_center = vals[len(vals) // 2]
    # Gentle smoothing so the vertical axis doesn't jump jarringly every frame
    return prev_center + (target_center - prev_center) * 0.25


def _build_highway_grid(
    *,
    song_time: float,
    reference: ReferencePitch | None,
    trail: deque[TrailPoint] | list[TrailPoint] | None,
    center_midi: float,
    grid_rows: int,
    grid_cols: int,
    past_seconds: float = 1.6,
    future_seconds: float = 4.4,
) -> list[Text]:
    """Render a lightweight scrolling pitch highway grid with vertical notes, target bars, and sung trail."""
    grid_rows = max(5, grid_rows)
    grid_cols = max(24, grid_cols)

    center_int = int(round(center_midi))
    top_midi = center_int + (grid_rows // 2)
    bottom_midi = top_midi - grid_rows + 1

    total_span = past_seconds + future_seconds
    playhead_col = max(4, min(grid_cols - 6, int(round((past_seconds / total_span) * grid_cols))))
    sec_per_col = total_span / float(grid_cols)

    # Initialize clean grid cells: (char, style)
    cells: list[list[tuple[str, str]]] = []
    for r in range(grid_rows):
        midi_val = top_midi - r
        is_c = (midi_val % 12) == 0
        bg_char = "·" if is_c else " "
        bg_style = "#1e293b" if is_c else ""
        row_cells = [(bg_char, bg_style)] * grid_cols
        row_cells[playhead_col] = ("│", "#64748b")
        cells.append(row_cells)

    # 1. Paint scrolling target vocal note bars (████) from right to left
    if reference is not None and reference.times:
        half_col_dt = max(0.06, sec_per_col * 0.85)
        for col in range(grid_cols):
            t_col = song_time + (col - playhead_col) * sec_per_col
            if t_col < 0.0:
                continue
            target_m = reference.target_midi_at(t_col, half_window=half_col_dt)
            if target_m is None:
                continue
            row = top_midi - int(round(target_m))
            if 0 <= row < grid_rows:
                if abs(col - playhead_col) <= 1:
                    cells[row][col] = ("█", f"bold {_C_VIOLET}")
                elif col > playhead_col:
                    cells[row][col] = ("█", f"bold {_C_CYAN}")
                else:
                    cells[row][col] = ("█", "#1e4b6e")

    # 2. Paint live sung pitch trail (color-coded green/yellow/red)
    if trail:
        last_pt: TrailPoint | None = None
        for pt in trail:
            dt = pt.song_time - song_time
            if dt < -past_seconds or dt > 0.15:
                continue
            col = int(round(playhead_col + dt / sec_per_col))
            if not (0 <= col < grid_cols):
                continue
            folded = _fold_midi_near(pt.midi, float(center_int)) if (reference is not None and reference.times) else pt.midi
            raw_row = top_midi - int(round(folded))
            if raw_row < 0:
                glyph = "▲"
                row = 0
            elif raw_row >= grid_rows:
                glyph = "▼"
                row = grid_rows - 1
            else:
                glyph = "━"
                row = raw_row
            cells[row][col] = (glyph, f"bold {pt.color}")
            last_pt = pt

        # Highlight live head dot at playhead when actively singing
        if last_pt is not None and (song_time - last_pt.song_time) <= 0.18:
            folded = _fold_midi_near(last_pt.midi, float(center_int)) if (reference is not None and reference.times) else last_pt.midi
            raw_row = top_midi - int(round(folded))
            if raw_row < 0:
                cells[0][playhead_col] = ("▲", f"bold {last_pt.color}")
            elif raw_row >= grid_rows:
                cells[grid_rows - 1][playhead_col] = ("▼", f"bold {last_pt.color}")
            else:
                cells[raw_row][playhead_col] = ("●", f"bold {last_pt.color}")

    # 3. Assemble Rich Text rows with vertical musical-note axis on the left
    rendered_rows: list[Text] = []
    for r in range(grid_rows):
        midi_val = top_midi - r
        note_lbl = midi_to_note_name(midi_val)
        is_c = (midi_val % 12) == 0
        is_sharp = "#" in note_lbl
        axis_style = f"bold {_C_CYAN}" if is_c else (_C_UP4 if is_sharp else _C_UP2)

        line = Text()
        line.append(f"{note_lbl:>3} ", style=axis_style)
        line.append("│", style=_C_BORDER_DIM)

        # Run-length encode adjacent identical styles for minimal Rich span overhead
        row_cells = cells[r]
        c_idx = 0
        while c_idx < grid_cols:
            ch, st = row_cells[c_idx]
            run_chars = [ch]
            c_idx += 1
            while c_idx < grid_cols and row_cells[c_idx][1] == st:
                run_chars.append(row_cells[c_idx][0])
                c_idx += 1
            line.append("".join(run_chars), style=st)
        rendered_rows.append(line)

    return rendered_rows


def _render_vocal_hud(
    snap: EngineSnapshot,
    lyrics: LyricsData,
    *,
    reference: ReferencePitch | None = None,
    trail: deque[TrailPoint] | list[TrailPoint] | None = None,
    center_midi: float = 60.0,
    has_target: bool = True,
    loading_target: bool = False,
    ref_not_found: bool = False,
    lyrics_offset: float = 0.0,
    show_offset_notice: bool = False,
    recording_notice: str = "",
    term_width: int = 100,
    hud_height: int = 11,
) -> Panel:
    """Scrolling pitch highway analyzer box (~30–35% height) with cue, note grid, and controls."""
    narrow = term_width < 82
    lyric_time = max(0.0, snap.song_time - lyrics_offset)

    # Top bar inside analyzer box: When-to-sing cue | Quick pitch action | Accuracy + Mic
    if snap.reference_mode:
        cue_label = "🎧 Ref Mode (Paused)" if narrow else "🎧 Reference Mode (Scoring Paused)"
        cue_text = Text(cue_label, style=f"bold {_C_VIOLET}")
        is_singing = False
    else:
        cue_text, is_singing = _build_sing_cue(
            lyrics,
            song_time=lyric_time,
            vocal_active=snap.vocal_active,
            has_target=has_target,
            loading_target=loading_target,
            ref_not_found=ref_not_found,
        )

    pitch = snap.latest_pitch
    voiced = bool(snap.mic_active and pitch is not None and pitch.voiced)
    sung_note = pitch.note_name if voiced and pitch is not None else "--"
    target_midi = snap.target_midi if has_target else None
    target_note = midi_to_note_name(target_midi) if target_midi is not None else "--"

    center_status = Text()
    if show_offset_notice:
        center_status.append(f"Lyrics Sync: {lyrics_offset:+.1f}s", style=f"bold {_C_GOLD}")
    elif recording_notice:
        notice_style = f"bold {_C_GREEN}" if recording_notice.startswith("Saved:") else f"bold {_C_GOLD}"
        center_status.append(recording_notice, style=notice_style)
    elif snap.reference_mode:
        if has_target:
            center_status.append("Target ", style=_C_UP3)
            center_status.append(f"{target_note:<3}", style=f"bold {_C_VIOLET}" if target_midi is not None else _C_UP4)
            center_status.append(" · ", style=_C_BORDER_DIM)
        center_status.append("Original Vocals", style=_C_VIOLET)
    elif not snap.mic_active:
        center_status.append("Mic off", style=_C_UP4)
    else:
        if has_target:
            center_status.append("Target ", style=_C_UP3)
            center_status.append(f"{target_note:<3}", style=f"bold {_C_VIOLET}" if target_midi is not None else _C_UP4)
            center_status.append(" · ", style=_C_BORDER_DIM)
        center_status.append("You ", style=_C_UP3)
        center_status.append(f"{sung_note:<3}", style=f"bold {_C_GREEN}" if voiced else _C_UP4)
        if voiced and pitch is not None:
            cents_err = (
                pitch_diff_cents(pitch.midi, target_midi, octave_agnostic=True)
                if (has_target and target_midi is not None)
                else pitch.cents
            )
            center_status.append("  ")
            center_status.append_text(_build_pitch_action(cents_err, voiced=True, compact=narrow))

    right_meta = Text()
    if snap.recording_state == "recording":
        right_meta.append("● REC", style=f"bold {_C_ROSE}")
        right_meta.append("  ", style="")
    elif snap.recording_state == "paused":
        right_meta.append("⏸ REC", style=f"bold {_C_GOLD}")
        right_meta.append("  ", style="")
    if narrow and show_offset_notice:
        right_meta.append(f"Sync:{lyrics_offset:+.1f}s  ", style=f"bold {_C_GOLD}")
    if snap.reference_mode:
        right_meta.append("Accuracy: ", style=_C_UP4)
        right_meta.append("--", style=_C_UP4)
    else:
        right_meta.append("Accuracy: ", style=_C_UP3)
        phrase_str = f"{snap.phrase_accuracy_pct:3.0f}%" if snap.phrase_accuracy_pct is not None else "--"
        right_meta.append(phrase_str, style=f"bold {_C_GOLD}")
    right_meta.append("  ", style="")
    mic_rms = snap.latest_pitch.rms if snap.latest_pitch is not None else 0.0
    right_meta.append_text(_build_mic_meter(mic_rms, snap.mic_active))

    top_row = Table.grid(expand=True, padding=(0, 1))
    top_row.add_column(justify="left", ratio=1, no_wrap=True, overflow="ellipsis")
    if not narrow:
        top_row.add_column(justify="center", no_wrap=True)
    top_row.add_column(justify="right", no_wrap=True)
    if narrow:
        top_row.add_row(cue_text, right_meta)
    else:
        top_row.add_row(cue_text, center_status, right_meta)

    # Scrolling vertical-note pitch highway grid
    grid_rows = max(5, hud_height - 4)
    grid_cols = max(24, term_width - 11)
    highway_lines = _build_highway_grid(
        song_time=snap.song_time,
        reference=reference if has_target else None,
        trail=None if snap.reference_mode else trail,
        center_midi=center_midi,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )

    # Bottom bar inside analyzer box: compact controls
    pause_label = "Pause" if snap.playing else "Resume"
    hints = Text()
    hints.append("[Space]", style=f"bold {_C_CYAN}")
    hints.append(f" {pause_label}  ", style=_C_UP3)
    if snap.has_reference_audio:
        if snap.reference_mode:
            hints.append("[V]", style=f"bold {_C_VIOLET}")
            hints.append(" Karaoke  ", style=_C_VIOLET)
        else:
            hints.append("[V]", style=f"bold {_C_CYAN}")
            hints.append(" Vocals  ", style=_C_UP3)
    if snap.recording_state != "off":
        hints.append("[R]", style=f"bold {_C_ROSE}")
        hints.append(" Stop Rec  ", style=_C_ROSE)
    else:
        hints.append("[R]", style=f"bold {_C_CYAN}")
        hints.append(" Record  ", style=_C_UP3)
    hints.append("[←/→]", style=f"bold {_C_CYAN}")
    hints.append(" Seek  ", style=_C_UP3)
    hints.append("[Q]", style=f"bold {_C_CYAN}")
    hints.append(" Quit", style=_C_UP3)
    if abs(lyrics_offset) >= 0.05 and not show_offset_notice:
        hints.append(f"   ({lyrics_offset:+.1f}s)", style=_C_UP4)
    elif has_target:
        hints.append("   ", style="")
        hints.append("██", style=f"bold {_C_CYAN}")
        hints.append(" Target", style=_C_UP4)
        if not snap.reference_mode:
            hints.append(" ", style="")
            hints.append("●", style=f"bold {_C_GREEN}")
            hints.append(" You", style=_C_UP4)

    if snap.reference_mode:
        border = _C_VIOLET
    elif snap.mic_active and is_singing:
        border = _C_GREEN
    else:
        border = _C_BORDER_DIM
    return Panel(
        Group(top_row, *highway_lines, Align.center(hints)),
        border_style=border,
        box=ROUNDED,
        padding=(0, 2),
        expand=True,
    )


def render_frame(
    snap: EngineSnapshot,
    lyrics: LyricsData,
    song_title: str,
    speed: float = 1.0,
    has_target: bool | None = None,
    loading_target: bool = False,
    ref_not_found: bool = False,
    lyrics_offset: float = 0.0,
    show_offset_notice: bool = False,
    recording_notice: str = "",
    reference: ReferencePitch | None = None,
    trail: deque[TrailPoint] | list[TrailPoint] | None = None,
    center_midi: float = 60.0,
    term_width: int = 100,
    term_height: int = 30,
) -> Layout:
    """Build the full-screen responsive karaoke layout:
    - Top Header (4 rows)
    - Center Lyrics Stage (~55-60% height, driven directly by audio playback clock + sync offset)
    - Bottom Scrolling Pitch Highway (~30-35% height)
    """
    header_h = 4
    hud_h = max(9, min(14, int(round(term_height * 0.34))))
    stage_h = max(7, term_height - header_h - hud_h)
    lyric_time = max(0.0, snap.song_time - lyrics_offset)
    target_mode = (
        (reference is not None and bool(reference.times)) or snap.target_midi is not None
        if has_target is None
        else has_target
    )

    layout = Layout(name="root")
    layout.split_column(
        Layout(
            _render_header(snap, song_title, speed=speed, term_width=term_width),
            name="header",
            size=header_h,
        ),
        Layout(
            _render_lyrics_stage(
                lyrics,
                song_time=lyric_time,
                duration=snap.duration,
                term_width=term_width,
                stage_height=stage_h,
            ),
            name="lyrics",
            ratio=1,
        ),
        Layout(
            _render_vocal_hud(
                snap,
                lyrics,
                reference=reference,
                trail=trail,
                center_midi=center_midi,
                has_target=target_mode,
                loading_target=loading_target,
                ref_not_found=ref_not_found,
                lyrics_offset=lyrics_offset,
                show_offset_notice=show_offset_notice,
                recording_notice=recording_notice,
                term_width=term_width,
                hud_height=hud_h,
            ),
            name="hud",
            size=hud_h,
        ),
    )
    return layout


def print_summary(console: Console, summary: SessionSummary) -> None:
    """Print a sleek end-of-song accuracy summary after playback exits."""
    lines = [
        f"[bold {_C_WHITE}]{summary.song_title}[/]",
        f"[{_C_UP3}]Played[/]  [{_C_UP1}]{_fmt_time(summary.duration_played)} / {_fmt_time(summary.total_duration)}[/]",
        "",
    ]
    if summary.scored_frames > 0:
        bias = summary.avg_cents_offset
        if abs(bias) < 8.0:
            tendency = f"[{_C_GREEN}]Right on pitch[/]"
        elif bias < 0:
            tendency = f"[{_C_GOLD}]Slightly flat ({bias:+.0f} cents)[/]"
        else:
            tendency = f"[{_C_GOLD}]Slightly sharp ({bias:+.0f} cents)[/]"

        mode_note = "vs vocal reference" if summary.has_reference else "tuning stability"
        lines.extend(
            [
                f"[{_C_CYAN}]Grade[/]     [bold {_C_VIOLET}]{summary.grade}[/]   ([bold {_C_GREEN}]{summary.accuracy_pct:.1f}%[/] accuracy · {mode_note})",
                f"[{_C_CYAN}]Pitch[/]     {tendency}",
                f"[{_C_CYAN}]Frames[/]    {summary.hit_frames} / {summary.scored_frames} in-tune ({summary.voiced_frames} voiced)",
            ]
        )
    else:
        lines.append(f"[{_C_UP3}]No vocal pitch samples recorded during this session.[/]")

    if summary.saved_recordings:
        lines.append("")
        for idx, rec_path in enumerate(summary.saved_recordings):
            label = "Recording" if idx == 0 else "         "
            lines.append(f"[{_C_CYAN}]{label}[/] [{_C_GREEN}]{rec_path}[/]")

    console.print()
    console.print(
        Panel(
            "\n".join(lines),
            title=f"[bold {_C_CYAN}]Session Summary[/]",
            border_style=_C_CYAN,
            box=ROUNDED,
            padding=(1, 3),
        )
    )


def run_karaoke_ui(
    engine: AudioEngine,
    lyrics: LyricsData,
    song_title: str,
    speed: float = 1.0,
    has_target: bool | None = None,
    ref_loading: threading.Event | None = None,
    ref_not_found: threading.Event | None = None,
    initial_lyrics_offset: float = 0.0,
    on_offset_change: Callable[[float], None] | None = None,
    console: Console | None = None,
) -> SessionSummary:
    """Run the 16 FPS Rich Live loop until the song ends or the user quits."""
    console = console or Console()
    frame_interval = 1.0 / UI_FPS

    lyrics_offset = round(float(initial_lyrics_offset), 2)
    engine.set_lyrics_offset(lyrics_offset)
    offset_notice_until = 0.0
    last_rec_seq = 0
    rec_notice_text = ""
    rec_notice_until = 0.0

    ref = engine.reference
    target_mode = (ref is not None and bool(ref.times)) if has_target is None else has_target
    init_vals = [m for m, v in zip(ref.midi[:300], ref.voiced[:300]) if v and m > 0.0] if ref else []
    center_midi = sorted(init_vals)[len(init_vals) // 2] if init_vals else 60.0
    had_ref = ref is not None
    trail: deque[TrailPoint] = deque(maxlen=120)

    engine.start(auto_play=True)
    try:
        with _raw_keyboard() as kb_fd:
            size = console.size
            with Live(
                render_frame(
                    engine.snapshot(),
                    lyrics,
                    song_title,
                    speed=speed,
                    has_target=target_mode,
                    loading_target=bool(ref_loading and ref_loading.is_set()),
                    ref_not_found=bool(ref_not_found and ref_not_found.is_set()),
                    lyrics_offset=lyrics_offset,
                    show_offset_notice=False,
                    reference=ref,
                    trail=trail,
                    center_midi=center_midi,
                    term_width=size.width,
                    term_height=size.height,
                ),
                console=console,
                refresh_per_second=UI_FPS,
                screen=True,
                auto_refresh=False,
            ) as live:
                while True:
                    loop_start = time.monotonic()

                    key = _poll_key(kb_fd)
                    if key in ("q", "Q", "\x03"):
                        break
                    elif key == " ":
                        engine.toggle_pause()
                    elif key in ("v", "V"):
                        if engine.has_reference_audio:
                            engine.toggle_reference_mode()
                            trail.clear()
                    elif key in ("r", "R"):
                        engine.toggle_recording()
                    elif key in ("LEFT", "a", "A"):
                        engine.seek_relative(-5.0)
                        trail.clear()
                    elif key in ("RIGHT", "d", "D"):
                        engine.seek_relative(5.0)
                        trail.clear()
                    elif key == "[":
                        lyrics_offset = round(max(-30.0, lyrics_offset - 0.5), 2)
                        engine.set_lyrics_offset(lyrics_offset)
                        offset_notice_until = loop_start + 3.0
                        if on_offset_change is not None:
                            on_offset_change(lyrics_offset)
                    elif key == "]":
                        lyrics_offset = round(min(30.0, lyrics_offset + 0.5), 2)
                        engine.set_lyrics_offset(lyrics_offset)
                        offset_notice_until = loop_start + 3.0
                        if on_offset_change is not None:
                            on_offset_change(lyrics_offset)

                    snap = engine.snapshot()

                    # Hot-pick up background-extracted official vocal reference pitch seamlessly
                    ref = engine.reference
                    if ref is not None and bool(ref.times):
                        target_mode = True
                        if not had_ref:
                            had_ref = True
                            center_midi = _compute_highway_center(ref, snap.song_time, trail, center_midi)
                    elif has_target is None:
                        target_mode = False

                    # Append latest voiced pitch point to scrolling trail (paused in Reference Mode)
                    if not snap.reference_mode and snap.mic_active and snap.latest_pitch is not None and snap.latest_pitch.voiced:
                        lp = snap.latest_pitch
                        if not trail or abs(lp.song_time - trail[-1].song_time) > 0.02:
                            cents_err = (
                                pitch_diff_cents(lp.midi, snap.target_midi, octave_agnostic=True)
                                if (target_mode and snap.target_midi is not None)
                                else lp.cents
                            )
                            trail.append(
                                TrailPoint(
                                    song_time=snap.song_time,
                                    midi=lp.midi,
                                    color=_judgement_color(cents_err),
                                )
                            )
                    # Prune old trail points outside visible scrollback
                    while trail and (snap.song_time - trail[0].song_time > 2.2 or trail[0].song_time > snap.song_time + 0.5):
                        trail.popleft()

                    center_midi = _compute_highway_center(ref, snap.song_time, trail, center_midi)

                    rec_seq, rec_msg = engine.recording_notice()
                    if rec_seq != last_rec_seq:
                        last_rec_seq = rec_seq
                        rec_notice_text = rec_msg
                        rec_notice_until = loop_start + 4.0

                    cur_size = console.size
                    live.update(
                        render_frame(
                            snap,
                            lyrics,
                            song_title,
                            speed=speed,
                            has_target=target_mode,
                            loading_target=bool(ref_loading and ref_loading.is_set()),
                            ref_not_found=bool(ref_not_found and ref_not_found.is_set()),
                            lyrics_offset=lyrics_offset,
                            show_offset_notice=(loop_start < offset_notice_until),
                            recording_notice=(rec_notice_text if loop_start < rec_notice_until else ""),
                            reference=ref,
                            trail=trail,
                            center_midi=center_midi,
                            term_width=cur_size.width,
                            term_height=cur_size.height,
                        ),
                        refresh=True,
                    )

                    if snap.finished:
                        time.sleep(0.5)
                        break

                    elapsed = time.monotonic() - loop_start
                    remaining = frame_interval - elapsed
                    if remaining > 0.0:
                        time.sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()

    if engine.recording_armed or engine.recording_notice()[0] > 0:
        with console.status("[bold cyan]Mixing & saving recording...[/]"):
            engine.finalize_recordings()

    summary = engine.build_summary()
    print_summary(console, summary)
    return summary
