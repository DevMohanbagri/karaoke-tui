"""Lightweight data models and musical pitch helpers for karaoke-tui."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def hz_to_midi(freq_hz: float) -> float:
    """Convert frequency in Hz to continuous MIDI note number (A4 = 440 Hz = 69)."""
    if freq_hz <= 0.0:
        return 0.0
    return 69.0 + 12.0 * math.log2(freq_hz / 440.0)


def midi_to_hz(midi: float) -> float:
    """Convert MIDI note number to frequency in Hz."""
    if midi <= 0.0:
        return 0.0
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def midi_to_note_name(midi: float) -> str:
    """Return nearest musical note name like 'C#4' for a MIDI number."""
    if midi <= 0.0 or math.isnan(midi):
        return "--"
    nearest = int(round(midi))
    octave = (nearest // 12) - 1
    return f"{NOTE_NAMES[nearest % 12]}{octave}"


def midi_to_note_and_cents(midi: float) -> tuple[str, float]:
    """Return nearest musical note name and cents deviation in [-50, +50]."""
    if midi <= 0.0 or math.isnan(midi):
        return "--", 0.0
    nearest = round(midi)
    cents = (midi - nearest) * 100.0
    return midi_to_note_name(nearest), cents


def pitch_diff_cents(sung_midi: float, target_midi: float, octave_agnostic: bool = True) -> float:
    """Return signed cents difference (sung - target), optionally folding octaves."""
    diff_semi = sung_midi - target_midi
    if octave_agnostic:
        diff_semi = ((diff_semi + 6.0) % 12.0) - 6.0
    return diff_semi * 100.0


def relative_cents_distance_hz(sung_hz: float, target_hz: float) -> float:
    """Return octave-folded absolute cents distance between two frequencies in Hz."""
    if sung_hz <= 0.0 or target_hz <= 0.0:
        return 600.0
    raw_cents = 1200.0 * math.log2(sung_hz / target_hz)
    return abs(((raw_cents + 600.0) % 1200.0) - 600.0)


def gaussian_pitch_score(diff_cents: float) -> float:
    """Smooth relative pitch accuracy score in [0.0, 100.0] using Gaussian decay.

    - <= 25 cents: 100.0 (in-tune deadzone)
    - > 25 cents:  100.0 * exp(-((diff_cents - 25.0) / 105.0) ** 2)
    - < 5.0:       clamped to 0.0
    """
    d = abs(float(diff_cents))
    if d <= 25.0:
        return 100.0
    score = 100.0 * math.exp(-((d - 25.0) / 105.0) ** 2)
    return 0.0 if score < 5.0 else score


@dataclass(slots=True)
class LyricLine:
    time: float
    text: str
    end_time: float | None = None

    def scaled(self, speed: float) -> LyricLine:
        factor = 1.0 / speed
        return LyricLine(
            time=self.time * factor,
            text=self.text,
            end_time=None if self.end_time is None else self.end_time * factor,
        )


@dataclass
class LyricsData:
    lines: list[LyricLine] = field(default_factory=list)
    plain_lines: list[str] = field(default_factory=list)
    source: str = "none"
    path: Path | None = None

    @property
    def has_synced(self) -> bool:
        return bool(self.lines)

    @property
    def has_plain(self) -> bool:
        return bool(self.plain_lines)

    def scaled(self, speed: float) -> LyricsData:
        if abs(speed - 1.0) < 1e-4 or not self.lines:
            return self
        return LyricsData(
            lines=[line.scaled(speed) for line in self.lines],
            plain_lines=list(self.plain_lines),
            source=self.source,
            path=self.path,
        )


@dataclass(slots=True)
class LivePitch:
    song_time: float
    freq_hz: float
    midi: float
    note_name: str
    cents: float
    voiced: bool
    rms: float
    confidence: float = 0.0


@dataclass
class ReferencePitch:
    duration: float
    times: list[float]
    midi: list[float]
    voiced: list[bool]

    def target_midi_at(self, song_time: float, half_window: float = 0.25) -> float | None:
        """Return smoothed reference vocal MIDI note at `song_time`, or None during rests.

        Uses a small local median window (±0.25s) so brief consonants and frame-level
        pitch tracker dropouts do not cause the target note to flicker off mid-phrase.
        """
        if not self.times:
            return None
        lo = bisect.bisect_left(self.times, song_time - half_window)
        hi = bisect.bisect_right(self.times, song_time + half_window)
        if lo >= hi:
            return None

        vals = [self.midi[i] for i in range(lo, hi) if self.voiced[i] and self.midi[i] > 0.0]
        if not vals:
            return None
        vals.sort()
        mid = len(vals) // 2
        if len(vals) % 2 == 1:
            return vals[mid]
        return 0.5 * (vals[mid - 1] + vals[mid])

    def closest_cents_error(
        self,
        sung_midi: float,
        song_time: float,
        *,
        sung_hz: float = 0.0,
        lookback_s: float = 0.35,
        lookahead_s: float = 0.20,
        octave_agnostic: bool = True,
    ) -> tuple[float, float] | None:
        """Return `(signed_cents, abs_folded_hz_cents)` against the nearest voiced target note."""
        if not self.times:
            return None
        lo = bisect.bisect_left(self.times, song_time - lookback_s)
        hi = bisect.bisect_right(self.times, song_time + lookahead_s)
        best: tuple[float, float] | None = None
        eff_sung_hz = sung_hz if sung_hz > 0.0 else midi_to_hz(sung_midi)
        for i in range(lo, hi):
            if self.voiced[i] and self.midi[i] > 0.0:
                target_hz = midi_to_hz(self.midi[i])
                abs_c = relative_cents_distance_hz(eff_sung_hz, target_hz)
                signed_c = pitch_diff_cents(sung_midi, self.midi[i], octave_agnostic=octave_agnostic)
                if best is None or abs_c < best[1]:
                    best = (signed_c, abs_c)
        return best

    def scaled(self, speed: float) -> ReferencePitch:
        if abs(speed - 1.0) < 1e-4:
            return self
        factor = 1.0 / speed
        return ReferencePitch(
            duration=self.duration * factor,
            times=[t * factor for t in self.times],
            midi=list(self.midi),
            voiced=list(self.voiced),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration": self.duration,
            "times": self.times,
            "midi": self.midi,
            "voiced": self.voiced,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReferencePitch:
        return cls(
            duration=float(data.get("duration", 0.0)),
            times=[float(x) for x in data.get("times", [])],
            midi=[float(x) for x in data.get("midi", [])],
            voiced=[bool(x) for x in data.get("voiced", [])],
        )


@dataclass
class SongAssets:
    song_id: str
    title: str
    artist: str
    source_path: Path
    backing_path: Path
    vocals_path: Path | None
    cache_dir: Path
    duration: float = 0.0


@dataclass
class SessionSummary:
    song_title: str
    duration_played: float
    total_duration: float
    scored_frames: int
    hit_frames: int
    voiced_frames: int
    accuracy_pct: float
    avg_cents_offset: float
    grade: str
    has_reference: bool
    saved_recordings: list[Path] = field(default_factory=list)
