"""Lenient, musical hybrid pitch accuracy scoring engine.

Combines five musical heuristics so natural singers are rewarded fairly:
1. Auto-key / range shift: dynamic median semitone transposition clamped to ±12 semitones
   over a rolling ~6.5-second window of voiced frames.
2. Time-forgiving window (±250ms): matches each sung frame against the closest shifted
   reference vocal pitch within [t - 0.25s, t + 0.25s].
3. 50% range-adapted pitch closeness (<=50c -> 100%, smooth Gaussian width 130c).
4. 50% melodic contour match (~200ms delta_sung vs delta_target, <=50c -> 100%, width 140c;
   falls back to pitch_score when no voiced frame exists ~200ms earlier).
5. Trimmed mean (drop bottom 20% of frame scores) over both the live rolling ~5s window
   and the full end-of-song session summary.
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from karaoke_tui.models import LivePitch, ReferencePitch, hz_to_midi


def pitch_closeness_score(diff_cents: float) -> float:
    """Generous continuous pitch closeness curve in [0.0, 100.0].

    - <= 50 cents: 100.0
    - > 50 cents:  100.0 * exp(-((diff_cents - 50.0) / 130.0) ** 2)
    """
    d = abs(float(diff_cents))
    if d <= 50.0:
        return 100.0
    return 100.0 * math.exp(-((d - 50.0) / 130.0) ** 2)


def contour_match_score(contour_err_cents: float) -> float:
    """Smooth melodic contour-match curve in [0.0, 100.0].

    - <= 50 cents: 100.0
    - > 50 cents:  100.0 * exp(-((contour_err_cents - 50.0) / 140.0) ** 2)
    """
    d = abs(float(contour_err_cents))
    if d <= 50.0:
        return 100.0
    return 100.0 * math.exp(-((d - 50.0) / 140.0) ** 2)


def trimmed_mean(scores: Sequence[float], drop_bottom_fraction: float = 0.20) -> float:
    """Sort scores ascending, drop the lowest `drop_bottom_fraction` (20%), average the rest."""
    n = len(scores)
    if n == 0:
        return 0.0
    ordered = sorted(scores)
    drop = min(n - 1, int(n * max(0.0, min(0.5, float(drop_bottom_fraction)))))
    kept = ordered[drop:]
    return sum(kept) / len(kept)


def _reference_points_in_window(
    reference: ReferencePitch,
    song_time: float,
    half_window_s: float = 0.25,
) -> list[tuple[float, float]]:
    """Return all valid `(time, midi)` reference vocal points within `[t - w, t + w]`."""
    if not reference.times:
        return []
    lo = bisect.bisect_left(reference.times, song_time - half_window_s)
    hi = bisect.bisect_right(reference.times, song_time + half_window_s)
    return [
        (reference.times[i], reference.midi[i])
        for i in range(lo, hi)
        if reference.voiced[i] and reference.midi[i] > 0.0
    ]


def _local_reference_midi(
    ref_points: Sequence[tuple[float, float]],
    song_time: float,
    tight_window_s: float = 0.08,
) -> float:
    """Return the local instantaneous reference MIDI around `song_time` from non-empty `ref_points`."""
    near = [m for t, m in ref_points if abs(t - song_time) <= tight_window_s]
    if near:
        return float(median(near))
    return min(ref_points, key=lambda pt: abs(pt[0] - song_time))[1]


@dataclass(slots=True)
class FrameScoreResult:
    song_time: float
    frame_score: float
    pitch_score: float
    contour_score: float
    signed_cents_error: float
    offset_semitones: float
    used_contour: bool


class HybridPitchScorer:
    """Stateful hybrid pitch accuracy engine (auto-key shift + ±250ms window + contour + 20% trim)."""

    def __init__(
        self,
        *,
        offset_window_s: float = 6.5,
        max_offset_semitones: float = 12.0,
        time_window_s: float = 0.25,
        contour_step_s: float = 0.20,
        phrase_window_s: float = 5.0,
        trim_bottom_fraction: float = 0.20,
    ) -> None:
        self.offset_window_s = max(2.0, float(offset_window_s))
        self.max_offset_semitones = max(0.0, float(max_offset_semitones))
        self.time_window_s = max(0.05, float(time_window_s))
        self.contour_step_s = max(0.05, float(contour_step_s))
        self.phrase_window_s = max(2.0, float(phrase_window_s))
        self.trim_bottom_fraction = max(0.0, min(0.45, float(trim_bottom_fraction)))

        # Rolling histories (all keyed by song_time)
        self._offset_history: deque[tuple[float, float]] = deque()
        self._contour_history: deque[tuple[float, float, float]] = deque()
        self._phrase_scores: deque[tuple[float, float]] = deque()

        # Full-session accumulation
        self._all_scores: list[float] = []
        self._cents_errors: list[float] = []
        self._scored_frames = 0
        self._hit_frames = 0
        self._voiced_frames = 0
        self._last_phrase_acc: float | None = None
        self._current_offset_semitones = 0.0

    @property
    def scored_frames(self) -> int:
        return self._scored_frames

    @property
    def hit_frames(self) -> int:
        return self._hit_frames

    @property
    def voiced_frames(self) -> int:
        return self._voiced_frames

    @property
    def current_offset_semitones(self) -> float:
        return self._current_offset_semitones

    @property
    def cents_errors(self) -> list[float]:
        return list(self._cents_errors)

    def reset_rolling(self) -> None:
        """Clear short-term rolling windows on seek (keeps cumulative session stats and held HUD score)."""
        self._offset_history.clear()
        self._contour_history.clear()
        self._phrase_scores.clear()

    def reset_contour_step(self) -> None:
        """Clear contour step buffer when resuming Karaoke Mode after Reference Mode."""
        self._contour_history.clear()

    def _prune_window(self, buf: deque, song_time: float, span_s: float) -> None:
        while buf and (buf[0][0] > song_time + 0.5 or (song_time - buf[0][0]) > span_s):
            buf.popleft()

    def evaluate_frame(
        self,
        sample: LivePitch,
        song_time: float,
        *,
        reference: ReferencePitch | None,
        playing: bool,
        reference_mode: bool,
        vocal_active: bool,
        rms_threshold: float,
        min_confidence: float,
    ) -> FrameScoreResult | None:
        """Evaluate one live mic frame; returns None when gated out (Reference Mode, rest, or noise)."""
        if reference_mode or not playing:
            return None

        # Prune rolling windows cleanly as time advances
        self._prune_window(self._phrase_scores, song_time, self.phrase_window_s)
        self._prune_window(self._offset_history, song_time, self.offset_window_s)
        self._prune_window(self._contour_history, song_time, 1.0)

        # Voice / noise gate
        if not (
            sample.voiced
            and sample.rms >= rms_threshold
            and sample.confidence >= min_confidence
        ):
            return None

        sung_midi = hz_to_midi(sample.freq_hz) if sample.freq_hz > 0.0 else sample.midi
        if sung_midi <= 0.0:
            return None

        has_ref_track = reference is not None and bool(reference.times)
        if has_ref_track:
            assert reference is not None
            ref_points = _reference_points_in_window(reference, song_time, self.time_window_s)
            if not ref_points:
                # No reference vocal pitch nearby (instrumental / rest) -> skip & hold last accuracy
                return None

            raw_target_midi = _local_reference_midi(ref_points, song_time)

            # 1. Auto-Key / Range Shift: rolling median semitone offset clamped to ±12 semitones
            self._offset_history.append((song_time, sung_midi - raw_target_midi))
            raw_offset = float(median(d for _, d in self._offset_history))
            offset = max(-self.max_offset_semitones, min(self.max_offset_semitones, raw_offset))
            self._current_offset_semitones = offset

            # 2. Time-Forgiving Window (±250ms): pick shifted reference pitch closest to sung_midi
            best_adapted = min(
                (ref_m + offset for _, ref_m in ref_points),
                key=lambda adapted: abs(sung_midi - adapted),
            )

            # 3. 50% Range-Adapted Pitch Closeness
            signed_cents = (sung_midi - best_adapted) * 100.0
            diff_cents = abs(signed_cents)
            p_score = pitch_closeness_score(diff_cents)

            # 4. 50% Melodic Contour / Pattern Match (~200ms step)
            min_dt = max(0.08, self.contour_step_s * 0.60)
            max_dt = self.contour_step_s * 1.75
            prev_candidates = [
                entry for entry in self._contour_history if min_dt <= (song_time - entry[0]) <= max_dt
            ]
            if prev_candidates:
                prev_t, prev_sung, prev_target = min(
                    prev_candidates,
                    key=lambda entry: abs((song_time - entry[0]) - self.contour_step_s),
                )
                delta_sung = sung_midi - prev_sung
                delta_target = raw_target_midi - prev_target
                if abs(delta_target) < 0.25 and abs(delta_sung) < 0.25:
                    # Stationary hold with no melodic movement in this 200ms step -> fall back to pitch_score
                    # so holding a wrong monotone note does not earn a free 100% contour match.
                    c_score = p_score
                    used_contour = False
                else:
                    contour_err_cents = abs(delta_sung - delta_target) * 100.0
                    c_score = contour_match_score(contour_err_cents)
                    used_contour = True
            else:
                c_score = p_score
                used_contour = False

            self._contour_history.append((song_time, sung_midi, raw_target_midi))
            frame_score = 0.5 * p_score + 0.5 * c_score
        else:
            # Tuner Mode fallback when no reference vocal contour exists at all
            if not vocal_active:
                return None
            signed_cents = sample.cents
            diff_cents = abs(signed_cents)
            p_score = pitch_closeness_score(diff_cents)
            c_score = p_score
            frame_score = p_score
            offset = 0.0
            used_contour = False

        # 5. Record for trimmed-mean rolling HUD & end-of-song session summary
        self._voiced_frames += 1
        self._scored_frames += 1
        if diff_cents <= 50.0:
            self._hit_frames += 1

        self._cents_errors.append(signed_cents)
        self._all_scores.append(frame_score)
        self._phrase_scores.append((song_time, frame_score))
        self._last_phrase_acc = trimmed_mean(
            [s for _, s in self._phrase_scores],
            drop_bottom_fraction=self.trim_bottom_fraction,
        )

        return FrameScoreResult(
            song_time=song_time,
            frame_score=frame_score,
            pitch_score=p_score,
            contour_score=c_score,
            signed_cents_error=signed_cents,
            offset_semitones=offset,
            used_contour=used_contour,
        )

    def phrase_accuracy(self, song_time: float | None = None) -> float | None:
        """Return rolling ~5s trimmed-mean accuracy, holding the last score across rests/breaks."""
        if self._phrase_scores:
            if song_time is not None:
                active = [
                    s
                    for t, s in self._phrase_scores
                    if t <= song_time + 0.5 and (song_time - t) <= self.phrase_window_s
                ]
                if active:
                    return trimmed_mean(active, drop_bottom_fraction=self.trim_bottom_fraction)
                return self._last_phrase_acc
            return trimmed_mean(
                [s for _, s in self._phrase_scores],
                drop_bottom_fraction=self.trim_bottom_fraction,
            )
        return self._last_phrase_acc

    def session_accuracy(self) -> float:
        """Return full-session trimmed-mean accuracy (drop lowest 20%, average remaining 80%)."""
        if not self._all_scores:
            return 0.0
        return trimmed_mean(self._all_scores, drop_bottom_fraction=self.trim_bottom_fraction)
