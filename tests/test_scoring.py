"""Unit tests and musical scenario simulations for the hybrid pitch accuracy engine."""

from __future__ import annotations

import math
import random

from karaoke_tui.audio.scoring import (
    HybridPitchScorer,
    contour_match_score,
    pitch_closeness_score,
    trimmed_mean,
)
from karaoke_tui.models import LivePitch, ReferencePitch, midi_to_hz


def _build_expressive_melody_ref(duration: float = 10.0, step: float = 0.05) -> ReferencePitch:
    """Build a realistic expressive vocal melody contour (varying across an octave, with vibrato/glides)."""
    # Melodic phrase cycling across wide intervals every ~0.35s (C4..C5)
    segments = [
        (0.0, 0.35, 60.0),
        (0.35, 0.70, 64.0),
        (0.70, 1.05, 67.0),
        (1.05, 1.40, 71.0),
        (1.40, 1.75, 69.0),
        (1.75, 2.10, 62.0),
        (2.10, 2.45, 65.0),
        (2.45, 2.80, 72.0),
        (2.80, 3.15, 67.0),
        (3.15, 3.50, 60.0),
        (3.50, 3.85, 64.0),
        (3.85, 4.20, 69.0),
        (4.20, 4.55, 62.0),
        (4.55, 4.90, 67.0),
        (4.90, 5.25, 71.0),
        (5.25, 5.60, 65.0),
        (5.60, 5.95, 60.0),
        (5.95, 6.30, 69.0),
        (6.30, 6.65, 64.0),
        (6.65, 7.00, 72.0),
        (7.00, 7.35, 67.0),
        (7.35, 7.70, 62.0),
        (7.70, 8.05, 65.0),
        (8.05, 8.40, 71.0),
        (8.40, 8.75, 64.0),
        (8.75, 9.10, 60.0),
        (9.10, 9.50, 67.0),
        (9.50, 10.0, 62.0),
    ]

    def note_at(t: float) -> float:
        for a, b, m in segments:
            if a <= t < b:
                return m
        return 62.0

    times: list[float] = []
    midis: list[float] = []
    voiced: list[bool] = []
    t = 0.0
    while t <= duration + 1e-6:
        times.append(round(t, 3))
        midis.append(note_at(t))
        voiced.append(True)
        t += step
    return ReferencePitch(duration=duration, times=times, midi=midis, voiced=voiced)


def _simulate_singing(
    ref: ReferencePitch,
    sung_midi_fn,
    *,
    dt: float = 0.055,
    start_t: float = 0.05,
    end_t: float = 9.9,
) -> HybridPitchScorer:
    scorer = HybridPitchScorer()
    t = start_t
    while t <= end_t:
        sm = sung_midi_fn(t)
        if sm is not None and sm > 0.0:
            hz = midi_to_hz(sm)
            sample = LivePitch(
                song_time=t,
                freq_hz=hz,
                midi=sm,
                note_name="A4",
                cents=0.0,
                voiced=True,
                rms=0.05,
                confidence=0.92,
            )
            scorer.evaluate_frame(
                sample,
                t,
                reference=ref,
                playing=True,
                reference_mode=False,
                vocal_active=True,
                rms_threshold=0.008,
                min_confidence=0.62,
            )
        t += dt
    return scorer


def test_hybrid_scoring_primitives() -> None:
    # 1. Pitch closeness curve: <=50c -> 100%, width=130c
    assert pitch_closeness_score(0.0) == 100.0
    assert pitch_closeness_score(50.0) == 100.0
    assert abs(pitch_closeness_score(100.0) - 100.0 * math.exp(-((50.0 / 130.0) ** 2))) < 1e-6
    assert abs(pitch_closeness_score(180.0) - 100.0 * math.exp(-1.0)) < 1e-6

    # 2. Contour match curve: <=50c -> 100%, width=140c
    assert contour_match_score(0.0) == 100.0
    assert contour_match_score(50.0) == 100.0
    assert abs(contour_match_score(190.0) - 100.0 * math.exp(-1.0)) < 1e-6

    # 3. Trimmed mean drops lowest 20% and averages top 80%
    vals = [0.0, 10.0, 80.0, 90.0, 100.0, 95.0, 85.0, 92.0, 88.0, 90.0]  # 10 items -> drop 2 lowest (0, 10)
    expected = sum([80.0, 85.0, 88.0, 90.0, 90.0, 92.0, 95.0, 100.0]) / 8.0
    assert abs(trimmed_mean(vals, 0.20) - expected) < 1e-9
    assert trimmed_mean([], 0.20) == 0.0
    assert trimmed_mean([77.0], 0.20) == 77.0


def test_time_forgiving_window_forgives_200ms_latency() -> None:
    # Reference jumps from C4 (60) to G4 (67) at t=1.00s
    times = [round(i * 0.05, 2) for i in range(60)]
    midis = [60.0 if t < 1.0 else 67.0 for t in times]
    ref = ReferencePitch(duration=3.0, times=times, midi=midis, voiced=[True] * len(times))
    scorer = HybridPitchScorer()

    # Prime offset at 0.0 on C4 before the jump
    for t in (0.40, 0.60, 0.80):
        scorer.evaluate_frame(
            LivePitch(t, midi_to_hz(60.0), 60.0, "C4", 0.0, True, 0.05, 0.95),
            t,
            reference=ref,
            playing=True,
            reference_mode=False,
            vocal_active=True,
            rms_threshold=0.008,
            min_confidence=0.62,
        )

    # Singer still finishes C4 at t=1.18s (180ms late into G4) -> ±250ms window finds C4 at t=0.95s!
    res = scorer.evaluate_frame(
        LivePitch(1.18, midi_to_hz(60.0), 60.0, "C4", 0.0, True, 0.05, 0.95),
        1.18,
        reference=ref,
        playing=True,
        reference_mode=False,
        vocal_active=True,
        rms_threshold=0.008,
        min_confidence=0.62,
    )
    assert res is not None
    assert res.pitch_score == 100.0


def test_contour_fallback_when_no_prior_voiced_frame() -> None:
    times = [round(i * 0.05, 2) for i in range(40)]
    midis = [64.0 for _ in times]
    ref = ReferencePitch(duration=2.0, times=times, midi=midis, voiced=[True] * len(times))
    scorer = HybridPitchScorer()

    # Very first voiced frame has no frame ~200ms earlier -> contour falls back to pitch_score
    res = scorer.evaluate_frame(
        LivePitch(0.5, midi_to_hz(64.0), 64.0, "E4", 0.0, True, 0.05, 0.95),
        0.5,
        reference=ref,
        playing=True,
        reference_mode=False,
        vocal_active=True,
        rms_threshold=0.008,
        min_confidence=0.62,
    )
    assert res is not None
    assert res.used_contour is False
    assert res.contour_score == res.pitch_score == 100.0


def test_offset_clamped_to_12_semitones() -> None:
    times = [round(i * 0.05, 2) for i in range(40)]
    midis = [72.0 for _ in times]  # C5
    ref = ReferencePitch(duration=2.0, times=times, midi=midis, voiced=[True] * len(times))
    scorer = HybridPitchScorer(max_offset_semitones=12.0)

    # Sing 18 semitones below C5 -> offset must clamp to -12.0
    res = scorer.evaluate_frame(
        LivePitch(0.5, midi_to_hz(54.0), 54.0, "F#3", 0.0, True, 0.05, 0.95),
        0.5,
        reference=ref,
        playing=True,
        reference_mode=False,
        vocal_active=True,
        rms_threshold=0.008,
        min_confidence=0.62,
    )
    assert res is not None
    assert res.offset_semitones == -12.0


def test_three_musical_singing_scenarios() -> None:
    ref = _build_expressive_melody_ref(duration=10.0)

    def ref_at(t: float) -> float:
        idx = min(len(ref.times) - 1, max(0, int(round(t / 0.05))))
        return ref.midi[idx]

    # Scenario 1: Singing in tune (0–40 cents off) -> ~95–100%
    rng1 = random.Random(101)
    s_intune = _simulate_singing(ref, lambda t: ref_at(t) + rng1.uniform(-0.40, 0.40))
    acc_intune = s_intune.session_accuracy()
    assert 95.0 <= acc_intune <= 100.0, f"Expected 95-100% for in-tune, got {acc_intune:.2f}%"

    # Scenario 2: Singing the same melody 4 semitones lower -> ~85–100%
    rng2 = random.Random(202)
    s_shifted = _simulate_singing(ref, lambda t: ref_at(t) - 4.0 + rng2.uniform(-0.35, 0.35))
    acc_shifted = s_shifted.session_accuracy()
    assert 85.0 <= acc_shifted <= 100.0, f"Expected 85-100% for -4 semitones, got {acc_shifted:.2f}%"
    assert abs(s_shifted.current_offset_semitones - (-4.0)) < 0.5

    # Scenario 3: Singing completely monotone / off-key -> ~25–50%
    rng3 = random.Random(303)
    s_monotone = _simulate_singing(ref, lambda _t: 64.0 + rng3.uniform(-0.10, 0.10))
    acc_monotone = s_monotone.session_accuracy()
    assert 25.0 <= acc_monotone <= 55.0, f"Expected ~25-50% for monotone, got {acc_monotone:.2f}%"

    rng4 = random.Random(404)
    s_offkey = _simulate_singing(ref, lambda _t: 60.0 + rng4.uniform(-4.0, 10.0))
    acc_offkey = s_offkey.session_accuracy()
    assert 20.0 <= acc_offkey <= 50.0, f"Expected ~25-50% for off-key, got {acc_offkey:.2f}%"
