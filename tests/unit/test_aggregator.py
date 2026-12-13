"""Unit tests for the FocusMeter multimodal sliding-window aggregator."""

from __future__ import annotations

import pytest

from focus_meter.config import AggregatorConfig, FocusMeterConfig
from focus_meter.pipeline.aggregator import FocusMeter
from focus_meter.schemas import ModalityResult


class FakeClock:
    """Deterministic clock for testing sliding-window expiration."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _make_meter(
    clock: FakeClock,
    window_seconds: float = 30.0,
    visual_weight: float = 0.5,
    audio_weight: float = 0.5,
) -> FocusMeter:
    config = FocusMeterConfig(
        aggregator=AggregatorConfig(
            window_seconds=window_seconds,
            visual_weight=visual_weight,
            audio_weight=audio_weight,
        )
    )
    return FocusMeter(config=config, clock=clock)


def test_empty_state_returns_none_scores() -> None:
    clock = FakeClock()
    meter = _make_meter(clock)

    snapshot = meter.get_focus()
    assert snapshot.focus_score is None
    assert snapshot.visual_score is None
    assert snapshot.audio_score is None
    assert snapshot.visual_samples == 0
    assert snapshot.audio_samples == 0
    assert snapshot.latest_visual is None
    assert snapshot.latest_audio is None


def test_visual_only_dynamic_reweighting() -> None:
    clock = FakeClock()
    meter = _make_meter(clock, visual_weight=0.5, audio_weight=0.5)

    meter.add_visual_result(ModalityResult(modality="visual", score=0.8, timestamp=clock()))
    meter.add_visual_result(ModalityResult(modality="visual", score=0.6, timestamp=clock()))

    snapshot = meter.get_focus()
    assert snapshot.visual_score == pytest.approx(0.7)
    assert snapshot.audio_score is None
    # With no audio samples, visual should receive 100% of the active weight.
    assert snapshot.focus_score == pytest.approx(0.7)
    assert snapshot.visual_samples == 2
    assert snapshot.audio_samples == 0


def test_audio_only_dynamic_reweighting() -> None:
    clock = FakeClock()
    meter = _make_meter(clock, visual_weight=0.5, audio_weight=0.5)

    meter.add_audio_result(ModalityResult(modality="audio", score=0.9, timestamp=clock()))
    meter.add_audio_result(ModalityResult(modality="audio", score=0.5, timestamp=clock()))

    snapshot = meter.get_focus()
    assert snapshot.visual_score is None
    assert snapshot.audio_score == pytest.approx(0.7)
    # Regression test: legacy FocusMeter averaged audio twice instead of re-weighting.
    assert snapshot.focus_score == pytest.approx(0.7)
    assert snapshot.visual_samples == 0
    assert snapshot.audio_samples == 2


def test_both_modalities_default_and_custom_weights() -> None:
    clock = FakeClock()
    equal_meter = _make_meter(clock, visual_weight=0.5, audio_weight=0.5)
    equal_meter.add_visual_result(ModalityResult(modality="visual", score=0.8, timestamp=clock()))
    equal_meter.add_audio_result(ModalityResult(modality="audio", score=0.4, timestamp=clock()))

    equal_snap = equal_meter.get_focus()
    assert equal_snap.visual_score == pytest.approx(0.8)
    assert equal_snap.audio_score == pytest.approx(0.4)
    assert equal_snap.focus_score == pytest.approx(0.6)

    custom_meter = _make_meter(clock, visual_weight=0.75, audio_weight=0.25)
    custom_meter.add_visual_result(ModalityResult(modality="visual", score=0.8, timestamp=clock()))
    custom_meter.add_audio_result(ModalityResult(modality="audio", score=0.4, timestamp=clock()))

    custom_snap = custom_meter.get_focus()
    assert custom_snap.focus_score == pytest.approx(0.75 * 0.8 + 0.25 * 0.4)


def test_sliding_window_prunes_stale_samples() -> None:
    clock = FakeClock(start=100.0)
    meter = _make_meter(clock, window_seconds=10.0)

    meter.add_visual_result(ModalityResult(modality="visual", score=0.2, timestamp=clock()))
    meter.add_audio_result(ModalityResult(modality="audio", score=0.4, timestamp=clock()))

    clock.advance(6.0)
    meter.add_visual_result(ModalityResult(modality="visual", score=0.8, timestamp=clock()))

    # At t=111, the t=100 samples are older than window_seconds=10 and must be pruned.
    clock.advance(5.0)
    snapshot = meter.get_focus()
    assert snapshot.visual_samples == 1
    assert snapshot.audio_samples == 0
    assert snapshot.visual_score == pytest.approx(0.8)
    assert snapshot.audio_score is None
    assert snapshot.focus_score == pytest.approx(0.8)


def test_none_scored_results_do_not_pollute_averages() -> None:
    clock = FakeClock()
    meter = _make_meter(clock)

    meter.add_visual_result(ModalityResult(modality="visual", score=None, timestamp=clock()))
    empty_snap = meter.get_focus()
    assert empty_snap.visual_score is None
    assert empty_snap.focus_score is None

    meter.add_visual_result(ModalityResult(modality="visual", score=0.9, timestamp=clock()))
    meter.add_visual_result(ModalityResult(modality="visual", score=None, timestamp=clock()))

    snap = meter.get_focus()
    assert snap.visual_score == pytest.approx(0.9)
    assert snap.focus_score == pytest.approx(0.9)


def test_reset_clears_all_windows() -> None:
    clock = FakeClock()
    meter = _make_meter(clock)

    meter.add_visual_result(ModalityResult(modality="visual", score=0.9, timestamp=clock()))
    meter.add_audio_result(ModalityResult(modality="audio", score=0.8, timestamp=clock()))
    assert meter.get_focus().focus_score is not None

    meter.reset()
    snap = meter.get_focus()
    assert snap.focus_score is None
    assert snap.visual_score is None
    assert snap.audio_score is None
    assert snap.visual_samples == 0
    assert snap.audio_samples == 0
    assert snap.latest_visual is None
    assert snap.latest_audio is None


def test_out_of_order_timestamps_track_latest_and_prune_expired() -> None:
    clock = FakeClock(start=200.0)
    meter = _make_meter(clock, window_seconds=10.0)

    newer = ModalityResult(modality="visual", score=0.9, timestamp=200.0)
    older_in_window = ModalityResult(modality="visual", score=0.5, timestamp=195.0)
    delayed_expired = ModalityResult(modality="visual", score=0.1, timestamp=180.0)

    meter.add_visual_result(newer)
    meter.add_visual_result(older_in_window)
    meter.add_visual_result(delayed_expired)

    snap = meter.get_focus(now=200.0)
    # Delayed sample at t=180 is outside [190, 200] and must be pruned.
    assert snap.visual_samples == 2
    assert snap.visual_score == pytest.approx(0.7)
    assert snap.latest_visual == newer


def test_zero_weights_return_none_focus_score() -> None:
    clock = FakeClock()
    meter = _make_meter(clock, visual_weight=0.0, audio_weight=0.0)

    meter.add_visual_result(ModalityResult(modality="visual", score=0.8, timestamp=clock()))
    assert meter.get_focus().focus_score is None

    meter.add_audio_result(ModalityResult(modality="audio", score=0.6, timestamp=clock()))
    snap = meter.get_focus()
    assert snap.visual_score == pytest.approx(0.8)
    assert snap.audio_score == pytest.approx(0.6)
    assert snap.focus_score is None


def test_feed_methods_delegate_to_pipelines() -> None:
    clock = FakeClock(start=500.0)
    visual_calls: list[tuple[object, float | None]] = []
    audio_calls: list[tuple[object, float | None]] = []

    class _StubVisualPipeline:
        def evaluate(self, image: object, timestamp: float | None = None) -> ModalityResult:
            visual_calls.append((image, timestamp))
            return ModalityResult(
                modality="visual",
                score=0.85,
                timestamp=timestamp if timestamp is not None else 0.0,
            )

    class _StubAudioPipeline:
        def evaluate(self, audio_path: object, timestamp: float | None = None) -> ModalityResult:
            audio_calls.append((audio_path, timestamp))
            return ModalityResult(
                modality="audio",
                score=0.55,
                timestamp=timestamp if timestamp is not None else 0.0,
            )

    meter = FocusMeter(
        config=FocusMeterConfig(),
        visual_pipeline=_StubVisualPipeline(),  # type: ignore[arg-type]
        audio_pipeline=_StubAudioPipeline(),  # type: ignore[arg-type]
        clock=clock,
    )

    vis_res = meter.add_visual_feed("fake_frame")
    aud_res = meter.add_audio_feed("clip.wav", timestamp=502.0)

    assert visual_calls == [("fake_frame", 500.0)]
    assert audio_calls == [("clip.wav", 502.0)]
    assert vis_res.score == pytest.approx(0.85)
    assert aud_res.score == pytest.approx(0.55)

    snap = meter.get_focus(now=502.0)
    assert snap.visual_samples == 1
    assert snap.audio_samples == 1
    assert snap.focus_score == pytest.approx(0.7)
