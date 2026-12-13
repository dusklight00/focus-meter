"""Unit tests for visualization helpers and frame validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from focus_meter.schemas import FocusSnapshot, ModalityResult, SignalScore
from focus_meter.utils.visualization import (
    _format_signal_line,
    _score_color_bgr,
    draw_focus_overlay,
    save_attention_plot,
)


class TestScoreColorBgr:
    def test_none_and_nan_return_gray(self) -> None:
        assert _score_color_bgr(None) == (180, 180, 180)
        assert _score_color_bgr(float("nan")) == (180, 180, 180)

    def test_high_medium_low_thresholds(self) -> None:
        assert _score_color_bgr(1.0) == (60, 190, 80)
        assert _score_color_bgr(0.7) == (60, 190, 80)
        assert _score_color_bgr(0.69) == (0, 190, 240)
        assert _score_color_bgr(0.4) == (0, 190, 240)
        assert _score_color_bgr(0.39) == (50, 60, 220)
        assert _score_color_bgr(0.0) == (50, 60, 220)


class TestFormatSignalLine:
    def test_none_score_formats_na(self) -> None:
        sig = SignalScore(name="drowsiness", score=None, confidence=0.0)
        assert _format_signal_line("drowsiness", sig) == "Drowsiness: N/A"

    def test_known_key_without_detail(self) -> None:
        sig = SignalScore(name="headpose", score=0.85, confidence=1.0)
        assert _format_signal_line("headpose", sig) == "Head Pose: 85%"

    def test_known_key_with_emotion_metadata(self) -> None:
        sig = SignalScore(
            name="facial_emotion",
            score=1.0,
            confidence=0.9,
            metadata={"emotion": "neutral"},
        )
        assert _format_signal_line("facial_emotion", sig) == "Emotion: 100% (neutral)"

    def test_custom_key_with_label_metadata(self) -> None:
        sig = SignalScore(
            name="vocal_emotion",
            score=0.5,
            confidence=0.8,
            metadata={"label": "sad"},
        )
        assert _format_signal_line("vocal_emotion", sig) == "Vocal Emotion: 50% (sad)"


class TestDrawFocusOverlayValidation:
    @staticmethod
    def _empty_snapshot() -> FocusSnapshot:
        return FocusSnapshot(
            focus_score=None,
            visual_score=None,
            audio_score=None,
            visual_samples=0,
            audio_samples=0,
        )

    def test_none_frame_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            draw_focus_overlay(None, self._empty_snapshot())

    def test_1d_frame_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            draw_focus_overlay(np.zeros((16,), dtype=np.uint8), self._empty_snapshot())

    def test_empty_frame_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            draw_focus_overlay(np.empty((0, 0, 3), dtype=np.uint8), self._empty_snapshot())


class TestSaveAttentionPlot:
    def test_empty_history_raises_value_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="empty"):
            save_attention_plot([], tmp_path / "out.png")

    def test_writes_valid_png_file(self, tmp_path: Path) -> None:
        history = [
            FocusSnapshot(
                focus_score=0.9,
                visual_score=0.9,
                audio_score=None,
                visual_samples=1,
                audio_samples=0,
                latest_visual=ModalityResult(
                    modality="visual",
                    score=0.9,
                    signals={
                        "drowsiness": SignalScore("drowsiness", 1.0),
                        "headpose": SignalScore("headpose", 0.8),
                    },
                    timestamp=10.0,
                ),
                timestamp=10.0,
            ),
            FocusSnapshot(
                focus_score=0.4,
                visual_score=0.4,
                audio_score=None,
                visual_samples=2,
                audio_samples=0,
                latest_visual=ModalityResult(
                    modality="visual",
                    score=0.4,
                    signals={
                        "drowsiness": SignalScore("drowsiness", 0.0),
                        "headpose": SignalScore("headpose", 0.8),
                    },
                    timestamp=12.0,
                ),
                timestamp=12.0,
            ),
        ]
        out_path = save_attention_plot(history, tmp_path / "nested" / "attention.png")
        assert out_path.is_file()
        assert out_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
