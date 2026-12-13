"""Pure unit tests for detector math and preprocessing helpers (no ML downloads)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from focus_meter.detectors.drowsiness import compute_aspect_ratio, compute_ear_yar
from focus_meter.detectors.facial_emotion import emotion_to_focus_score
from focus_meter.detectors.headpose import headpose_to_focus_score
from focus_meter.detectors.offensive_language import preprocess_tweet_text
from focus_meter.detectors.vocal_emotion import pad_feature_1d, vocal_emotion_to_focus_score


class TestDrowsinessMath:
    def test_compute_aspect_ratio_normal(self) -> None:
        assert compute_aspect_ratio(10.0, 2.5) == pytest.approx(0.25)
        assert compute_aspect_ratio(4.0, 0.0) == pytest.approx(0.0)

    def test_compute_aspect_ratio_zero_or_negative_width_returns_none(self) -> None:
        assert compute_aspect_ratio(0.0, 2.5) is None
        assert compute_aspect_ratio(-5.0, 2.5) is None

    @pytest.mark.parametrize(
        ("width", "height"),
        [
            (float("nan"), 2.0),
            (2.0, float("nan")),
            (float("inf"), 2.0),
            (2.0, float("inf")),
            (2.0, -1.0),
        ],
    )
    def test_compute_aspect_ratio_non_finite_or_negative_height_returns_none(
        self, width: float, height: float
    ) -> None:
        assert compute_aspect_ratio(width, height) is None

    def test_compute_ear_yar_valid_synthetic_landmarks(self) -> None:
        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
        # Right eye (386, 263, 374, 362): width = 0.2 * 100 = 20, height = 0.05 * 100 = 5 -> 0.25
        landmarks[362] = SimpleNamespace(x=0.60, y=0.40)
        landmarks[263] = SimpleNamespace(x=0.80, y=0.40)
        landmarks[386] = SimpleNamespace(x=0.70, y=0.375)
        landmarks[374] = SimpleNamespace(x=0.70, y=0.425)
        # Left eye (159, 133, 145, 33): width = 0.2 * 100 = 20, height = 0.05 * 100 = 5 -> 0.25
        landmarks[33] = SimpleNamespace(x=0.20, y=0.40)
        landmarks[133] = SimpleNamespace(x=0.40, y=0.40)
        landmarks[159] = SimpleNamespace(x=0.30, y=0.375)
        landmarks[145] = SimpleNamespace(x=0.30, y=0.425)
        # Mouth (13, 308, 14, 78): width = 0.2 * 100 = 20, height = 0.10 * 100 = 10 -> 0.50
        landmarks[78] = SimpleNamespace(x=0.40, y=0.70)
        landmarks[308] = SimpleNamespace(x=0.60, y=0.70)
        landmarks[13] = SimpleNamespace(x=0.50, y=0.65)
        landmarks[14] = SimpleNamespace(x=0.50, y=0.75)

        result = compute_ear_yar(landmarks, frame_width=100, frame_height=100)
        assert result is not None
        ear, yar = result
        assert ear == pytest.approx(0.25)
        assert yar == pytest.approx(0.50)

    def test_compute_ear_yar_too_few_landmarks_returns_none(self) -> None:
        short_landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(386)]
        assert compute_ear_yar(short_landmarks, frame_width=640, frame_height=480) is None

    @pytest.mark.parametrize(("w", "h"), [(0, 480), (-10, 480), (640, 0), (640, -1)])
    def test_compute_ear_yar_non_positive_dimensions_returns_none(
        self, w: int, h: int
    ) -> None:
        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
        assert compute_ear_yar(landmarks, frame_width=w, frame_height=h) is None


class TestHeadposeMath:
    def test_zero_deviation_is_full_focus(self) -> None:
        score, deviation = headpose_to_focus_score(0.0, 0.0, max_deviation_degrees=25.0)
        assert score == pytest.approx(1.0)
        assert deviation == pytest.approx(0.0)

    def test_threshold_deviation_is_zero_focus(self) -> None:
        score_yaw, dev_yaw = headpose_to_focus_score(25.0, 0.0, max_deviation_degrees=25.0)
        assert score_yaw == pytest.approx(0.0)
        assert dev_yaw == pytest.approx(25.0)

        score_pitch, dev_pitch = headpose_to_focus_score(0.0, -25.0, max_deviation_degrees=25.0)
        assert score_pitch == pytest.approx(0.0)
        assert dev_pitch == pytest.approx(25.0)

    def test_above_threshold_clamps_to_zero(self) -> None:
        score, deviation = headpose_to_focus_score(40.0, 0.0, max_deviation_degrees=25.0)
        assert score == pytest.approx(0.0)
        assert deviation == pytest.approx(40.0)

    def test_diagonal_yaw_and_pitch(self) -> None:
        # 3-4-5 triangle -> 5 deg deviation out of 25 deg max -> 0.8 focus score.
        score, deviation = headpose_to_focus_score(3.0, -4.0, max_deviation_degrees=25.0)
        assert deviation == pytest.approx(5.0)
        assert score == pytest.approx(0.8)

        # 15-20-25 triangle -> 25 deg deviation -> 0.0 focus score.
        score_edge, dev_edge = headpose_to_focus_score(-15.0, 20.0, max_deviation_degrees=25.0)
        assert dev_edge == pytest.approx(math.hypot(15.0, 20.0))
        assert score_edge == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("yaw", "pitch", "max_dev"),
        [
            (float("nan"), 0.0, 25.0),
            (0.0, float("nan"), 25.0),
            (0.0, 0.0, float("nan")),
        ],
    )
    def test_nan_inputs_raise_value_error(
        self, yaw: float, pitch: float, max_dev: float
    ) -> None:
        with pytest.raises(ValueError):
            headpose_to_focus_score(yaw, pitch, max_deviation_degrees=max_dev)


class TestEmotionScoring:
    def test_facial_emotion_to_focus_score(self) -> None:
        focused = {"neutral", "sad", "fear"}
        assert emotion_to_focus_score("neutral", focused) == pytest.approx(1.0)
        assert emotion_to_focus_score("sad", focused) == pytest.approx(1.0)
        assert emotion_to_focus_score("happy", focused) == pytest.approx(0.0)
        assert emotion_to_focus_score("angry", focused) == pytest.approx(0.0)

    def test_vocal_emotion_to_focus_score(self) -> None:
        focused = {"neutral", "sad", "fearful"}
        assert vocal_emotion_to_focus_score("neutral", focused) == pytest.approx(1.0)
        assert vocal_emotion_to_focus_score("fearful", focused) == pytest.approx(1.0)
        assert vocal_emotion_to_focus_score("happy", focused) == pytest.approx(0.0)
        assert vocal_emotion_to_focus_score("disgust", focused) == pytest.approx(0.0)

    def test_vocal_emotion_does_not_false_match_substrings_or_empty(self) -> None:
        assert vocal_emotion_to_focus_score("angry__female", {"male"}) == pytest.approx(0.0)
        assert vocal_emotion_to_focus_score("angry__female", {""}) == pytest.approx(0.0)
        assert vocal_emotion_to_focus_score("", {"neutral"}) == pytest.approx(0.0)
        assert vocal_emotion_to_focus_score("neutral__female", {"neutral"}) == pytest.approx(1.0)


class TestOffensiveTextPreprocessing:
    def test_preprocess_tweet_text_normalizes_handles_and_urls(self) -> None:
        raw = "Hey @alice check https://example.com/lecture and http://foo.bar/1"
        assert preprocess_tweet_text(raw) == "Hey @user check http and http"

    def test_preprocess_tweet_text_preserves_plain_text(self) -> None:
        raw = "Paying attention to the math lecture"
        assert preprocess_tweet_text(raw) == raw


class TestVocalFeaturePadding:
    def test_pad_feature_1d_shorter_zero_pads(self) -> None:
        feature = np.arange(1, 101, dtype=np.float32)
        padded = pad_feature_1d(feature, max_pad=216)
        assert padded.shape == (1, 216)
        assert np.allclose(padded[0, :100], feature)
        assert np.all(padded[0, 100:] == 0.0)

    def test_pad_feature_1d_longer_truncates(self) -> None:
        feature = np.arange(300, dtype=np.float32)
        padded = pad_feature_1d(feature, max_pad=216)
        assert padded.shape == (1, 216)
        assert np.allclose(padded[0], feature[:216])

    def test_pad_feature_1d_exact_length(self) -> None:
        feature = np.ones(216, dtype=np.float32) * 3.5
        padded = pad_feature_1d(feature, max_pad=216)
        assert padded.shape == (1, 216)
        assert np.allclose(padded[0], feature)
