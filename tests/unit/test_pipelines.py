"""Unit tests for VisualPipeline and AudioPipeline using lightweight stub detectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from focus_meter.config import AudioConfig, VisualConfig
from focus_meter.pipeline.audio import AudioPipeline
from focus_meter.pipeline.visual import VisualPipeline
from focus_meter.schemas import SignalScore


class StubVisualDetector:
    def __init__(self, name: str, score: float | None, confidence: float = 1.0) -> None:
        self.name = name
        self._score = score
        self._confidence = 0.0 if score is None else confidence

    def predict(self, image: Any) -> SignalScore:
        return SignalScore(name=self.name, score=self._score, confidence=self._confidence)


class StubTranscriber:
    def __init__(self, transcript: str | None) -> None:
        self._transcript = transcript
        self.calls: list[str | Path] = []

    def transcribe(self, audio_path: str | Path) -> str | None:
        self.calls.append(audio_path)
        return self._transcript


class StubTextDetector:
    def __init__(self, name: str, score: float | None) -> None:
        self.name = name
        self._score = score
        self.calls: list[str] = []

    def predict(self, text: str) -> SignalScore:
        self.calls.append(text)
        return SignalScore(
            name=self.name,
            score=self._score,
            confidence=0.0 if self._score is None else 1.0,
        )


class StubAudioDetector:
    def __init__(self, name: str, score: float | None) -> None:
        self.name = name
        self._score = score
        self.calls: list[str | Path] = []

    def predict(self, audio_path: str | Path) -> SignalScore:
        self.calls.append(audio_path)
        return SignalScore(
            name=self.name,
            score=self._score,
            confidence=0.0 if self._score is None else 1.0,
        )


class TestVisualPipeline:
    def test_all_detectors_succeed_weighted_average(self) -> None:
        config = VisualConfig(
            drowsiness_weight=0.5,
            headpose_weight=0.3,
            emotion_weight=0.2,
        )
        pipeline = VisualPipeline(
            config=config,
            detectors={
                "drowsiness": StubVisualDetector("drowsiness", 1.0),
                "headpose": StubVisualDetector("headpose", 0.5),
                "emotion": StubVisualDetector("emotion", 0.0),
            },
        )

        result = pipeline.evaluate(image="dummy_frame", timestamp=42.0)
        assert result.modality == "visual"
        assert result.timestamp == 42.0
        assert result.score == pytest.approx(0.5 * 1.0 + 0.3 * 0.5 + 0.2 * 0.0)
        assert set(result.signals.keys()) == {"drowsiness", "headpose", "emotion"}

    def test_missing_detector_score_dynamically_reweights(self) -> None:
        config = VisualConfig(
            drowsiness_weight=0.5,
            headpose_weight=0.3,
            emotion_weight=0.2,
        )
        pipeline = VisualPipeline(
            config=config,
            detectors={
                "drowsiness": StubVisualDetector("drowsiness", None),
                "headpose": StubVisualDetector("headpose", 0.9),
                "emotion": StubVisualDetector("emotion", 0.4),
            },
        )

        result = pipeline.evaluate(image="dummy_frame")
        # Remaining active weights: 0.3 and 0.2 (sum = 0.5).
        expected = (0.3 * 0.9 + 0.2 * 0.4) / (0.3 + 0.2)
        assert result.score == pytest.approx(expected)
        assert result.signals["drowsiness"].score is None

    def test_all_detectors_none_returns_none(self) -> None:
        pipeline = VisualPipeline(
            config=VisualConfig(),
            detectors={
                "drowsiness": StubVisualDetector("drowsiness", None),
                "headpose": StubVisualDetector("headpose", None),
                "emotion": StubVisualDetector("emotion", None),
            },
        )

        result = pipeline.evaluate(image="dummy_frame")
        assert result.score is None


class TestAudioPipeline:
    def test_all_audio_signals_succeed_weighted_average(self) -> None:
        config = AudioConfig(offensive_weight=0.4, vocal_emotion_weight=0.6)
        transcriber = StubTranscriber("focused lecture discussion")
        offensive = StubTextDetector("offensive_language", 1.0)
        vocal = StubAudioDetector("vocal_emotion", 0.5)

        pipeline = AudioPipeline(
            config=config,
            transcriber=transcriber,
            offensive_detector=offensive,
            vocal_emotion_detector=vocal,
        )

        result = pipeline.evaluate("clip.wav", timestamp=99.0)
        assert result.modality == "audio"
        assert result.timestamp == 99.0
        assert result.score == pytest.approx(0.4 * 1.0 + 0.6 * 0.5)
        assert offensive.calls == ["focused lecture discussion"]
        assert vocal.calls == ["clip.wav"]

    def test_silence_transcription_none_still_scores_vocal_emotion(self) -> None:
        config = AudioConfig(offensive_weight=0.5, vocal_emotion_weight=0.5)
        transcriber = StubTranscriber(None)
        offensive = StubTextDetector("offensive_language", 0.2)
        vocal = StubAudioDetector("vocal_emotion", 0.8)

        pipeline = AudioPipeline(
            config=config,
            transcriber=transcriber,
            offensive_detector=offensive,
            vocal_emotion_detector=vocal,
        )

        result = pipeline.evaluate("silence.wav")
        assert offensive.calls == []
        assert result.signals["offensive_language"].score is None
        assert result.signals["vocal_emotion"].score == pytest.approx(0.8)
        assert result.score == pytest.approx(0.8)

    def test_all_audio_signals_none_returns_none(self) -> None:
        pipeline = AudioPipeline(
            config=AudioConfig(),
            transcriber=StubTranscriber(None),
            offensive_detector=StubTextDetector("offensive_language", None),
            vocal_emotion_detector=StubAudioDetector("vocal_emotion", None),
        )

        result = pipeline.evaluate("empty.wav")
        assert result.score is None

    @pytest.mark.parametrize("blank_transcript", ["", "   ", "\t\n"])
    def test_blank_or_whitespace_transcript_skips_offensive_detector(
        self, blank_transcript: str
    ) -> None:
        transcriber = StubTranscriber(blank_transcript)
        offensive = StubTextDetector("offensive_language", 0.2)
        vocal = StubAudioDetector("vocal_emotion", 0.9)

        pipeline = AudioPipeline(
            config=AudioConfig(offensive_weight=0.5, vocal_emotion_weight=0.5),
            transcriber=transcriber,
            offensive_detector=offensive,
            vocal_emotion_detector=vocal,
        )

        result = pipeline.evaluate("blank.wav")
        assert offensive.calls == []
        assert result.signals["offensive_language"].score is None
        assert result.signals["offensive_language"].metadata.get("reason") == "no_speech"
        assert result.score == pytest.approx(0.9)
