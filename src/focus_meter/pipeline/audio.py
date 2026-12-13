"""Audio attentiveness pipeline combining speech toxicity and vocal emotion."""

from __future__ import annotations

import time
from pathlib import Path

from focus_meter.config import AudioConfig
from focus_meter.detectors.base import AudioDetector, SpeechTranscriber, TextDetector
from focus_meter.schemas import ModalityResult, SignalScore


class AudioPipeline:
    """Runs speech-to-text, offensive-language scoring, and vocal emotion classification."""

    def __init__(
        self,
        config: AudioConfig | None = None,
        transcriber: SpeechTranscriber | None = None,
        offensive_detector: TextDetector | None = None,
        vocal_emotion_detector: AudioDetector | None = None,
    ) -> None:
        self.config = config or AudioConfig()
        # Keep components lazy so unit tests and partial pipelines avoid loading unused models.
        self._transcriber = transcriber
        self._offensive_detector = offensive_detector
        self._vocal_emotion_detector = vocal_emotion_detector

    @property
    def transcriber(self) -> SpeechTranscriber:
        if self._transcriber is None:
            from focus_meter.detectors.speech_to_text import SpeechToTextDetector

            self._transcriber = SpeechToTextDetector()
        return self._transcriber

    @property
    def offensive_detector(self) -> TextDetector:
        if self._offensive_detector is None:
            from focus_meter.detectors.offensive_language import OffensiveLanguageDetector

            self._offensive_detector = OffensiveLanguageDetector(self.config.offensive)
        return self._offensive_detector

    @property
    def vocal_emotion_detector(self) -> AudioDetector:
        if self._vocal_emotion_detector is None:
            from focus_meter.detectors.vocal_emotion import VocalEmotionDetector

            self._vocal_emotion_detector = VocalEmotionDetector(self.config.vocal_emotion)
        return self._vocal_emotion_detector

    def evaluate(
        self,
        audio_path: str | Path,
        timestamp: float | None = None,
    ) -> ModalityResult:
        """Evaluate an audio clip and dynamically weight available audio signals."""
        event_time = timestamp if timestamp is not None else time.time()

        transcript = self.transcriber.transcribe(audio_path)
        if transcript is not None and transcript.strip():
            offensive_signal = self.offensive_detector.predict(transcript)
        else:
            offensive_signal = SignalScore(
                name="offensive_language",
                score=None,
                confidence=0.0,
                metadata={"reason": "no_speech"},
            )

        vocal_signal = self.vocal_emotion_detector.predict(audio_path)

        signals: dict[str, SignalScore] = {
            "offensive_language": offensive_signal,
            "vocal_emotion": vocal_signal,
        }

        weighted_sum = 0.0
        total_weight = 0.0

        for signal, weight in (
            (offensive_signal, self.config.offensive_weight),
            (vocal_signal, self.config.vocal_emotion_weight),
        ):
            if signal.score is None or weight <= 0.0:
                continue
            weighted_sum += signal.score * weight
            total_weight += weight

        score = min(1.0, max(0.0, weighted_sum / total_weight)) if total_weight > 0.0 else None

        return ModalityResult(
            modality="audio",
            score=score,
            signals=signals,
            timestamp=event_time,
        )
