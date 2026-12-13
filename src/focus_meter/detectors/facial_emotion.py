"""Visual facial emotion detector backed by the FER library."""

from __future__ import annotations

import math
from typing import Any

from focus_meter.config import FacialEmotionConfig
from focus_meter.schemas import SignalScore


def emotion_to_focus_score(emotion: str, focused_emotions: set[str]) -> float:
    """Return ``1.0`` when the emotion is in ``focused_emotions``, else ``0.0``."""
    normalized = {label.lower() for label in focused_emotions}
    return 1.0 if emotion.lower() in normalized else 0.0


class FacialEmotionDetector:
    """Classifies dominant facial emotion from a BGR frame and scores attentiveness."""

    name: str = "facial_emotion"

    def __init__(self, config: FacialEmotionConfig | None = None) -> None:
        # Lazy-import FER so pure scoring helpers can be imported without TensorFlow/Keras.
        import cv2

        try:
            from fer import FER
        except ImportError:
            # fer>=25 moved FER into the fer.fer submodule.
            from fer.fer import FER

        self.config = config or FacialEmotionConfig()
        # fer.find_faces() evaluates isinstance(..., cv2.CascadeClassifier) even in MTCNN mode;
        # OpenCV 5.x removed CascadeClassifier, so provide a sentinel type when using MTCNN.
        if self.config.mtcnn and not hasattr(cv2, "CascadeClassifier"):
            cv2.CascadeClassifier = type("_CascadeClassifierSentinel", (), {})  # type: ignore[attr-defined]
        self._focused_emotions: set[str] = {e.lower() for e in self.config.focused_emotions}
        self._detector = FER(mtcnn=self.config.mtcnn)

    def predict(self, image: Any) -> SignalScore:
        """Detect facial emotion from a BGR frame without mutating it in-place."""
        if image is None or getattr(image, "size", 0) == 0:
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "no_face"},
            )

        detections = self._detector.detect_emotions(image)
        if not detections:
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "no_face"},
            )

        raw_emotions = detections[0].get("emotions") or {}
        if not raw_emotions:
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "no_face"},
            )

        emotions_dict = {str(label): float(prob) for label, prob in raw_emotions.items()}
        top_emotion = max(emotions_dict, key=lambda label: emotions_dict[label])
        raw_confidence = emotions_dict[top_emotion]
        if not math.isfinite(raw_confidence):
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "invalid_output"},
            )
        confidence = max(0.0, min(1.0, raw_confidence))
        score = emotion_to_focus_score(top_emotion, self._focused_emotions)

        return SignalScore(
            name=self.name,
            score=score,
            confidence=confidence,
            metadata={"emotion": top_emotion, "scores": emotions_dict},
        )
