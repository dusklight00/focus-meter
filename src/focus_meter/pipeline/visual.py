"""Visual attentiveness pipeline combining drowsiness, head pose, and facial emotion."""

from __future__ import annotations

import time
from typing import Any

from focus_meter.config import VisualConfig
from focus_meter.detectors.base import VisualDetector
from focus_meter.schemas import ModalityResult, SignalScore


class VisualPipeline:
    """Runs visual detectors on a single BGR frame and computes a weighted focus score."""

    def __init__(
        self,
        config: VisualConfig | None = None,
        detectors: dict[str, VisualDetector] | None = None,
    ) -> None:
        self.config = config or VisualConfig()
        # Delay loading heavy CV/ML models until first evaluation when no detectors are injected.
        self._detectors: dict[str, VisualDetector] | None = (
            dict(detectors) if detectors is not None else None
        )

    @property
    def detectors(self) -> dict[str, VisualDetector]:
        """Return active visual detectors, lazily instantiating defaults on first access."""
        if self._detectors is None:
            self._detectors = self._build_default_detectors()
        return self._detectors

    def _build_default_detectors(self) -> dict[str, VisualDetector]:
        from focus_meter.detectors.drowsiness import DrowsinessDetector
        from focus_meter.detectors.facial_emotion import FacialEmotionDetector
        from focus_meter.detectors.headpose import HeadposeDetector

        return {
            "drowsiness": DrowsinessDetector(self.config.drowsiness),
            "headpose": HeadposeDetector(self.config.headpose),
            "facial_emotion": FacialEmotionDetector(self.config.emotion),
        }

    def _signal_weights(self) -> dict[str, float]:
        return {
            "drowsiness": self.config.drowsiness_weight,
            "headpose": self.config.headpose_weight,
            "facial_emotion": self.config.emotion_weight,
            "emotion": self.config.emotion_weight,
        }

    def evaluate(self, image: Any, timestamp: float | None = None) -> ModalityResult:
        """Evaluate a BGR frame without mutating it and aggregate active signal scores."""
        event_time = timestamp if timestamp is not None else time.time()
        signals: dict[str, SignalScore] = {}
        weights = self._signal_weights()

        weighted_sum = 0.0
        total_weight = 0.0

        shared_bbox: Any = None
        for key, detector in self.detectors.items():
            # Reuse the face bbox already detected by drowsiness to avoid running a second
            # MediaPipe FaceLandmarker pass inside HeadposeDetector.
            if key == "headpose" and shared_bbox is not None:
                try:
                    signal = detector.predict(image, face_bbox=shared_bbox)  # type: ignore[call-arg]
                except TypeError:
                    signal = detector.predict(image)
            else:
                signal = detector.predict(image)
            signals[key] = signal
            if key == "drowsiness" and isinstance(signal.metadata.get("bbox"), list):
                shared_bbox = signal.metadata["bbox"]

            if signal.score is None:
                continue

            # Unknown injected detector keys default to unit weight.
            weight = weights.get(key, 1.0)
            if weight <= 0.0:
                continue

            weighted_sum += signal.score * weight
            total_weight += weight

        score = min(1.0, max(0.0, weighted_sum / total_weight)) if total_weight > 0.0 else None

        return ModalityResult(
            modality="visual",
            score=score,
            signals=signals,
            timestamp=event_time,
        )
