"""Shared data contracts for detectors, pipelines, and focus aggregation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from time import time
from typing import Any


@dataclass(frozen=True)
class SignalScore:
    """Normalized output of a single detector.

    Attributes:
        name: Short identifier for the signal (e.g. ``"drowsiness"``).
        score: Attentiveness score in ``[0.0, 1.0]``, or ``None`` when the
            detector could not produce a measurement (e.g. no face detected or
            silent audio).
        confidence: Confidence in ``[0.0, 1.0]`` (0.0 when ``score`` is None).
        metadata: Optional detector-specific details (EAR/YAR, yaw/pitch, emotion label).
    """

    name: str
    score: float | None
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.score is not None and not (0.0 <= self.score <= 1.0):
            raise ValueError(f"SignalScore.score must be in [0, 1], got {self.score}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"SignalScore.confidence must be in [0, 1], got {self.confidence}")


@dataclass(frozen=True)
class ModalityResult:
    """Aggregated output for a single modality (visual or audio) at one timestamp."""

    modality: str
    score: float | None
    signals: dict[str, SignalScore] = field(default_factory=dict)
    timestamp: float = field(default_factory=time)

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp):
            raise ValueError(f"ModalityResult.timestamp must be finite, got {self.timestamp}")
        if self.score is not None and not (0.0 <= self.score <= 1.0):
            raise ValueError(f"ModalityResult.score must be in [0, 1], got {self.score}")


@dataclass(frozen=True)
class FocusSnapshot:
    """Combined multimodal attentiveness reading over the active sliding window."""

    focus_score: float | None
    visual_score: float | None
    audio_score: float | None
    visual_samples: int
    audio_samples: int
    latest_visual: ModalityResult | None = None
    latest_audio: ModalityResult | None = None
    timestamp: float = field(default_factory=time)
