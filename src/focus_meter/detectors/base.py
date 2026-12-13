"""Protocol interfaces implemented by all visual and audio detectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from focus_meter.schemas import SignalScore


@runtime_checkable
class VisualDetector(Protocol):
    """Contract for detectors operating on a single BGR image frame."""

    name: str

    def predict(self, image: Any) -> SignalScore:
        """Analyze an OpenCV BGR image without mutating it in-place."""
        ...


@runtime_checkable
class AudioDetector(Protocol):
    """Contract for detectors operating on an audio file path."""

    name: str

    def predict(self, audio_path: str | Path) -> SignalScore:
        """Analyze an audio clip and return a normalized SignalScore."""
        ...


@runtime_checkable
class SpeechTranscriber(Protocol):
    """Contract for speech-to-text providers."""

    def transcribe(self, audio_path: str | Path) -> str | None:
        """Return transcribed text, or None if speech cannot be recognized."""
        ...


@runtime_checkable
class TextDetector(Protocol):
    """Contract for detectors operating on transcribed text."""

    name: str

    def predict(self, text: str) -> SignalScore:
        """Score transcribed text and return a normalized SignalScore."""
        ...
