"""Temporal sliding-window multimodal focus aggregator."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from focus_meter.config import FocusMeterConfig
from focus_meter.pipeline.audio import AudioPipeline
from focus_meter.pipeline.visual import VisualPipeline
from focus_meter.schemas import FocusSnapshot, ModalityResult


class FocusMeter:
    """Aggregates visual and audio ModalityResults over a bounded sliding time window."""

    def __init__(
        self,
        config: FocusMeterConfig | None = None,
        visual_pipeline: VisualPipeline | None = None,
        audio_pipeline: AudioPipeline | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config or FocusMeterConfig()
        # Pipelines are lazy so visual-only or audio-only sessions skip unused models.
        self._visual_pipeline = visual_pipeline
        self._audio_pipeline = audio_pipeline
        self._clock = clock

        self._visual_window: deque[ModalityResult] = deque()
        self._audio_window: deque[ModalityResult] = deque()

    @property
    def visual_pipeline(self) -> VisualPipeline:
        if self._visual_pipeline is None:
            self._visual_pipeline = VisualPipeline(config=self.config.visual)
        return self._visual_pipeline

    @property
    def audio_pipeline(self) -> AudioPipeline:
        if self._audio_pipeline is None:
            self._audio_pipeline = AudioPipeline(config=self.config.audio)
        return self._audio_pipeline

    def _prune(self, window: deque[ModalityResult], now: float) -> None:
        cutoff = now - self.config.aggregator.window_seconds
        if not window:
            return
        kept = [entry for entry in window if entry.timestamp >= cutoff]
        if len(kept) == len(window):
            return
        window.clear()
        window.extend(kept)

    def add_visual_result(self, result: ModalityResult) -> ModalityResult:
        """Record a pre-computed visual ModalityResult and prune expired entries."""
        self._visual_window.append(result)
        # Anchor pruning to the newest buffered timestamp so delayed out-of-order samples
        # cannot shift the reference time backwards.
        reference_time = max(result.timestamp, max(e.timestamp for e in self._visual_window))
        self._prune(self._visual_window, reference_time)
        return result

    def add_visual_feed(self, image: Any, timestamp: float | None = None) -> ModalityResult:
        """Evaluate a BGR image through VisualPipeline and record the result."""
        event_time = timestamp if timestamp is not None else self._clock()
        result = self.visual_pipeline.evaluate(image, timestamp=event_time)
        return self.add_visual_result(result)

    def add_audio_result(self, result: ModalityResult) -> ModalityResult:
        """Record a pre-computed audio ModalityResult and prune expired entries."""
        self._audio_window.append(result)
        reference_time = max(result.timestamp, max(e.timestamp for e in self._audio_window))
        self._prune(self._audio_window, reference_time)
        return result

    def add_audio_feed(
        self,
        audio_path: str | Path,
        timestamp: float | None = None,
    ) -> ModalityResult:
        """Evaluate an audio file through AudioPipeline and record the result."""
        event_time = timestamp if timestamp is not None else self._clock()
        result = self.audio_pipeline.evaluate(audio_path, timestamp=event_time)
        return self.add_audio_result(result)

    def reset(self) -> None:
        """Clear all buffered visual and audio samples."""
        self._visual_window.clear()
        self._audio_window.clear()

    def get_focus(self, now: float | None = None) -> FocusSnapshot:
        """Compute the current FocusSnapshot over non-expired visual and audio samples."""
        current_time = now if now is not None else self._clock()
        self._prune(self._visual_window, current_time)
        self._prune(self._audio_window, current_time)

        valid_visual = [r.score for r in self._visual_window if r.score is not None]
        valid_audio = [r.score for r in self._audio_window if r.score is not None]

        visual_score = (sum(valid_visual) / len(valid_visual)) if valid_visual else None
        audio_score = (sum(valid_audio) / len(valid_audio)) if valid_audio else None

        visual_weight = self.config.aggregator.visual_weight
        audio_weight = self.config.aggregator.audio_weight

        focus_score: float | None
        if visual_score is not None and audio_score is not None:
            total_weight = visual_weight + audio_weight
            focus_score = (
                (visual_score * visual_weight + audio_score * audio_weight) / total_weight
                if total_weight > 0.0
                else None
            )
        elif visual_score is not None:
            focus_score = visual_score if visual_weight > 0.0 else None
        elif audio_score is not None:
            focus_score = audio_score if audio_weight > 0.0 else None
        else:
            focus_score = None

        if focus_score is not None:
            focus_score = min(1.0, max(0.0, focus_score))

        latest_visual = (
            max(self._visual_window, key=lambda r: r.timestamp) if self._visual_window else None
        )
        latest_audio = (
            max(self._audio_window, key=lambda r: r.timestamp) if self._audio_window else None
        )

        return FocusSnapshot(
            focus_score=focus_score,
            visual_score=visual_score,
            audio_score=audio_score,
            visual_samples=len(valid_visual),
            audio_samples=len(valid_audio),
            latest_visual=latest_visual,
            latest_audio=latest_audio,
            timestamp=current_time,
        )
