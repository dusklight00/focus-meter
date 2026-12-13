"""Focus Meter: multimodal student attentiveness estimation package."""

from __future__ import annotations

from focus_meter.config import FocusMeterConfig, load_config
from focus_meter.pipeline.aggregator import FocusMeter
from focus_meter.pipeline.audio import AudioPipeline
from focus_meter.pipeline.visual import VisualPipeline
from focus_meter.schemas import FocusSnapshot, ModalityResult, SignalScore

__all__ = [
    "AudioPipeline",
    "FocusMeter",
    "FocusMeterConfig",
    "FocusSnapshot",
    "ModalityResult",
    "SignalScore",
    "VisualPipeline",
    "load_config",
]
