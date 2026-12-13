"""Typed configuration loader for Focus Meter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from focus_meter.utils.paths import resolve_project_path


class AggregatorConfig(BaseModel):
    window_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    visual_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    audio_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)


class DrowsinessConfig(BaseModel):
    ear_threshold: float = Field(default=0.20, gt=0, allow_inf_nan=False)
    yar_threshold: float = Field(default=0.40, gt=0, allow_inf_nan=False)
    min_detection_confidence: float = Field(default=0.6, ge=0, le=1, allow_inf_nan=False)
    min_tracking_confidence: float = Field(default=0.6, ge=0, le=1, allow_inf_nan=False)
    model_path: str = "models/drowsiness/face_landmarker.task"


class HeadposeConfig(BaseModel):
    max_deviation_degrees: float = Field(default=25.0, gt=0, allow_inf_nan=False)
    cascade_path: str = "models/headpose/lbpcascade_frontalface_improved.xml"
    weights_path: str = "models/headpose/model-b66.pkl"
    face_landmarker_path: str = "models/drowsiness/face_landmarker.task"
    device: str = "auto"


class FacialEmotionConfig(BaseModel):
    mtcnn: bool = True
    focused_emotions: list[str] = Field(default_factory=lambda: ["neutral", "sad", "fear"])


class VisualConfig(BaseModel):
    drowsiness_weight: float = Field(default=1 / 3, ge=0, allow_inf_nan=False)
    headpose_weight: float = Field(default=1 / 3, ge=0, allow_inf_nan=False)
    emotion_weight: float = Field(default=1 / 3, ge=0, allow_inf_nan=False)
    drowsiness: DrowsinessConfig = Field(default_factory=DrowsinessConfig)
    headpose: HeadposeConfig = Field(default_factory=HeadposeConfig)
    emotion: FacialEmotionConfig = Field(default_factory=FacialEmotionConfig)


class OffensiveConfig(BaseModel):
    model_name: str = "cardiffnlp/twitter-roberta-base-offensive"
    mapping_url: str = (
        "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/offensive/mapping.txt"
    )
    fetch_remote_mapping: bool = False
    device: str = "auto"


class VocalEmotionConfig(BaseModel):
    model_path: str = "models/vocal_emotion/model.h5"
    encoder_path: str = "models/vocal_emotion/encoder.pkl"
    max_pad_length: int = Field(default=216, gt=0)
    sample_rate: int = Field(default=44100, gt=0)
    duration_seconds: float = Field(default=2.5, gt=0, allow_inf_nan=False)
    offset_seconds: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    n_mfcc: int = Field(default=13, gt=0)
    focused_emotions: list[str] = Field(default_factory=lambda: ["neutral", "sad", "fearful"])


class AudioConfig(BaseModel):
    offensive_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    vocal_emotion_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    offensive: OffensiveConfig = Field(default_factory=OffensiveConfig)
    vocal_emotion: VocalEmotionConfig = Field(default_factory=VocalEmotionConfig)


class FocusMeterConfig(BaseModel):
    aggregator: AggregatorConfig = Field(default_factory=AggregatorConfig)
    visual: VisualConfig = Field(default_factory=VisualConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)


def load_config(path: str | Path | None = None) -> FocusMeterConfig:
    """Load configuration from a YAML file, falling back to defaults if not found."""
    target = Path(path) if path is not None else resolve_project_path("configs/default.yaml")
    if not target.exists():
        return FocusMeterConfig()
    if target.is_dir():
        raise ValueError(f"Config path is a directory, expected a YAML file: {target}")

    with target.open("r", encoding="utf-8") as handle:
        raw: Any = yaml.safe_load(handle)
    if raw is None:
        raw = {}
    elif not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {target}, got {type(raw).__name__}")
    return FocusMeterConfig.model_validate(raw)
