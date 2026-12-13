"""Inference-only vocal emotion detector using a 1D-CNN on MFCC features."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from focus_meter.config import VocalEmotionConfig
from focus_meter.schemas import SignalScore
from focus_meter.utils.paths import resolve_project_path

logger = logging.getLogger(__name__)


def pad_feature_1d(
    feature: list[float] | np.ndarray,
    max_pad: int = 216,
) -> np.ndarray:
    """Zero-pad or truncate a 1D feature vector to shape ``(1, max_pad)``.

    Replaces the legacy ``np.pad([feature], (0, max_pad - len(feature)))`` call
    which mistakenly padded both axes of a 2D array and raised ``ValueError``
    whenever ``len(feature) > max_pad``.
    """
    arr = np.asarray(feature, dtype=np.float32).reshape(-1)
    if arr.shape[0] >= max_pad:
        padded = arr[:max_pad]
    else:
        padded = np.pad(arr, (0, max_pad - arr.shape[0]), mode="constant")
    return padded.reshape(1, max_pad)


def vocal_emotion_to_focus_score(label: str, focused_emotions: set[str]) -> float:
    """Map a predicted vocal emotion label (e.g. ``'neutral__female'``) to 1.0 or 0.0."""
    base_emotion = label.strip().lower().split("__", 1)[0]
    normalized_focused = {e.strip().lower() for e in focused_emotions if e.strip()}
    return 1.0 if base_emotion in normalized_focused else 0.0


def _import_load_model() -> Any:
    """Import Keras ``load_model`` across standalone Keras 2/3 and tf.keras."""
    try:
        from keras.models import load_model

        return load_model
    except ImportError:
        from tensorflow.keras.models import load_model

        return load_model


class VocalEmotionDetector:
    """Classify vocal emotion from an audio clip and map it to a focus score.

    Implements the ``AudioDetector`` protocol. Training and dataset extraction
    live in ``scripts/train_vocal_emotion.py``.
    """

    name: str = "vocal_emotion"

    def __init__(self, config: VocalEmotionConfig | None = None) -> None:
        self.config = config or VocalEmotionConfig()
        self._focused_emotions = {emotion.lower() for emotion in self.config.focused_emotions}

        # Lazy imports keep module import lightweight when audio dependencies are absent.
        import pickle

        import librosa

        load_model = _import_load_model()
        self._librosa: Any = librosa

        model_path = resolve_project_path(self.config.model_path)
        encoder_path = resolve_project_path(self.config.encoder_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"Vocal emotion model not found: {model_path}")
        if not encoder_path.is_file():
            raise FileNotFoundError(f"Vocal emotion label encoder not found: {encoder_path}")

        self._model: Any = load_model(str(model_path))
        with encoder_path.open("rb") as handle:
            self._encoder: Any = pickle.load(handle)

    def _extract_feature(self, audio_path: Path) -> np.ndarray:
        samples, sample_rate = self._librosa.load(
            str(audio_path),
            res_type="soxr_hq",
            duration=self.config.duration_seconds,
            sr=self.config.sample_rate,
            offset=self.config.offset_seconds,
        )
        if samples is None or len(samples) == 0:
            raise ValueError("Loaded audio clip contains no samples")

        mfccs = self._librosa.feature.mfcc(
            y=samples,
            sr=sample_rate,
            n_mfcc=self.config.n_mfcc,
        )
        return np.mean(mfccs, axis=0)

    def predict(self, audio_path: str | Path) -> SignalScore:
        """Analyze an audio clip and return a normalized vocal-emotion ``SignalScore``."""
        path = Path(audio_path)
        if not path.is_file():
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "audio_file_not_found", "path": str(path)},
            )

        try:
            feature = self._extract_feature(path)
        except Exception as exc:
            logger.warning("Failed to extract MFCC features from %s: %s", path, exc)
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": f"feature_extraction_failed: {exc}", "path": str(path)},
            )

        feature_padded = pad_feature_1d(feature, max_pad=self.config.max_pad_length)
        # Conv1D expects a trailing channel dimension (batch, steps, 1).
        model_input = (
            feature_padded[..., np.newaxis]
            if len(getattr(self._model, "input_shape", ())) == 3
            else feature_padded
        )

        probabilities = np.asarray(self._model.predict(model_input, verbose=0)[0], dtype=float)
        if probabilities.size == 0 or not np.all(np.isfinite(probabilities)):
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "invalid_output"},
            )
        top_index = int(np.argmax(probabilities))
        label = str(self._encoder.inverse_transform([top_index])[0])
        confidence = max(0.0, min(1.0, float(probabilities[top_index])))
        score = vocal_emotion_to_focus_score(label, self._focused_emotions)

        return SignalScore(
            name=self.name,
            score=score,
            confidence=confidence,
            metadata={"label": label},
        )
