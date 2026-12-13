"""Visual drowsiness detector using MediaPipe FaceMesh EAR and YAR metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from focus_meter.config import DrowsinessConfig
from focus_meter.schemas import SignalScore
from focus_meter.utils.paths import resolve_project_path

# MediaPipe 468-point FaceMesh indices for eye and mouth bounding extrema.
_RIGHT_EYE_INDICES = (386, 263, 374, 362)
_LEFT_EYE_INDICES = (159, 133, 145, 33)
_MOUTH_INDICES = (13, 308, 14, 78)
_MIN_LANDMARK_COUNT = max(_RIGHT_EYE_INDICES + _LEFT_EYE_INDICES + _MOUTH_INDICES) + 1


def compute_aspect_ratio(width: float, height: float) -> float | None:
    """Return height/width aspect ratio, or None when dimensions are invalid."""
    if not (math.isfinite(width) and math.isfinite(height)) or width <= 0 or height < 0:
        return None
    return float(height) / float(width)


def _region_aspect_ratio(
    landmarks: Sequence[Any],
    indices: tuple[int, ...],
    frame_width: int,
    frame_height: int,
) -> float | None:
    xs = [landmarks[idx].x for idx in indices]
    ys = [landmarks[idx].y for idx in indices]
    width = (max(xs) - min(xs)) * frame_width
    height = (max(ys) - min(ys)) * frame_height
    return compute_aspect_ratio(width, height)


def compute_ear_yar(
    landmarks: Sequence[Any],
    frame_width: int,
    frame_height: int,
) -> tuple[float, float] | None:
    """Compute Eye Aspect Ratio (EAR) and Yawn Aspect Ratio (YAR) from face landmarks.

    Returns ``None`` if frame dimensions are invalid, landmarks are incomplete,
    or any facial region collapses to zero width.
    """
    if frame_width <= 0 or frame_height <= 0:
        return None
    if not landmarks or len(landmarks) < _MIN_LANDMARK_COUNT:
        return None

    right_ear = _region_aspect_ratio(landmarks, _RIGHT_EYE_INDICES, frame_width, frame_height)
    left_ear = _region_aspect_ratio(landmarks, _LEFT_EYE_INDICES, frame_width, frame_height)
    mouth_ar = _region_aspect_ratio(landmarks, _MOUTH_INDICES, frame_width, frame_height)

    if right_ear is None or left_ear is None or mouth_ar is None:
        return None

    ear = (right_ear + left_ear) / 2.0
    return ear, mouth_ar


class DrowsinessDetector:
    """Detects eye closure and yawning from a single BGR frame."""

    name: str = "drowsiness"

    def __init__(self, config: DrowsinessConfig | None = None) -> None:
        # Lazy-import heavy CV dependencies so pure EAR/YAR helpers remain testable without them.
        import cv2
        import mediapipe as mp

        self.config = config or DrowsinessConfig()
        self._cv2 = cv2
        self._mp = mp
        self._face_mesh: Any = None
        self._landmarker: Any = None

        # MediaPipe 1.x removed mp.solutions in favor of the Tasks FaceLandmarker API.
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
        else:
            from mediapipe.tasks.python import BaseOptions, vision

            model_path = resolve_project_path(self.config.model_path)
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"MediaPipe face landmarker model not found: {model_path}"
                )
            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(model_path),
                    delegate=BaseOptions.Delegate.CPU,
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        for attr in ("_face_mesh", "_landmarker"):
            resource = getattr(self, attr, None)
            if resource is not None:
                resource.close()
                setattr(self, attr, None)

    def __enter__(self) -> DrowsinessDetector:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def predict(self, image: Any) -> SignalScore:
        """Score alertness from a BGR frame without mutating it in-place."""
        if image is None or getattr(image, "size", 0) == 0:
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "no_face"},
            )

        height, width = image.shape[:2]
        rgb = self._cv2.cvtColor(image, self._cv2.COLOR_BGR2RGB)
        if self._face_mesh is not None:
            result = self._face_mesh.process(rgb)
            if not result.multi_face_landmarks:
                return SignalScore(
                    name=self.name,
                    score=None,
                    confidence=0.0,
                    metadata={"reason": "no_face"},
                )
            landmarks = result.multi_face_landmarks[0].landmark
        else:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
            if not result.face_landmarks:
                return SignalScore(
                    name=self.name,
                    score=None,
                    confidence=0.0,
                    metadata={"reason": "no_face"},
                )
            landmarks = result.face_landmarks[0]
        params = compute_ear_yar(landmarks, width, height)
        if params is None:
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "no_face"},
            )

        ear, yar = params
        xs = [lm.x * width for lm in landmarks]
        ys = [lm.y * height for lm in landmarks]
        bx1, bx2 = int(min(xs)), int(max(xs))
        by1, by2 = int(min(ys)), int(max(ys))
        bbox = [bx1, by1, max(0, bx2 - bx1), max(0, by2 - by1)]
        # Either closed eyes OR yawning independently indicates drowsiness.
        is_drowsy = ear < self.config.ear_threshold or yar > self.config.yar_threshold
        score = 0.0 if is_drowsy else 1.0
        return SignalScore(
            name=self.name,
            score=score,
            confidence=1.0,
            metadata={"ear": ear, "yar": yar, "is_drowsy": is_drowsy, "bbox": bbox},
        )
