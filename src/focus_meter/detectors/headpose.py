"""Visual head-pose detector using LBP cascade face detection and a lightweight CNN."""

from __future__ import annotations

import math
from typing import Any

from focus_meter.config import HeadposeConfig
from focus_meter.schemas import SignalScore
from focus_meter.utils.paths import resolve_project_path


def headpose_to_focus_score(
    yaw: float,
    pitch: float,
    max_deviation_degrees: float = 25.0,
) -> tuple[float, float]:
    """Convert yaw/pitch angles (degrees) into ``(focus_score, angular_distance)``.

    ``focus_score`` decays linearly from ``1.0`` at center (0 deg) to ``0.0`` at
    ``max_deviation_degrees`` and is clamped to ``[0.0, 1.0]``.
    """
    if not math.isfinite(max_deviation_degrees) or max_deviation_degrees <= 0:
        raise ValueError(
            f"max_deviation_degrees must be finite and positive, got {max_deviation_degrees}"
        )
    if not (math.isfinite(yaw) and math.isfinite(pitch)):
        raise ValueError("yaw and pitch must be finite")

    angular_distance = math.hypot(yaw, pitch)
    unfocus = min(angular_distance / max_deviation_degrees, 1.0)
    focus_score = max(0.0, min(1.0, 1.0 - unfocus))
    return focus_score, angular_distance


def _scale_and_clamp_bbox(
    bbox: Any,
    scale: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    """Expand a face bounding box around its center and clamp to image bounds."""
    bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    side = max(bw, bh) * scale
    x1 = max(int(bx + bw / 2.0 - side / 2.0), 0)
    y1 = max(int(by + bh / 2.0 - side / 2.0), 0)
    x2 = min(int(x1 + side), frame_width)
    y2 = min(int(y1 + side), frame_height)
    return x1, y1, max(0, x2 - x1), max(0, y2 - y1)


class HeadposeDetector:
    """Estimates roll/yaw/pitch head pose and scores gaze alignment with the camera."""

    name: str = "headpose"

    def __init__(self, config: HeadposeConfig | None = None) -> None:
        # Lazy-import heavy CV/PyTorch dependencies so pure scoring helpers work standalone.
        import cv2
        import torch
        from PIL import Image
        from torchvision import transforms

        from focus_meter.detectors.headpose_net import Network, load_snapshot

        self.config = config or HeadposeConfig()
        self._cv2 = cv2
        self._torch = torch
        self._pil_image = Image

        weights_path = resolve_project_path(self.config.weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Headpose weights file not found: {weights_path}")

        self._face_cascade: Any = None
        self._mp: Any = None
        self._landmarker: Any = None

        # OpenCV 5.x removed CascadeClassifier; fallback FaceLandmarker is created lazily on demand
        # so VisualPipeline can supply a shared bbox from DrowsinessDetector without loading twice.
        if hasattr(cv2, "CascadeClassifier"):
            cascade_path = resolve_project_path(self.config.cascade_path)
            if not cascade_path.exists():
                raise FileNotFoundError(f"Headpose cascade file not found: {cascade_path}")
            self._face_cascade = cv2.CascadeClassifier(str(cascade_path))
            if self._face_cascade.empty():
                raise RuntimeError(f"Failed to load OpenCV cascade classifier: {cascade_path}")

        device_pref = self.config.device.lower()
        if device_pref == "auto":
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(device_pref)

        self._pose_estimator = Network(bin_train=False)
        load_snapshot(self._pose_estimator, weights_path)
        self._pose_estimator.to(self._device)
        self._pose_estimator.eval()

        self._transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def close(self) -> None:
        """Release any lazily-initialized MediaPipe FaceLandmarker resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def _ensure_landmarker(self) -> None:
        if self._landmarker is not None:
            return
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        lm_path = resolve_project_path(self.config.face_landmarker_path)
        if not lm_path.is_file():
            raise FileNotFoundError(f"MediaPipe face landmarker model not found: {lm_path}")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(lm_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def _detect_primary_face_bbox(
        self,
        image: Any,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, int, int] | None:
        if self._face_cascade is not None:
            gray = self._cv2.cvtColor(image, self._cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(gray, 1.2)
            if len(faces) == 0:
                return None
            # Evaluate only the first detected face to keep per-frame latency bounded.
            bx, by, bw, bh = faces[0]
            return int(bx), int(by), int(bw), int(bh)

        self._ensure_landmarker()
        rgb = self._cv2.cvtColor(image, self._cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        lms = result.face_landmarks[0]
        xs = [lm.x * frame_width for lm in lms]
        ys = [lm.y * frame_height for lm in lms]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        return int(x1), int(y1), int(x2 - x1), int(y2 - y1)

    def predict(
        self,
        image: Any,
        face_bbox: tuple[int, int, int, int] | list[int] | None = None,
    ) -> SignalScore:
        """Estimate head pose from a BGR frame without mutating the input image."""
        if image is None or getattr(image, "size", 0) == 0:
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "no_face"},
            )

        frame_height, frame_width = image.shape[:2]
        if face_bbox is not None and len(face_bbox) == 4:
            raw_bbox: tuple[int, int, int, int] | None = (
                int(face_bbox[0]),
                int(face_bbox[1]),
                int(face_bbox[2]),
                int(face_bbox[3]),
            )
        else:
            raw_bbox = self._detect_primary_face_bbox(image, frame_width, frame_height)
        if raw_bbox is None:
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "no_face"},
            )

        x, y, w, h = _scale_and_clamp_bbox(raw_bbox, 1.5, frame_width, frame_height)
        if w <= 0 or h <= 0:
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "no_face"},
            )

        face_crop = image[y : y + h, x : x + w]
        resized = self._cv2.resize(face_crop, (224, 224))
        rgb = self._cv2.cvtColor(resized, self._cv2.COLOR_BGR2RGB)
        tensor = self._transform(self._pil_image.fromarray(rgb)).unsqueeze(0).to(self._device)

        with self._torch.no_grad():
            roll_t, yaw_t, pitch_t = self._pose_estimator(tensor)

        if roll_t.numel() == 0:
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "no_face"},
            )

        roll = float(roll_t[0].item())
        yaw = float(yaw_t[0].item())
        pitch = float(pitch_t[0].item())
        if not (math.isfinite(yaw) and math.isfinite(pitch) and math.isfinite(roll)):
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "invalid_output"},
            )
        focus_score, dist = headpose_to_focus_score(
            yaw,
            pitch,
            max_deviation_degrees=self.config.max_deviation_degrees,
        )
        return SignalScore(
            name=self.name,
            score=focus_score,
            confidence=1.0,
            metadata={
                "roll": roll,
                "yaw": yaw,
                "pitch": pitch,
                "distance_deg": dist,
                "bbox": [x, y, w, h],
            },
        )
