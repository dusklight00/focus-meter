# Architecture

## Overview

Focus Meter is a `src/`-layout Python package (`focus_meter`) that estimates student attentiveness as a scalar score in `[0, 1]` over a configurable sliding time window. It separates **detectors** (single-signal inference), **pipelines** (per-modality orchestration), **temporal aggregation** (`FocusMeter`), **UI** (`apps/web/app.py`), and **offline training** (`scripts/train_vocal_emotion.py`).

```
                  ┌────────────────────────────────────┐
                  │   FocusMeter (pipeline/aggregator) │
                  │   Sliding window (default 30s)     │
                  │   Dynamic visual/audio re-weighting│
                  └──────────────────┬─────────────────┘
              ┌──────────────────────┴──────────────────────┐
              ▼                                             ▼
   ┌───────────────────────┐                     ┌───────────────────────┐
   │    VisualPipeline     │                     │     AudioPipeline     │
   │  (pipeline/visual.py) │                     │  (pipeline/audio.py)  │
   │  Dynamic active-avg   │                     │  Dynamic active-avg   │
   └───────────┬───────────┘                     └───────────┬───────────┘
     ┌─────────┼─────────┐                             ┌─────┴─────┐
     ▼         ▼         ▼                             ▼           ▼
Drowsiness  Headpose  FacialEmotion              SpeechToText  VocalEmotion
(MediaPipe) (PyTorch)   (FER)                     └─►Offensive (Keras 1D-CNN)
                                                     (RoBERTa)
```

## Core Contracts (`schemas.py`, `detectors/base.py`, `config.py`)

- **`SignalScore`**: Frozen dataclass `(name, score: float | None, confidence: float, metadata: dict)`. Scores are validated to `[0.0, 1.0]`. A `None` score indicates a missing/unusable observation (no face detected, silent audio) rather than a zero focus penalty.
- **`ModalityResult`**: Frozen dataclass `(modality, score: float | None, signals: dict[str, SignalScore], timestamp: float)`.
- **`FocusSnapshot`**: Frozen dataclass containing `focus_score`, `visual_score`, `audio_score`, active sample counts, and latest modality results.
- **`FocusMeterConfig`**: Pydantic models loaded from `configs/default.yaml` via `load_config()`.
- **CWD-independent paths (`utils/paths.py`)**: `resolve_project_path()` resolves relative model/config paths against the repo root (or `FOCUS_METER_ROOT` env var).

## Pipelines and Scoring

### Temporal Aggregator (`src/focus_meter/pipeline/aggregator.py`)
- `FocusMeter` holds bounded `deque[ModalityResult]` windows for visual and audio readings, pruning entries older than `now - window_seconds`.
- Both `visual_pipeline` and `audio_pipeline` are lazily initialized on first use (so visual-only or audio-only sessions do not load unused models).
- `get_focus()` averages non-`None` modality scores in the active window and dynamically re-weights `visual_weight` and `audio_weight` over available modalities.

### Visual Pipeline (`src/focus_meter/pipeline/visual.py`)
Runs three non-mutating detectors on an OpenCV BGR frame and computes a weighted average over active (non-`None`) signals:

1. **Drowsiness (`detectors/drowsiness.py`)**: MediaPipe FaceMesh computes bounding-box `EAR` (average of left/right eyes) and `YAR` (mouth). Flags drowsiness (`score = 0.0`) when `EAR < ear_threshold` **or** `YAR > yar_threshold`, else `1.0`. Guards `width <= 0` and missing faces (`score = None`).
2. **Head pose (`detectors/headpose.py`, `detectors/headpose_net.py`)**: OpenCV LBP cascade + vendored PyTorch `Network` (`models/headpose/model-b66.pkl`, MIT license). Maps `sqrt(yaw^2 + pitch^2)` against `max_deviation_degrees` (default `25°`) into `[0.0, 1.0]`. Never mutates the input image.
3. **Facial emotion (`detectors/facial_emotion.py`)**: `fer.FER(mtcnn=True)` dominant emotion. Maps configured `focused_emotions` (`neutral`, `sad`, `fear`) to `1.0`, others to `0.0`, and missing faces to `score = None`.

### Audio Pipeline (`src/focus_meter/pipeline/audio.py`)
Runs two signals on a `.wav` file and dynamically weights active (non-`None`) scores:

1. **Speech-to-text + Offensive language (`detectors/speech_to_text.py`, `detectors/offensive_language.py`)**: Transcribes audio via `SpeechRecognition` (returning `None` on silence or API error instead of crashing), then scores text with HuggingFace `cardiffnlp/twitter-roberta-base-offensive` (`score = 1.0 - P(offensive)`). Uses local default labels unless `fetch_remote_mapping: true`.
2. **Vocal emotion (`detectors/vocal_emotion.py`)**: Extracts 13 MFCCs over a 2.5 s window (`sr=44100`, `offset=0.5`), pads/truncates cleanly to `(1, 216)`, and runs the cached Keras 1D-CNN (`models/vocal_emotion/model.h5`, `encoder.pkl`). Maps configured `focused_emotions` (`neutral`, `sad`, `fearful`) to `1.0`, others to `0.0`.

### UI, CLI, and Offline Training
- **CLI (`src/focus_meter/cli.py`)**: `focus-meter --image <path> --audio <path> [--config <yaml>] [--format json|text]`.
- **Web UI (`apps/web/app.py`)**: Streamlit app wired to `FocusMeter` with start/stop monitoring, safe webcam/video capture teardown, `audio_recorder_streamlit` integration, and `draw_focus_overlay()` rendering.
- **Training (`scripts/train_vocal_emotion.py`)**: Standalone CLI script to train the Keras 1D-CNN on RAVDESS-format datasets, fitting `LabelEncoder` once across all labels before `train_test_split`.

## Remaining Technical Debt / Future Improvements

- **Redundant face detection:** Visual detectors currently run MediaPipe FaceMesh, OpenCV LBP cascade, and MTCNN independently per frame; sharing one face detector or using MediaPipe FaceLandmarker + `solvePnP` would significantly improve FPS.
- **Framework sprawl:** Full `[all]` installation still pulls both PyTorch (headpose, RoBERTa) and TensorFlow/Keras (vocal emotion, `fer`/MTCNN). Migrating vocal emotion and facial emotion to PyTorch/ONNX would unify the runtime stack.
- **Offline STT:** `SpeechToTextDetector` uses Google Web Speech API (requires internet); swapping in local `faster-whisper` + VAD would make the entire pipeline offline-capable.
- **Model file storage:** `models/vocal_emotion/model.h5` (3.0 MB) and `models/headpose/model-b66.pkl` are still stored directly in git rather than Git LFS or a download script.
- **CI workflow:** No GitHub Actions workflow is configured yet to run `pytest` and `ruff check` on PRs.
