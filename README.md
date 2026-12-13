# Focus Meter

An educational aid that estimates student attentiveness in classrooms (including support for students with diverse learning needs such as dyslexia and ADHD) by combining visual and audio cues into a `[0, 1]` sliding-window focus score.

## Flow Diagram

![flowchart](images/flowchart.png)

## Architecture

Focus Meter is structured as a Python package (`src/focus_meter/`) with pluggable detectors, dynamic missing-signal re-weighting, and a configurable sliding time window (`configs/default.yaml`):

- **Visual Pipeline (`src/focus_meter/pipeline/visual.py`)**
  - **Drowsiness** (`detectors/drowsiness.py`): MediaPipe FaceMesh EAR/YAR thresholding (`EAR < 0.20` or `YAR > 0.40`).
  - **Head Pose** (`detectors/headpose.py`): OpenCV LBP face cascade + lightweight PyTorch CNN (`models/headpose/model-b66.pkl`, MIT licensed) mapping `sqrt(yaw² + pitch²)` against a `25°` deviation threshold.
  - **Facial Emotion** (`detectors/facial_emotion.py`): `fer` (`FER(mtcnn=True)`) dominant emotion classification.
- **Audio Pipeline (`src/focus_meter/pipeline/audio.py`)**
  - **Speech-to-Text & Offensive Language** (`detectors/speech_to_text.py`, `detectors/offensive_language.py`): `SpeechRecognition` + HuggingFace `cardiffnlp/twitter-roberta-base-offensive`.
  - **Vocal Emotion** (`detectors/vocal_emotion.py`): Keras 1D-CNN on 13-MFCC features (`models/vocal_emotion/model.h5`, `encoder.pkl`).
- **Web UI (`apps/web/app.py`)**: Streamlit interface wired to `FocusMeter` with webcam/lecture video playback, audio recording, and live per-signal focus metrics.

## Quick Start

```bash
# Install core + dev tools (fast)
uv sync --extra dev
.venv/bin/pytest
.venv/bin/ruff check .

# Install full ML + UI stack
uv sync --extra all

# Evaluate sample image and audio via CLI
.venv/bin/focus-meter --image tests/fixtures/sample3.jpg --audio tests/fixtures/sample.wav

# Run the Streamlit UI
.venv/bin/streamlit run apps/web/app.py
```

## Documentation

- [AGENTS.md](AGENTS.md) — Repo map, commands, conventions, and knowledge graph usage
- [docs/architecture.md](docs/architecture.md) — Pipelines, data contracts, scoring formulas, and roadmap
- [docs/operations.md](docs/operations.md) — Installation extras, running locally, training, and troubleshooting
- [docs/decisions.md](docs/decisions.md) — Architectural and modeling decisions
