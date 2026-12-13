# Operations

## Prerequisites and Installation

Dependencies are managed via `pyproject.toml` and `uv` (Python `>=3.10`). Heavy ML libraries are split into optional extras so core development and unit testing stay fast and lightweight:

```bash
# Core package + unit tests & linter (fast, no heavy ML frameworks)
uv sync --extra dev

# Optional extras as needed:
uv sync --extra visual   # OpenCV, MediaPipe, PyTorch, FER/MTCNN
uv sync --extra audio    # SpeechRecognition, Transformers, Librosa, TensorFlow/Keras
uv sync --extra ui       # Streamlit, audio-recorder-streamlit
uv sync --extra all      # Everything
```

## Environment Variables and Secrets

| Variable | Purpose | Required |
|---|---|---|
| `FOCUS_METER_ROOT` | Override repository root used by `resolve_project_path()` for configs and models | No (auto-detected from package location) |

No API keys or secrets are required.

## External Network Dependencies

| Service | Target | Trigger |
|---|---|---|
| HuggingFace Hub | `cardiffnlp/twitter-roberta-base-offensive` | First instantiation of `OffensiveLanguageDetector` (cached locally by `transformers`) |
| GitHub Raw (optional) | `tweeteval/main/datasets/offensive/mapping.txt` | Only if `audio.offensive.fetch_remote_mapping: true` in config (defaults to `false`, using local labels) |
| Google Web Speech API | Via `SpeechRecognition.recognize_google()` | `SpeechToTextDetector.transcribe()` (returns `None` gracefully if offline) |

## Running Locally

All commands work from any working directory (paths are resolved relative to the project root):

```bash
# CLI evaluation on sample image and/or audio
.venv/bin/focus-meter --image tests/fixtures/sample3.jpg --audio tests/fixtures/sample.wav

# Visual-only or audio-only CLI evaluation
.venv/bin/focus-meter --image tests/fixtures/sample3.jpg --format text
.venv/bin/focus-meter --audio tests/fixtures/sample.wav --format json

# Streamlit web UI
.venv/bin/streamlit run apps/web/app.py

# Local WebSocket API bridge for the Google Meet Chrome extension
.venv/bin/python -m apps.api.server
# Then load apps/chrome-extension/ as an unpacked extension in chrome://extensions
```

### Offline Vocal Emotion Training

Place RAVDESS-formatted actor folders (`Actor_XX/*.wav`) in a local directory and run:

```bash
.venv/bin/python scripts/train_vocal_emotion.py \
  --dataset-dir path/to/ravdess \
  --output-model models/vocal_emotion/model.h5 \
  --output-encoder models/vocal_emotion/encoder.pkl \
  --epochs 100
```

## Testing and Linting

```bash
.venv/bin/pytest            # Fast unit tests (no ML model downloads required)
.venv/bin/ruff check .      # Lint across src/, tests/, apps/, scripts/
```

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` for `cv2`, `mediapipe`, `torch`, `fer`, `librosa`, or `streamlit` | Only core/dev extras installed | Install the needed extra: `uv sync --extra visual` / `--extra audio` / `--extra ui` / `--extra all` |
| `FileNotFoundError` for `models/...` when running from outside repo | Package installed non-editably without `FOCUS_METER_ROOT` | Set `FOCUS_METER_ROOT=/path/to/focus-meter` or pass `--config` with absolute model paths |
| `offensive_language` returns `score: null` (`reason: no_speech`) | Silent audio clip or offline environment blocking Google Web Speech API | Expected graceful degradation; `AudioPipeline` automatically re-weights to `vocal_emotion` |
