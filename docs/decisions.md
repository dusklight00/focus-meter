# Decisions

Short record of architectural and implementation decisions, newest first.

## 2026-12 — Restructure into `src/focus_meter/` package with optional extras and sliding-window aggregation
- **What:** Replaced flat root scripts and `services/` folders with a standard `src/focus_meter/` package (`pyproject.toml`, `configs/default.yaml`, typed `schemas.py`/`config.py`, `detectors/`, `pipeline/`, `apps/web/`, `scripts/`, `tests/`). Removed duplicate `features copy.json` / `labels copy.json`, unreferenced `.h5` checkpoints, and unused vendored demo files.
- **Why:** Eliminates CWD-relative path breakage, import-time side effects, mixed training/inference code, and framework coupling. Optional extras (`visual`, `audio`, `ui`, `dev`) let unit tests and linting run without installing PyTorch + TensorFlow.
- **Key behavioral fixes:**
  - Fixed `FocusMeter` missing `visual_focus_sum` and double-averaged audio bug, adding a configurable sliding time window (`window_seconds: 30.0`) with dynamic re-weighting when a modality or signal returns `None`.
  - Fixed `DrowsinessDetector` to flag drowsiness on `EAR < threshold OR YAR > threshold` (previously `and`).
  - Made frame evaluation non-mutating (visualization moved to `utils/visualization.py`).
  - Fixed `VocalEmotionDetector` 2D `np.pad` bug and `SpeechToTextDetector` crash on silence/offline errors.

## 2024-01 — Emotion-to-focus mapping treats neutral, sad, and fear as focused
- **What:** Both `FacialEmotionDetector` and `VocalEmotionDetector` default to treating `neutral`, `sad`, and `fear`/`fearful` as focused (`1.0`), configurable in `configs/default.yaml`.
- **Why:** Heuristic classifying subdued/non-disruptive affective states as attentive during a lecture; externalized to config so it can be tuned without code changes.

## 2024-01 — Vendor lightweight PyTorch head pose CNN (`model-b66.pkl`)
- **What:** Retained the lightweight PyTorch `Network` architecture (`src/focus_meter/detectors/headpose_net.py`, MIT license in `models/headpose/LICENSE`) and pre-trained `model-b66.pkl` while removing the vendored CLI/training scripts.
- **Why:** Fast CPU inference (~0.88 MB weights) without external package dependencies.
