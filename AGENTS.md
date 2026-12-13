# Focus Meter

Multimodal student attentiveness estimator in Python combining visual signals (drowsiness, head pose, facial emotion) and audio signals (speech-to-text + offensive language detection, vocal emotion) into a `[0, 1]` sliding-window focus score.

## Repo map

| Path | Role |
|---|---|
| `pyproject.toml` | Package metadata, optional dependency extras (`visual`, `audio`, `ui`, `dev`, `all`), `ruff`, `pytest`, CLI script |
| `configs/default.yaml` | Thresholds (EAR/YAR, max headpose angle), modality weights, focused emotion sets, sliding window, model paths |
| `src/focus_meter/schemas.py` | Core data contracts: `SignalScore`, `ModalityResult`, `FocusSnapshot` |
| `src/focus_meter/config.py` | Typed Pydantic config models and `load_config()` |
| `src/focus_meter/detectors/` | Detector protocols (`base.py`) and implementations (`drowsiness.py`, `headpose.py`, `headpose_net.py`, `facial_emotion.py`, `speech_to_text.py`, `offensive_language.py`, `vocal_emotion.py`) |
| `src/focus_meter/pipeline/` | `VisualPipeline`, `AudioPipeline`, and sliding-window `FocusMeter` aggregator (`aggregator.py`) |
| `src/focus_meter/utils/` | CWD-independent `paths.py` and non-mutating `visualization.py` |
| `src/focus_meter/cli.py` | `focus-meter` CLI entry point |
| `apps/web/app.py` | Streamlit web UI wired to `FocusMeter` |
| `apps/api/server.py` | Local HTTP + WebSocket API bridge (`ws://127.0.0.1:8000/ws/focus`) for browser extensions |
| `apps/chrome-extension/` | Manifest V3 Chrome extension for Google Meet (taps self-view `<video>`, streams to local API) |
| `scripts/train_vocal_emotion.py` | Offline Keras 1D-CNN training script for vocal emotion |
| `models/` | Pre-trained weights (`models/headpose/model-b66.pkl`, `lbpcascade_frontalface_improved.xml`, `LICENSE`; `models/vocal_emotion/model.h5`, `encoder.pkl`) |
| `tests/` | Unit tests (`tests/unit/`) and sample fixtures (`tests/fixtures/`) |
| `docs/` | Detailed documentation ([architecture](docs/architecture.md), [operations](docs/operations.md), [decisions](docs/decisions.md)) |
| `graphify-out/` | Auto-generated Graphify knowledge graph (`graph.json`, `GRAPH_REPORT.md`, `graph.html`) |

## Key commands

```bash
uv sync --extra dev                         # Lightweight core + test/lint env
uv sync --extra all                         # Full ML + Streamlit UI env
.venv/bin/pytest                            # Run unit tests (no ML downloads needed)
.venv/bin/ruff check .                      # Lint codebase
.venv/bin/focus-meter --help                # CLI entry point
.venv/bin/streamlit run apps/web/app.py     # Launch Streamlit UI
.venv/bin/python -m apps.api.server         # Start local WebSocket API for Chrome extension
graphify update .                           # Rebuild AST knowledge graph
```

## Workflow

- Default branch: `main` (`origin/main`). Work on feature/fix branches; do not push directly to `main`.
- No CI/CD pipeline is configured yet; run `pytest` and `ruff check .` locally before committing.

## Conventions

- **Package layout:** All runtime code lives under `src/focus_meter/`. Offline training scripts belong in `scripts/`, apps in `apps/`, tests in `tests/`.
- **Detector contract:** Every detector implements a protocol in `src/focus_meter/detectors/base.py`, lazy-imports heavy ML libraries inside `__init__`, never mutates input images in-place, and returns `SignalScore(score=None, confidence=0.0)` when input is missing/unusable instead of crashing.
- **No import-time side effects:** No module may load models or run inference at import time.
- **Paths & config:** Resolve all relative paths through `focus_meter.utils.paths.resolve_project_path()` (supports `FOCUS_METER_ROOT` env var). Put thresholds and weights in `configs/default.yaml`, not magic numbers in code.
- **Comments:** Write comments in English. Explain *why* (constraint, threshold rationale, gotcha), not *what*. Remove commented-out code blocks, do not add changelog notes or secrets, attach an owner or issue number to `TODO`s, and keep comments in sync with code.

## Keeping docs current

Update docs in the same change when:
- Modules, scoring formulas, pipelines, or known issues change -> `docs/architecture.md`
- Dependencies, run commands, model paths, or external services change -> `docs/operations.md`
- Non-obvious architecture or modeling choices are made -> `docs/decisions.md`
- New time-wasting gotchas or conventions appear -> `AGENTS.md`
- Code files change -> run `graphify update .` (also automated by git hooks)

## Knowledge graph

Query `graphify-out/graph.json` before broad grepping: `graphify def NAME`, `graphify callers NAME`, `graphify callees NAME`, `graphify explain "X"`, `graphify path "A" "B"`, or `graphify section "Heading"`. See `.agents/rules/graphify.md`.
