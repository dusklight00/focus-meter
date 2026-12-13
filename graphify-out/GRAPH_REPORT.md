# Graph Report - focus-meter  (2026-12-13)

## Corpus Check
- 46 files · ~17,847 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 3, .pkl 2, .task 1)

## Summary
- 612 nodes · 1256 edges · 34 communities (22 shown, 12 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 138 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `c3cb4786`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- headpose.py
- ModalityResult
- app.py
- AudioPipeline
- Focus Meter
- vocal_emotion
- VocalEmotionDetector
- offensive_language.py
- VisualPipeline
- DrowsinessDetector
- train_vocal_emotion.py
- FocusSnapshot
- resolve_project_path
- focus-meter
- load_config
- schemas.py
- server.py
- test_api.py
- BaseModel
- create_app
- manifest.json
- content.js
- popup.js
- train
- test_web_helpers.py
- TestFormatScore
- Focus Meter Chrome Extension (Google Meet)
- parse_args

## God Nodes (most connected - your core abstractions)
1. `SignalScore` - 48 edges
2. `ModalityResult` - 37 edges
3. `FocusMeter` - 34 edges
4. `AudioPipeline` - 29 edges
5. `VisualPipeline` - 24 edges
6. `FocusSnapshot` - 20 edges
7. `main()` - 19 edges
8. `load_config()` - 19 edges
9. `resolve_project_path()` - 19 edges
10. `FakeClock` - 16 edges

## Surprising Connections (you probably didn't know these)
- `Conventions` --references--> `resolve_project_path()`  [INFERRED]
  AGENTS.md → src/focus_meter/utils/paths.py
- `Environment Variables and Secrets` --references--> `resolve_project_path()`  [INFERRED]
  docs/operations.md → src/focus_meter/utils/paths.py
- `Troubleshooting` --references--> `AudioPipeline`  [INFERRED]
  docs/operations.md → src/focus_meter/pipeline/audio.py
- `Visual Pipeline (`src/focus_meter/pipeline/visual.py`)` --references--> `Network`  [INFERRED]
  docs/architecture.md → src/focus_meter/detectors/headpose_net.py
- `2024-01 — Vendor lightweight PyTorch head pose CNN (`model-b66.pkl`)` --references--> `Network`  [INFERRED]
  docs/decisions.md → src/focus_meter/detectors/headpose_net.py

## Import Cycles
- None detected.

## Communities (34 total, 12 thin omitted)

### Community 0 - "headpose.py"
Cohesion: 0.12
Nodes (7): adjust_feature_order(), Bottleneck, conv_bn(), h_sigmoid, h_swish, load_snapshot(), Network

### Community 1 - "ModalityResult"
Cohesion: 0.07
Nodes (27): Architecture, Audio Pipeline (`src/focus_meter/pipeline/audio.py`), Overview, Pipelines and Scoring, Remaining Technical Debt / Future Improvements, Temporal Aggregator (`src/focus_meter/pipeline/aggregator.py`), UI, CLI, and Offline Training, Visual Pipeline (`src/focus_meter/pipeline/visual.py`) (+19 more)

### Community 2 - "app.py"
Cohesion: 0.15
Nodes (7): _append_history_point(), format_score(), main(), process_recorded_audio(), _render_attention_chart(), _render_snapshot_metrics(), _run_monitoring_loop()

### Community 3 - "AudioPipeline"
Cohesion: 0.09
Nodes (10): AudioConfig, AudioDetector, SpeechTranscriber, TextDetector, SpeechToTextDetector, AudioPipeline, StubAudioDetector, StubTextDetector (+2 more)

### Community 4 - "Focus Meter"
Cohesion: 0.08
Nodes (20): Conventions, Focus Meter, Keeping docs current, Key commands, Knowledge graph, Repo map, Workflow, Environment Variables and Secrets (+12 more)

### Community 5 - "vocal_emotion"
Cohesion: 0.05
Nodes (40): aggregator, audio_weight, visual_weight, window_seconds, audio, offensive, offensive_weight, vocal_emotion (+32 more)

### Community 6 - "VocalEmotionDetector"
Cohesion: 0.08
Nodes (11): 2024-01 — Emotion-to-focus mapping treats neutral, sad, and fear as focused, 2024-01 — Vendor lightweight PyTorch head pose CNN (`model-b66.pkl`), 2026-12 — Restructure into `src/focus_meter/` package with optional extras and sliding-window aggregation, Decisions, emotion_to_focus_score(), FacialEmotionDetector, pad_feature_1d(), vocal_emotion_to_focus_score() (+3 more)

### Community 7 - "offensive_language.py"
Cohesion: 0.12
Nodes (5): OffensiveConfig, _fetch_remote_labels(), OffensiveLanguageDetector, preprocess_tweet_text(), TestOffensiveTextPreprocessing

### Community 8 - "VisualPipeline"
Cohesion: 0.09
Nodes (7): VisualConfig, VisualDetector, HeadposeDetector, _scale_and_clamp_bbox(), VisualPipeline, StubVisualDetector, TestVisualPipeline

### Community 9 - "DrowsinessDetector"
Cohesion: 0.10
Nodes (7): compute_aspect_ratio(), compute_ear_yar(), DrowsinessDetector, _region_aspect_ratio(), headpose_to_focus_score(), TestDrowsinessMath, TestHeadposeMath

### Community 10 - "train_vocal_emotion.py"
Cohesion: 0.27
Nodes (4): _extract_feature(), _generate_label_wavefile(), _load_or_extract_dataset(), _pad_features()

### Community 12 - "FocusSnapshot"
Cohesion: 0.12
Nodes (11): _format_text(), FocusSnapshot, _StubFocusMeter, test_cli_plot_flag_writes_png(), test_directory_passed_to_audio_exits_one(), test_directory_passed_to_image_exits_one(), test_format_json_serializes_numpy_scalars_and_paths(), test_format_text_renders_scores_and_signals() (+3 more)

### Community 13 - "resolve_project_path"
Cohesion: 0.22
Nodes (3): get_project_root(), resolve_project_path(), TestPaths

### Community 17 - "load_config"
Cohesion: 0.22
Nodes (5): _get_or_create_focus_meter(), Core Contracts (`schemas.py`, `detectors/base.py`, `config.py`), FocusMeterConfig, load_config(), TestConfigLoading

### Community 18 - "schemas.py"
Cohesion: 0.07
Nodes (11): SignalScore, draw_attention_graph_panel(), draw_focus_overlay(), _format_signal_line(), save_attention_plot(), _score_color_bgr(), TestSchemas, TestDrawFocusOverlayValidation (+3 more)

### Community 20 - "test_api.py"
Cohesion: 0.18
Nodes (6): _make_stub_app(), _factory(), _StubVisualDetector, test_health_endpoint(), test_websocket_frame_and_reset(), test_websocket_invalid_frame_and_ping()

### Community 22 - "BaseModel"
Cohesion: 0.17
Nodes (6): AggregatorConfig, DrowsinessConfig, FacialEmotionConfig, HeadposeConfig, VocalEmotionConfig, _import_load_model()

### Community 23 - "create_app"
Cohesion: 0.20
Nodes (4): create_app(), ws_focus(), _decode_image_bytes(), _serialize_snapshot()

### Community 24 - "manifest.json"
Cohesion: 0.18
Nodes (10): action, default_popup, default_title, content_scripts, description, host_permissions, manifest_version, name (+2 more)

### Community 25 - "content.js"
Cohesion: 0.42
Nodes (9): applySettings(), captureAndSendFrame(), connectWebSocket(), drawSparkline(), findSelfVideo(), renderSnapshot(), restartCaptureLoop(), scoreColor() (+1 more)

### Community 26 - "popup.js"
Cohesion: 0.22
Nodes (9): DEFAULTS, fpsInput, fpsVal, persistAndPush(), resetBtn, sendToMeetTab(), statusEl, toggleBtn (+1 more)

### Community 27 - "train"
Cohesion: 0.36
Nodes (3): build_model(), _import_keras(), train()

## Knowledge Gaps
- **1 isolated node(s):** `focus-meter`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 240 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SignalScore` connect `schemas.py` to `AudioPipeline`, `Focus Meter`, `VocalEmotionDetector`, `offensive_language.py`, `VisualPipeline`, `DrowsinessDetector`, `config.py`, `FocusSnapshot`, `load_config`, `test_api.py`, `schemas.py`?**
  _High betweenness centrality (0.153) - this node is a cross-community bridge._
- **Are the 21 inferred relationships involving `SignalScore` (e.g. with `Repo map` and `Core Contracts (`schemas.py`, `detectors/base.py`, `config.py`)`) actually correct?**
  _`SignalScore` has 21 INFERRED edges - model-reasoned connections that need verification._
- **What connects `focus-meter` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `headpose.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1225071225071225 - nodes in this community are weakly interconnected._
- **Why does `ModalityResult` connect `ModalityResult` to `app.py`, `AudioPipeline`, `Focus Meter`, `VisualPipeline`, `config.py`, `FocusSnapshot`, `load_config`, `schemas.py`, `schemas.py`?**
  _High betweenness centrality (0.076) - this node is a cross-community bridge._
- **Are the 18 inferred relationships involving `ModalityResult` (e.g. with `Repo map` and `Core Contracts (`schemas.py`, `detectors/base.py`, `config.py`)`) actually correct?**
  _`ModalityResult` has 18 INFERRED edges - model-reasoned connections that need verification._
- **Should `ModalityResult` be split into smaller, more focused modules?**
  _Cohesion score 0.06885245901639345 - nodes in this community are weakly interconnected._