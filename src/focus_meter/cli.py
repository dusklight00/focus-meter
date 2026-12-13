"""Command-line interface for evaluating focus from an image and/or audio clip."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from focus_meter.config import load_config
from focus_meter.pipeline.aggregator import FocusMeter
from focus_meter.schemas import FocusSnapshot


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="focus-meter",
        description="Evaluate multimodal student attentiveness from an image and/or audio clip.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to a YAML configuration file.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to an image file to evaluate through the visual pipeline.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Path to a video file to sample and evaluate through the visual pipeline.",
    )
    parser.add_argument(
        "--webcam",
        type=int,
        nargs="?",
        const=0,
        default=None,
        help="Open live webcam (default camera index 0) with real-time OpenCV + attention graph.",
    )
    parser.add_argument(
        "--no-emotion",
        action="store_true",
        help="Skip FacialEmotionDetector (avoids loading TensorFlow/FER; lower RAM & higher FPS).",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=1.0,
        help="Frames per second to sample when using --video (default: 1.0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of sampled frames to evaluate from --video.",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="Path to a WAV audio file to evaluate through the audio pipeline.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Optional output image path (e.g. attention.png) for an attention-over-time graph.",
    )
    return parser


def _format_text(snapshot: FocusSnapshot) -> str:
    def _fmt(val: float | None) -> str:
        return f"{val:.3f}" if val is not None else "N/A"

    lines = [
        f"Focus Score : {_fmt(snapshot.focus_score)}",
        f"Visual Score: {_fmt(snapshot.visual_score)} (samples={snapshot.visual_samples})",
        f"Audio Score : {_fmt(snapshot.audio_score)} (samples={snapshot.audio_samples})",
    ]
    if snapshot.latest_visual is not None:
        lines.append("Visual Signals:")
        for key, sig in snapshot.latest_visual.signals.items():
            lines.append(f"  - {key}: {_fmt(sig.score)} (conf={sig.confidence:.2f})")
    if snapshot.latest_audio is not None:
        lines.append("Audio Signals:")
        for key, sig in snapshot.latest_audio.signals.items():
            lines.append(f"  - {key}: {_fmt(sig.score)} (conf={sig.confidence:.2f})")
    return "\n".join(lines)


def _json_default(obj: Any) -> Any:
    """Serialize numpy scalars/arrays and Paths to JSON-compatible primitives."""
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning a POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.image is None and args.video is None and args.audio is None and args.webcam is None:
        parser.error("Provide at least one of --image, --video, --audio, or --webcam.")

    if args.sample_fps <= 0:
        parser.error("--sample-fps must be positive.")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive.")

    if args.config is not None and not args.config.is_file():
        print(f"Error: config file not found: {args.config}", file=sys.stderr)
        return 1

    try:
        config = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Error: failed to load config: {exc}", file=sys.stderr)
        return 1

    if args.no_emotion:
        from focus_meter.detectors.drowsiness import DrowsinessDetector
        from focus_meter.detectors.headpose import HeadposeDetector
        from focus_meter.pipeline.visual import VisualPipeline

        visual_pipeline = VisualPipeline(
            config=config.visual,
            detectors={
                "drowsiness": DrowsinessDetector(config.visual.drowsiness),
                "headpose": HeadposeDetector(config.visual.headpose),
            },
        )
        meter = FocusMeter(config=config, visual_pipeline=visual_pipeline)
    else:
        meter = FocusMeter(config=config)
    history: list[FocusSnapshot] = []

    if args.webcam is not None:
        import time

        import cv2
        import numpy as np

        from focus_meter.utils.visualization import (
            draw_attention_graph_panel,
            draw_focus_overlay,
        )

        # Pre-load ML detectors before opening the camera to avoid GStreamer/LiteRT thread
        # contention and ensure the window appears immediately on the first frame.
        print("Loading visual detectors...", file=sys.stderr, flush=True)
        _ = meter.visual_pipeline.detectors

        cap = cv2.VideoCapture(args.webcam, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(args.webcam)
        if not cap.isOpened():
            print(f"Error: failed to open webcam index {args.webcam}", file=sys.stderr)
            return 1
        print(
            "Webcam opened. Press 'q' or 'Esc' to quit, 'r' to reset.",
            file=sys.stderr,
            flush=True,
        )

        window_name = "Focus Meter (q=quit, r=reset)"
        max_points = 120
        fps_ema: float | None = None
        try:
            while True:
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                meter.add_visual_feed(frame)
                snap = meter.get_focus()
                history.append(snap)
                if len(history) > max_points:
                    del history[:-max_points]

                elapsed = max(1e-6, time.perf_counter() - t0)
                inst_fps = 1.0 / elapsed
                fps_ema = inst_fps if fps_ema is None else 0.8 * fps_ema + 0.2 * inst_fps

                annotated = draw_focus_overlay(frame, snap)
                graph_panel = draw_attention_graph_panel(
                    history,
                    width=annotated.shape[1],
                    height=220,
                    fps=fps_ema,
                )
                combined = np.vstack([annotated, graph_panel])
                cv2.imshow(window_name, combined)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    meter.reset()
                    history.clear()
        finally:
            cap.release()
            cv2.destroyAllWindows()

        if args.plot is not None and history:
            from focus_meter.utils.visualization import save_attention_plot

            saved_path = save_attention_plot(history, args.plot)
            print(f"Saved attention graph to {saved_path}", file=sys.stderr)
        return 0

    if args.image is not None:
        if not args.image.is_file():
            print(f"Error: image file not found: {args.image}", file=sys.stderr)
            return 1
        # Lazy import so audio-only CLI invocations do not require OpenCV.
        import cv2

        frame = cv2.imread(str(args.image))
        if frame is None:
            print(f"Error: failed to decode image: {args.image}", file=sys.stderr)
            return 1
        meter.add_visual_feed(frame)
        history.append(meter.get_focus())

    video_end_ts: float | None = None
    if args.video is not None:
        if not args.video.is_file():
            print(f"Error: video file not found: {args.video}", file=sys.stderr)
            return 1
        import cv2

        cap = cv2.VideoCapture(str(args.video))
        if not cap.isOpened():
            print(f"Error: failed to open video: {args.video}", file=sys.stderr)
            return 1
        try:
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if native_fps <= 0.0:
                native_fps = 30.0
            stride = max(1, int(round(native_fps / args.sample_fps)))
            frame_idx = 0
            evaluated = 0
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if frame_idx % stride == 0:
                    ts = frame_idx / native_fps
                    meter.add_visual_feed(frame, timestamp=ts)
                    history.append(meter.get_focus(now=ts))
                    video_end_ts = ts
                    evaluated += 1
                    if args.max_frames is not None and evaluated >= args.max_frames:
                        break
                frame_idx += 1
        finally:
            cap.release()

    if args.audio is not None:
        if not args.audio.is_file():
            print(f"Error: audio file not found: {args.audio}", file=sys.stderr)
            return 1
        meter.add_audio_feed(args.audio, timestamp=video_end_ts)
        history.append(meter.get_focus(now=video_end_ts))

    snapshot = history[-1] if history else meter.get_focus(now=video_end_ts)

    if args.plot is not None:
        from focus_meter.utils.visualization import save_attention_plot

        plot_history = history or [snapshot]
        saved_path = save_attention_plot(plot_history, args.plot)
        print(f"Saved attention graph to {saved_path}", file=sys.stderr)

    if args.format == "text":
        print(_format_text(snapshot))
    else:
        print(json.dumps(asdict(snapshot), indent=2, default=_json_default))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
