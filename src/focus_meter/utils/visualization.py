"""Pure OpenCV visualization helpers for rendering FocusSnapshot overlays."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from focus_meter.schemas import FocusSnapshot, SignalScore

_SIGNAL_LABELS: dict[str, str] = {
    "drowsiness": "Drowsiness",
    "headpose": "Head Pose",
    "facial_emotion": "Emotion",
}


def _score_color_bgr(score: float | None) -> tuple[int, int, int]:
    """Map a normalized focus score to a BGR status color (green / amber / red / gray)."""
    if score is None or not math.isfinite(score):
        return (180, 180, 180)
    if score >= 0.7:
        return (60, 190, 80)
    if score >= 0.4:
        return (0, 190, 240)
    return (50, 60, 220)


def _format_signal_line(key: str, signal: SignalScore) -> str:
    label = _SIGNAL_LABELS.get(key, key.replace("_", " ").title())
    if signal.score is None:
        return f"{label}: N/A"
    pct = int(round(signal.score * 100))
    detail = signal.metadata.get("emotion") or signal.metadata.get("label")
    if detail:
        return f"{label}: {pct}% ({detail})"
    return f"{label}: {pct}%"


def draw_focus_overlay(frame: Any, snapshot: FocusSnapshot) -> Any:
    """Return a new BGR frame annotated with the focus badge and visual signal statuses.

    Never mutates ``frame`` in-place.
    """
    if frame is None or getattr(frame, "ndim", 0) not in (2, 3) or frame.size == 0:
        raise ValueError("frame must be a non-empty 2D or 3D image array")

    # Lazy import keeps OpenCV optional for headless/audio-only environments.
    import cv2

    if frame.ndim == 2:
        annotated = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        annotated = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    else:
        annotated = frame.copy()
    height, width = annotated.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    badge_color = _score_color_bgr(snapshot.focus_score)

    if snapshot.focus_score is not None and math.isfinite(snapshot.focus_score):
        headline = f"Focus: {int(round(snapshot.focus_score * 100))}%"
    else:
        headline = "Focus: N/A"

    signal_lines: list[tuple[str, tuple[int, int, int]]] = []
    if snapshot.latest_visual is not None:
        signals = snapshot.latest_visual.signals
        # Render canonical visual signals in a stable order first, followed by any custom keys.
        ordered_keys = [k for k in ("drowsiness", "headpose", "facial_emotion") if k in signals]
        ordered_keys.extend(k for k in signals if k not in ordered_keys)
        for key in ordered_keys:
            sig = signals[key]
            signal_lines.append((_format_signal_line(key, sig), _score_color_bgr(sig.score)))

    margin = 12
    line_height = 24
    panel_width = min(max(240, width // 3), max(1, width - 2 * margin))
    panel_height = min(44 + len(signal_lines) * line_height + 10, max(1, height - 2 * margin))

    x1, y1 = margin, margin
    x2, y2 = min(width - 1, x1 + panel_width), min(height - 1, y1 + panel_height)

    if x1 < x2 and y1 < y2:
        # Semi-transparent dark backdrop keeps text legible across bright or busy webcam frames.
        backdrop = annotated.copy()
        cv2.rectangle(backdrop, (x1, y1), (x2, y2), (24, 24, 24), thickness=-1)
        cv2.addWeighted(backdrop, 0.72, annotated, 0.28, 0.0, dst=annotated)

        cv2.rectangle(annotated, (x1, y1), (min(x2, x1 + 6), y2), badge_color, thickness=-1)

        cv2.putText(
            annotated,
            headline,
            (x1 + 14, y1 + 30),
            font,
            0.75,
            badge_color,
            2,
            cv2.LINE_AA,
        )

        y_cursor = y1 + 56
        for text, color in signal_lines:
            if y_cursor > y2 - 6:
                break
            cv2.putText(
                annotated,
                text,
                (x1 + 14, y_cursor),
                font,
                0.52,
                color,
                1,
                cv2.LINE_AA,
            )
            y_cursor += line_height

    return annotated


def save_attention_plot(
    history: Sequence[FocusSnapshot],
    output_path: str | Path,
    title: str = "Attention Over Time",
) -> Path:
    """Save a time-series attention chart PNG from a sequence of FocusSnapshots."""
    if not history:
        raise ValueError("Cannot plot attention graph from an empty snapshot history")

    # Lazy-import matplotlib with Agg backend so headless CLI runs require no display.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    t0 = history[0].timestamp
    times = [snap.timestamp - t0 for snap in history]
    focus_vals = [
        snap.focus_score
        if snap.focus_score is not None and math.isfinite(snap.focus_score)
        else math.nan
        for snap in history
    ]

    signal_series: dict[str, list[float]] = {
        "drowsiness": [],
        "headpose": [],
        "facial_emotion": [],
        "offensive_language": [],
        "vocal_emotion": [],
    }
    for snap in history:
        vis_signals = snap.latest_visual.signals if snap.latest_visual is not None else {}
        aud_signals = snap.latest_audio.signals if snap.latest_audio is not None else {}
        merged = {**vis_signals, **aud_signals}
        for key, series in signal_series.items():
            sig = merged.get(key)
            if sig is not None and sig.score is not None and math.isfinite(sig.score):
                series.append(sig.score)
            else:
                series.append(math.nan)

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=130)
    ax.plot(
        times,
        focus_vals,
        label="Focus Score",
        color="#2563eb",
        linewidth=2.6,
        marker="o",
        markersize=4,
    )

    styles = {
        "drowsiness": ("Drowsiness", "#16a34a", "--"),
        "headpose": ("Head Pose", "#ea580c", "-."),
        "facial_emotion": ("Facial Emotion", "#9333ea", ":"),
        "offensive_language": ("Offensive Lang", "#dc2626", "--"),
        "vocal_emotion": ("Vocal Emotion", "#0891b2", ":"),
    }
    for key, (label, color, linestyle) in styles.items():
        values = signal_series[key]
        if any(math.isfinite(v) for v in values):
            ax.plot(
                times,
                values,
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=1.5,
                alpha=0.85,
            )

    ax.axhline(0.7, color="#16a34a", linestyle=":", linewidth=0.8, alpha=0.45)
    ax.axhline(0.4, color="#dc2626", linestyle=":", linewidth=0.8, alpha=0.45)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Attentiveness Score [0, 1]")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return target


def draw_attention_graph_panel(
    history: Sequence[FocusSnapshot],
    width: int = 640,
    height: int = 220,
    fps: float | None = None,
) -> Any:
    """Render a live rolling attention-over-time BGR chart panel using OpenCV."""
    import cv2
    import numpy as np

    panel = np.full((height, width, 3), 24, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    pad_l, pad_r, pad_t, pad_b = 48, 16, 28, 28
    plot_w = max(1, width - pad_l - pad_r)
    plot_h = max(1, height - pad_t - pad_b)

    header = "Attention Over Time (live)"
    if fps is not None and math.isfinite(fps):
        header += f"  |  {fps:.1f} FPS"
    cv2.putText(panel, header, (pad_l, 19), font, 0.52, (235, 235, 235), 1, cv2.LINE_AA)

    # Horizontal gridlines at 0%, 40%, 70%, 100%.
    grid_levels = (
        (1.0, (70, 70, 70)),
        (0.7, (55, 110, 55)),
        (0.4, (55, 55, 120)),
        (0.0, (70, 70, 70)),
    )
    for level, color in grid_levels:
        y = int(pad_t + (1.0 - level) * plot_h)
        cv2.line(panel, (pad_l, y), (width - pad_r, y), color, 1, cv2.LINE_AA)
        cv2.putText(
            panel,
            f"{int(level * 100):3d}%",
            (4, y + 4),
            font,
            0.38,
            (165, 165, 165),
            1,
            cv2.LINE_AA,
        )

    # Legend along the bottom.
    legend_items = [
        ("Focus", (245, 130, 37)),
        ("HeadPose", (60, 140, 240)),
        ("Drowsy", (80, 200, 80)),
        ("Emotion", (230, 100, 180)),
    ]
    lx = pad_l
    for label, color in legend_items:
        cv2.line(panel, (lx, height - 10), (lx + 16, height - 10), color, 2, cv2.LINE_AA)
        cv2.putText(panel, label, (lx + 20, height - 6), font, 0.4, (210, 210, 210), 1, cv2.LINE_AA)
        lx += 95

    if len(history) < 2:
        return panel

    n = len(history)

    def _draw_series(
        values: list[float | None],
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        pts: list[tuple[int, int]] = []
        for idx, val in enumerate(values):
            if val is None or not math.isfinite(val):
                if len(pts) >= 2:
                    arr = np.array(pts, dtype=np.int32)
                    cv2.polylines(panel, [arr], False, color, thickness, cv2.LINE_AA)
                pts = []
                continue
            clamped = max(0.0, min(1.0, val))
            x = int(pad_l + (idx / (n - 1)) * plot_w)
            y = int(pad_t + (1.0 - clamped) * plot_h)
            pts.append((x, y))
        if len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32)
            cv2.polylines(panel, [arr], False, color, thickness, cv2.LINE_AA)

    def _sig_val(snap: FocusSnapshot, key: str) -> float | None:
        if snap.latest_visual is None:
            return None
        sig = snap.latest_visual.signals.get(key)
        return sig.score if sig is not None else None

    _draw_series([_sig_val(s, "drowsiness") for s in history], (80, 200, 80), 1)
    _draw_series([_sig_val(s, "headpose") for s in history], (60, 140, 240), 1)
    _draw_series([_sig_val(s, "facial_emotion") for s in history], (230, 100, 180), 1)
    _draw_series([s.focus_score for s in history], (245, 130, 37), 2)
    return panel
