"""Streamlit web interface for real-time Focus Meter monitoring."""

from __future__ import annotations

import hashlib
import tempfile
import time
from pathlib import Path
from typing import Any

from focus_meter.config import FocusMeterConfig, load_config
from focus_meter.pipeline.aggregator import FocusMeter
from focus_meter.schemas import FocusSnapshot, ModalityResult
from focus_meter.utils.visualization import draw_focus_overlay

try:
    import cv2
except ImportError:  # pragma: no cover - optional runtime dependency
    cv2 = None  # type: ignore[assignment]

try:
    import streamlit as st
except ImportError:  # pragma: no cover - optional runtime dependency
    st = None  # type: ignore[assignment]

try:
    from audio_recorder_streamlit import audio_recorder
except ImportError:  # pragma: no cover - optional runtime dependency
    audio_recorder = None


def format_score(score: float | None) -> str:
    """Format a normalized [0, 1] score as a percentage string."""
    if score is None:
        return "N/A"
    return f"{score * 100:.1f}%"


def process_recorded_audio(focus_meter: FocusMeter, audio_bytes: bytes) -> ModalityResult:
    """Persist recorded WAV bytes to a temporary file and feed the audio pipeline."""
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(audio_bytes)
        return focus_meter.add_audio_feed(temp_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def _get_or_create_focus_meter(config_path: str | None) -> FocusMeter:
    """Initialize and cache FocusMeter in Streamlit session state."""
    cached_path = st.session_state.get("focus_meter_config_path")
    if "focus_meter" not in st.session_state or cached_path != config_path:
        if config_path and not Path(config_path).exists():
            st.warning(f"Config path does not exist: {config_path}. Using default settings.")
        try:
            cfg = load_config(config_path or None)
        except Exception as exc:
            st.error(f"Failed to load configuration: {exc}. Falling back to defaults.")
            cfg = FocusMeterConfig()
        st.session_state["focus_meter"] = FocusMeter(config=cfg)
        st.session_state["focus_meter_config_path"] = config_path
    return st.session_state["focus_meter"]


def _render_snapshot_metrics(container: Any, snapshot: FocusSnapshot) -> None:
    """Render overall focus metrics and per-signal breakdown into a placeholder."""
    with container.container():
        m1, m2, m3 = st.columns(3)
        m1.metric("Overall Focus", format_score(snapshot.focus_score))
        m2.metric(
            "Visual Focus",
            format_score(snapshot.visual_score),
            help=f"{snapshot.visual_samples} sample(s) in active window",
        )
        m3.metric(
            "Audio Focus",
            format_score(snapshot.audio_score),
            help=f"{snapshot.audio_samples} sample(s) in active window",
        )

        col_vis, col_aud = st.columns(2)
        with col_vis:
            st.subheader("Visual Signals")
            if snapshot.latest_visual and snapshot.latest_visual.signals:
                for signal in snapshot.latest_visual.signals.values():
                    st.write(
                        f"**{signal.name}**: {format_score(signal.score)} "
                        f"(conf: {signal.confidence:.2f})"
                    )
                    if signal.metadata:
                        st.caption(str(signal.metadata))
            else:
                st.caption("No visual signals recorded yet.")

        with col_aud:
            st.subheader("Audio Signals")
            if snapshot.latest_audio and snapshot.latest_audio.signals:
                for signal in snapshot.latest_audio.signals.values():
                    st.write(
                        f"**{signal.name}**: {format_score(signal.score)} "
                        f"(conf: {signal.confidence:.2f})"
                    )
                    if signal.metadata:
                        st.caption(str(signal.metadata))
            else:
                st.caption("No audio signals recorded yet.")


def _append_history_point(snapshot: FocusSnapshot, max_points: int = 120) -> list[dict[str, Any]]:
    """Append a FocusSnapshot reading to session history for live charting."""
    history: list[dict[str, Any]] = st.session_state.setdefault("focus_history", [])
    vis_signals = snapshot.latest_visual.signals if snapshot.latest_visual is not None else {}
    point = {
        "Focus": snapshot.focus_score,
        "Drowsiness": vis_signals["drowsiness"].score if "drowsiness" in vis_signals else None,
        "Head Pose": vis_signals["headpose"].score if "headpose" in vis_signals else None,
        "Facial Emotion": (
            vis_signals["facial_emotion"].score if "facial_emotion" in vis_signals else None
        ),
    }
    history.append(point)
    if len(history) > max_points:
        del history[:-max_points]
    return history


def _render_attention_chart(chart_placeholder: Any, history: list[dict[str, Any]]) -> None:
    """Render the rolling attention-over-time line chart when history is non-empty."""
    if not history:
        return
    with chart_placeholder.container():
        st.subheader("Attention Over Time")
        st.line_chart(history, use_container_width=True)


def _run_monitoring_loop(
    focus_meter: FocusMeter,
    enable_webcam: bool,
    camera_index: int,
    lecture_path: str,
    frame_interval: float,
    webcam_placeholder: Any,
    lecture_placeholder: Any,
    metrics_placeholder: Any,
    chart_placeholder: Any,
) -> None:
    """Stream frames while monitoring is active, always releasing video captures."""
    if cv2 is None:
        st.error("OpenCV (`cv2`) is required for video monitoring.")
        st.session_state["monitoring"] = False
        return

    webcam_cap = None
    lecture_cap = None

    try:
        webcam_cap = cv2.VideoCapture(camera_index) if enable_webcam else None
        lecture_cap = cv2.VideoCapture(lecture_path) if lecture_path else None

        if webcam_cap is not None and not webcam_cap.isOpened():
            st.warning(f"Could not open webcam at index {camera_index}.")
            webcam_cap.release()
            webcam_cap = None

        if lecture_cap is not None and not lecture_cap.isOpened():
            st.warning(f"Could not open lecture video: {lecture_path}")
            lecture_cap.release()
            lecture_cap = None

        if webcam_cap is None and lecture_cap is None:
            st.info(
                "No active video source available. Enable webcam or provide a lecture video path."
            )
            st.session_state["monitoring"] = False
            return

        # Clicking Stop triggers a Streamlit rerun that interrupts this loop.
        while st.session_state.get("monitoring", False):
            any_frame = False

            if webcam_cap is not None:
                ret, frame = webcam_cap.read()
                if ret and frame is not None:
                    any_frame = True
                    try:
                        focus_meter.add_visual_feed(frame)
                        snapshot = focus_meter.get_focus()
                        annotated = draw_focus_overlay(frame, snapshot)
                    except Exception as exc:
                        st.error(f"Visual processing failed: {exc}")
                        st.session_state["monitoring"] = False
                        break
                    webcam_placeholder.image(
                        annotated,
                        channels="BGR",
                        caption="Student Webcam",
                        use_container_width=True,
                    )
                    _render_snapshot_metrics(metrics_placeholder, snapshot)
                    history = _append_history_point(snapshot)
                    _render_attention_chart(chart_placeholder, history)
                else:
                    st.warning("Webcam stream ended or failed to read frame.")
                    st.session_state["monitoring"] = False
                    break

            if lecture_cap is not None:
                ret_lec, lecture_frame = lecture_cap.read()
                if ret_lec and lecture_frame is not None:
                    any_frame = True
                    lecture_placeholder.image(
                        lecture_frame,
                        channels="BGR",
                        caption="Lecture Feed",
                        use_container_width=True,
                    )
                else:
                    # Stop lecture playback gracefully when the file finishes.
                    lecture_cap.release()
                    lecture_cap = None

            if not any_frame:
                st.session_state["monitoring"] = False
                break

            if frame_interval > 0:
                time.sleep(frame_interval)
    except Exception as exc:
        st.error(f"Monitoring stopped due to an unexpected error: {exc}")
        st.session_state["monitoring"] = False
    finally:
        if webcam_cap is not None:
            webcam_cap.release()
        if lecture_cap is not None:
            lecture_cap.release()


def main() -> None:
    """Entry point for the Focus Meter Streamlit web app."""
    if st is None:
        raise RuntimeError("Streamlit is not installed. Install streamlit to run this app.")

    st.set_page_config(page_title="Focus Meter", layout="wide")
    st.title("Focus Meter")

    if "monitoring" not in st.session_state:
        st.session_state["monitoring"] = False
    if "last_audio_hash" not in st.session_state:
        st.session_state["last_audio_hash"] = None

    with st.sidebar:
        st.header("Configuration")
        config_path = st.text_input("Config YAML path (optional)", value="")
        enable_webcam = st.checkbox("Enable webcam", value=True)
        camera_index = int(st.number_input("Webcam index", min_value=0, value=0, step=1))
        lecture_path = st.text_input("Lecture video path (optional)", value="").strip()
        frame_interval = st.slider(
            "Frame interval (seconds, 0 = max FPS)",
            min_value=0.0,
            max_value=2.0,
            value=0.05,
            step=0.05,
        )

        focus_meter = _get_or_create_focus_meter(config_path.strip() or None)

        col_start, col_stop = st.columns(2)
        if col_start.button("Start", use_container_width=True):
            st.session_state["monitoring"] = True
        if col_stop.button("Stop", use_container_width=True):
            st.session_state["monitoring"] = False

        if st.button("Reset Window", use_container_width=True):
            focus_meter.reset()
            st.session_state["last_audio_hash"] = None
            st.session_state["focus_history"] = []

    metrics_placeholder = st.empty()
    chart_placeholder = st.empty()
    col_lecture, col_webcam = st.columns(2)

    with col_lecture:
        lecture_placeholder = st.empty()

    with col_webcam:
        webcam_placeholder = st.empty()
        if audio_recorder is not None:
            audio_bytes = audio_recorder(text="Record audio clip")
            if audio_bytes:
                st.audio(audio_bytes, format="audio/wav")
                # Avoid re-scoring identical bytes across Streamlit reruns.
                audio_hash = hashlib.sha256(audio_bytes).hexdigest()
                if audio_hash != st.session_state["last_audio_hash"]:
                    try:
                        process_recorded_audio(focus_meter, audio_bytes)
                        st.session_state["last_audio_hash"] = audio_hash
                    except Exception as exc:
                        st.error(f"Failed to process recorded audio: {exc}")
        else:
            st.info("Install `audio-recorder-streamlit` to enable in-browser audio recording.")

    _render_snapshot_metrics(metrics_placeholder, focus_meter.get_focus())
    _render_attention_chart(chart_placeholder, st.session_state.get("focus_history", []))

    if st.session_state["monitoring"]:
        _run_monitoring_loop(
            focus_meter=focus_meter,
            enable_webcam=enable_webcam,
            camera_index=camera_index,
            lecture_path=lecture_path,
            frame_interval=frame_interval,
            webcam_placeholder=webcam_placeholder,
            lecture_placeholder=lecture_placeholder,
            metrics_placeholder=metrics_placeholder,
            chart_placeholder=chart_placeholder,
        )


if __name__ == "__main__":
    main()
