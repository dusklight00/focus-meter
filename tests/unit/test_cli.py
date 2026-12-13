"""Unit tests for the focus-meter CLI entry point."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from focus_meter import cli
from focus_meter.schemas import FocusSnapshot, ModalityResult, SignalScore


class _StubFocusMeter:
    """Lightweight FocusMeter replacement for CLI tests."""

    def __init__(self, snapshot: FocusSnapshot) -> None:
        self._snapshot = snapshot
        self.visual_calls: list[Any] = []
        self.audio_calls: list[Path] = []

    def add_visual_feed(self, image: Any, timestamp: float | None = None) -> ModalityResult:
        self.visual_calls.append(image)
        assert self._snapshot.latest_visual is not None
        return self._snapshot.latest_visual

    def add_audio_feed(self, audio_path: Path, timestamp: float | None = None) -> ModalityResult:
        self.audio_calls.append(audio_path)
        assert self._snapshot.latest_audio is not None
        return self._snapshot.latest_audio

    def get_focus(self, now: float | None = None) -> FocusSnapshot:
        return self._snapshot


def test_missing_inputs_exits_with_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2


def test_nonexistent_config_exits_one(tmp_path: Path) -> None:
    audio_file = tmp_path / "clip.wav"
    audio_file.write_bytes(b"RIFF")
    missing_cfg = tmp_path / "does_not_exist.yaml"

    assert cli.main(["--config", str(missing_cfg), "--audio", str(audio_file)]) == 1


def test_nonexistent_image_exits_one(tmp_path: Path) -> None:
    missing_img = tmp_path / "missing.jpg"
    assert cli.main(["--image", str(missing_img)]) == 1


def test_nonexistent_audio_exits_one(tmp_path: Path) -> None:
    missing_audio = tmp_path / "missing.wav"
    assert cli.main(["--audio", str(missing_audio)]) == 1


def test_directory_passed_to_image_exits_one(tmp_path: Path) -> None:
    assert cli.main(["--image", str(tmp_path)]) == 1


def test_directory_passed_to_audio_exits_one(tmp_path: Path) -> None:
    assert cli.main(["--audio", str(tmp_path)]) == 1


def test_format_json_serializes_numpy_scalars_and_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio_file = tmp_path / "clip.wav"
    audio_file.write_bytes(b"RIFF")

    audio_result = ModalityResult(
        modality="audio",
        score=0.8,
        signals={
            "vocal_emotion": SignalScore(
                name="vocal_emotion",
                score=0.8,
                confidence=0.95,
                metadata={
                    "prob": np.float32(0.95),
                    "class_idx": np.int64(2),
                    "is_focused": np.bool_(True),
                    "source": audio_file,
                },
            )
        },
        timestamp=1234.5,
    )
    snapshot = FocusSnapshot(
        focus_score=0.8,
        visual_score=None,
        audio_score=0.8,
        visual_samples=0,
        audio_samples=1,
        latest_audio=audio_result,
        timestamp=1234.5,
    )
    stub = _StubFocusMeter(snapshot)
    monkeypatch.setattr(cli, "FocusMeter", lambda config=None: stub)

    exit_code = cli.main(["--audio", str(audio_file), "--format", "json"])
    assert exit_code == 0
    assert stub.audio_calls == [audio_file]

    payload = json.loads(capsys.readouterr().out)
    assert payload["focus_score"] == pytest.approx(0.8)
    assert payload["audio_samples"] == 1
    meta = payload["latest_audio"]["signals"]["vocal_emotion"]["metadata"]
    assert meta["prob"] == pytest.approx(0.95, rel=1e-5)
    assert meta["class_idx"] == 2
    assert meta["is_focused"] is True
    assert meta["source"] == str(audio_file)


def test_format_text_renders_scores_and_signals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio_file = tmp_path / "clip.wav"
    audio_file.write_bytes(b"RIFF")

    audio_result = ModalityResult(
        modality="audio",
        score=0.75,
        signals={
            "offensive_language": SignalScore(
                name="offensive_language",
                score=0.75,
                confidence=0.9,
            )
        },
        timestamp=100.0,
    )
    snapshot = FocusSnapshot(
        focus_score=0.75,
        visual_score=None,
        audio_score=0.75,
        visual_samples=0,
        audio_samples=1,
        latest_audio=audio_result,
        timestamp=100.0,
    )
    stub = _StubFocusMeter(snapshot)
    monkeypatch.setattr(cli, "FocusMeter", lambda config=None: stub)

    exit_code = cli.main(["--audio", str(audio_file), "--format", "text"])
    assert exit_code == 0

    output = capsys.readouterr().out
    assert "Focus Score : 0.750" in output
    assert "Visual Score: N/A (samples=0)" in output
    assert "Audio Score : 0.750 (samples=1)" in output
    assert "offensive_language: 0.750 (conf=0.90)" in output


def test_cli_plot_flag_writes_png(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_file = tmp_path / "clip.wav"
    audio_file.write_bytes(b"RIFF")
    plot_file = tmp_path / "attention.png"

    snapshot = FocusSnapshot(
        focus_score=0.82,
        visual_score=None,
        audio_score=0.82,
        visual_samples=0,
        audio_samples=1,
        latest_audio=ModalityResult(
            modality="audio",
            score=0.82,
            signals={"vocal_emotion": SignalScore("vocal_emotion", 0.82)},
            timestamp=10.0,
        ),
        timestamp=10.0,
    )
    stub = _StubFocusMeter(snapshot)
    monkeypatch.setattr(cli, "FocusMeter", lambda config=None: stub)

    exit_code = cli.main(["--audio", str(audio_file), "--plot", str(plot_file)])
    assert exit_code == 0
    assert plot_file.is_file()
    assert plot_file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
