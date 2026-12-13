"""Unit tests for Streamlit web app pure helper functions."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from focus_meter.schemas import ModalityResult
from focus_meter.utils.paths import resolve_project_path


def _load_web_app_module() -> ModuleType:
    app_path = resolve_project_path("apps/web/app.py")
    spec = importlib.util.spec_from_file_location("focus_meter_web_app", app_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


web_app = _load_web_app_module()


class TestFormatScore:
    def test_none_returns_na(self) -> None:
        assert web_app.format_score(None) == "N/A"

    @pytest.mark.parametrize(
        ("score", "expected"),
        [
            (0.0, "0.0%"),
            (0.5, "50.0%"),
            (0.756, "75.6%"),
            (1.0, "100.0%"),
        ],
    )
    def test_formats_percentage(self, score: float, expected: str) -> None:
        assert web_app.format_score(score) == expected


class TestProcessRecordedAudio:
    def test_cleans_up_temp_wav_on_success(self) -> None:
        seen_paths: list[Path] = []
        payload = b"RIFFfakewavbytes"

        class _StubMeter:
            def add_audio_feed(self, audio_path: Path) -> ModalityResult:
                seen_paths.append(audio_path)
                assert audio_path.exists()
                assert audio_path.suffix == ".wav"
                assert audio_path.read_bytes() == payload
                return ModalityResult(modality="audio", score=0.9, timestamp=10.0)

        result = web_app.process_recorded_audio(_StubMeter(), payload)
        assert result.score == pytest.approx(0.9)
        assert len(seen_paths) == 1
        assert not seen_paths[0].exists()

    def test_cleans_up_temp_wav_on_exception(self) -> None:
        seen_paths: list[Path] = []

        class _FailingMeter:
            def add_audio_feed(self, audio_path: Path) -> ModalityResult:
                seen_paths.append(audio_path)
                assert audio_path.exists()
                raise RuntimeError("audio pipeline failure")

        with pytest.raises(RuntimeError, match="audio pipeline failure"):
            web_app.process_recorded_audio(_FailingMeter(), b"RIFFdata")

        assert len(seen_paths) == 1
        assert not seen_paths[0].exists()
