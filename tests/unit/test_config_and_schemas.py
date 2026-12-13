"""Unit tests for configuration loading, schemas, and path resolution."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from focus_meter.config import AggregatorConfig, DrowsinessConfig, FocusMeterConfig, load_config
from focus_meter.schemas import ModalityResult, SignalScore
from focus_meter.utils.paths import get_project_root, resolve_project_path


class TestConfigLoading:
    def test_load_default_yaml(self) -> None:
        cfg = load_config()
        assert isinstance(cfg, FocusMeterConfig)
        assert cfg.aggregator.window_seconds == pytest.approx(30.0)
        assert cfg.aggregator.visual_weight == pytest.approx(0.5)
        assert cfg.aggregator.audio_weight == pytest.approx(0.5)
        assert cfg.visual.drowsiness.ear_threshold == pytest.approx(0.20)
        assert cfg.visual.drowsiness.yar_threshold == pytest.approx(0.40)
        assert cfg.visual.headpose.max_deviation_degrees == pytest.approx(25.0)
        assert cfg.visual.emotion.focused_emotions == ["neutral", "sad", "fear"]
        assert cfg.audio.vocal_emotion.max_pad_length == 216
        assert cfg.audio.vocal_emotion.focused_emotions == ["neutral", "sad", "fearful"]

    def test_load_config_fallback_when_missing(self, tmp_path: Path) -> None:
        missing = tmp_path / "nonexistent.yaml"
        cfg = load_config(missing)
        assert cfg == FocusMeterConfig()

    def test_load_config_custom_yaml(self, tmp_path: Path) -> None:
        custom = tmp_path / "custom.yaml"
        custom.write_text(
            "aggregator:\n"
            "  window_seconds: 15.0\n"
            "  visual_weight: 0.7\n"
            "  audio_weight: 0.3\n",
            encoding="utf-8",
        )
        cfg = load_config(custom)
        assert cfg.aggregator.window_seconds == pytest.approx(15.0)
        assert cfg.aggregator.visual_weight == pytest.approx(0.7)
        assert cfg.aggregator.audio_weight == pytest.approx(0.3)

    def test_load_config_rejects_directory(self, tmp_path: Path) -> None:
        with pytest.raises((ValueError, IsADirectoryError)):
            load_config(tmp_path)

    @pytest.mark.parametrize("content", ["- item1\n- item2\n", "just_a_string\n", "42\n"])
    def test_load_config_rejects_non_dict_yaml_root(
        self, tmp_path: Path, content: str
    ) -> None:
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(bad_yaml)

    def test_config_rejects_infinite_floats(self) -> None:
        with pytest.raises(ValidationError):
            AggregatorConfig(window_seconds=float("inf"))
        with pytest.raises(ValidationError):
            DrowsinessConfig(ear_threshold=float("inf"))


class TestSchemas:
    @pytest.mark.parametrize("score", [0.0, 0.25, 0.5, 1.0])
    def test_signal_score_valid_values(self, score: float) -> None:
        signal = SignalScore(name="drowsiness", score=score, confidence=0.9)
        assert signal.score == score
        assert signal.confidence == pytest.approx(0.9)

    def test_signal_score_allows_none(self) -> None:
        signal = SignalScore(name="drowsiness", score=None, confidence=0.0)
        assert signal.score is None
        assert signal.confidence == 0.0

    @pytest.mark.parametrize("bad_score", [-0.01, -1.0, 1.01, 2.0])
    def test_signal_score_out_of_range_raises(self, bad_score: float) -> None:
        with pytest.raises(ValueError, match="SignalScore.score"):
            SignalScore(name="headpose", score=bad_score)

    @pytest.mark.parametrize("bad_conf", [-0.1, 1.1])
    def test_signal_score_confidence_out_of_range_raises(self, bad_conf: float) -> None:
        with pytest.raises(ValueError, match="SignalScore.confidence"):
            SignalScore(name="headpose", score=0.5, confidence=bad_conf)

    def test_modality_result_defaults(self) -> None:
        result = ModalityResult(modality="visual", score=0.75)
        assert result.modality == "visual"
        assert result.score == pytest.approx(0.75)
        assert result.signals == {}
        assert isinstance(result.timestamp, float)

    @pytest.mark.parametrize("bad_score", [float("nan"), -0.1, 1.1, float("inf")])
    def test_modality_result_rejects_invalid_score(self, bad_score: float) -> None:
        with pytest.raises(ValueError):
            ModalityResult(modality="visual", score=bad_score)

    @pytest.mark.parametrize("bad_ts", [float("nan"), float("inf"), float("-inf")])
    def test_modality_result_rejects_non_finite_timestamp(self, bad_ts: float) -> None:
        with pytest.raises(ValueError):
            ModalityResult(modality="visual", score=0.5, timestamp=bad_ts)


class TestPaths:
    def test_get_project_root_points_to_repo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("FOCUS_METER_ROOT", raising=False)
        root = get_project_root()
        assert (root / "configs" / "default.yaml").exists()

    def test_get_project_root_honors_env_override(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("FOCUS_METER_ROOT", str(tmp_path))
        assert get_project_root() == tmp_path.resolve()

    def test_resolve_project_path_relative_and_absolute(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("FOCUS_METER_ROOT", str(tmp_path))
        expected = tmp_path.resolve() / "configs" / "default.yaml"
        assert resolve_project_path("configs/default.yaml") == expected

        abs_target = (tmp_path / "already_abs.bin").resolve()
        assert resolve_project_path(abs_target) == abs_target

    def test_resolve_project_path_expands_tilde(self) -> None:
        resolved = resolve_project_path("~/focus_meter_test.yaml")
        assert resolved == Path("~/focus_meter_test.yaml").expanduser()
