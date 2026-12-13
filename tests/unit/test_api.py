"""Unit tests for the local HTTP + WebSocket API server (apps/api/server.py)."""

from __future__ import annotations

from typing import Any

import numpy as np
from apps.api.server import create_app
from starlette.testclient import TestClient

from focus_meter.config import FocusMeterConfig
from focus_meter.pipeline.aggregator import FocusMeter
from focus_meter.pipeline.visual import VisualPipeline
from focus_meter.schemas import SignalScore


class _StubVisualDetector:
    def __init__(self, name: str, score: float) -> None:
        self.name = name
        self._score = score

    def predict(self, image: Any) -> SignalScore:
        return SignalScore(name=self.name, score=self._score, confidence=1.0)


def _make_stub_app() -> Any:
    def _factory() -> FocusMeter:
        vp = VisualPipeline(
            detectors={
                "drowsiness": _StubVisualDetector("drowsiness", 1.0),
                "headpose": _StubVisualDetector("headpose", 0.7),
                "facial_emotion": _StubVisualDetector("facial_emotion", 1.0),
            }
        )
        return FocusMeter(config=FocusMeterConfig(), visual_pipeline=vp)

    def _decoder(payload: bytes) -> Any:
        if payload == b"FAKE_JPEG":
            return np.zeros((16, 16, 3), dtype=np.uint8)
        return None

    return create_app(meter_factory=_factory, frame_decoder=_decoder)


def test_health_endpoint() -> None:
    client = TestClient(_make_stub_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "service": "focus-meter"}


def test_websocket_frame_and_reset() -> None:
    client = TestClient(_make_stub_app())
    with client.websocket_connect("/ws/focus") as ws:
        ws.send_bytes(b"FAKE_JPEG")
        msg = ws.receive_json()
        assert msg["type"] == "snapshot"
        assert msg["data"]["visual_samples"] == 1
        assert abs(msg["data"]["focus_score"] - 0.9) < 1e-6

        ws.send_json({"action": "reset"})
        reset_msg = ws.receive_json()
        assert reset_msg["type"] == "snapshot"
        assert reset_msg["data"]["visual_samples"] == 0
        assert reset_msg["data"]["focus_score"] is None


def test_websocket_invalid_frame_and_ping() -> None:
    client = TestClient(_make_stub_app())
    with client.websocket_connect("/ws/focus") as ws:
        ws.send_bytes(b"NOT_AN_IMAGE")
        err = ws.receive_json()
        assert err["type"] == "error"

        ws.send_json({"action": "ping"})
        pong = ws.receive_json()
        assert pong == {"type": "pong"}


def test_http_frame_and_reset_endpoints() -> None:
    import base64

    client = TestClient(_make_stub_app())
    b64 = base64.b64encode(b"FAKE_JPEG").decode("ascii")
    resp = client.post(
        "/api/frame",
        json={"session_id": "tab-1", "image_b64": f"data:image/jpeg;base64,{b64}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["type"] == "snapshot"
    assert abs(body["data"]["focus_score"] - 0.9) < 1e-6

    reset_resp = client.post("/api/reset?session_id=tab-1")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["data"]["visual_samples"] == 0
