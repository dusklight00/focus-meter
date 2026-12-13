"""Local HTTP + WebSocket API bridge for the Focus Meter Chrome extension."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from focus_meter.config import FocusMeterConfig, load_config
from focus_meter.pipeline.aggregator import FocusMeter
from focus_meter.schemas import FocusSnapshot

logger = logging.getLogger(__name__)

# Cap inbound frame payloads to 2 MB to prevent accidental memory spikes from huge frames.
MAX_FRAME_BYTES = 2 * 1024 * 1024


def _decode_image_bytes(payload: bytes) -> Any:
    """Decode JPEG/PNG bytes into an OpenCV BGR ndarray, or return None on failure."""
    if not payload or len(payload) > MAX_FRAME_BYTES:
        return None
    import cv2

    buf = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return frame


def _serialize_snapshot(snapshot: FocusSnapshot) -> dict[str, Any]:
    """Convert FocusSnapshot to a JSON-safe dict for WebSocket clients."""

    def _default(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "tolist") and callable(obj.tolist):
            return obj.tolist()
        if hasattr(obj, "item") and callable(obj.item):
            return obj.item()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    return json.loads(json.dumps(asdict(snapshot), default=_default))


def create_app(
    config: FocusMeterConfig | None = None,
    meter_factory: Callable[[], FocusMeter] | None = None,
    frame_decoder: Callable[[bytes], Any] | None = None,
) -> Starlette:
    """Create the ASGI app serving `/health` and `/ws/focus` for browser extensions."""
    resolved_config = config or load_config()
    decode_fn = frame_decoder or _decode_image_bytes

    # Share a single VisualPipeline across sessions so ML weights load only once in RAM.
    shared_meter = meter_factory() if meter_factory is not None else FocusMeter(resolved_config)
    http_sessions: dict[str, FocusMeter] = {}

    def _get_session_meter(session_id: str) -> FocusMeter:
        meter = http_sessions.get(session_id)
        if meter is None:
            if meter_factory is not None:
                meter = meter_factory()
            else:
                meter = FocusMeter(
                    config=resolved_config,
                    visual_pipeline=shared_meter.visual_pipeline,
                )
            # Bound session table size so stale tabs cannot grow memory unbounded.
            if len(http_sessions) >= 32:
                http_sessions.pop(next(iter(http_sessions)))
            http_sessions[session_id] = meter
        return meter

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "focus-meter"})

    async def score_frame(request: Request) -> JSONResponse:
        """HTTP endpoint used by MV3 background service worker (bypasses Meet page CSP)."""
        content_type = request.headers.get("content-type", "")
        session_id = request.query_params.get("session_id", "default")
        if "application/json" in content_type:
            try:
                body = await request.json()
            except Exception:
                return JSONResponse(
                    {"type": "error", "message": "Invalid JSON body"}, status_code=400
                )
            session_id = str(body.get("session_id") or session_id)
            b64_data = str(body.get("image_b64") or "")
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64_data, validate=True)
            except Exception:
                return JSONResponse(
                    {"type": "error", "message": "Invalid base64 image"}, status_code=400
                )
        else:
            raw_bytes = await request.body()

        frame = await asyncio.to_thread(decode_fn, raw_bytes)
        if frame is None:
            return JSONResponse(
                {"type": "error", "message": "Invalid or oversized image frame"},
                status_code=400,
            )

        session_meter = _get_session_meter(session_id)
        try:
            await asyncio.to_thread(session_meter.add_visual_feed, frame)
            snap = session_meter.get_focus()
        except Exception as exc:
            logger.warning("Frame evaluation failed: %s", exc)
            return JSONResponse(
                {"type": "error", "message": "Visual evaluation failed"},
                status_code=500,
            )
        return JSONResponse({"type": "snapshot", "data": _serialize_snapshot(snap)})

    async def reset_session(request: Request) -> JSONResponse:
        session_id = request.query_params.get("session_id", "default")
        session_meter = _get_session_meter(session_id)
        session_meter.reset()
        snap = session_meter.get_focus()
        return JSONResponse({"type": "snapshot", "data": _serialize_snapshot(snap)})

    async def ws_focus(websocket: WebSocket) -> None:
        await websocket.accept()
        # Each WebSocket connection gets its own sliding window while reusing loaded detectors.
        if meter_factory is not None:
            session_meter = meter_factory()
        else:
            session_meter = FocusMeter(
                config=resolved_config,
                visual_pipeline=shared_meter.visual_pipeline,
            )

        try:
            while True:
                message = await websocket.receive()
                msg_type = message.get("type")
                if msg_type == "websocket.disconnect":
                    break

                text_data = message.get("text")
                if text_data is not None:
                    try:
                        cmd = json.loads(text_data)
                    except json.JSONDecodeError:
                        await websocket.send_json({"type": "error", "message": "Invalid JSON"})
                        continue
                    if cmd.get("action") == "reset":
                        session_meter.reset()
                        snap = session_meter.get_focus()
                        await websocket.send_json(
                            {"type": "snapshot", "data": _serialize_snapshot(snap)}
                        )
                    elif cmd.get("action") == "ping":
                        await websocket.send_json({"type": "pong"})
                    continue

                raw_bytes = message.get("bytes")
                if raw_bytes is not None:
                    frame = await asyncio.to_thread(decode_fn, raw_bytes)
                    if frame is None:
                        await websocket.send_json(
                            {"type": "error", "message": "Invalid or oversized image frame"}
                        )
                        continue
                    try:
                        await asyncio.to_thread(session_meter.add_visual_feed, frame)
                        snap = session_meter.get_focus()
                        await websocket.send_json(
                            {"type": "snapshot", "data": _serialize_snapshot(snap)}
                        )
                    except Exception as exc:
                        logger.warning("Frame evaluation failed: %s", exc)
                        await websocket.send_json(
                            {"type": "error", "message": "Visual evaluation failed"}
                        )
        except WebSocketDisconnect:
            pass

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=[
                "https://meet.google.com",
                "http://localhost",
                "http://127.0.0.1",
            ],
            allow_origin_regex=r"^chrome-extension://.*$",
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )
    ]

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/api/frame", score_frame, methods=["POST"]),
            Route("/api/reset", reset_session, methods=["POST"]),
            WebSocketRoute("/ws/focus", ws_focus),
        ],
        middleware=middleware,
    )


def main() -> None:
    """Run the local Focus Meter WebSocket bridge on 127.0.0.1."""
    parser = argparse.ArgumentParser(description="Focus Meter local WebSocket API server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    args = parser.parse_args()

    import uvicorn

    cfg = load_config(args.config)
    app = create_app(config=cfg)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
