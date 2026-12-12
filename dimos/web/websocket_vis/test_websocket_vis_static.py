# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""The command center serves the checkout's build rather than a stale cached UI."""

import asyncio
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import AsyncMock

from starlette.testclient import TestClient

from dimos.web.websocket_vis import websocket_vis_module as web_module


def test_local_command_center_build_and_assets(tmp_path: Path, monkeypatch) -> None:
    build = tmp_path / "dist-standalone"
    (build / "assets").mkdir(parents=True)
    (build / "index.html").write_text('<script src="/assets/main.js"></script>')
    (build / "assets" / "main.js").write_text("window.localBuild = true;")
    monkeypatch.setattr(web_module, "_COMMAND_CENTER_DIR", build)

    def no_cached_download(*args, **kwargs):
        raise AssertionError("A local build must not download a cached command center")

    monkeypatch.setattr(web_module, "get_data", no_cached_download)
    module = web_module.WebsocketVisModule.__new__(web_module.WebsocketVisModule)
    module._global_config = SimpleNamespace(viewer="none")
    module._create_server()
    with TestClient(module.app) as client:
        response = client.get("/command-center")
        assert response.status_code == 200
        assert "/assets/main.js" in response.text
        assert client.get("/assets/main.js").text == "window.localBuild = true;"


def test_control_events_require_finite_numeric_payloads() -> None:
    module = web_module.WebsocketVisModule.__new__(web_module.WebsocketVisModule)
    module._global_config = SimpleNamespace(viewer="none")
    module.goal_frame_id = "odom"
    goals = []
    module.goal_request = SimpleNamespace(publish=goals.append)
    module._create_server()
    handlers = module.sio.handlers["/"]
    for point in ([float("nan"), 0], [1], [True, 2], {"x": 1, "y": 2}):
        asyncio.run(handlers["click"]("test", point))
    asyncio.run(handlers["gps_goal"]("test", {"lat": 91, "lon": 0}))
    asyncio.run(handlers["move_command"]("test", {"linear": {"x": float("inf")}}))
    assert goals == []
    asyncio.run(handlers["click"]("test", [1, 2]))
    assert len(goals) == 1 and goals[0].x == 1 and goals[0].y == 2


def test_generic_websocket_connect_accepts_auth_and_scopes_initial_state() -> None:
    module = web_module.WebsocketVisModule.__new__(web_module.WebsocketVisModule)
    module.state_lock = RLock()
    module.vis_state = {"map": "ready"}
    module.gps_goal_points = []
    module._reset_costmap_encoder = lambda: None
    module._create_server()
    module.sio.emit = AsyncMock()

    connect = module.sio.handlers["/"]["connect"]
    asyncio.run(connect("new-client", {}, {"agentContext": "a" * 64}))

    module.sio.emit.assert_awaited_once_with("full_state", {"map": "ready"}, room="new-client")
