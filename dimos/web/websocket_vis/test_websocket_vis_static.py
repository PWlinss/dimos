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


def test_camera_coalesces_on_server_loop_without_delaying_other_events(monkeypatch) -> None:
    monkeypatch.setattr(web_module.Module, "__init__", lambda self: None)
    web = web_module.WebsocketVisModule()
    web._create_server()

    async def exercise() -> None:
        await web._start_broadcast()
        started, release, control, latest = (asyncio.Event() for _ in range(4))
        frames, updates = [], []
        slow = asyncio.Queue()
        slow.put_nowait("map")
        slow.put_nowait("agent")
        web.sio.manager.get_participants = lambda *_: [("slow", "s"), ("fast", "f")]
        web.sio.eio.sockets = {
            "s": SimpleNamespace(queue=slow), "f": SimpleNamespace(queue=asyncio.Queue()),
        }

        async def emit(event, data, **kwargs):
            assert asyncio.get_running_loop() is web._broadcast_loop
            if event == "camera_frame":
                frames.append((data, kwargs["skip_sid"]))
                if data == 1:
                    started.set()
                    await release.wait()
                else:
                    latest.set()
            else:
                updates.append((event, data, kwargs))
                if len(updates) == 2:
                    control.set()

        web.sio.emit = emit
        try:
            await asyncio.to_thread(web._emit, "camera_frame", 1)
            await asyncio.wait_for(started.wait(), 1)
            for i in range(2, 101):
                web._emit("camera_frame", i)
            web._emit("costmap", "delta")
            web._emit("agent_idle", True)
            await asyncio.wait_for(control.wait(), 1)
            assert updates == [("costmap", "delta", {}), ("agent_idle", True, {})]
            assert frames == [(1, ["slow"])] and slow.qsize() == 2
            assert slow.get_nowait() == "map" and slow.get_nowait() == "agent"
            release.set()
            await asyncio.wait_for(latest.wait(), 1)
            assert frames == [(1, ["slow"]), (100, [])]
        finally:
            await web._stop_broadcast()
        web._emit("camera_frame", 101)
        assert web._broadcast_loop is None and web._pending_camera is None

    asyncio.run(exercise())


def test_camera_shutdown_cancels_pending_send(monkeypatch) -> None:
    monkeypatch.setattr(web_module.Module, "__init__", lambda self: None)
    web = web_module.WebsocketVisModule()
    web._create_server()

    async def exercise() -> None:
        await web._start_broadcast()
        entered = asyncio.Event()

        async def delayed(*args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

        web.sio.emit = delayed
        web._emit("camera_frame", 1)
        await asyncio.wait_for(entered.wait(), 1)
        web._emit("camera_frame", 2)
        await web._stop_broadcast()
        assert web._camera_sender.cancelled() and web._pending_camera is None

    asyncio.run(exercise())
