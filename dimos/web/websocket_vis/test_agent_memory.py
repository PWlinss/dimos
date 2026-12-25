import asyncio
import json
from threading import RLock
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from dimos.agents.agent import Agent
from dimos.perception.spatial_perception import SpatialMemory
from dimos.web.websocket_vis.agent_memory import (
    AgentMemoryWebConfig,
    NXAgentMemoryWebModule,
    _chat_room,
    _context_owner,
    _progress_text,
    recent_response_duration_seconds,
    serialize_chat_message,
)
from dimos.web.websocket_vis.posture_state import read_posture_state
from dimos.web.websocket_vis.websocket_vis_module import WebsocketVisModule


def test_patrol_progress_keeps_resumed_reports_separate_from_return_leg() -> None:
    snapshot = dict(
        phase="navigating", goal="家", patrol_places=["家"], patrol_index=0,
        patrol_total=2, patrol_completed=2, patrol_return_home=True,
    )
    for phase, expected in [
        ("navigating", "正在返程"), ("failed", "返程未完成"),
        ("cancelled", "返程未完成"), ("completed", "已返程"),
    ]:
        message = _progress_text(dict(snapshot, phase=phase))
        assert expected in message and "巡检报告 2/2" in message and "0/1" not in message
    at_b = _progress_text(dict(snapshot, goal="乙", patrol_completed=1))
    assert "巡检报告 1/2" in at_b and "返程" not in at_b
    assert "0/2" in _progress_text({"phase": "navigating", "patrol_places": ["乙", "家"]})


def test_chat_serialization_and_bounded_reconnect_history() -> None:
    human = serialize_chat_message(HumanMessage(content="hello", id="human-1"))
    ai = serialize_chat_message(
        AIMessage(
            content="",
            id="ai-1",
            tool_calls=[{"name": "navigate", "args": {"room": "kitchen"}, "id": "call-1"}],
        )
    )
    tool = serialize_chat_message(
        ToolMessage(content="started", tool_call_id="call-1", name="navigate")
    )

    assert human["role"] == "human" and human["id"] == "human-1"
    assert ai["role"] == "ai" and ai["tool_calls"][0]["args"] == {"room": "kitchen"}
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call-1"

    events: list[tuple[str, object]] = []
    fake = SimpleNamespace(
        _chat_messages=[],
        state_lock=RLock(),
        _emit=lambda event, data: events.append((event, data)),
    )
    for index in range(205):
        NXAgentMemoryWebModule._on_agent_message(
            fake, HumanMessage(content=str(index), id=f"message-{index}")
        )
    fake._agent_available = lambda: True
    fake._agent_idle = False
    fake._memory = object()
    state = NXAgentMemoryWebModule._connection_state(fake)

    assert len(state["agent_messages"]) == 200
    assert state["agent_messages"][0]["id"] == "message-5"
    assert state["agent_messages"][-1]["id"] == "message-204"
    assert state["agent_messages"][-1]["id"] == events[-1][1]["id"]
    assert state["agent_available"] is True and state["agent_idle"] is False
    assert state["memory_available"] is True


def test_recent_response_duration_uses_completed_text_reply_and_skips_tool_artifacts() -> None:
    messages = [
        {"id": "h", "role": "human", "content": "go to kitchen", "tool_calls": [], "ts": 10.0},
        {"id": "h2", "role": "human", "content": "and stop there", "tool_calls": [], "ts": 10.5},
        {"id": "call", "role": "ai", "content": "", "tool_calls": [{"id": "1", "name": "navigate", "args": {}}], "ts": 11.0},
        {"id": "artifact", "role": "human", "content": "This is the artefact for the 'observe' tool.", "tool_calls": [], "ts": 12.0},
        {"id": "tool", "role": "tool", "content": "image", "tool_calls": [], "ts": 13.0},
        {"id": "answer", "role": "ai", "content": "Done", "tool_calls": [], "ts": 15.5},
    ]

    assert recent_response_duration_seconds(messages) == 5.0  # type: ignore[arg-type]
    assert recent_response_duration_seconds(messages[:2]) is None  # type: ignore[arg-type]
    assert recent_response_duration_seconds(
        messages + [{"id": "pending", "role": "human", "content": "next", "tool_calls": [], "ts": 20.0}]
    ) == 5.0  # type: ignore[arg-type]


def test_agent_memory_web_config_accepts_blueprint_model_value() -> None:
    config = AgentMemoryWebConfig(agent_model="openai:qwen3.8-omni-flash")

    assert config.agent_model == "openai:qwen3.8-omni-flash"


def test_agent_send_validates_and_publishes_human_input_only() -> None:
    published: list[str] = []
    fake = SimpleNamespace(
        human_input=SimpleNamespace(transport=object(), publish=published.append),
        agent=SimpleNamespace(transport=object()),
        state_lock=RLock(),
        _agent_idle=True,
    )
    fake._agent_available = lambda: (
        fake.agent.transport is not None and fake.human_input.transport is not None
    )
    fake._emit = lambda *_args: None

    assert _run(NXAgentMemoryWebModule._on_agent_send(fake, "sid", {"text": " go "})) == {
        "ok": True
    }
    assert published == [" go "]
    assert _run(NXAgentMemoryWebModule._on_agent_send(fake, "sid", {"text": "  "}))[
        "ok"
    ] is False
    assert _run(
        NXAgentMemoryWebModule._on_agent_send(fake, "sid", {"text": "x" * 4001})
    )["ok"] is False

    fake.human_input.transport = None
    result = _run(NXAgentMemoryWebModule._on_agent_send(fake, "sid", {"text": "hello"}))
    assert result == {"ok": False, "error": "agent transport is not bound"}
    assert published == [" go "]
    fake.human_input.transport = object()
    fake._agent_idle = False
    assert _run(NXAgentMemoryWebModule._on_agent_send(fake, "sid", {"text": "busy"})) == {
        "ok": False,
        "error": "agent is not idle",
    }
    assert published == [" go "]


def test_viewer_none_still_starts_command_center_web_server(monkeypatch) -> None:
    started: list[bool] = []
    monkeypatch.setattr(WebsocketVisModule, "start", lambda _self: started.append(True))
    subscriptions: list[object] = []
    stream = SimpleNamespace(subscribe=lambda callback: subscriptions.append(callback))
    fake = object.__new__(NXAgentMemoryWebModule)
    fake.__dict__.update(
        _global_config=SimpleNamespace(viewer="none"),
        _disposables=SimpleNamespace(add=lambda _disposable: None),
        agent=stream,
        agent_idle=stream,
        color_image=stream,
        _tf=SimpleNamespace(start=lambda: None),
    )

    fake._subscribe_camera = lambda: NXAgentMemoryWebModule._subscribe_camera(fake)
    NXAgentMemoryWebModule.start(fake)

    assert started == [True]
    assert len(subscriptions) == 3


def test_camera_stream_emits_at_most_five_frames_per_second(monkeypatch) -> None:
    events: list[tuple[str, object]] = []
    times = iter((1.0, 1.1, 1.21))
    monkeypatch.setattr("dimos.web.websocket_vis.agent_memory.time.monotonic", lambda: next(times))
    fake = SimpleNamespace(
        state_lock=RLock(),
        vis_state={},
        _last_camera_emit=0.0,
        _emit=lambda event, frame: events.append((event, frame)),
    )

    fake._navigation_overlay = lambda *args: {"status": "calibration_missing", "lines": [], "points": []}
    fake._emit_camera_frame = lambda *args: NXAgentMemoryWebModule._emit_camera_frame(fake, *args)

    class Frame:
        ts = 123.0
        frame_id = "camera"
        width = 960
        height = 540

        def to_base64(self, **kwargs):  # type: ignore[no-untyped-def]
            assert kwargs == {"quality": 70, "max_width": 960, "max_height": 540}
            return "jpeg-data"

    for _ in range(3):
        NXAgentMemoryWebModule._on_color_image(fake, Frame())  # type: ignore[arg-type]

    assert len(events) == 2
    assert events[0] == (
        "camera_frame",
        {"src": "data:image/jpeg;base64,jpeg-data", "ts": 123.0,
         "navigation_overlay": {"status": "calibration_missing", "lines": [], "points": []}},
    )
    assert fake.vis_state["camera_frame"] == events[-1][1]


def test_memory_search_rejects_queries_over_512_characters() -> None:
    fake = SimpleNamespace()
    result = _run(
        NXAgentMemoryWebModule._on_memory_search(
            fake, "sid", {"query": "x" * 513}
        )
    )

    assert result == {"ok": False, "error": "query must be at most 512 characters"}


def test_agent_publishes_initial_idle_after_graph_and_worker_are_ready(monkeypatch) -> None:
    class Worker:
        started = False

        def start(self):
            self.started = True

    idle_values: list[bool] = []
    worker = Worker()
    fake = SimpleNamespace(
        rpc=object(),
        config=SimpleNamespace(
            model_fixture=None, model_kwargs={}, model="test", system_prompt="test prompt",
            context_memory_enabled=False,
        ),
        _lock=RLock(),
        _state_graph=None,
        _thread=worker,
        agent_idle=SimpleNamespace(publish=idle_values.append),
    )
    monkeypatch.setattr("langchain.agents.create_agent", lambda **_kwargs: object())

    Agent.on_system_modules(fake, [])

    assert fake._state_graph is not None
    assert worker.started is True
    assert idle_values == [True]


def test_spatial_memory_visual_apis_are_bounded_read_only_and_locked() -> None:
    class Lock:
        active = False

        def __enter__(self):
            self.active = True

        def __exit__(self, *_args):
            self.active = False

    lock = Lock()

    class Collection:
        def get(self, *, include):
            assert lock.active
            if include == ["metadatas"]:
                return {
                "ids": ["old", "new"],
                "metadatas": [
                    {"timestamp": 1, "pos_x": 1, "coordinate_frame": "odom"},
                    {"timestamp": 2, "pos_x": 2, "coordinate_frame": "odom"},
                ],
                }
            assert include == ["metadatas", "documents"]
            return {"ids": ["s", "t"], "documents": ["S", "T"], "metadatas": [
                {"location_id": "s", "location_name": "S", "rot_z": -.3, "observation_id": "frame1"},
                {"location_id": "t", "location_name": "T"},
            ]}

    class VectorDB:
        image_collection = Collection()
        location_collection = Collection()
        queried: list[tuple[str, int]] = []

        def query_by_text(self, query, limit):
            assert lock.active
            self.queried.append((query, limit))
            return [
                {"id": f"result-{i}", "metadata": {"timestamp": i}, "distance": 0.1 * i}
                for i in range(5)
            ]

    memory = SpatialMemory.__new__(SpatialMemory)
    memory._process_lock = lock
    memory.vector_db = VectorDB()
    memory._visual_memory = SimpleNamespace(images={})
    memory.world_frame_id = "odom"
    memory.frame_count = 4
    memory.stored_frame_count = 2
    memory.robot_locations = []

    snapshot = memory.get_visualization_snapshot()
    results = memory.search_visualization("blue sofa")

    assert snapshot["stats"]["stored_frame_count"] == 2
    assert [row["observation_verified"] for row in snapshot["locations"]] == [True, False]
    assert snapshot["locations"][0]["yaw_rad"] == -.3
    assert [record["id"] for record in snapshot["records"]] == ["new", "old"]
    assert all(record["thumbnail"] is None for record in snapshot["records"])
    assert len(results) == 3 and results[0]["similarity"] == 1.0
    assert memory.vector_db.queried == [("blue sofa", 3)]
    assert lock.active is False


def test_posture_status_reads_only_fresh_recognized_mode(tmp_path) -> None:
    path = tmp_path / "sport-mode.json"
    path.write_text(
        json.dumps({
            "mode": 10,
            "body_height": 0.075,
            "boot_id": "test-boot",
            "source_stamp": {"sec": 1_800_000_000, "nanosec": 1},
            "received_monotonic": 9.5,
        }),
        encoding="utf-8",
    )

    assert read_posture_state(
        str(path), now_monotonic=10.0, current_boot_id="test-boot"
    ) == {"ok": True, "state": "estimated_lying", "mode": 10, "body_height": 0.075}
    assert read_posture_state(
        str(path), now_monotonic=10.0, current_boot_id="new-boot"
    ) == {
        "ok": False,
        "state": "unknown",
        "error": "SportModeState mode snapshot belongs to another boot or boot ID is unavailable",
    }
    assert read_posture_state(
        str(path), now_monotonic=11.0, current_boot_id="test-boot"
    ) == {
        "ok": False,
        "state": "unknown",
        "error": "SportModeState mode snapshot is stale",
    }

    path.write_text(
        json.dumps({
            "mode": 4,
            "body_height": 0.18,
            "boot_id": "test-boot",
            "source_stamp": {"sec": 1_800_000_000, "nanosec": 1},
            "received_monotonic": 10.0,
        }),
        encoding="utf-8",
    )
    assert read_posture_state(
        str(path), now_monotonic=10.1, current_boot_id="test-boot"
    )["state"] == "unknown"


def test_posture_status_returns_unknown_without_real_mode_snapshot(monkeypatch, tmp_path) -> None:
    import dimos.web.websocket_vis.agent_memory as agent_memory

    monkeypatch.setattr(
        agent_memory,
        "read_posture_state",
        lambda: read_posture_state(
            str(tmp_path / "missing.json"), current_boot_id="test-boot"
        ),
    )
    result = _run(
        NXAgentMemoryWebModule._on_posture_status(SimpleNamespace(), "sid")
    )

    assert result == {
        "ok": False,
        "state": "unknown",
        "error": "SportModeState mode snapshot is unavailable",
    }


def test_posture_set_requires_exact_action_token_and_both_gates(monkeypatch) -> None:
    import dimos.web.websocket_vis.agent_memory as agent_memory

    monkeypatch.setenv("DIMOS_GATE_TOKEN", "test-token")
    submitted: list[str] = []
    monkeypatch.setattr(
        agent_memory, "_send_posture_request", lambda action: submitted.append(action) or True
    )

    class Gates:
        def __init__(self, status):
            self.value = status
            self.calls = 0

        def status(self):
            self.calls += 1
            return self.value

    gates = Gates({"ok": True, "relay": False, "gateway": True})
    fake = SimpleNamespace(
        _motion_gate=gates,
        _gate_lock=__import__("asyncio").Lock(),
        _last_posture_command_at=0.0,
    )

    invalid = _run(
        NXAgentMemoryWebModule._on_posture_set(
            fake, "sid", {"action": "stand", "token": "wrong"}
        )
    )
    malformed = _run(
        NXAgentMemoryWebModule._on_posture_set(
            fake, "sid", {"action": "stand; sit", "token": "test-token"}
        )
    )
    closed = _run(
        NXAgentMemoryWebModule._on_posture_set(
            fake, "sid", {"action": "sit", "token": "test-token"}
        )
    )

    assert invalid == {"ok": False, "state": "unknown", "error": "gate authorization failed"}
    assert malformed["ok"] is False and "action" in malformed["error"]
    assert closed["ok"] is False and "both motion gates" in closed["error"]
    assert gates.calls == 1
    assert submitted == []


def test_posture_set_reports_submission_without_claiming_execution(monkeypatch) -> None:
    import dimos.web.websocket_vis.agent_memory as agent_memory

    monkeypatch.setenv("DIMOS_GATE_TOKEN", "test-token")
    submitted: list[str] = []
    monkeypatch.setattr(
        agent_memory, "_send_posture_request", lambda action: submitted.append(action) or True
    )
    fake = SimpleNamespace(
        _motion_gate=SimpleNamespace(
            status=lambda: {"ok": True, "relay": True, "gateway": True}
        ),
        _gate_lock=__import__("asyncio").Lock(),
        _last_posture_command_at=0.0,
    )

    result = _run(
        NXAgentMemoryWebModule._on_posture_set(
            fake, "sid", {"action": "sit", "token": "test-token"}
        )
    )

    assert result["ok"] is True
    assert result["state"] == "unknown"
    assert "execution" in result["error"] and "unconfirmed" in result["error"]
    assert submitted == ["sit"]


def test_posture_udp_packet_uses_only_local_gateway_and_allowlisted_action(monkeypatch) -> None:
    import dimos.web.websocket_vis.agent_memory as agent_memory

    class FakeSocket:
        packet: bytes | None = None
        destination: tuple[str, int] | None = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def sendto(self, packet: bytes, destination: tuple[str, int]) -> int:
            self.packet = packet
            self.destination = destination
            return len(packet)

    fake_socket = FakeSocket()
    monkeypatch.setattr(agent_memory.socket, "socket", lambda *_args: fake_socket)

    assert agent_memory._send_posture_request("sit") is True
    assert fake_socket.destination == ("127.0.0.1", 39101)
    assert json.loads(fake_socket.packet or b"") == {"action": "sit"}


def _run(coro):
    import asyncio

    return asyncio.run(coro)


def test_navigation_snapshot_returns_task_and_handles_unavailable_rpc() -> None:
    snapshot = {"task_id": "task-1", "phase": "navigating", "segment_id": "segment-1"}
    fake = SimpleNamespace(read_navigation_snapshot=lambda: snapshot)
    assert _run(NXAgentMemoryWebModule._on_navigation_snapshot(fake, "sid")) == {
        "ok": True, "data": snapshot,
    }

    def unavailable():  # type: ignore[no-untyped-def]
        raise RuntimeError("RPC unavailable")

    fake.read_navigation_snapshot = unavailable
    assert _run(NXAgentMemoryWebModule._on_navigation_snapshot(fake, "sid")) == {
        "ok": True, "data": None,
    }
    assert NXAgentMemoryWebModule.read_navigation_snapshot(fake) is None


def test_scoped_socket_connect_reconnect_routes_chat_and_snapshot(monkeypatch) -> None:
    web = NXAgentMemoryWebModule(context_memory_enabled=True)
    web.agent = SimpleNamespace(transport=object())
    web._agent_idle = True
    web._reset_costmap_encoder = lambda: None
    web._create_server()

    async def exercise() -> None:
        emitted = []
        rooms = []
        submitted = []
        web._context_agent = SimpleNamespace(
            submit_context_turn=lambda *args: submitted.append(args) or True,
        )
        web.read_private_navigation_snapshot = lambda owner: {"is_owner_a": owner == owner_a}
        web.read_navigation_snapshot = lambda: None

        async def emit(event, data, room=None):
            emitted.append((event, data, room))

        async def enter_room(sid, room):
            rooms.append((sid, room))

        monkeypatch.setattr(web.sio, "emit", emit)
        monkeypatch.setattr(web.sio, "enter_room", enter_room)
        handlers = web.sio.handlers["/"]
        cap_a = {"agentContext": "a" * 64}
        cap_b = {"agentContext": "b" * 64}
        owner_a = _context_owner("socket-a", cap_a)
        owner_b = _context_owner("socket-b", cap_b)

        await handlers["connect"]("socket-a", {}, cap_a)
        await handlers["connect"]("socket-b", {}, cap_b)
        assert rooms == [("socket-a", _chat_room(owner_a)), ("socket-b", _chat_room(owner_b))]
        assert await handlers["agent_send"]("socket-a", {
            "text": "private request",
            "owner": owner_b,
            "sid": "socket-b",
        }) == {"ok": True}
        assert submitted == [("private request", owner_a, "socket-a")]
        assert (await handlers["navigation_snapshot"]("socket-a"))["data"] == {"is_owner_a": True}
        assert (await handlers["navigation_snapshot"]("socket-b"))["data"] == {"is_owner_a": False}

        web._broadcast_loop = asyncio.get_running_loop()
        await asyncio.to_thread(web._on_agent_message, AIMessage(
            content="private result",
            additional_kwargs={"dimos_context_owner": owner_a, "dimos_context_sid": "socket-a"},
        ))
        assert [(item["content"], room) for event, item, room in emitted if event == "agent_message"] == [
            ("private result", _chat_room(owner_a)),
        ]
        assert "agent_messages" not in web.vis_state

        await handlers["disconnect"]("socket-a", "test")
        assert not (await handlers["agent_send"]("socket-a", {"text": "late"}))["ok"]
        await handlers["connect"]("new-a", {}, cap_a)
        await handlers["connect"]("new-b", {}, cap_b)
        await handlers["connect"]("ephemeral", {}, {"agentContext": "invalid"})
        snapshots = {room: item for event, item, room in emitted if event == "full_state"}
        assert [msg["content"] for msg in snapshots["new-a"]["agent_messages"]] == ["private result"]
        assert snapshots["new-b"]["agent_messages"] == []
        assert snapshots["ephemeral"]["agent_messages"] == []
        assert cap_a["agentContext"] not in repr(emitted)
        assert owner_a not in repr(snapshots)

    try:
        _run(exercise())
    finally:
        web.stop()


def test_context_progress_is_private_and_does_not_replace_the_active_turn() -> None:
    web = NXAgentMemoryWebModule(context_memory_enabled=True)
    web.agent = SimpleNamespace(transport=object())
    web._agent_idle = True
    web._create_server()
    submitted = []
    web._context_agent = SimpleNamespace(
        submit_context_turn=lambda *args: submitted.append(args) or True,
    )
    owner, other = "a" * 64, "b" * 64
    web._socket_owners.update(first=owner, second=other)
    task = {"active": True, "goal": "乙", "phase": "navigating", "steps": 2,
            "max_steps": 6, "patrol_places": ["甲", "乙", "家"], "patrol_index": 1}
    web.read_private_navigation_snapshot = lambda key: task if key == owner else {"phase": "idle"}
    web._emit_context_message = lambda *args: None

    async def exercise() -> None:
        send = web.sio.handlers["/"]["agent_send"]
        for question in ("现在找到哪里了？", "请查询当前任务进度", "巡检到哪了", "现在到哪一步了？"):
            assert (await send("first", {"text": question}))["ok"]
            assert not submitted and web._agent_idle is True
            messages = web._chat_by_owner[owner]
            assert messages[-2]["content"] == question
            assert "乙" in messages[-1]["content"] and "导航中" in messages[-1]["content"]
        task.update(phase="failed", active=False, arrived=True, observed=True,
                    save_requested=True, saved=False)
        assert (await send("first", {"text": "任务进度"}))["ok"]
        reply = web._chat_by_owner[owner][-1]["content"]
        assert "已确认目标" in reply and "已确认到达" in reply and "未确认保存观察点" in reply
        task.update(last_result={"stop_confirmed": False})
        assert (await send("first", {"text": "任务进度"}))["ok"]
        assert "现场接管" in web._chat_by_owner[owner][-1]["content"]
        assert not submitted
        assert (await send("second", {"text": "任务进度", "owner": owner}))["ok"]
        assert "乙" not in repr(web._chat_by_owner[other])
        web.read_private_navigation_snapshot = lambda key: None
        assert (await send("first", {"text": "查询进度"}))["ok"]
        assert "无法" in web._chat_by_owner[owner][-1]["content"]
        assert not submitted
        assert (await send("first", {"text": "先停下，再汇报进度"}))["ok"]
        assert submitted == [("先停下，再汇报进度", owner, "first")]

    try:
        _run(exercise())
    finally:
        web.stop()


def test_plain_location_can_only_be_upgraded_with_matching_observation() -> None:
    from dimos.types.robot_location import RobotLocation

    memory = SpatialMemory.__new__(SpatialMemory)
    memory._process_lock = RLock()
    memory._task_events = SimpleNamespace(scope="room")
    row = dict(location_name="cabinet", location_id="id1", pos_x=2., pos_y=3.,
               rot_z=.1, coordinate_frame="odom")
    rows = [row]

    def update(ids, metadatas):
        assert ids == ["id1"]
        row.update(metadatas[0])

    collection = SimpleNamespace(
        get=lambda **_: {"ids": ["id1"] * len(rows), "metadatas": rows}, update=update
    )
    memory.vector_db = SimpleNamespace(location_collection=collection)
    point = RobotLocation("cabinet", (2., 3., 0.), (0., 0., .1), metadata={
        "coordinate_frame": "odom", "observation_id": "img", "image_ts": 1., "evidence": "front",
    })
    assert memory.exact_observation("cabinet", "room") is None
    assert memory.save_reviewed_observation(point, "other") == "invalid"
    rows.append(row)
    assert memory.save_reviewed_observation(point, "room") == "ambiguous"
    rows.pop()
    row["pos_x"] = 1.
    assert memory.save_reviewed_observation(point, "room") == "different_pose"
    row["pos_x"] = 2.
    row["rot_z"] = 1.
    assert memory.save_reviewed_observation(point, "room") == "different_pose"
    row["rot_z"] = .1
    collection.update = lambda **_: None
    assert memory.save_reviewed_observation(point, "room") == "unconfirmed"
    def rounded_update(ids, metadatas):
        import math

        update(ids, metadatas)
        row["timestamp"] = math.nextafter(row["timestamp"], 0.0)

    collection.update = rounded_update
    assert memory.save_reviewed_observation(point, "room") == "upgraded"
    timestamp = row["timestamp"]
    row["timestamp"] += .01
    assert memory._confirm_observation_write(point, "id1", "upgraded") == "unconfirmed"
    row["timestamp"] = timestamp
    assert memory.save_reviewed_observation(point, "room") == "verified"
    saved = memory.exact_observation("cabinet", "room")
    assert saved and saved.location_id == "id1" and saved.metadata["observation_id"] == "img"
    row["pos_y"] += .2
    assert memory.save_reviewed_observation(point, "room") == "different_pose"
    row["location_id"] = "wrong_id"
    assert memory.exact_observation("cabinet", "room") is None


def test_exact_observation_requires_unique_scoped_verified_tag():
    memory = SpatialMemory.__new__(SpatialMemory)
    memory._process_lock = RLock()
    memory._task_events = SimpleNamespace(scope="room")
    row = dict(location_name="cabinet", location_id="id1", observation_id="img",
               pos_x=2.0, pos_y=3.0, rot_z=.1, coordinate_frame="odom")
    rows = [row]
    collection = SimpleNamespace(get=lambda **_: {"metadatas": rows, "ids": ["id1"] * len(rows)})
    memory.vector_db = SimpleNamespace(location_collection=collection)
    assert memory.exact_observation("cabinet", "room").rotation[2] == .1
    assert memory.exact_observation("cabinet", "other") is None
    assert memory.exact_observation("other", "room") is None
    rows.append(row)
    assert memory.exact_observation("cabinet", "room") is None
    rows.pop()
    del row["observation_id"]
    assert memory.exact_observation("cabinet", "room") is None


def test_reviewed_drawer_roundtrip_in_local_chroma() -> None:
    import uuid

    import chromadb
    from chromadb.config import Settings

    from dimos.types.robot_location import RobotLocation

    db = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    collection = db.create_collection(name="test-drawer-" + uuid.uuid4().hex, embedding_function=None)
    memory = SpatialMemory.__new__(SpatialMemory)
    memory._process_lock = RLock()
    memory._task_events = SimpleNamespace(scope="room")

    def store(location):
        collection.add(ids=[location.location_id], embeddings=[[1., 0.]],
                       documents=[location.name], metadatas=[location.to_vector_metadata()])

    memory.vector_db = SimpleNamespace(location_collection=collection, tag_location=store)
    try:
        for name, expected in (("木质抽屉柜观察点", "upgraded"), ("新站", "created")):
            point = RobotLocation(name, (-.14607, -.56265, .303425), (0., 0., -.2925),
                                  metadata={"coordinate_frame": "odom"})
            old_id = point.location_id
            if expected == "upgraded":
                store(point)
                point.location_id = "new"
            point.metadata.update(observation_id="frame", image_ts=1798121976.234, evidence="看清三层")
            assert memory.save_reviewed_observation(point, "room") == expected
            saved = memory.exact_observation(name, "room")
            assert saved and saved.location_id == old_id and saved.metadata["observation_id"] == "frame"
            assert memory.save_reviewed_observation(point, "room") == "verified"
        assert collection.count() == 2
    finally:
        db.delete_collection(collection.name)
