from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any


HERE = Path(__file__).parent
ROOT = HERE.parents[2]
SPEC = importlib.util.spec_from_file_location("posture_contract", HERE / "posture_contract.py")
posture_contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(posture_contract)
POSTURE_STATE_SPEC = importlib.util.spec_from_file_location(
    "posture_state", ROOT / "dimos/web/websocket_vis/posture_state.py"
)
posture_state = importlib.util.module_from_spec(POSTURE_STATE_SPEC)
POSTURE_STATE_SPEC.loader.exec_module(posture_state)


def _extract_method(source_path, class_name, method_name, namespace):
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    module = ast.Module(body=[method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source_path), "exec"), namespace)
    return namespace[method_name]


def test_posture_contract_is_exact_and_maps_stand_and_sit_to_approved_api_ids():
    assert posture_contract.posture_api_id({"action": "stand"}) == 1006
    assert posture_contract.posture_api_id({"action": "sit"}) == 1005
    assert posture_contract.posture_api_id({"action": "sit", "x": 1}) is None
    assert posture_contract.posture_api_id({"action": "unknown"}) is None


def test_gateway_drops_when_disabled_and_rate_limits_enabled_posture_requests():
    moment = [10.0]
    handle_payload = _extract_method(
        HERE / "udp_to_sport_request.py",
        "UdpToSportRequest",
        "_handle_payload",
        {
            "json": json,
            "time": SimpleNamespace(monotonic=lambda: moment[0]),
            "posture_api_id": posture_contract.posture_api_id,
            "POSTURE_COMMAND_INTERVAL_SEC": 2.0,
        },
    )
    published: list[int] = []
    fake = SimpleNamespace(
        _udp_packets=0,
        _malformed_packets=0,
        _dropped_disabled=0,
        _enabled=False,
        _avoid_service_enabled=False,
        _last_posture_request_time=0.0,
        _publish_posture=published.append,
        get_logger=lambda: SimpleNamespace(warning=lambda _message: None),
    )
    packet = json.dumps({"action": "sit"}).encode()

    handle_payload(fake, packet)
    assert fake._dropped_disabled == 1
    assert published == []

    fake._enabled = True
    handle_payload(fake, packet)
    moment[0] = 11.9
    handle_payload(fake, packet)
    assert published == [1005]
    assert fake._malformed_packets == 1

    handle_payload(fake, json.dumps({"action": "stand", "yaw": 1}).encode())
    assert fake._malformed_packets == 2
    assert published == [1005]


def test_native_sensor_adapter_atomically_writes_fresh_mode_snapshot_with_throttle():
    moment = [20.0]
    writes: list[tuple[str, dict]] = []
    warnings: list[str] = []
    adapter_callback = _extract_method(
        HERE / "nx_local_sensor_adapter.py",
        "NxLocalSensorAdapter",
        "_on_sport_state",
        {
            "SportModeState": object,
            "time": SimpleNamespace(monotonic=lambda: moment[0]),
            "atomic_write_snapshot": lambda path, snapshot: writes.append((path, snapshot)),
            "math": __import__("math"),
            "_read_boot_id": lambda: "test-boot",
            "_SPORT_MODE_WRITE_INTERVAL_SEC": 0.2,
        },
    )
    fake = SimpleNamespace(
        _calibrator=SimpleNamespace(observe=lambda *_args: None),
        _sport_mode_path="/tmp/test-sport-mode.json",
        _last_sport_mode_write=0.0,
        _warn_drop=warnings.append,
    )
    message = SimpleNamespace(
        stamp=SimpleNamespace(sec=1_800_000_000, nanosec=123),
        mode=5,
        body_height=0.075,
    )

    adapter_callback(fake, message)
    moment[0] = 20.1
    message.mode = 10
    adapter_callback(fake, message)
    moment[0] = 20.3
    adapter_callback(fake, message)

    assert len(writes) == 2
    assert writes[0][0] == "/tmp/test-sport-mode.json"
    assert writes[0][1] == {
        "mode": 5,
        "body_height": 0.075,
        "boot_id": "test-boot",
        "source_stamp": {"sec": 1_800_000_000, "nanosec": 123},
        "received_monotonic": 20.0,
    }
    assert writes[1][1]["mode"] == 10
    assert writes[1][1]["body_height"] == 0.075
    assert writes[1][1]["received_monotonic"] == 20.3
    assert warnings == []


def test_posture_status_rejects_stale_and_prior_boot_snapshots(tmp_path):
    path = tmp_path / "sport-mode.json"
    path.write_text(
        json.dumps({
            "mode": 10,
            "body_height": 0.075,
            "boot_id": "boot-a",
            "source_stamp": {"sec": 1_800_000_000, "nanosec": 123},
            "received_monotonic": 20.0,
        }),
        encoding="utf-8",
    )

    assert posture_state.read_posture_state(
        str(path), now_monotonic=20.5, current_boot_id="boot-a"
    ) == {"ok": True, "state": "estimated_lying", "mode": 10, "body_height": 0.075}
    assert posture_state.read_posture_state(
        str(path), now_monotonic=22.0, current_boot_id="boot-a"
    )["state"] == "unknown"

    path.write_text(
        json.dumps({
            "mode": 0,
            "body_height": 0.321,
            "boot_id": "boot-a",
            "source_stamp": {"sec": 1_800_000_000, "nanosec": 123},
            "received_monotonic": 20.0,
        }),
        encoding="utf-8",
    )
    assert posture_state.read_posture_state(
        str(path), now_monotonic=20.5, current_boot_id="boot-a"
    ) == {"ok": True, "state": "estimated_standing", "mode": 0, "body_height": 0.321}
    for invalid_height in (0, -0.1, float("nan"), float("inf"), True):
        path.write_text(
            json.dumps({
                "mode": 10,
                "body_height": invalid_height,
                "boot_id": "boot-a",
                "source_stamp": {"sec": 1_800_000_000, "nanosec": 123},
                "received_monotonic": 20.0,
            }),
            encoding="utf-8",
        )
        assert posture_state.read_posture_state(
            str(path), now_monotonic=20.5, current_boot_id="boot-a"
        )["state"] == "unknown"

    path.write_text(
        json.dumps({
            "mode": 10,
            "body_height": 0.18,
            "boot_id": "boot-a",
            "source_stamp": {"sec": 1_800_000_000, "nanosec": 123},
            "received_monotonic": 20.0,
        }),
        encoding="utf-8",
    )
    assert posture_state.read_posture_state(
        str(path), now_monotonic=20.5, current_boot_id="boot-a"
    )["state"] == "unknown"
    assert posture_state.read_posture_state(
        str(path), now_monotonic=19.9, current_boot_id="boot-a"
    )["state"] == "unknown"
    assert posture_state.read_posture_state(
        str(path), now_monotonic=20.5, current_boot_id="boot-b"
    )["state"] == "unknown"


def test_socketio_posture_set_authenticates_gates_and_only_reports_local_submission():
    source = ROOT / "dimos/web/websocket_vis/agent_memory.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    owner = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NXAgentMemoryWebModule"
    )
    method = next(
        node for node in owner.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "_on_posture_set"
    )
    namespace = {
        "Any": Any,
        "asyncio": asyncio,
        "time": SimpleNamespace(monotonic=lambda: 10.0),
        "authorize_gate_token": lambda supplied: supplied == "mock-token",
        "_send_posture_request": lambda action: submitted.append(action) or True,
        "_POSTURE_ACTION_INTERVAL_SEC": 2.0,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), "exec"), namespace)
    submitted: list[str] = []

    class FakeGate:
        state = {"ok": True, "relay": True, "gateway": True}

        def status(self):
            return dict(self.state)

    fake = SimpleNamespace(
        _motion_gate=FakeGate(),
        _gate_lock=asyncio.Lock(),
        _last_posture_command_at=0.0,
    )
    handler = namespace["_on_posture_set"]

    rejected = asyncio.run(handler(fake, "sid", {"action": "sit", "token": "wrong"}))
    assert rejected["ok"] is False and submitted == []
    fake._motion_gate.state["relay"] = False
    closed = asyncio.run(handler(fake, "sid", {"action": "sit", "token": "mock-token"}))
    assert closed["ok"] is False and submitted == []

    fake._motion_gate.state["relay"] = True
    sent = asyncio.run(handler(fake, "sid", {"action": "sit", "token": "mock-token"}))
    assert sent["ok"] is True and sent["state"] == "unknown"
    assert "unconfirmed" in sent["error"] and submitted == ["sit"]
    limited = asyncio.run(handler(fake, "sid", {"action": "sit", "token": "mock-token"}))
    assert limited["ok"] is False and len(submitted) == 1


def test_native_sensor_adapter_battery_snapshot_throttles_and_rejects_invalid_soc():
    moment = [20.0]
    writes = []
    callback = _extract_method(
        HERE / "nx_local_sensor_adapter.py", "NxLocalSensorAdapter", "_on_low_state",
        {"time": SimpleNamespace(monotonic=lambda: moment[0]),
         "atomic_write_snapshot": lambda path, snapshot: writes.append((path, snapshot)),
         "_read_boot_id": lambda: "test-boot", "_BATTERY_WRITE_INTERVAL_SEC": 2.0},
    )
    fake = SimpleNamespace(_battery_path="battery.json", _last_battery_write=0.0,
                           _warn_drop=lambda message: None)
    message = SimpleNamespace(bms_state=SimpleNamespace(soc=42))
    callback(fake, message)
    moment[0] = 21.0
    callback(fake, message)
    moment[0] = 22.1
    for value in (255, 42.5, True):
        message.bms_state.soc = value
        callback(fake, message)
    assert writes == [("battery.json", {"soc_percent": 42, "boot_id": "test-boot",
                                        "received_monotonic": 20.0})]
    message.bms_state.soc = 0
    callback(fake, message)
    assert len(writes) == 2 and writes[1][1]["soc_percent"] == 0
