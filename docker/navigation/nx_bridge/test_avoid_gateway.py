"""Regression checks for fail-closed native avoidance command handling."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace


SOURCE = Path(__file__).with_name("udp_to_sport_request.py")


def _method(name, namespace):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "UdpToSportRequest")
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name)
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    module = ast.Module(body=[method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace[name]


def test_nonzero_velocity_requires_both_avoid_confirmations():
    sent = []
    handler = _method("_handle_payload", {
        "json": json,
        "posture_api_id": lambda _: None,
        "time": __import__("time"),
    })
    now = object()
    fake = SimpleNamespace(
        _udp_packets=0, _malformed_packets=0, _dropped_disabled=0,
        _avoid_not_ready_drops=0, _enabled=True, _control_mode="obstacles_avoid",
        _max_linear_x=0.8, _max_linear_y=0.5, _max_angular_z=1.2,
        _avoid_switch_enabled=True, _avoid_remote_command_enabled=None,
        _last_command_time=None, _clamp=lambda v, limit: max(-limit, min(v, limit)),
        _publish_avoid_move=lambda *values: sent.append(values),
        get_clock=lambda: SimpleNamespace(now=lambda: now),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None),
    )
    packet = b'{"x":0.4,"y":0.0,"yaw":0.0}'
    handler(fake, packet)
    assert sent == [] and fake._last_command_time is None
    fake._avoid_remote_command_enabled = True
    handler(fake, packet)
    assert sent == [(0.4, 0.0, 0.0)] and fake._last_command_time is now


def test_late_enable_response_cannot_reactivate_after_stop():
    stop = _method("_stop_avoid_control", {})
    on_response = _method("_on_avoid_response", {"json": json})
    calls = []
    fake = SimpleNamespace(
        _avoid_remote_command_enabled=True,
        _pending_avoid_requests={123: ("use_remote_command", 1.0, True)},
        _publish_avoid_move=lambda *args: calls.append(("move", args)),
        _set_avoid_remote_command=lambda value: calls.append(("remote", value)),
    )
    stop(fake)
    response = SimpleNamespace(header=SimpleNamespace(identity=SimpleNamespace(id=123)))
    on_response(fake, response)
    assert fake._avoid_remote_command_enabled is None
    assert calls == [("move", (0.0, 0.0, 0.0)), ("remote", False)]
