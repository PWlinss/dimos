"""Regression checks for fail-closed native avoidance command handling."""

import ast
import json
import time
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
        "math": __import__("math"),
        "posture_api_id": lambda _: None,
        "time": __import__("time"),
    })
    now = object()
    fake = SimpleNamespace(
        _udp_packets=0, _malformed_packets=0, _dropped_disabled=0,
        _avoid_not_ready_drops=0, _enabled=True, _control_mode="obstacles_avoid",
        _avoid_auto_arm=False,
        _max_linear_x=0.8, _max_linear_y=0.5, _max_angular_z=1.2,
        _avoid_switch_enabled=True, _avoid_remote_command_enabled=None,
        _last_command_time=None, _clamp=lambda v, limit: max(-limit, min(v, limit)),
        _publish_avoid_move=lambda *values: sent.append(values),
        get_clock=lambda: SimpleNamespace(now=lambda: now),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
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


def test_auto_arm_requires_fresh_nonzero_and_never_replays_trigger_velocity():
    handler = _method("_handle_payload", {
        "json": json, "time": time, "math": __import__("math"),
        "posture_api_id": lambda _: None,
    })
    interrupt = _method("_avoid_auto_interrupt", {})
    calls = []
    now = object()
    fake = SimpleNamespace(
        _udp_packets=0, _malformed_packets=0, _dropped_disabled=0,
        _avoid_not_ready_drops=0, _enabled=True, _control_mode="obstacles_avoid",
        _avoid_service_enabled=True, _avoid_auto_arm=True, _avoid_auto_fault=False,
        _avoid_auto_state="idle", _avoid_auto_pending=set(), _avoid_auto_generation=0,
        _pending_avoid_requests={}, _avoid_auto_last_command=0,
        _avoid_auto_command_seq=0, _avoid_auto_armed_seq=0, _last_command_time=None,
        _max_linear_x=0.8, _max_linear_y=0.5, _max_angular_z=1.2,
        _clamp=lambda v, limit: max(-limit, min(v, limit)),
        _avoid_auto_begin=lambda: calls.append("handshake"),
        _avoid_auto_cancel=lambda: (calls.append(("move", (0.0, 0.0, 0.0))), calls.append(("remote", False)), setattr(fake, "_avoid_auto_state", "release_pending")),
        _publish_avoid_move=lambda *v: calls.append(("move", v)),
        _set_avoid_remote_command=lambda v: calls.append(("remote", v)),
        get_clock=lambda: SimpleNamespace(now=lambda: now),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None),
    )
    handler(fake, b'{"x":0.4,"y":0,"yaw":0}')
    assert calls == ["handshake"]
    # ACKs may arm the gateway, but the trigger velocity is not retained.
    fake._avoid_auto_state = "armed"
    handler(fake, b'{"x":0,"y":0,"yaw":0}')
    assert calls[-2:] == [("move", (0.0, 0.0, 0.0)), ("remote", False)]
    assert not any(call == ("move", (0.4, 0.0, 0.0)) for call in calls)


def test_auto_arm_zero_cancels_pending_and_late_ack_is_ignored():
    handler = _method("_handle_payload", {
        "json": json, "time": time, "math": __import__("math"),
        "posture_api_id": lambda _: None,
    })
    on_response = _method("_on_avoid_response", {"json": json, "time": time})
    interrupt = _method("_avoid_auto_interrupt", {})
    calls = []
    fake = SimpleNamespace(
        _udp_packets=0, _malformed_packets=0, _dropped_disabled=0,
        _avoid_not_ready_drops=0, _enabled=True, _control_mode="obstacles_avoid",
        _avoid_service_enabled=True, _avoid_auto_arm=True, _avoid_auto_fault=False,
        _avoid_auto_state="switch_pending", _avoid_auto_pending={123},
        _avoid_auto_generation=0, _avoid_auto_last_command=time.monotonic(),
        _avoid_auto_command_seq=1, _avoid_auto_armed_seq=0, _pending_avoid_requests={123:("switch_get",time.monotonic(),None)},
        _avoid_switch_enabled=None, _avoid_remote_command_enabled=None,
        _last_command_time=None, _max_linear_x=0.8, _max_linear_y=0.5,
        _max_angular_z=1.2, _command_timeout_sec=0.5,
        _clamp=lambda v, limit: max(-limit, min(v, limit)),
        _avoid_auto_cancel=lambda: (calls.append(("move", (0.0, 0.0, 0.0))), calls.append(("remote", False)), setattr(fake, "_avoid_auto_state", "release_pending"), fake._avoid_auto_pending.clear(), fake._pending_avoid_requests.clear()),
        _publish_avoid_move=lambda *v: calls.append(("move", v)),
        _set_avoid_remote_command=lambda v: calls.append(("remote", v)),
        get_clock=lambda: SimpleNamespace(now=lambda: object()),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
    )
    handler(fake, b'{"x":0,"y":0,"yaw":0}')
    assert fake._avoid_auto_pending == set() and fake._pending_avoid_requests == {}
    response = SimpleNamespace(header=SimpleNamespace(identity=SimpleNamespace(id=123), status=SimpleNamespace(code=0)), data='{"enable":true}')
    on_response(fake, response)
    assert fake._avoid_auto_state == "release_pending"
    assert calls == [("move", (0.0, 0.0, 0.0)), ("remote", False)]


def test_auto_fault_latches_until_gateway_rearm_and_rejects_nonfinite_velocity():
    handler = _method("_handle_payload", {
        "json": json, "time": time, "math": __import__("math"),
        "posture_api_id": lambda _: None,
    })
    fake = SimpleNamespace(
        _udp_packets=0, _malformed_packets=0, _dropped_disabled=0,
        _avoid_not_ready_drops=0, _enabled=True, _control_mode="obstacles_avoid",
        _avoid_service_enabled=True, _avoid_auto_arm=True, _avoid_auto_fault=True,
        _avoid_auto_state="fault", _avoid_auto_pending=set(), _avoid_auto_last_command=0,
        _avoid_auto_command_seq=0, _avoid_auto_armed_seq=0, _last_command_time=None,
        _max_linear_x=0.8, _max_linear_y=0.5, _max_angular_z=1.2,
        _clamp=lambda v, limit: max(-limit, min(v, limit)),
        _avoid_auto_begin=lambda: (_ for _ in ()).throw(AssertionError("retry")),
        _publish_avoid_move=lambda *v: None,
        get_clock=lambda: SimpleNamespace(now=lambda: object()),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None),
    )
    handler(fake, b'{"x":0.2,"y":0,"yaw":0}')
    assert fake._avoid_auto_state == "fault"
    handler(fake, b'{"x":NaN,"y":0,"yaw":0}')
    assert fake._malformed_packets == 1


def test_auto_timeout_latches_and_only_gate_off_on_rearms():
    check_timeouts = _method("_check_avoid_request_timeouts", {
        "time": time, "AVOID_SERVICE_TIMEOUT_SEC": 3.0,
    })
    on_parameters = _method("_on_parameters", {
        "SetParametersResult": lambda **kwargs: SimpleNamespace(**kwargs),
    })
    on_response = _method("_on_avoid_response", {"json": json, "time": time})
    calls = []
    fake = SimpleNamespace(
        _pending_avoid_requests={
            42: ("switch_get", time.monotonic() - 4, None),
            43: ("use_remote_command", time.monotonic() - 4, True),
        },
        _avoid_auto_pending={42, 43}, _avoid_auto_fault=False, _avoid_auto_state="switch_pending",
        _avoid_auto_generation=0, _avoid_auto_arm=True, _enabled=True,
        _avoid_auto_release_unconfirmed=False,
        _control_mode="obstacles_avoid", _last_command_time=None,
        _avoid_switch_enabled=None, _avoid_remote_command_enabled=None,
        _publish_avoid_move=lambda *v: calls.append(("move", v)),
        _set_avoid_remote_command=lambda v: (calls.append(("remote", v)), 99)[1],
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
        _timeout_stops=0,
    )
    # Bind the actual fail helper so timeout semantics, including the latch, are exercised.
    fail = _method("_avoid_auto_fail", {})
    fake._avoid_auto_fail = lambda reason, **kwargs: fail(fake, reason, **kwargs)
    def publish_release(enabled):
        fake._pending_avoid_requests[99] = ("use_remote_command", time.monotonic(), enabled)
        return 99
    fake._set_avoid_remote_command = publish_release
    check_timeouts(fake)
    assert fake._avoid_auto_fault and fake._avoid_auto_state == "fault"
    assert set(fake._pending_avoid_requests) == {99} and fake._avoid_auto_pending == {99}
    on_response(fake, SimpleNamespace(
        header=SimpleNamespace(identity=SimpleNamespace(id=99), status=SimpleNamespace(code=0)),
        data="",
    ))
    assert fake._avoid_auto_release_unconfirmed is False and fake._avoid_auto_fault is True

    fake._avoid_auto_cancel = lambda **kwargs: None
    fake._publish_avoid_move = lambda *v: calls.append(("move", v))
    fake._set_avoid_remote_command = lambda v: calls.append(("remote", v))
    disabled = on_parameters(fake, [SimpleNamespace(name="enabled", value=False)])
    assert disabled.successful is True
    enabled = on_parameters(fake, [SimpleNamespace(name="enabled", value=True)])
    assert enabled.successful is True
    assert fake._avoid_auto_fault is False and fake._avoid_auto_state == "idle"
    fake._avoid_auto_fault = True
    fake._avoid_auto_release_unconfirmed = True
    on_parameters(fake, [SimpleNamespace(name="enabled", value=False)])
    on_parameters(fake, [SimpleNamespace(name="enabled", value=True)])
    assert fake._avoid_auto_fault is True and fake._avoid_auto_state == "fault"


def test_auto_cancel_waits_for_release_ack_without_repeating_or_restarting():
    cancel = _method("_avoid_auto_cancel", {})
    interrupt = _method("_avoid_auto_interrupt", {})
    calls = []
    fake = SimpleNamespace(
        _avoid_auto_arm=True, _avoid_auto_state="remote_pending", _avoid_auto_fault=False,
        _avoid_auto_generation=0, _avoid_auto_pending={7},
        _pending_avoid_requests={7: ("use_remote_command", time.monotonic(), True)},
        _avoid_remote_command_enabled=None,
        _publish_avoid_move=lambda *v: calls.append(("move", v)),
        _set_avoid_remote_command=lambda v: (calls.append(("remote", v)), 9)[1],
    )
    fake._avoid_auto_interrupt = lambda: interrupt(fake)
    cancel(fake)
    assert fake._avoid_auto_state == "release_pending"
    assert fake._avoid_auto_pending == {9}
    calls_before = list(calls)
    cancel(fake)
    assert calls == calls_before

    # A non-zero command while releasing cannot start another SwitchGet.
    handler = _method("_handle_payload", {
        "json": json, "time": time, "math": __import__("math"),
        "posture_api_id": lambda _: None,
    })
    fake.__dict__.update(
        _udp_packets=0, _malformed_packets=0, _dropped_disabled=0,
        _avoid_not_ready_drops=0, _enabled=True, _control_mode="obstacles_avoid",
        _avoid_service_enabled=True, _avoid_auto_last_command=0,
        _avoid_auto_command_seq=0, _last_command_time=None,
        _max_linear_x=0.8, _max_linear_y=0.5, _max_angular_z=1.2,
        _clamp=lambda v, limit: max(-limit, min(v, limit)),
        _avoid_auto_begin=lambda: calls.append("handshake"),
        get_clock=lambda: SimpleNamespace(now=lambda: object()),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
    )
    handler(fake, b'{"x":0.2,"y":0,"yaw":0}')
    assert "handshake" not in calls and fake._avoid_not_ready_drops == 1


def test_armed_auto_mode_verifies_switch_and_stops_output_while_check_pending():
    check_timeout = _method("_check_timeout", {
        "time": time,
        "AVOID_SWITCH_VERIFY_INTERVAL_SEC": 0.5,
        "AVOID_SERVICE_API_IDS": {"switch_get": 1002, "use_remote_command": 1004},
    })
    on_response = _method("_on_avoid_response", {"json": json, "time": time})
    calls = []
    fake = SimpleNamespace(
        _avoid_auto_arm=True, _control_mode="obstacles_avoid", _avoid_auto_state="armed",
        _avoid_auto_last_command=time.monotonic(), _avoid_auto_last_switch_check=0,
        _command_timeout_sec=0.5, _timeout_stops=0, _last_command_time=None, _enabled=True,
        _avoid_auto_pending=set(), _pending_avoid_requests={},
        _avoid_auto_command_seq=0,
        _publish_avoid_request=lambda *args, **kwargs: (calls.append(("switch_get", args)), 55)[1],
        _publish_avoid_move=lambda *v: calls.append(("move", v)),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
    )
    check_timeout(fake)
    assert fake._avoid_auto_state == "verify_pending"
    assert 55 in fake._avoid_auto_pending
    assert calls == [("switch_get", (1002, "{}", "switch_get")), ("move", (0.0, 0.0, 0.0))]

    fake._pending_avoid_requests[55] = ("switch_get", time.monotonic(), None)
    response = SimpleNamespace(
        header=SimpleNamespace(identity=SimpleNamespace(id=55), status=SimpleNamespace(code=0)),
        data='{"enable":true}',
    )
    on_response(fake, response)
    assert fake._avoid_auto_state == "armed"
    assert time.monotonic() - fake._avoid_auto_last_switch_check < 0.1


def test_release_failure_and_timeout_latch_without_retrying_release():
    on_response = _method("_on_avoid_response", {"json": json, "time": time})
    timeout = _method("_check_avoid_request_timeouts", {
        "time": time, "AVOID_SERVICE_TIMEOUT_SEC": 3.0,
    })
    failures = []
    fake = SimpleNamespace(
        _pending_avoid_requests={91: ("use_remote_command", time.monotonic(), False)},
        _avoid_auto_pending={91}, _avoid_auto_state="release_pending",
        _avoid_remote_command_enabled=None, _control_mode="obstacles_avoid",
        _avoid_auto_fail=lambda reason, **kwargs: failures.append((reason, kwargs)),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
    )
    response = SimpleNamespace(
        header=SimpleNamespace(identity=SimpleNamespace(id=91), status=SimpleNamespace(code=7)),
        data="",
    )
    on_response(fake, response)
    assert failures == [("use_remote_command status=7", {"release": False})]

    fake._pending_avoid_requests = {92: ("use_remote_command", time.monotonic() - 4, False)}
    fake._avoid_auto_pending = {92}
    timeout(fake)
    assert failures[-1] == ("use_remote_command timeout", {"release": False})
    assert fake._pending_avoid_requests == {}


def test_switch_confirmation_expiry_blocks_move_and_closed_switch_latches():
    handler = _method("_handle_payload", {
        "json": json, "time": time, "math": __import__("math"),
        "AVOID_SWITCH_MAX_AGE_SEC": 1.5,
        "posture_api_id": lambda _: None,
    })
    reasons = []
    fake = SimpleNamespace(
        _udp_packets=0, _malformed_packets=0, _dropped_disabled=0,
        _avoid_not_ready_drops=0, _enabled=True, _control_mode="obstacles_avoid",
        _avoid_service_enabled=True, _avoid_auto_arm=True, _avoid_auto_fault=False,
        _avoid_auto_state="armed", _avoid_auto_pending=set(), _avoid_auto_last_command=0,
        _avoid_auto_command_seq=0, _last_command_time=None,
        _avoid_auto_last_switch_check=time.monotonic() - 2,
        _max_linear_x=0.8, _max_linear_y=0.5, _max_angular_z=1.2,
        _clamp=lambda v, limit: max(-limit, min(v, limit)),
        _publish_avoid_move=lambda *v: (_ for _ in ()).throw(AssertionError("stale move")),
        _avoid_auto_fail=lambda reason, **kwargs: reasons.append(reason),
        get_clock=lambda: SimpleNamespace(now=lambda: object()),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
    )
    handler(fake, b'{"x":0.2,"y":0,"yaw":0}')
    assert reasons == ["avoidance switch confirmation expired"]

    on_response = _method("_on_avoid_response", {"json": json, "time": time})
    fake._pending_avoid_requests = {77: ("switch_get", time.monotonic(), None)}
    fake._avoid_auto_pending = {77}
    fake._avoid_auto_state = "verify_pending"
    response = SimpleNamespace(
        header=SimpleNamespace(identity=SimpleNamespace(id=77), status=SimpleNamespace(code=0)),
        data='{"enable":false}',
    )
    on_response(fake, response)
    assert reasons[-1] == "avoidance switch is off"


def test_verify_pending_timeout_cancels_and_late_ack_cannot_rearm():
    check_timeout = _method("_check_timeout", {
        "time": time,
        "AVOID_SWITCH_VERIFY_INTERVAL_SEC": 0.5,
        "AVOID_SERVICE_API_IDS": {"switch_get": 1002, "use_remote_command": 1004},
    })
    on_response = _method("_on_avoid_response", {"json": json, "time": time})
    cancel = _method("_avoid_auto_cancel", {})
    interrupt = _method("_avoid_auto_interrupt", {})
    calls = []
    fake = SimpleNamespace(
        _avoid_auto_arm=True, _avoid_auto_state="verify_pending", _control_mode="obstacles_avoid",
        _avoid_auto_last_command=time.monotonic() - 1, _command_timeout_sec=0.5,
        _timeout_stops=0, _last_command_time=None, _enabled=True,
        _avoid_auto_pending={55}, _pending_avoid_requests={55:("switch_get",time.monotonic(),None)},
        _avoid_auto_generation=0, _avoid_auto_fault=False, _avoid_remote_command_enabled=True,
        _publish_avoid_move=lambda *v: calls.append(("move", v)),
        _set_avoid_remote_command=lambda value: (calls.append(("remote", value)), 66)[1],
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
    )
    fake._avoid_auto_interrupt = lambda: interrupt(fake)
    fake._avoid_auto_cancel = lambda **kwargs: cancel(fake, **kwargs)
    check_timeout(fake)
    assert fake._avoid_auto_state == "release_pending"
    assert fake._avoid_auto_pending == {66}

    # The verification ACK was invalidated by the timeout; it cannot arm again.
    late = SimpleNamespace(header=SimpleNamespace(identity=SimpleNamespace(id=55)))
    on_response(fake, late)
    assert fake._avoid_auto_state == "release_pending"

    fake._avoid_auto_state = "verify_pending"
    fake._avoid_auto_last_command = time.monotonic() - 1
    fake._avoid_auto_pending = {57}
    fake._pending_avoid_requests = {57: ("switch_get", time.monotonic(), None)}
    stale_success = SimpleNamespace(
        header=SimpleNamespace(identity=SimpleNamespace(id=57), status=SimpleNamespace(code=0)),
        data='{"enable":true}',
    )
    on_response(fake, stale_success)
    assert fake._avoid_auto_state == "release_pending"
    assert calls[-2:] == [("move", (0.0, 0.0, 0.0)), ("remote", False)]


def test_verify_timeout_retries_once_in_flight_then_matching_ack_rearms():
    check_timeouts = _method("_check_avoid_request_timeouts", {
        "time": time, "AVOID_SERVICE_TIMEOUT_SEC": 3.0,
        "AVOID_SWITCH_VERIFY_RETRY_INTERVAL_SEC": 0.5,
        "AVOID_SWITCH_VERIFY_MAX_RETRIES": 2,
        "AVOID_SERVICE_API_IDS": {"switch_get": 1002},
    })
    on_response = _method("_on_avoid_response", {"json": json, "time": time})
    query_calls, move_calls = [], []
    fake = SimpleNamespace(
        _pending_avoid_requests={1: ("switch_get", time.monotonic() - 0.6, None)},
        _avoid_auto_pending={1}, _avoid_auto_state="verify_pending",
        _avoid_auto_verify_retries=0, _avoid_auto_fault=False, _avoid_auto_generation=0,
        _enabled=True, _avoid_auto_arm=True, _avoid_auto_last_command=time.monotonic(),
        _command_timeout_sec=0.5, _avoid_auto_command_seq=9, _avoid_auto_last_switch_check=0,
        _avoid_remote_command_enabled=True,
        _publish_avoid_request=lambda *args, **kwargs: (
            query_calls.append(args),
            fake._pending_avoid_requests.update({2: ("switch_get", time.monotonic(), None)}),
            2,
        )[-1],
        _publish_avoid_move=lambda *v: move_calls.append(v),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
    )
    check_timeouts(fake)
    assert fake._avoid_auto_state == "verify_pending"
    assert fake._avoid_auto_verify_retries == 1
    assert fake._avoid_auto_pending == {2}
    assert query_calls == [(1002, "{}", "switch_get")]
    assert move_calls == []

    response = SimpleNamespace(
        header=SimpleNamespace(identity=SimpleNamespace(id=2), status=SimpleNamespace(code=0)),
        data='{"enable":true}',
    )
    on_response(fake, response)
    assert fake._avoid_auto_state == "armed"
    assert fake._avoid_auto_verify_retries == 0


def test_verify_retry_exhaustion_latches_and_releases():
    check_timeouts = _method("_check_avoid_request_timeouts", {
        "time": time, "AVOID_SERVICE_TIMEOUT_SEC": 3.0,
        "AVOID_SWITCH_VERIFY_RETRY_INTERVAL_SEC": 0.5,
        "AVOID_SWITCH_VERIFY_MAX_RETRIES": 2,
        "AVOID_SERVICE_API_IDS": {"switch_get": 1002},
    })
    fail = _method("_avoid_auto_fail", {})
    calls = []
    fake = SimpleNamespace(
        _pending_avoid_requests={3: ("switch_get", time.monotonic() - 0.6, None)},
        _avoid_auto_pending={3}, _avoid_auto_state="verify_pending",
        _avoid_auto_verify_retries=2, _avoid_auto_fault=False, _avoid_auto_generation=0,
        _avoid_remote_command_enabled=True, _avoid_auto_release_unconfirmed=False,
        _enabled=True, _avoid_auto_last_command=time.monotonic(), _command_timeout_sec=0.5,
        _publish_avoid_move=lambda *v: calls.append(("move", v)),
        _set_avoid_remote_command=lambda enabled: (calls.append(("release", enabled)), 99)[1],
        get_logger=lambda: SimpleNamespace(warning=lambda _: None),
    )
    fake._avoid_auto_fail = lambda reason, **kwargs: fail(fake, reason, **kwargs)
    check_timeouts(fake)
    assert fake._avoid_auto_fault is True and fake._avoid_auto_state == "fault"
    assert fake._pending_avoid_requests == {} and fake._avoid_auto_pending == {99}
    assert calls == [("move", (0.0, 0.0, 0.0)), ("release", False)]


def test_zero_during_verify_cancels_retry_and_ignores_late_response():
    handler = _method("_handle_payload", {
        "json": json, "time": time, "math": __import__("math"),
        "posture_api_id": lambda _: None,
    })
    check_timeouts = _method("_check_avoid_request_timeouts", {
        "time": time, "AVOID_SERVICE_TIMEOUT_SEC": 3.0,
        "AVOID_SWITCH_VERIFY_RETRY_INTERVAL_SEC": 0.5,
        "AVOID_SWITCH_VERIFY_MAX_RETRIES": 2,
        "AVOID_SERVICE_API_IDS": {"switch_get": 1002},
    })
    on_response = _method("_on_avoid_response", {"json": json, "time": time})
    cancel = _method("_avoid_auto_cancel", {})
    interrupt = _method("_avoid_auto_interrupt", {})
    query_calls, move_calls = [], []
    fake = SimpleNamespace(
        _udp_packets=0, _malformed_packets=0, _dropped_disabled=0, _avoid_not_ready_drops=0,
        _enabled=True, _control_mode="obstacles_avoid", _avoid_service_enabled=True,
        _avoid_auto_arm=True, _avoid_auto_fault=False, _avoid_auto_state="verify_pending",
        _avoid_auto_pending={4}, _pending_avoid_requests={4: ("switch_get", time.monotonic() - 0.6, None)},
        _avoid_auto_generation=0, _avoid_auto_verify_retries=1,
        _avoid_auto_last_command=time.monotonic(), _avoid_auto_command_seq=3,
        _last_command_time=None, _avoid_remote_command_enabled=True,
        _max_linear_x=0.8, _max_linear_y=0.5, _max_angular_z=1.2,
        _clamp=lambda v, limit: max(-limit, min(v, limit)),
        _publish_avoid_move=lambda *v: move_calls.append(v),
        _set_avoid_remote_command=lambda enabled: (query_calls.append(("release", enabled)), 5)[1],
        get_clock=lambda: SimpleNamespace(now=lambda: object()),
        get_logger=lambda: SimpleNamespace(warning=lambda _: None, info=lambda _: None),
    )
    fake._avoid_auto_interrupt = lambda: interrupt(fake)
    fake._avoid_auto_cancel = lambda **kwargs: cancel(fake, **kwargs)
    handler(fake, b'{"x":0,"y":0,"yaw":0}')
    assert fake._avoid_auto_state == "release_pending"
    assert fake._avoid_auto_pending == {5}
    check_timeouts(fake)
    assert query_calls == [("release", False)]

    late = SimpleNamespace(header=SimpleNamespace(identity=SimpleNamespace(id=4)))
    on_response(fake, late)
    assert fake._avoid_auto_state == "release_pending"
    assert query_calls == [("release", False)]
