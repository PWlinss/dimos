#!/usr/bin/env python3
# Copyright 2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convert loopback UDP commands to guarded Unitree Sport or avoid requests."""

import json
import math
import os
import socket
import time
from typing import Any, Dict, Optional, Tuple

import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from unitree_api.msg import Request, Response

from posture_contract import posture_api_id


MOVE_API_ID = 1008
STOP_MOVE_API_ID = 1003
POSTURE_COMMAND_INTERVAL_SEC = 2.0
AVOID_SERVICE_API_IDS = {"switch_get": 1002, "move": 1003, "use_remote_command": 1004}
AVOID_SERVICE_TIMEOUT_SEC = 3.0
AVOID_SWITCH_VERIFY_INTERVAL_SEC = 0.5
AVOID_SWITCH_VERIFY_RETRY_INTERVAL_SEC = 0.5
AVOID_SWITCH_VERIFY_MAX_RETRIES = 2
AVOID_SWITCH_MAX_AGE_SEC = 1.5


class UdpToSportRequest(Node):
    """Runs on the NX robot-bus DDS participant with an explicit enable gate."""

    def __init__(self) -> None:
        super().__init__("udp_to_sport_request")
        self.declare_parameter("udp_host", "127.0.0.1")
        self.declare_parameter("udp_port", 39101)
        self.declare_parameter("enabled", False)
        self.declare_parameter("max_linear_x", 0.8)
        self.declare_parameter("max_linear_y", 0.5)
        self.declare_parameter("max_angular_z", 1.2)
        self.declare_parameter("command_timeout_sec", 0.5)
        self.declare_parameter("stats_interval_sec", 2.0)
        self.declare_parameter(
            "avoid_service_enabled",
            os.getenv("DIMOS_NX_AVOID_SERVICE_ENABLED", "false").lower() == "true",
        )
        self.declare_parameter("control_mode", os.getenv("DIMOS_NX_CONTROL_MODE", "sport"))

        initial_enabled = self.get_parameter("enabled").value
        if not isinstance(initial_enabled, bool):
            raise TypeError("enabled must be a boolean")
        self._enabled = initial_enabled
        self._max_linear_x = self.get_parameter("max_linear_x").value
        self._max_linear_y = self.get_parameter("max_linear_y").value
        self._max_angular_z = self.get_parameter("max_angular_z").value
        self._command_timeout_sec = self.get_parameter("command_timeout_sec").value
        self._stats_interval_sec = self.get_parameter("stats_interval_sec").value
        self._avoid_service_enabled = self.get_parameter("avoid_service_enabled").value
        self._control_mode = self.get_parameter("control_mode").value
        if not isinstance(self._avoid_service_enabled, bool):
            raise TypeError("avoid_service_enabled must be a boolean")
        if self._control_mode not in ("sport", "obstacles_avoid"):
            raise ValueError("control_mode must be 'sport' or 'obstacles_avoid'")
        if self._control_mode == "obstacles_avoid" and not self._avoid_service_enabled:
            raise ValueError("obstacles_avoid control_mode requires avoid_service_enabled")
        self._last_command_time = None
        self._udp_packets = 0
        self._malformed_packets = 0
        self._dropped_disabled = 0
        self._move_requests = 0
        self._stop_requests = 0
        self._timeout_stops = 0
        self._posture_requests = 0
        self._last_posture_request_time = 0.0
        self._pending_avoid_requests: Dict[int, Tuple[str, float, Optional[bool]]] = {}
        self._avoid_switch_enabled: Optional[bool] = None
        self._avoid_remote_command_enabled: Optional[bool] = None
        self._avoid_not_ready_drops = 0
        self._avoid_auto_arm = os.getenv("DIMOS_NX_AVOID_AUTO_ARM", "false").lower() == "true"
        self._avoid_auto_state = "idle"
        self._avoid_auto_fault = False
        self._avoid_auto_pending = set()
        self._avoid_auto_generation = 0
        self._avoid_auto_last_command = 0.0
        self._avoid_auto_command_seq = 0
        self._avoid_auto_armed_seq = 0
        self._avoid_auto_last_switch_check = 0.0
        self._avoid_auto_verify_retries = 0
        self._avoid_auto_release_unconfirmed = False

        udp_host = self.get_parameter("udp_host").value
        udp_port = self.get_parameter("udp_port").value
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind((udp_host, udp_port))
        self._socket.setblocking(False)
        self._publisher = self.create_publisher(Request, "/api/sport/request", 10)
        self._avoid_publisher = None
        if self._avoid_service_enabled:
            self._avoid_publisher = self.create_publisher(
                Request, "/api/obstacles_avoid/request", 10
            )
            self._avoid_response_sub = self.create_subscription(
                Response,
                "/api/obstacles_avoid/response",
                self._on_avoid_response,
                10,
            )
        self._poll_timer = self.create_timer(0.02, self._poll_udp)
        self._timeout_timer = self.create_timer(0.05, self._check_timeout)
        self._stats_timer = self.create_timer(self._stats_interval_sec, self._log_stats)
        self._avoid_timeout_timer = self.create_timer(0.1, self._check_avoid_request_timeouts)
        self.add_on_set_parameters_callback(self._on_parameters)
        self.get_logger().info(
            f"Go2 Sport gateway started: enabled={self._enabled} udp={udp_host}:{udp_port}"
        )

    def _on_parameters(self, parameters: Any) -> SetParametersResult:
        protected = {"udp_host", "udp_port", "avoid_service_enabled", "control_mode"}
        if any(parameter.name in protected for parameter in parameters):
            return SetParametersResult(
                successful=False,
                reason="udp_host and udp_port require a gateway restart",
            )
        if any(
            parameter.name == "enabled" and not isinstance(parameter.value, bool)
            for parameter in parameters
        ):
            return SetParametersResult(
                successful=False,
                reason="enabled must be a boolean",
            )

        was_enabled = self._enabled
        for parameter in parameters:
            if parameter.name == "enabled":
                self._enabled = parameter.value
            elif parameter.name == "max_linear_x":
                self._max_linear_x = parameter.value
            elif parameter.name == "max_linear_y":
                self._max_linear_y = parameter.value
            elif parameter.name == "max_angular_z":
                self._max_angular_z = parameter.value
            elif parameter.name == "command_timeout_sec":
                self._command_timeout_sec = parameter.value
            elif parameter.name == "stats_interval_sec":
                self._stats_interval_sec = parameter.value

        if was_enabled and not self._enabled:
            self._last_command_time = None
            if self._control_mode == "obstacles_avoid":
                if self._avoid_auto_arm:
                    self._avoid_auto_cancel(force=True)
                else:
                    self._stop_avoid_control()
            else:
                self._publish_stop()
        elif not was_enabled and self._enabled and self._avoid_auto_arm:
            if self._avoid_auto_release_unconfirmed:
                self._avoid_auto_fault = True
                self._avoid_auto_state = "fault"
            else:
                self._avoid_auto_fault = False
                if self._avoid_auto_state != "release_pending":
                    self._avoid_auto_state = "idle"
            self._avoid_auto_generation += 1

        return SetParametersResult(successful=True)

    def _poll_udp(self) -> None:
        while True:
            try:
                payload, _ = self._socket.recvfrom(4096)
            except BlockingIOError:
                return
            self._handle_payload(payload)

    def _handle_payload(self, payload: bytes) -> None:
        self._udp_packets += 1
        try:
            command = json.loads(payload.decode())
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._malformed_packets += 1
            self.get_logger().warning("Discarded malformed local command packet")
            return

        if isinstance(command, dict) and "action" in command:
            if not self._enabled:
                self._dropped_disabled += 1
                return
            api_id = posture_api_id(command)
            if api_id is not None:
                now = time.monotonic()
                if now - self._last_posture_request_time < POSTURE_COMMAND_INTERVAL_SEC:
                    self._malformed_packets += 1
                    self.get_logger().warning("Discarded rate-limited posture command")
                    return
                self._publish_posture(api_id)
                self._last_posture_request_time = now
                return

            if not self._avoid_service_enabled:
                self._malformed_packets += 1
                self.get_logger().warning("Discarded avoid-service command: service is disabled")
                return
            is_release = (
                command.get("action") == "avoid_remote_command"
                and command.get("enabled") is False
            )
            if not is_release and any(
                action != "move" for action, _, _ in self._pending_avoid_requests.values()
            ):
                self._avoid_not_ready_drops += 1
                return
            if command == {"action": "avoid_switch_get"}:
                self._avoid_switch_enabled = None
                self._publish_avoid_request(
                    AVOID_SERVICE_API_IDS["switch_get"], "{}", "switch_get", no_reply=False
                )
                return
            if self._control_mode != "obstacles_avoid":
                self._malformed_packets += 1
                self.get_logger().warning(
                    "Discarded remote-command action: control_mode is not obstacles_avoid"
                )
                return
            if (
                set(command) == {"action", "enabled"}
                and command.get("action") == "avoid_remote_command"
                and isinstance(command.get("enabled"), bool)
            ):
                if not command["enabled"]:
                    if self._avoid_auto_arm:
                        self._avoid_auto_cancel()
                    else:
                        self._stop_avoid_control()
                else:
                    self._set_avoid_remote_command(True)
                return

            if "action" in command:
                self._malformed_packets += 1
                self.get_logger().warning("Discarded invalid posture or avoid-service command")
                return

        try:
            x, y, yaw = (float(command[key]) for key in ("x", "y", "yaw"))
            if not all(map(math.isfinite, (x, y, yaw))):
                raise ValueError("velocity must be finite")
            x = self._clamp(x, self._max_linear_x)
            y = self._clamp(y, self._max_linear_y)
            yaw = self._clamp(yaw, self._max_angular_z)
        except (KeyError, TypeError, ValueError):
            self._malformed_packets += 1
            self.get_logger().warning("Discarded malformed local velocity packet")
            return

        if not self._enabled:
            self._dropped_disabled += 1
            return

        now = self.get_clock().now()
        if x == 0.0 and y == 0.0 and yaw == 0.0:
            if self._avoid_auto_arm and self._control_mode == "obstacles_avoid":
                self._last_command_time = None
                self._avoid_auto_cancel()
            else:
                self._last_command_time = now
                self._publish_motion_stop()
        elif self._control_mode == "obstacles_avoid":
            if self._avoid_auto_arm:
                self._avoid_auto_last_command = time.monotonic()
                self._avoid_auto_command_seq += 1
                if self._avoid_auto_fault:
                    self._avoid_not_ready_drops += 1
                elif self._avoid_auto_state == "armed":
                    if time.monotonic() - self._avoid_auto_last_switch_check > AVOID_SWITCH_MAX_AGE_SEC:
                        self._avoid_auto_fail("avoidance switch confirmation expired")
                        self._avoid_not_ready_drops += 1
                    else:
                        self._last_command_time = now
                        self._publish_avoid_move(x, y, yaw)
                elif self._avoid_auto_state == "idle":
                    self._avoid_auto_begin()
                else:
                    self._avoid_not_ready_drops += 1
                return
            if self._avoid_switch_enabled is True and self._avoid_remote_command_enabled is True:
                self._last_command_time = now
                self._publish_avoid_move(x, y, yaw)
            else:
                self._avoid_not_ready_drops += 1
        else:
            self._last_command_time = now
            self._publish_move(x, y, yaw)

    def _check_timeout(self) -> None:
        if (self._avoid_auto_arm and self._control_mode == "obstacles_avoid"
                and self._avoid_auto_state in ("switch_pending", "remote_pending", "armed", "verify_pending")
                and self._avoid_auto_last_command
                and time.monotonic() - self._avoid_auto_last_command > self._command_timeout_sec):
            self._last_command_time = None
            self._timeout_stops += 1
            self._avoid_auto_cancel()
            return
        if (self._avoid_auto_arm and self._control_mode == "obstacles_avoid"
                and self._avoid_auto_state == "armed"
                and time.monotonic() - self._avoid_auto_last_switch_check >= AVOID_SWITCH_VERIFY_INTERVAL_SEC):
            self._avoid_auto_state = "verify_pending"
            self._avoid_auto_verify_retries = 0
            self._last_command_time = None
            request_id = self._publish_avoid_request(
                AVOID_SERVICE_API_IDS["switch_get"], "{}", "switch_get", no_reply=False
            )
            if request_id < 0:
                self._avoid_auto_fail("switch_get publish failed during verification")
            else:
                self._avoid_auto_pending.add(request_id)
            self._publish_avoid_move(0.0, 0.0, 0.0)
            return
        if not self._enabled or self._last_command_time is None:
            return

        elapsed = (self.get_clock().now() - self._last_command_time).nanoseconds / 1e9
        if elapsed > self._command_timeout_sec:
            self._last_command_time = None
            self._timeout_stops += 1
            if self._control_mode == "obstacles_avoid":
                if self._avoid_auto_arm:
                    self._avoid_auto_cancel()
                else:
                    self._stop_avoid_control()
            else:
                self._publish_stop()

    def _publish_move(self, x: float, y: float, yaw: float) -> None:
        request = Request()
        request.header.identity.id = int(time.monotonic_ns() & 0x7FFFFFFF)
        request.header.identity.api_id = MOVE_API_ID
        request.parameter = json.dumps({"x": x, "y": y, "z": yaw}, separators=(",", ":"))
        self._publisher.publish(request)
        self._move_requests += 1

    def _publish_stop(self) -> None:
        request = Request()
        request.header.identity.id = int(time.monotonic_ns() & 0x7FFFFFFF)
        request.header.identity.api_id = STOP_MOVE_API_ID
        self._publisher.publish(request)
        self._stop_requests += 1

    def _publish_posture(self, api_id: int) -> None:
        request = Request()
        request.header.identity.id = int(time.monotonic_ns() & 0x7FFFFFFF)
        request.header.identity.api_id = api_id
        self._publisher.publish(request)
        self._posture_requests += 1

    def _publish_avoid_request(
        self,
        api_id: int,
        parameter: str,
        action: str,
        *,
        no_reply: bool,
        remote_command_enabled: Optional[bool] = None,
    ) -> int:
        request = Request()
        request_id = time.monotonic_ns()
        request.header.identity.id = request_id
        request.header.identity.api_id = api_id
        request.header.lease.id = 0
        request.header.policy.priority = 0
        request.header.policy.noreply = no_reply
        request.parameter = parameter
        try:
            self._avoid_publisher.publish(request)
        except Exception as exc:
            if action == "switch_get":
                self._avoid_switch_enabled = None
            elif action == "use_remote_command":
                self._avoid_remote_command_enabled = None
            self.get_logger().warning(f"Avoid service {action} publish failed: {exc}")
            if self._control_mode == "obstacles_avoid" and action != "move":
                self._publish_avoid_move(0.0, 0.0, 0.0)
                if action == "switch_get" or remote_command_enabled is True:
                    self._set_avoid_remote_command(False)
            return -1
        if not no_reply:
            if action == "use_remote_command":
                self._avoid_remote_command_enabled = None
            self._pending_avoid_requests[request_id] = (
                action,
                time.monotonic(),
                remote_command_enabled,
            )
        return request_id

    def _set_avoid_remote_command(self, enabled: bool) -> int:
        return self._publish_avoid_request(
            AVOID_SERVICE_API_IDS["use_remote_command"],
            json.dumps(
                {"is_remote_commands_from_api": enabled},
                separators=(",", ":"),
            ),
            "use_remote_command",
            no_reply=False,
            remote_command_enabled=enabled,
        )

    def _avoid_auto_begin(self) -> None:
        if self._avoid_auto_fault or not self._enabled or not self._avoid_auto_arm:
            return
        self._avoid_auto_state = "switch_pending"
        request_id = self._publish_avoid_request(
            AVOID_SERVICE_API_IDS["switch_get"], "{}", "switch_get", no_reply=False
        )
        if request_id < 0:
            self._avoid_auto_fail("switch_get publish failed")
        else:
            self._avoid_auto_pending.add(request_id)

    def _avoid_auto_interrupt(self) -> None:
        if not self._avoid_auto_arm:
            return
        self._avoid_auto_generation += 1
        self._avoid_auto_pending.clear()
        self._pending_avoid_requests.clear()
        self._avoid_auto_verify_retries = 0
        if not self._avoid_auto_fault:
            self._avoid_auto_state = "idle"

    def _avoid_auto_cancel(self, *, force: bool = False) -> None:
        if not self._avoid_auto_arm:
            return
        if not force and self._avoid_auto_state in ("idle", "release_pending", "fault"):
            return
        self._avoid_auto_interrupt()
        self._publish_avoid_move(0.0, 0.0, 0.0)
        if self._avoid_auto_fault:
            return
        self._avoid_auto_state = "release_pending"
        self._avoid_auto_release_unconfirmed = True
        request_id = self._set_avoid_remote_command(False)
        if request_id < 0:
            self._avoid_auto_fail("release publish failed", release=False)
        else:
            self._avoid_auto_pending.add(request_id)

    def _avoid_auto_fail(self, reason: str, *, release: bool = True) -> None:
        self._avoid_auto_fault = True
        self._avoid_auto_state = "fault"
        self._avoid_auto_generation += 1
        self._avoid_auto_pending.clear()
        self._pending_avoid_requests.clear()
        self._avoid_remote_command_enabled = None
        self._publish_avoid_move(0.0, 0.0, 0.0)
        if release:
            self._avoid_auto_release_unconfirmed = True
            request_id = self._set_avoid_remote_command(False)
            if request_id >= 0:
                self._avoid_auto_pending.add(request_id)
        self.get_logger().warning(f"Avoid auto-arm latched fault: {reason}")

    def _publish_avoid_move(self, x: float, y: float, yaw: float) -> None:
        # Unitree's ObstaclesAvoidClient.Move uses mode=0 and a no-reply request.
        result = self._publish_avoid_request(
            AVOID_SERVICE_API_IDS["move"],
            json.dumps({"x": x, "y": y, "yaw": yaw, "mode": 0}, separators=(",", ":")),
            "move",
            no_reply=True,
        )
        if result >= 0:
            self._move_requests += 1
        else:
            self._avoid_remote_command_enabled = None

    def _publish_motion_stop(self) -> None:
        if self._control_mode == "obstacles_avoid":
            self._publish_avoid_move(0.0, 0.0, 0.0)
        else:
            self._publish_stop()

    def _stop_avoid_control(self) -> None:
        # Fail closed locally first, then best-effort stop and relinquish API input.
        self._avoid_remote_command_enabled = None
        self._pending_avoid_requests = {
            request_id: pending
            for request_id, pending in self._pending_avoid_requests.items()
            if pending[0] == "move"
        }
        self._publish_avoid_move(0.0, 0.0, 0.0)
        self._set_avoid_remote_command(False)

    def _on_avoid_response(self, response: Response) -> None:
        request_id = response.header.identity.id
        pending = self._pending_avoid_requests.pop(request_id, None)
        if pending is None:
            return
        auto_request = request_id in self._avoid_auto_pending
        if auto_request:
            self._avoid_auto_pending.discard(request_id)
        action, _, requested_remote_enabled = pending
        status = response.header.status.code
        if status != 0:
            if auto_request:
                self._avoid_auto_fail(
                    f"{action} status={status}",
                    release=not (action == "use_remote_command" and requested_remote_enabled is False),
                )
                return
            if action == "switch_get":
                self._avoid_switch_enabled = None
            elif action == "use_remote_command":
                self._avoid_remote_command_enabled = None
            if self._control_mode == "obstacles_avoid" and (
                action == "switch_get" or requested_remote_enabled is True
            ):
                self._stop_avoid_control()
            elif self._control_mode == "obstacles_avoid":
                self._publish_avoid_move(0.0, 0.0, 0.0)
            self.get_logger().warning(
                f"Avoid service {action} failed: status={status} request_id={request_id}"
            )
            return
        if action == "switch_get":
            try:
                enabled = json.loads(response.data)["enable"]
                if not isinstance(enabled, bool):
                    raise ValueError("enable is not boolean")
            except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self._avoid_switch_enabled = None
                if auto_request:
                    self._avoid_auto_fail(f"invalid switch_get data: {exc}")
                elif self._control_mode == "obstacles_avoid":
                    self._stop_avoid_control()
                self.get_logger().warning(f"Avoid service switch_get returned invalid data: {exc}")
                return
            self._avoid_switch_enabled = enabled
            self.get_logger().info(f"Avoid service switch_get: enabled={enabled}")
            if not enabled and self._control_mode == "obstacles_avoid":
                if auto_request:
                    self._avoid_auto_fail("avoidance switch is off")
                    return
                self._stop_avoid_control()
            if auto_request and enabled and self._avoid_auto_state == "verify_pending":
                if (not self._enabled or not self._avoid_auto_last_command
                        or time.monotonic() - self._avoid_auto_last_command > self._command_timeout_sec):
                    self._avoid_auto_cancel()
                    return
                self._avoid_auto_last_switch_check = time.monotonic()
                self._avoid_auto_verify_retries = 0
                self._avoid_auto_state = "armed"
                self._avoid_auto_armed_seq = self._avoid_auto_command_seq
                return
            if auto_request and enabled:
                if (time.monotonic() - self._avoid_auto_last_command > self._command_timeout_sec
                        or self._avoid_auto_state != "switch_pending"):
                    self._avoid_auto_cancel()
                    return
                self._avoid_auto_state = "remote_pending"
                next_id = self._publish_avoid_request(
                    AVOID_SERVICE_API_IDS["use_remote_command"],
                    json.dumps({"is_remote_commands_from_api": True}, separators=(",", ":")),
                    "use_remote_command", no_reply=False, remote_command_enabled=True
                )
                if next_id < 0:
                    self._avoid_auto_fail("use_remote_command publish failed")
                else:
                    self._avoid_auto_pending.add(next_id)
        else:
            self._avoid_remote_command_enabled = requested_remote_enabled
            if (auto_request and action == "use_remote_command"
                    and requested_remote_enabled is False):
                self._avoid_auto_release_unconfirmed = False
                if self._avoid_auto_state == "release_pending":
                    self._avoid_auto_state = "idle"
                return
            self.get_logger().info(
                f"Avoid service {action} acknowledged: enabled={requested_remote_enabled}; "
                "physical remote ownership is not confirmed"
            )
            if auto_request and action == "use_remote_command" and requested_remote_enabled is True:
                if (self._avoid_auto_state != "remote_pending" or
                        time.monotonic() - self._avoid_auto_last_command > self._command_timeout_sec):
                    self._avoid_auto_cancel()
                else:
                    self._avoid_auto_state = "armed"
                    self._avoid_auto_last_switch_check = time.monotonic()
                    self._avoid_auto_armed_seq = self._avoid_auto_command_seq

    def _check_avoid_request_timeouts(self) -> None:
        now = time.monotonic()
        expired = [
            request_id
            for request_id, (action, sent_at, _) in self._pending_avoid_requests.items()
            if now - sent_at > (
                AVOID_SWITCH_VERIFY_RETRY_INTERVAL_SEC
                if (action == "switch_get" and request_id in self._avoid_auto_pending
                    and self._avoid_auto_state == "verify_pending")
                else AVOID_SERVICE_TIMEOUT_SEC
            )
        ]
        for request_id in expired:
            pending = self._pending_avoid_requests.pop(request_id, None)
            if pending is None:
                continue
            action, _, requested_remote_enabled = pending
            auto_request = request_id in self._avoid_auto_pending
            self._avoid_auto_pending.discard(request_id)
            if auto_request:
                if action == "switch_get" and self._avoid_auto_state == "verify_pending":
                    if (not self._enabled or not self._avoid_auto_last_command
                            or now - self._avoid_auto_last_command > self._command_timeout_sec):
                        self._avoid_auto_cancel()
                        continue
                    if self._avoid_auto_verify_retries < AVOID_SWITCH_VERIFY_MAX_RETRIES:
                        self._avoid_auto_verify_retries += 1
                        retry_id = self._publish_avoid_request(
                            AVOID_SERVICE_API_IDS["switch_get"], "{}", "switch_get", no_reply=False
                        )
                        if retry_id >= 0:
                            self._avoid_auto_pending.add(retry_id)
                            self.get_logger().warning(
                                "Avoid SwitchGet verification timed out; "
                                f"retry={self._avoid_auto_verify_retries}/"
                                f"{AVOID_SWITCH_VERIFY_MAX_RETRIES} request_id={retry_id}"
                            )
                            continue
                        self._avoid_auto_fail("switch_get verification retry publish failed")
                        continue
                self._avoid_auto_fail(
                    f"{action} timeout",
                    release=not (action == "use_remote_command" and requested_remote_enabled is False),
                )
                continue
            if action == "switch_get":
                self._avoid_switch_enabled = None
                if self._control_mode == "obstacles_avoid":
                    self._stop_avoid_control()
            elif action == "use_remote_command":
                self._avoid_remote_command_enabled = None
                if requested_remote_enabled is True:
                    self._stop_avoid_control()
                else:
                    self._publish_avoid_move(0.0, 0.0, 0.0)
            self.get_logger().warning(
                f"Avoid service {action} timed out: request_id={request_id}"
            )

    def _log_stats(self) -> None:
        self.get_logger().info(
            "sport gateway stats: "
            f"enabled={self._enabled} udp_packets={self._udp_packets} "
            f"malformed={self._malformed_packets} "
            f"dropped_disabled={self._dropped_disabled} "
            f"move_requests={self._move_requests} "
            f"stop_requests={self._stop_requests} "
            f"posture_requests={self._posture_requests} "
            f"avoid_switch={self._avoid_switch_enabled} "
            f"avoid_remote_command={self._avoid_remote_command_enabled} "
            f"avoid_auto_arm={self._avoid_auto_arm} "
            f"avoid_auto_state={self._avoid_auto_state} "
            f"avoid_auto_fault={self._avoid_auto_fault} "
            f"avoid_not_ready_drops={self._avoid_not_ready_drops} "
            f"timeout_stops={self._timeout_stops}"
        )

    @staticmethod
    def _clamp(value: float, limit: float) -> float:
        return max(-abs(limit), min(value, abs(limit)))

    def destroy_node(self) -> bool:
        if self._enabled:
            if self._control_mode == "obstacles_avoid":
                self._stop_avoid_control()
            else:
                self._publish_motion_stop()
        self._socket.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UdpToSportRequest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
