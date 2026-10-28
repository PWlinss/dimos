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

"""Explicit, token-protected control for the two NX ROS motion gates."""

import logging
import os
import re
import secrets
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any


# Eight serialized CLI calls fit inside the frontend's 60-second mutation ack.
_TIMEOUT_SECONDS = 6.0
_BOOL_OUTPUT = re.compile(r"Boolean value is: (True|False)\s*")
_SET_OUTPUT = re.compile(r"Set parameter successful\s*")
_DEFAULT_WIFI_DDS_URI = (
    Path(__file__).resolve().parents[3]
    .joinpath("docker", "navigation", "nx_bridge", "cyclonedds_pusai_wifi.xml")
    .as_uri()
)
_logger = logging.getLogger(__name__)


class NXMotionGate:
    """Read and set only the relay and downstream Sport gateway enabled flags."""

    _NODES = {"relay": "/nx_cmd_vel_relay", "gateway": "/udp_to_sport_request"}

    def __init__(self, runner: Callable[..., Any] = subprocess.run) -> None:
        self._runner = runner

    def status(self) -> dict[str, Any]:
        states, errors = self._read_all()
        return self._result(states, errors)

    def set(self, enabled: bool, sid: str = "") -> dict[str, Any]:
        current, read_errors = self._read_all()
        before_errors = list(read_errors)
        _logger.info(
            "NX motion gate set before: sid=%s enabled=%s relay=%s gateway=%s error=%s",
            sid,
            enabled,
            current.get("relay"),
            current.get("gateway"),
            "; ".join(before_errors) or None,
        )
        if enabled and read_errors:
            return self._audit_result(
                current,
                ["cannot open gates without a successful initial read", *read_errors],
                sid,
                enabled,
            )
        if enabled and (
            current.get("relay") is not False or current.get("gateway") is not False
        ):
            return self._audit_result(
                current,
                ["cannot open gates unless both gates are currently false"],
                sid,
                enabled,
            )

        errors: list[str] = []
        order = ("gateway", "relay") if enabled else ("relay", "gateway")
        for gate in order:
            set_error = self._set_one(gate, enabled)
            if set_error:
                errors.append(set_error)
            observed, read_error = self._read_one(gate)
            if read_error:
                errors.append(read_error)
            elif observed is not enabled:
                errors.append(f"{gate} readback did not match requested state")
            if enabled and gate == "gateway" and (set_error or read_error or observed is not True):
                break

        final, final_errors = self._read_all()
        errors.extend(final_errors)
        if not final_errors and any(final.get(gate) is not enabled for gate in self._NODES):
            errors.append("final gate state did not match requested state")
        return self._audit_result(final, errors, sid, enabled)

    def _audit_result(
        self,
        states: dict[str, bool | None],
        errors: list[str],
        sid: str,
        enabled: bool,
    ) -> dict[str, Any]:
        _logger.info(
            "NX motion gate set after: sid=%s enabled=%s relay=%s gateway=%s error=%s",
            sid,
            enabled,
            states.get("relay"),
            states.get("gateway"),
            "; ".join(errors) or None,
        )
        return self._result(states, errors)

    def _read_all(self) -> tuple[dict[str, bool | None], list[str]]:
        states: dict[str, bool | None] = {}
        errors: list[str] = []
        for gate in self._NODES:
            states[gate], error = self._read_one(gate)
            if error:
                errors.append(error)
        return states, errors

    def _read_one(self, gate: str) -> tuple[bool | None, str | None]:
        node = self._NODES[gate]
        result, error = self._run(["ros2", "param", "get", node, "enabled"])
        if error:
            return None, f"{gate} read failed: {error}"
        output = result.stdout if isinstance(result.stdout, str) else ""
        match = _BOOL_OUTPUT.fullmatch(output.strip())
        if result.returncode != 0 or match is None:
            return None, f"{gate} read returned an invalid boolean"
        return match.group(1) == "True", None

    def _set_one(self, gate: str, enabled: bool) -> str | None:
        node = self._NODES[gate]
        value = "true" if enabled else "false"
        result, error = self._run(["ros2", "param", "set", node, "enabled", value])
        if error:
            return f"{gate} set failed: {error}"
        output = result.stdout if isinstance(result.stdout, str) else ""
        if result.returncode != 0 or _SET_OUTPUT.fullmatch(output.strip()) is None:
            return f"{gate} set was not confirmed"
        return None

    def _run(self, argv: list[str]) -> tuple[Any | None, str | None]:
        try:
            result = self._runner(
                argv,
                capture_output=True,
                text=True,
                timeout=_TIMEOUT_SECONDS,
                check=False,
                env=self._ros2_environment(),
            )
        except subprocess.TimeoutExpired:
            return None, "command timed out"
        except OSError as exc:
            return None, f"command unavailable ({type(exc).__name__})"
        return result, None

    @staticmethod
    def _ros2_environment() -> dict[str, str]:
        env = os.environ.copy()
        env["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
        env["CYCLONEDDS_URI"] = os.environ.get("DIMOS_NX_GATE_DDS_URI") or _DEFAULT_WIFI_DDS_URI
        return env

    def _result(self, states: dict[str, bool | None], errors: list[str]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ok": (
                not errors
                and states.get("relay") is not None
                and states.get("gateway") is not None
            ),
            "relay": states.get("relay"),
            "gateway": states.get("gateway"),
        }
        if errors:
            result["error"] = "; ".join(errors)
        return result


def authorize_gate_token(supplied: Any, configured: str | None = None) -> bool:
    """Validate the browser token without ever including it in an error."""
    expected = os.environ.get("DIMOS_GATE_TOKEN", "") if configured is None else configured
    if not isinstance(expected, str) or not expected or not isinstance(supplied, str):
        return False
    try:
        return secrets.compare_digest(expected, supplied)
    except (TypeError, ValueError):
        return False


__all__ = ["NXMotionGate", "authorize_gate_token"]
