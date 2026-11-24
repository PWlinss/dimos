# Copyright 2025 Dimensional Inc.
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

"""Loopback-only NX management page and durable startup worker."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import requests

from dimos.core.run_registry import REGISTRY_DIR, RunEntry, is_pid_alive
from dimos.mapping.nx_scenes import list_scenes, select_scene

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = os.environ.get("DIMOS_NX_PUBLIC_ORIGIN", "").rstrip("/")
DDS = "file:///home/unitree/cyclonedds_ws/cyclonedds.xml"
UNIT = "dimos-nx-web-launch.service"
STOP_UNIT = "dimos-nx-web-stop.service"
BLUEPRINT = "unitree-go2-nx-closed-loop"
ACTIVE_STATES = ("active", "activating", "reloading")
lock = threading.Lock()


def runs() -> list[RunEntry]:
    entries = []
    for path in REGISTRY_DIR.glob("*.json"):
        # A partial or unreadable entry must block startup instead of being deleted.
        try:
            entry = RunEntry.load(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise RuntimeError("Invalid run registry entry") from exc
        if is_pid_alive(entry.pid):
            entries.append(entry)
    return entries


def launch_state(unit: str = UNIT) -> str:
    result = subprocess.run(
        ["systemctl", "--user", "show", unit, "--property=ActiveState", "--value"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode:
        if "not found" in result.stderr.lower() or "could not be found" in result.stderr.lower():
            return "inactive"
        raise RuntimeError("无法读取启动服务状态")
    return result.stdout.strip()


def queue_action(unit: str, state: str, *args: str) -> None:
    if state == "failed":
        subprocess.run(["systemctl", "--user", "reset-failed", unit], check=True, timeout=5)
    subprocess.run(
        [
            "systemd-run",
            "--user",
            f"--unit={unit}",
            "--no-block",
            f"--working-directory={ROOT}",
            "--",
            sys.executable,
            "-m",
            "scripts.nx_web_manager",
            *args,
        ],
        cwd=ROOT,
        check=True,
        timeout=10,
        capture_output=True,
    )


def port_open() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 7779), timeout=1):
            return True
    except OSError:
        return False


def ready() -> bool:
    if not any(entry.blueprint == BLUEPRINT for entry in runs()):
        return False
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.get("http://127.0.0.1:7779/command-center", timeout=2)
            return response.status_code == 200 and "<html" in response.text[:4096].lower()
    except requests.RequestException:
        return False


def gates_closed() -> None:
    command = """set -e
unset PYTHONPATH ROS_DOMAIN_ID
source /opt/ros/foxy/setup.bash
source /home/unitree/cyclonedds_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI="$1"
failed=0
for node in /nx_cmd_vel_relay /udp_to_sport_request; do
  if ! result=$(timeout 6 ros2 param set "$node" enabled false) || [[ "$result" != "Set parameter successful" ]]; then
    echo "Failed to close gate $node: $result" >&2
    failed=1
  fi
done
for node in /nx_cmd_vel_relay /udp_to_sport_request; do
  if ! result=$(timeout 6 ros2 param get "$node" enabled) || [[ "$result" != "Boolean value is: False" ]]; then
    echo "Gate $node is not confirmed closed: $result" >&2
    failed=1
  fi
done
exit "$failed"
"""
    subprocess.run(["bash", "-c", command, "gate-check", DDS], check=True, timeout=40)


def launch(scene: str) -> None:
    if port_open() or runs():
        raise RuntimeError("DimOS already running")
    gates_closed()
    if port_open() or runs():
        raise RuntimeError("DimOS started during gate check")
    select_scene(scene)
    for script in ("nx_local_sensors.sh", "start_nx_closed_loop.sh"):
        subprocess.run(
            [
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                "/usr/bin/bash",
                str(ROOT / "scripts" / script),
                "start",
            ],
            cwd=ROOT,
            check=True,
            timeout=180,
        )
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if ready():
            return
        time.sleep(2)
    raise RuntimeError("DimOS readiness timed out")


def stop(run_id: str, pid: int) -> None:
    entries = runs()
    if not entries and not port_open() and not is_pid_alive(pid):
        return
    if len(entries) != 1 or entries[0].blueprint != BLUEPRINT:
        raise RuntimeError("DimOS target is ambiguous")
    entry = entries[0]
    if entry.run_id != run_id or entry.pid != pid:
        raise RuntimeError("DimOS target changed")
    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    args = [arg.decode() for arg in cmdline if arg]
    original = entry.original_argv
    if args[1:3] == ["-m", "dimos.robot.cli.dimos"]:
        tail = args[3:]
    elif original and args[1:2] == original[:1]:
        tail = args[2:]
    else:
        tail = []
    if (
        not original
        or BLUEPRINT not in original[1:]
        or not ({"--daemon", "-d"} & set(original[1:]))
        or tail != original[1:]
    ):
        raise RuntimeError("DimOS process identity mismatch")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if not is_pid_alive(pid) and not port_open() and not runs():
            return
        time.sleep(1)
    raise RuntimeError("DimOS did not stop")


def current() -> dict:
    try:
        active = launch_state()
        stopping = launch_state(STOP_UNIT)
        entries = runs()
        target = len(entries) == 1 and entries[0].blueprint == BLUEPRINT
        if stopping in ACTIVE_STATES:
            return {"status": "stopping", "error": "", "can_stop": False}
        if stopping == "failed" and target:
            return {"status": "error", "error": "关闭失败, 请检查关闭服务日志", "can_stop": True}
        if active in ACTIVE_STATES:
            return {"status": "starting", "error": ""}
        if ready():
            return {"status": "ready", "error": "", "can_stop": target}
        if active == "failed" and not target:
            return {"status": "error", "error": "启动失败, 请检查启动服务日志"}
        if port_open() or entries:
            return {
                "status": "error",
                "error": "DimOS 已运行但页面尚未就绪, 请检查状态",
                "can_stop": target,
            }
        return {"status": "stopped", "error": ""}
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, TypeError, KeyError):
        return {"status": "error", "error": "无法读取 DimOS 状态"}


PAGE = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    def reply(self, code: int, data: Any, kind: str = "application/json; charset=utf-8") -> None:
        body = (
            data.encode()
            if isinstance(data, str)
            else json.dumps(data, ensure_ascii=False).encode()
        )
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/manage", "/manage/"):
            self.reply(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/manage/status":
            self.reply(200, {**current(), **list_scenes()})
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        if (
            self.path not in ("/manage/start", "/manage/stop")
            or not ORIGIN
            or self.headers.get("Origin") != ORIGIN
            or self.headers.get("Content-Type") != "application/json"
        ):
            self.reply(403, {"error": "请求被拒绝"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024:
                raise ValueError()
            payload = json.loads(self.rfile.read(length))
            if self.path == "/manage/stop":
                with lock:
                    active = launch_state()
                    stopping = launch_state(STOP_UNIT)
                    if stopping in ACTIVE_STATES:
                        self.reply(202, {"status": "stopping"})
                        return
                    if active in ACTIVE_STATES:
                        self.reply(409, {"error": "DimOS 正在启动"})
                        return
                    entries = runs()
                    if not entries and not port_open():
                        self.reply(200, {"status": "stopped"})
                        return
                    if len(entries) != 1 or entries[0].blueprint != BLUEPRINT:
                        self.reply(409, {"error": "无法确定 DimOS 目标"})
                        return
                    entry = entries[0]
                    queue_action(STOP_UNIT, stopping, "--stop", entry.run_id, str(entry.pid))
                self.reply(202, {"status": "stopping"})
                return
            scene = payload["scene"]
            if not isinstance(scene, str) or (
                scene != "__new__" and scene not in list_scenes()["scenes"]
            ):
                raise ValueError()
            with lock:
                active = launch_state()
                if (
                    launch_state(STOP_UNIT) in ACTIVE_STATES
                    or active in ACTIVE_STATES
                    or port_open()
                    or runs()
                ):
                    self.reply(409, {"error": "DimOS 正在运行或启动中"})
                    return
                queue_action(UNIT, active, "--launch", scene)
            self.reply(202, {"status": "starting"})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            self.reply(400, {"error": "场景无效"})
        except (OSError, subprocess.SubprocessError, RuntimeError):
            action = "关闭" if self.path == "/manage/stop" else "启动"
            self.reply(503, {"error": f"{action}服务不可用"})


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--launch":
        launch(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "--stop":
        stop(sys.argv[2], int(sys.argv[3]))
    else:
        if not ORIGIN:
            raise RuntimeError("DIMOS_NX_PUBLIC_ORIGIN is required")
        ThreadingHTTPServer(("127.0.0.1", 7780), Handler).serve_forever()
