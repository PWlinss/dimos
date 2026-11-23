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
BLUEPRINT = "unitree-go2-nx-closed-loop"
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


def launch_state() -> str:
    result = subprocess.run(
        ["systemctl", "--user", "show", UNIT, "--property=ActiveState", "--value"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode:
        if "not found" in result.stderr.lower() or "could not be found" in result.stderr.lower():
            return "inactive"
        raise RuntimeError("无法读取启动服务状态")
    return result.stdout.strip()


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
for node in /nx_cmd_vel_relay /udp_to_sport_request; do
  result=$(timeout 6 ros2 param get "$node" enabled)
  [[ "$result" == "Boolean value is: False" ]] || exit 1
done
"""
    subprocess.run(
        ["bash", "-c", command, "gate-check", DDS], check=True, timeout=25, capture_output=True
    )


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


def current() -> dict:
    try:
        active = launch_state()
        if active in ("active", "activating", "reloading"):
            return {"status": "starting", "error": ""}
        if ready():
            return {"status": "ready", "error": ""}
        if active == "failed":
            return {"status": "error", "error": "启动失败, 请检查启动服务日志"}
        if port_open() or runs():
            return {"status": "error", "error": "DimOS 已运行但页面尚未就绪, 请检查状态"}
        return {"status": "stopped", "error": ""}
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, TypeError, KeyError):
        return {"status": "error", "error": "无法读取 DimOS 状态"}


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width">
  <title>NX 管理</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px 16px; background: #f2f5f8; color: #1e293b; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
    main { width: min(100%, 420px); background: #fff; border: 1px solid #e2e8f0; border-radius: 24px; padding: 48px 32px 40px; box-shadow: 0 12px 36px rgba(30, 41, 59, .06); }
    h1 { margin: 0 0 38px; font-size: 28px; letter-spacing: -.03em; text-align: center; }
    .panel { padding: 20px; border: 1px solid #e2e8f0; border-radius: 16px; background: #f8fafb; }
    .panel h2 { margin: 0 0 14px; font-size: 14px; }
    .row { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 11px 0; font-size: 14px; }
    .row + .row { border-top: 1px solid #e2e8f0; }
    .row > span { color: #64748b; }
    .state { margin: 0; color: #475569; font-weight: 600; text-align: right; }
    .state[data-state="online"], .state[data-state="ready"] { color: #137344; }
    .state[data-state="error"], .state[data-state="offline"] { color: #b42318; }
    .control { margin-top: 38px; }
    label { display: block; margin-bottom: 10px; font-size: 14px; font-weight: 700; }
    select, button, .action { width: 100%; min-height: 48px; border-radius: 10px; font: inherit; }
    select { padding: 0 12px; border: 1px solid #cbd5e1; color: #1e293b; background: #fff; }
    button, .action { display: block; padding: 13px 16px; border: 0; background: #16804a; color: #fff; font-weight: 700; text-align: center; text-decoration: none; cursor: pointer; }
    button { margin-top: 24px; }
    button:hover:not(:disabled), .action:hover { background: #116b3e; }
    button:disabled { background: #dce4e1; color: #53685d; cursor: not-allowed; }
    :focus-visible { outline: 3px solid #55b985; outline-offset: 3px; }
    #error { margin: 12px 0 0; color: #b42318; font-size: 14px; line-height: 1.5; }
    #error:empty { display: none; }
    .action { margin-top: 24px; }
    [hidden] { display: none !important; }
    @media (max-width: 480px) { main { padding: 40px 24px 32px; border-radius: 20px; } }
  </style>
</head>
<body>
  <main>
    <h1>NX 管理</h1>
    <section class="panel" aria-labelledby="status-title">
      <h2 id="status-title">运行状态</h2>
      <div class="row"><span>NX</span><p class="state" id="online" role="status">连接中</p></div>
      <div class="row"><span>DimOS</span><p class="state" id="status" role="status">等待连接</p></div>
    </section>
    <div class="control">
      <label for="scene">启动场景</label>
      <select id="scene"></select>
      <button id="start" disabled>启动 DimOS</button>
      <p id="error" role="alert"></p>
      <a class="action" id="open" href="/command-center" hidden>打开 Command Center</a>
    </div>
  </main>
  <script>
    let initialized = false;
    const el = id => document.getElementById(id);
    async function refresh() {
      try {
        const response = await fetch('/manage/status');
        if (!response.ok) throw new Error();
        const data = await response.json();
        el('online').textContent = '在线';
        el('online').dataset.state = 'online';
        el('status').dataset.state = data.status;
        el('status').textContent =
          {stopped: '已停止', starting: '启动中', ready: '已就绪', error: '错误'}[data.status];
        el('error').textContent = data.error || '';
        el('start').disabled = data.status === 'starting' || data.status === 'ready';
        el('start').hidden = data.status === 'ready';
        el('open').hidden = data.status !== 'ready';
        if (!initialized) {
          for (const [value, label] of [['__new__', '空白场景'], ...data.scenes.map(x => [x, x])]) {
            const option = document.createElement('option');
            option.value = value;
            option.textContent = label;
            el('scene').append(option);
          }
          el('scene').value = data.selected || '__new__';
          initialized = true;
        }
      } catch (error) {
        el('online').textContent = '连接断开';
        el('online').dataset.state = 'offline';
        el('status').textContent = '未知';
        el('status').dataset.state = '';
        el('start').disabled = true;
        el('start').hidden = false;
        el('open').hidden = true;
      }
    }
    el('start').onclick = async () => {
      el('start').disabled = true;
      try {
        const response = await fetch('/manage/start', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({scene: el('scene').value})
        });
        if (!response.ok) {
          const data = await response.json();
          await refresh();
          el('error').textContent = data.error || '启动请求失败';
          return;
        }
        await refresh();
      } catch (error) {
        await refresh();
        el('error').textContent = '启动请求失败, 请检查连接';
      }
    };
    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>"""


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
            self.path != "/manage/start"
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
            scene = json.loads(self.rfile.read(length))["scene"]
            if not isinstance(scene, str) or (
                scene != "__new__" and scene not in list_scenes()["scenes"]
            ):
                raise ValueError()
            with lock:
                active = launch_state()
                if active in ("active", "activating", "reloading") or port_open() or runs():
                    self.reply(409, {"error": "DimOS 正在运行或启动中"})
                    return
                if active == "failed":
                    subprocess.run(
                        ["systemctl", "--user", "reset-failed", UNIT], check=True, timeout=5
                    )
                subprocess.run(
                    [
                        "systemd-run",
                        "--user",
                        "--unit=dimos-nx-web-launch",
                        "--no-block",
                        f"--working-directory={ROOT}",
                        "--",
                        sys.executable,
                        "-m",
                        "scripts.nx_web_manager",
                        "--launch",
                        scene,
                    ],
                    cwd=ROOT,
                    check=True,
                    timeout=10,
                    capture_output=True,
                )
            self.reply(202, {"status": "starting"})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            self.reply(400, {"error": "场景无效"})
        except (OSError, subprocess.SubprocessError, RuntimeError):
            self.reply(503, {"error": "启动服务不可用"})


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--launch":
        launch(sys.argv[2])
    else:
        if not ORIGIN:
            raise RuntimeError("DIMOS_NX_PUBLIC_ORIGIN is required")
        ThreadingHTTPServer(("127.0.0.1", 7780), Handler).serve_forever()
