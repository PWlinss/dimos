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

import http.client
import json
import os
import shutil
import subprocess
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import nx_web_manager as m


class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.server = m.ThreadingHTTPServer(("127.0.0.1", 0), m.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.origin = patch.object(m, "ORIGIN", "https://nx.example")
        self.origin.start()

    def tearDown(self):
        self.origin.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def post(self, scene, origin="https://nx.example"):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port)
        conn.request(
            "POST",
            "/manage/start",
            json.dumps({"scene": scene}),
            {"Origin": origin, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        response.read()
        conn.close()
        return response.status

    def test_requests(self):
        with (
            patch.object(m, "list_scenes", return_value={"scenes": ["saved"]}),
            patch.object(m, "launch_state", return_value="inactive"),
            patch.object(m, "port_open", return_value=False),
            patch.object(m, "runs", return_value=[]),
            patch.object(m.subprocess, "run") as run,
        ):
            self.assertEqual(self.post("__new__", "https://evil.example"), 403)
            self.assertEqual(self.post("missing"), 400)
            self.assertEqual(self.post("saved"), 202)
            self.assertEqual(run.call_count, 1)
            args = run.call_args.args[0]
            self.assertIn(f"--working-directory={m.ROOT}", args)
            self.assertEqual(args[args.index("--") + 1], m.sys.executable)
            with patch.object(m, "launch_state", return_value="activating"):
                self.assertEqual(self.post("saved"), 409)
            with patch.object(m, "runs", return_value=[object()]):
                self.assertEqual(self.post("saved"), 409)
            self.assertEqual(run.call_count, 1)

    def test_stop_interlock_and_repeated_request(self):
        entry = SimpleNamespace(blueprint=m.BLUEPRINT, run_id="run", pid=123)

        def post_stop(origin="https://nx.example"):
            conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port)
            conn.request(
                "POST", "/manage/stop", "{}", {"Origin": origin, "Content-Type": "application/json"}
            )
            response = conn.getresponse()
            response.read()
            conn.close()
            return response.status

        with (
            patch.object(m, "launch_state", return_value="inactive"),
            patch.object(m, "runs", return_value=[entry]),
            patch.object(m.subprocess, "run") as run,
        ):
            self.assertEqual(post_stop("https://evil.example"), 403)
            self.assertEqual(post_stop(), 202)
            self.assertIn("--stop", run.call_args.args[0])
            with patch.object(
                m,
                "launch_state",
                side_effect=lambda unit=m.UNIT: "active" if unit == m.STOP_UNIT else "inactive",
            ):
                self.assertEqual(post_stop(), 202)
                self.assertEqual(m.current()["status"], "stopping")
                self.assertEqual(self.post("__new__"), 409)
            self.assertEqual(run.call_count, 1)

    def test_stop_outcome_and_identity(self):
        original = [
            "/checkout/dimos/robot/cli/dimos.py",
            "--viewer",
            "none",
            "run",
            m.BLUEPRINT,
            "--daemon",
        ]
        entry = SimpleNamespace(
            blueprint=m.BLUEPRINT, run_id="run", pid=123, original_argv=original
        )
        cmdline = b"/venv/bin/python\0-m\0dimos.robot.cli.dimos\0--viewer\0none\0run\0unitree-go2-nx-closed-loop\0--daemon\0"
        with (
            patch.object(m, "runs", side_effect=[[entry], []]),
            patch.object(m.Path, "read_bytes", return_value=cmdline),
            patch.object(m.os, "kill") as kill,
            patch.object(m, "is_pid_alive", return_value=False),
            patch.object(m, "port_open", return_value=False),
        ):
            m.stop("run", 123)
            kill.assert_called_once_with(123, m.signal.SIGTERM)
        with (
            patch.object(m, "runs", return_value=[entry]),
            patch.object(m.Path, "read_bytes", return_value=b"python\0other\0"),
            patch.object(m.os, "kill") as kill,
        ):
            with self.assertRaises(RuntimeError):
                m.stop("run", 123)
            kill.assert_not_called()
        with (
            patch.object(m, "runs", return_value=[entry]),
            patch.object(m.Path, "read_bytes", return_value=cmdline),
            patch.object(m.os, "kill") as kill,
            patch.object(m.time, "monotonic", side_effect=[0, 61]),
        ):
            with self.assertRaises(RuntimeError):
                m.stop("run", 123)
            kill.assert_called_once_with(123, m.signal.SIGTERM)
        with (
            patch.object(m, "runs", return_value=[]),
            patch.object(m, "port_open", return_value=False),
            patch.object(m, "is_pid_alive", return_value=False),
            patch.object(m.os, "kill") as kill,
        ):
            m.stop("run", 123)
            kill.assert_not_called()

    def test_page_frame_protection(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port)
        try:
            conn.request("GET", "/manage")
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("X-Frame-Options"), "DENY")
            response.read()
        finally:
            conn.close()

    def test_worker_and_readiness(self):
        calls = []
        with (
            patch.object(m, "gates_closed", side_effect=lambda: calls.append("gates")),
            patch.object(m, "select_scene", side_effect=lambda scene: calls.append(scene)),
            patch.object(m.subprocess, "run", side_effect=lambda argv, **kw: calls.append(argv[5])),
            patch.object(m, "ready", return_value=True),
            patch.object(m, "runs", return_value=[]),
            patch.object(m, "port_open", return_value=False),
        ):
            m.launch("__new__")
        self.assertEqual(calls[:2], ["gates", "__new__"])
        self.assertTrue(calls[2].endswith("nx_local_sensors.sh"))
        self.assertTrue(calls[3].endswith("start_nx_closed_loop.sh"))
        with (
            patch.object(m, "runs", return_value=[SimpleNamespace(blueprint="other")]),
            patch.object(m.requests, "Session") as request,
        ):
            self.assertFalse(m.ready())
            request.assert_not_called()

    def test_gate_close_and_fail_closed_launch(self):
        with patch.object(m.subprocess, "run") as run:
            m.gates_closed()
        command = run.call_args.args[0][2]
        command = "\n".join(line for line in command.splitlines() if not line.startswith("source "))
        bash = r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt" else shutil.which("bash")
        if not bash:
            self.skipTest("bash unavailable")
        mock = """
timeout() {
  echo "$3 $4 $5 $6" >&2
  if [[ "$4" == set ]]; then
    if [[ "$5" == /nx_cmd_vel_relay && "$FAIL_RELAY" == 1 ]]; then return 1; fi
    echo "Set parameter successful"
  else
    echo "Boolean value is: False"
  fi
}
"""
        for fail in (0, 1):
            result = subprocess.run(
                [bash, "-c", f"FAIL_RELAY={fail}\n{mock}\n{command}", "test", "test"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, fail)
            self.assertIn("param set /udp_to_sport_request enabled", result.stderr)
            self.assertIn("param get /udp_to_sport_request enabled", result.stderr)
        with (
            patch.object(m, "port_open", return_value=False),
            patch.object(m, "runs", return_value=[]),
            patch.object(m, "gates_closed", side_effect=subprocess.CalledProcessError(1, "gate")),
            patch.object(m, "select_scene") as select,
            patch.object(m.subprocess, "run") as launch_run,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                m.launch("__new__")
            select.assert_not_called()
            launch_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
