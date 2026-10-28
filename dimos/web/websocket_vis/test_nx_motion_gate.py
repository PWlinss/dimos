import os
import subprocess
import unittest
from unittest.mock import patch

from dimos.web.websocket_vis.nx_motion_gate import NXMotionGate, authorize_gate_token


class FakeRos2:
    def __init__(self, relay: bool = False, gateway: bool = False) -> None:
        self.states = {"/nx_cmd_vel_relay": relay, "/udp_to_sport_request": gateway}
        self.calls: list[list[str]] = []
        self.environments: list[dict[str, str]] = []
        self.bad_get_node: str | None = None
        self.fail_set_node: str | None = None

    def __call__(self, argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        self.environments.append(kwargs["env"])
        if argv[2] == "get":
            node = argv[3]
            if node == self.bad_get_node:
                return subprocess.CompletedProcess(argv, 0, "Boolean value is: maybe\n", "")
            value = self.states[node]
            return subprocess.CompletedProcess(
                argv, 0, f"Boolean value is: {value}\n", ""
            )

        node = argv[3]
        if node == self.fail_set_node:
            return subprocess.CompletedProcess(argv, 1, "", "set rejected")
        self.states[node] = argv[5] == "true"
        return subprocess.CompletedProcess(argv, 0, "Set parameter successful\n", "")


class NXMotionGateTests(unittest.TestCase):
    def test_status_reports_unknown_for_non_boolean_ros_output(self) -> None:
        runner = FakeRos2()
        runner.bad_get_node = "/nx_cmd_vel_relay"

        result = NXMotionGate(runner).status()

        self.assertEqual(
            result,
            {
                "ok": False,
                "relay": None,
                "gateway": False,
                "error": "relay read returned an invalid boolean",
            },
        )

    def test_gate_set_enable_orders_gateway_before_relay_and_reads_back(self) -> None:
        runner = FakeRos2()

        result = NXMotionGate(runner).set(True)

        self.assertEqual(result, {"ok": True, "relay": True, "gateway": True})
        set_nodes = [call[3] for call in runner.calls if call[2] == "set"]
        self.assertEqual(set_nodes, ["/udp_to_sport_request", "/nx_cmd_vel_relay"])

    def test_gate_set_disable_orders_relay_before_gateway(self) -> None:
        runner = FakeRos2(relay=True, gateway=True)

        result = NXMotionGate(runner).set(False)

        self.assertEqual(result, {"ok": True, "relay": False, "gateway": False})
        set_nodes = [call[3] for call in runner.calls if call[2] == "set"]
        self.assertEqual(set_nodes, ["/nx_cmd_vel_relay", "/udp_to_sport_request"])

    def test_enable_does_not_open_relay_when_gateway_set_fails(self) -> None:
        runner = FakeRos2()
        runner.fail_set_node = "/udp_to_sport_request"

        result = NXMotionGate(runner).set(True)

        self.assertFalse(result["ok"])
        self.assertFalse(result["relay"])
        self.assertFalse(result["gateway"])
        self.assertEqual(
            [call[3] for call in runner.calls if call[2] == "set"],
            ["/udp_to_sport_request"],
        )

    def test_enable_requires_both_initial_gate_reads(self) -> None:
        runner = FakeRos2()
        runner.bad_get_node = "/nx_cmd_vel_relay"

        result = NXMotionGate(runner).set(True)

        self.assertFalse(result["ok"])
        self.assertIsNone(result["relay"])
        self.assertEqual(result["gateway"], False)
        self.assertFalse(any(call[2] == "set" for call in runner.calls))

    def test_enable_refuses_to_set_when_either_gate_is_already_open(self) -> None:
        for initial in (
            FakeRos2(relay=True, gateway=False),
            FakeRos2(relay=False, gateway=True),
        ):
            with self.subTest(states=initial.states):
                result = NXMotionGate(initial).set(True)
                self.assertFalse(result["ok"])
                self.assertEqual(result["relay"], initial.states["/nx_cmd_vel_relay"])
                self.assertEqual(result["gateway"], initial.states["/udp_to_sport_request"])
                self.assertIn("both gates are currently false", result["error"])
                self.assertFalse(any(call[2] == "set" for call in initial.calls))

    def test_token_rejects_bad_value_and_empty_configuration(self) -> None:
        with patch.dict("os.environ", {"DIMOS_GATE_TOKEN": "configured-secret"}):
            self.assertFalse(authorize_gate_token("wrong"))
            self.assertFalse(authorize_gate_token(None))
            self.assertFalse(authorize_gate_token("秘密"))
            self.assertTrue(authorize_gate_token("configured-secret"))

    def test_empty_configured_token_disables_authorization(self) -> None:
        with patch.dict("os.environ", {"DIMOS_GATE_TOKEN": ""}):
            self.assertFalse(authorize_gate_token("configured-secret"))

    def test_ros2_child_uses_explicit_wifi_dds_without_overwriting_parent_env(self) -> None:
        runner = FakeRos2()
        with patch.dict(
            "os.environ",
            {
                "RMW_IMPLEMENTATION": "outer-rmw",
                "CYCLONEDDS_URI": "outer-dds",
                "DIMOS_NX_GATE_DDS_URI": "file:///custom/wifi.xml",
            },
        ):
            NXMotionGate(runner).status()
            self.assertEqual(os.environ["RMW_IMPLEMENTATION"], "outer-rmw")
            self.assertEqual(os.environ["CYCLONEDDS_URI"], "outer-dds")
        self.assertEqual(
            runner.environments[0]["RMW_IMPLEMENTATION"], "rmw_cyclonedds_cpp"
        )
        self.assertEqual(
            runner.environments[0]["CYCLONEDDS_URI"], "file:///custom/wifi.xml"
        )

    def test_audit_logs_include_sid_and_states_but_not_token(self) -> None:
        runner = FakeRos2()
        with self.assertLogs("dimos.web.websocket_vis.nx_motion_gate", level="INFO") as logs:
            NXMotionGate(runner).set(True, "socket-123")
        output = "\n".join(logs.output)
        self.assertIn("sid=socket-123", output)
        self.assertIn("relay=True", output)
        self.assertIn("gateway=True", output)
        self.assertNotIn("secret-token", output)
