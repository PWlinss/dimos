# Copyright 2025-2026 Dimensional Inc.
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

import json
import time
from types import SimpleNamespace

from dimos.agents.skills import nx_read_only as module


def _offline_skill() -> module.NXReadOnlySkill:
    # The inputs below are fakes. Do not start Module's RPC and LCM transports.
    skill = module.NXReadOnlySkill.__new__(module.NXReadOnlySkill)
    skill._model = "test"
    return skill


def test_stationary_inspection_requires_new_frame(monkeypatch):
    skill = _offline_skill()
    monkeypatch.setattr(
        module, "inspect_question", lambda model, image, location, question: question
    )
    skill.color_image = SimpleNamespace(get_next=lambda timeout: SimpleNamespace(ts=time.time()))
    assert skill.inspect_current_view("what?") == "what?"
    skill.color_image = SimpleNamespace(
        get_next=lambda timeout: SimpleNamespace(ts=time.time() - 10)
    )
    assert "no fresh camera frame" in skill.inspect_current_view("what?")
    assert "question is required" in skill.inspect_current_view("")


def test_status_reports_unknown_sources(monkeypatch):
    skill = _offline_skill()
    skill._navigation = SimpleNamespace(
        get_navigation_snapshot=lambda: {"phase": "idle", "active": False}
    )
    monkeypatch.setattr(
        module, "NXMotionGate", lambda: SimpleNamespace(status=lambda: {"relay": False})
    )
    monkeypatch.setattr(
        module, "read_posture_state", lambda: {"state": "unknown", "error": "unavailable"}
    )
    monkeypatch.setattr(
        module,
        "read_battery_state",
        lambda: {"ok": False, "soc_percent": None, "age_sec": 12, "error": "stale"},
    )
    status = json.loads(skill.get_robot_status())
    assert status["motion_gates"]["relay"] is False
    assert status["posture"]["state"] == "unknown"
    assert status["battery"]["soc_percent"] is None and status["battery"]["error"] == "stale"
    monkeypatch.setattr(
        module,
        "read_battery_state",
        lambda: {"ok": True, "soc_percent": 55, "age_sec": 0.2, "error": None},
    )
    assert json.loads(skill.get_robot_status())["battery"]["soc_percent"] == 55
    assert status["observed_at_utc"] and status["navigation"]["phase"] == "idle"


def test_status_is_partial_when_a_source_raises(monkeypatch):
    skill = _offline_skill()

    def fail():
        raise RuntimeError("unavailable")

    skill._navigation = SimpleNamespace(get_navigation_snapshot=fail)
    monkeypatch.setattr(module, "NXMotionGate", lambda: SimpleNamespace(status=fail))
    monkeypatch.setattr(module, "read_posture_state", fail)
    monkeypatch.setattr(module, "read_battery_state", fail)
    status = json.loads(skill.get_robot_status())
    for key in ("navigation", "motion_gates", "posture", "battery"):
        assert status[key] == {"state": "unknown", "reason": "RuntimeError"}
