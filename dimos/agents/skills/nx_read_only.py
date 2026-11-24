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

from datetime import datetime, timezone
import json
import math
import time
from typing import Any, Protocol

from dimos.agents.annotation import skill
from dimos.agents.skills.site_inspection import inspect_question
from dimos.core.module import Module
from dimos.core.stream import In
from dimos.msgs.sensor_msgs import Image
from dimos.spec.utils import Spec
from dimos.web.websocket_vis.battery_state import read_battery_state
from dimos.web.websocket_vis.nx_motion_gate import NXMotionGate
from dimos.web.websocket_vis.posture_state import read_posture_state


class NavigationSnapshotSpec(Spec, Protocol):
    def get_navigation_snapshot(self) -> dict[str, Any]: ...


class NXReadOnlySkill(Module):
    color_image: In[Image]
    _navigation: NavigationSnapshotSpec

    def __init__(self, verifier_model: str) -> None:
        super().__init__()
        self._model = verifier_model

    @skill
    def inspect_current_view(self, question: str) -> str:
        """Answer a visual question using a newly received stationary camera frame."""
        if not question.strip():
            return "Error: a visual question is required."
        try:
            image = self.color_image.get_next(timeout=3.0)
        except Exception:
            return "Error: no fresh camera frame available."
        now = time.time()
        stamp = getattr(image, "ts", None)
        if (
            image is None
            or isinstance(stamp, bool)
            or not isinstance(stamp, (int, float))
            or not math.isfinite(stamp)
            or not -0.1 <= now - stamp <= 3.0
        ):
            return "Error: no fresh camera frame available."
        try:
            return inspect_question(self._model, image, "", question)
        except Exception:
            return "视觉检查未完成。模型调用失败或结果格式无效。"

    @skill
    def get_robot_status(self) -> str:
        """Read motion gate, posture, navigation and battery status without moving the robot."""
        timestamp = datetime.now(timezone.utc).isoformat()

        def read(fn):
            try:
                return fn()
            except Exception as exc:
                return {"state": "unknown", "reason": type(exc).__name__}

        def navigation():
            snapshot = self._navigation.get_navigation_snapshot()
            fields = (
                "task_id",
                "goal",
                "phase",
                "active",
                "patrol_places",
                "patrol_index",
                "steps",
                "max_steps",
                "deadline_in",
                "last_result",
                "recovery_reason",
                "verification",
            )
            return {key: snapshot[key] for key in fields if key in snapshot}

        return json.dumps(
            {
                "observed_at_utc": timestamp,
                "motion_gates": read(lambda: NXMotionGate().status()),
                "posture": read(read_posture_state),
                "navigation": read(navigation),
                "battery": read(read_battery_state),
            },
            ensure_ascii=False,
        )


nx_read_only_skill = NXReadOnlySkill.blueprint
