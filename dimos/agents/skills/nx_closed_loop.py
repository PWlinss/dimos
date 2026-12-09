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

from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
import threading
import time
from typing import Any, Protocol
import uuid

from langchain_core.messages import HumanMessage
from reactivex.disposable import Disposable

from dimos.agents.agent import AgentSpec
from dimos.agents.annotation import skill
from dimos.agents.skills.navigation import NavigationSkillContainer
from dimos.core.core import rpc
from dimos.core.stream import In
from dimos.msgs.geometry_msgs import PoseStamped, Quaternion, Vector3
from dimos.msgs.geometry_msgs.Vector3 import make_vector3
from dimos.msgs.sensor_msgs import Image
from dimos.navigation.base import NavigationState
from dimos.spec.utils import Spec
from dimos.types.robot_location import RobotLocation


class NXAgentSpec(AgentSpec, Protocol):
    def invalidate_navigation(self, task_id: str) -> None: ...


class SpatialMemorySpec(Spec, Protocol):
    def get_visualization_snapshot(self) -> dict[str, Any]: ...
    def query_by_text(self, text: str, limit: int = 5) -> list[dict[str, Any]]: ...
    def search_visualization(self, query: str) -> list[dict[str, Any]]: ...
    def query_tagged_location(self, query: str) -> RobotLocation | None: ...
    def tag_location_if_absent(self, robot_location: RobotLocation) -> bool: ...


class VisualGoalSpec(Spec, Protocol):
    def frontier_candidates(self, x: float, y: float, pit_patrol: bool = False,
                            excluded: list[list[float]] | None = None) -> dict[str, Any]: ...
    def locate_visual_goal(
        self,
        observation_id: str,
        u: float,
        v: float,
        image_ts: float,
        image_width: int,
        image_height: int,
        capture_pose: dict[str, Any],
    ) -> dict[str, Any]: ...


class NavigationSpec(Spec, Protocol):
    def set_goal(self, goal: PoseStamped, known_free_only: bool = False, forbidden_boundary: Any = None) -> bool: ...
    def set_direct_goal(self, goal: PoseStamped) -> bool: ...
    def get_direct_goal_result(self) -> str: ...
    def get_state(self) -> NavigationState: ...
    def is_goal_reached(self) -> bool: ...
    def cancel_goal(self) -> bool: ...


@dataclass(frozen=True)
class _Candidate:
    candidate_id: str
    task_id: str
    source: str
    score: float
    x: float
    y: float
    z: float
    yaw: float
    frame_id: str


@dataclass
class _Task:
    task_id: str
    query: str
    started: float
    deadline: float
    steps: int = 0
    candidate_id: str | None = None
    active: bool = True
    segment_active: bool = False
    cancel: threading.Event | None = None
    observe_calls: int = 0
    last_observed_image_received_monotonic: float | None = None
    phase: str = "observing"
    goal_type: str = "object"
    observation_id: str | None = None
    observation: Any = None
    observation_pose: dict[str, Any] | None = None
    observation_name: str = ""
    unsupported_image_points: set[tuple[float, float]] = field(default_factory=set)
    last_result: dict[str, Any] = field(default_factory=dict)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    verification: str = "not_checked"
    segment_id: str | None = None
    source: str | None = None
    failed_candidates: list[str] = field(default_factory=list)
    segment_start: tuple[float, float] = (0.0, 0.0)
    segment_start_sample: float | None = None
    segment_start_yaw: float = 0.0
    last_motion_xy: tuple[float, float] = (0.0, 0.0)
    last_motion_ts: float = 0.0
    travelled_distance: float = 0.0
    failed_positions: list[tuple[float, float]] = field(default_factory=list)
    visited_frontiers: list[tuple[float, float]] = field(default_factory=list)
    exploration_allowed: bool = False
    recoveries: int = 0
    visual_target: tuple[float, float, float] | None = None
    scene_id: str = "session"
    session_id: str = ""
    input_generation: int = 0
    ledger_written: bool = False
    inspection: bool = False
    inspection_question: str = ""
    inspection_attempted: bool = False
    patrol: list[tuple[str, str]] = field(default_factory=list)
    patrol_index: int = 0
    patrol_questions: list[str] = field(default_factory=list)
    patrol_reports: list[str] = field(default_factory=list)
    patrol_return_home: bool = False
    pit_patrol: bool = False
    pit_recorded: bool = False
    moved_during_assessment: bool = False
    pit_mission_segment: str | None = None
    perimeter_route: list[tuple[float, float]] = field(default_factory=list)
    perimeter_index: int = 0
    perimeter_forbidden: list[tuple[float, float]] = field(default_factory=list)
    relative_request: bool = False
    relative_steps: list[tuple[float, float]] = field(default_factory=list)
    relative_index: int = 0


def _requested_observation_name(text: str) -> str:
    if re.search(r"(?:不|不要|不需要|不用|无需|不必|禁止|别)\s*(?:自动\s*)?保存", text):
        return ""
    match = re.search(r"保存\s*(?:一个\s*)?名为\s*「([^「」\r\n]{1,100})」", text)
    return match.group(1).strip() if match else ""


def _is_saved_places_request(text: str) -> bool:
    return bool(re.fullmatch(
        r"\s*(?:请\s*)?(?:(?:列出|查看|显示)(?:所有)?(?:已)?保存的?地点"
        r"|(?:有哪些|有什么)(?:已)?保存的?地点|(?:已)?保存的?地点有哪些"
        r"|(?:list (?:all )?saved places|saved places list))[\s。？?！!]*",
        text, re.IGNORECASE,
    ))


def _is_ordered_patrol_request(text: str) -> bool:
    return bool(re.search(r"(?:依次|按顺序)(?:去|前往)?\s*(?:巡检|巡视|检查)", text))


def _is_relative_request(text: str) -> bool:
    return bool(re.match(r"^\s*(?:(?:请|麻烦|不要|别|do not|don't)\s*)?(?:原地\s*)?(?:前进|向前|左转|右转|forward\b|turn\s+(?:left|right)\b)", text, re.I))


def _parse_relative_steps(text: str) -> list[tuple[float, float]] | None:
    """Accept only a complete, explicit sequence; never discard unknown words."""
    text = re.sub(r"^(?:请|麻烦)\s*", "", text.strip().lower())
    text = re.sub(r"(?:然后|再|接着|then|and then|and|，|,|；|;|。|\s)+", " ", text).strip()
    text = re.sub(r"(?:走完后|完成后|然后)?(?:观察|看看|看一下)(?:周围|四周|环境)?$", "", text).strip()
    number = r"(?:\d+(?:\.\d+)?|半)"
    pattern = re.compile(rf"(前进|向前|原地左转|原地右转|左转|右转|forward|turn left|turn right)\s*({number})\s*(米|m|度|°|degrees?)")
    steps = []
    while text:
        match = pattern.match(text)
        if not match:
            return None
        direction, raw, unit = match.groups()
        value = 0.5 if raw == "半" else float(raw)
        if not math.isfinite(value) or value <= 0:
            return None
        if direction in ("前进", "向前", "forward") and unit in ("米", "m"):
            steps.append((value, 0.0))
        elif direction in ("左转", "右转", "原地左转", "原地右转", "turn left", "turn right") and unit in ("度", "°", "degree", "degrees"):
            steps.append((0.0, value if direction in ("左转", "原地左转", "turn left") else -value))
        else:
            return None
        text = text[match.end():].strip()
    return steps or None


class NXClosedLoopNavigationSkillContainer(NavigationSkillContainer):
    """Bounded, observation-driven navigation over historical robot poses."""

    _max_observations_per_task = 2
    _turn_grace_sec = 12.0
    _no_progress_sec = 8.0

    _spatial_memory: SpatialMemorySpec
    _navigation_spec: NavigationSpec
    _agent_spec: NXAgentSpec
    _visual_goal: VisualGoalSpec
    human_input: In[str]

    def __init__(
        self,
        goal_frame_id: str = "odom",
        max_odom_age_sec: float | None = 1.0,
        max_steps: int = 6,
        max_segment_distance: float = 2.0,
        segment_timeout_sec: float = 45.0,
        task_timeout_sec: float = 180.0,
        image_timeout_sec: float = 3.0,
        verifier_model: str = "openai:qwen3.8-omni-flash",
        pit_patrol_enabled: bool = False,
        pit_patrol_max_steps: int = 60,
        pit_patrol_timeout_sec: float = 3600.0,
    ) -> None:
        if pit_patrol_max_steps <= 0 or not math.isfinite(pit_patrol_timeout_sec) or pit_patrol_timeout_sec <= 0:
            raise ValueError("pit patrol budgets must be positive and finite")
        self._pit_patrol_enabled = pit_patrol_enabled
        self._pit_patrol_max_steps = pit_patrol_max_steps
        self._pit_patrol_timeout_sec = pit_patrol_timeout_sec
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        for name, value in (
            ("max_segment_distance", max_segment_distance),
            ("segment_timeout_sec", segment_timeout_sec),
            ("task_timeout_sec", task_timeout_sec),
            ("image_timeout_sec", image_timeout_sec),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if max_odom_age_sec is not None and (
            not math.isfinite(max_odom_age_sec) or max_odom_age_sec <= 0
        ):
            raise ValueError("max_odom_age_sec must be positive and finite when set")
        super().__init__(
            goal_frame_id=goal_frame_id,
            enable_visual_navigation=False,
            max_odom_age_sec=max_odom_age_sec,
            require_coordinate_frame=True,
        )
        self._max_steps = max_steps
        self._max_segment_distance = max_segment_distance
        self._segment_timeout_sec = segment_timeout_sec
        self._task_timeout_sec = task_timeout_sec
        self._image_timeout_sec = image_timeout_sec
        self._verifier_model = verifier_model
        self._session_tags: dict[str, dict[str, Any]] = {}
        self._session_id = uuid.uuid4().hex
        self._task_lock = threading.RLock()
        self._task: _Task | None = None
        self._candidates: dict[str, _Candidate] = {}
        self._latest_image_received_monotonic: float | None = None
        self._human_input_count = 0
        self._last_human_input = ""
        self._last_started_input_count: int | None = None
        self._turn_fenced = False

    def _step_budget(self, task: _Task) -> int:
        return self._pit_patrol_max_steps if task.pit_patrol else self._max_steps

    def _valid_task(self) -> _Task | None:
        with self._task_lock:
            task = self._task
            if (task is None or not task.active or time.monotonic() >= task.deadline
                    or self._turn_fenced or task.input_generation != self._human_input_count):
                return None
            return task

    def _new_task(self, query: str, *, pit_patrol: bool = False) -> _Task | None:
        with self._task_lock:
            if self._turn_fenced or self._last_started_input_count == self._human_input_count:
                return None
            previous = self._task
            if previous is not None and previous.active:
                try:
                    self._stop_navigation(strict=True, reason="replaced by new task")
                except Exception:
                    logging.getLogger(__name__).exception("Cannot replace navigation without a confirmed stop")
                    return None
            self._last_started_input_count = self._human_input_count
            task = _Task(
                uuid.uuid4().hex, query, time.monotonic(), time.monotonic() + (
                    self._pit_patrol_timeout_sec if pit_patrol else self._task_timeout_sec)
            )
            task.pit_patrol = pit_patrol
            task.scene_id = os.getenv("DIMOS_NX_SCENE_MEMORY") or "session"
            if not hasattr(self, "_session_id"):
                self._session_id = uuid.uuid4().hex
            task.session_id = self._session_id
            task.input_generation = self._human_input_count
            self._task = task
            self._candidates = {}
            threading.Thread(target=self._expire_task, args=(task,), daemon=True).start()
            return task

    def _record_terminal(self, task: _Task) -> None:
        """Append one terminal record scoped to the selected scene and process session."""
        if task.ledger_written:
            return
        root = os.getenv("DIMOS_NX_NAVIGATION_LOG_DIR")
        if root:
            directory = Path(root)
        elif task.scene_id != "session":
            directory = Path(task.scene_id) / "navigation_tasks"
        else:
            directory = Path.home() / ".local" / "state" / "dimos" / "navigation_tasks"
        scene = hashlib.sha256(task.scene_id.encode("utf-8")).hexdigest()[:16]
        directory = directory / scene
        record = {
            "task_id": task.task_id,
            "goal": task.query,
            "goal_type": task.goal_type,
            "scene_id": scene,
            "session_id": task.session_id,
            "source": task.source,
            "candidate_id": task.candidate_id,
            "attempts": task.attempts,
            "phase": task.phase,
            "last_result": task.last_result,
            "verification": task.verification,
            "recorded_at": time.time(),
        }
        if task.patrol:
            record["patrol"] = {
                "places": [name for name, _ in task.patrol],
                "index": task.patrol_index,
                "current_place": task.query,
                "reports": list(task.patrol_reports),
            }
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f"{task.session_id}.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            task.ledger_written = True
        except OSError:
            logging.getLogger(__name__).exception("Could not persist navigation task record")

    def _expire_task(self, task: _Task) -> None:
        time.sleep(max(0.0, task.deadline - time.monotonic()))
        with self._task_lock:
            if self._task is not task or not task.active:
                return
            task.active = False
            task.phase = "failed"
            task.last_result = {
                "segment_id": task.segment_id,
                "status": "timed-out",
                "reason": "task deadline expired",
            }
            if task.cancel:
                task.cancel.set()
            if task.segment_active:
                try:
                    self._navigation_spec.cancel_goal()
                except Exception:
                    pass
                task.segment_active = False
            self._record_terminal(task)
            self._send_agent_message(f"Task {task.task_id} terminal: task deadline expired.", None)

    def _on_human_input(self, message: str) -> None:
        if message.strip():
            with self._task_lock:
                self._human_input_count += 1
                self._last_human_input = message
                if self._task is not None and self._task.active:
                    try:
                        self._stop_navigation(strict=True, reason="superseded by a new user request")
                    except Exception:
                        logging.getLogger(__name__).exception("Could not stop superseded navigation")

    @staticmethod
    def _metadata(row: dict[str, Any]) -> dict[str, Any]:
        metadata = row.get("metadata")
        if isinstance(metadata, list) and metadata:
            metadata = metadata[0]
        return metadata if isinstance(metadata, dict) else {}

    def _add_candidate(
        self, task: _Task, source: str, score: float, metadata: dict[str, Any]
    ) -> _Candidate | None:
        try:
            x, y = float(metadata["pos_x"]), float(metadata["pos_y"])
            z = float(metadata.get("pos_z", 0.0))
            yaw = float(metadata.get("rot_z", 0.0))
            score = float(score)
        except (KeyError, TypeError, ValueError):
            return None
        frame_id = str(metadata.get("coordinate_frame", ""))
        if (
            frame_id != self._goal_frame_id
            or not all(math.isfinite(v) for v in (x, y, z, yaw, score))
            or score < self._similarity_threshold
        ):
            return None
        candidate_id = uuid.uuid4().hex
        candidate = _Candidate(candidate_id, task.task_id, source, score, x, y, z, yaw, frame_id)
        with self._task_lock:
            if self._valid_task() is not task:
                return None
            self._candidates[candidate_id] = candidate
        return candidate

    @staticmethod
    def _score(row: dict[str, Any]) -> float:
        try:
            if row.get("similarity") is not None:
                return float(row["similarity"])
            return 1.0 - float(row.get("distance", 1.0))
        except (TypeError, ValueError):
            return float("nan")

    @rpc
    def get_navigation_snapshot(self) -> dict[str, Any]:
        """Return structured task state for the command center."""
        with self._task_lock:
            task = self._task
            if task is None:
                return {"task_id": None, "phase": "idle", "active": False}
            return {
                "task_id": task.task_id,
                "goal": task.query,
                "patrol_places": [name for name, _ in task.patrol],
                "patrol_index": task.patrol_index,
                "patrol_reports": list(task.patrol_reports),
                "phase": task.phase,
                "scene_id": task.scene_id,
                "active": task.active,
                "source": task.source,
                "candidate_id": task.candidate_id,
                "segment_id": task.segment_id,
                "steps": task.steps,
                "max_steps": self._step_budget(task),
                "deadline_in": max(0.0, task.deadline - time.monotonic()),
                "last_result": dict(task.last_result),
                "recovery_reason": task.last_result.get("reason"),
                "verification": task.verification,
                "observation_id": task.observation_id,
                "attempts": list(task.attempts),
            }

    def _freeze_observation(self, task: _Task, image: Image) -> str:
        task.observation_id = uuid.uuid4().hex
        task.observation = image
        task.observation_pose = None
        task.unsupported_image_points.clear()
        try:
            tf = self.tf.get(self._goal_frame_id, "base_link", image.ts, time_tolerance=0.1)
            if tf is not None:
                task.observation_pose = {
                    "x": tf.translation.x,
                    "y": tf.translation.y,
                    "z": tf.translation.z,
                    "yaw": tf.rotation.to_euler().z,
                    "frame_id": self._goal_frame_id,
                    "ts": image.ts,
                }
        except (AttributeError, ValueError):
            pass
        task.last_observed_image_received_monotonic = self._latest_image_received_monotonic
        return task.observation_id

    @skill
    def start_navigation_task(
        self, goal: str, goal_type: str = "object", inspection: bool = False,
        inspection_question: str = "",
    ) -> Any:
        """Start a navigation task and receive a fresh image; no memory search or motion.

        Args:
            goal: User's destination or object.
            goal_type: object, place, or exploration for an explicit area exploration.
            inspection: True only when the user explicitly requests inspection at a saved place.
            inspection_question: Exact visual question from the user, or empty for the standard site report.
        """
        return self._start_navigation_task(goal, goal_type, inspection, inspection_question)

    def _start_navigation_task(self, goal: str, goal_type: str, inspection: bool,
                               inspection_question: str, *, pit_patrol: bool = False) -> Any:
        if not self._skill_started:
            return "Error: navigation is not started."
        if not goal.strip() or goal_type not in ("object", "place", "exploration"):
            return "Error: provide a goal and goal_type object, place, or exploration."
        error = self._odom_error()
        if error:
            return error
        with self._task_lock:
            question = inspection_question.strip()
            text = self._last_human_input.casefold()
            if _is_saved_places_request(text):
                return "Error: use list_saved_places for this request."
            if not pit_patrol and _is_ordered_patrol_request(text):
                return "Error: use start_patrol to keep the requested inspection order."
            observation_name = _requested_observation_name(self._last_human_input)
            if observation_name and not pit_patrol and (
                goal_type != "object" or goal.strip().casefold() not in text
            ):
                return "Error: use the requested object's exact description and goal_type=object."
            if inspection and question and question.casefold() not in text:
                return ("Error: inspection_question must be an exact contiguous excerpt of "
                        "the user request; correct the arguments.")
            task = self._new_task(goal.strip(), pit_patrol=pit_patrol)
            if task is None:
                return "Error: a navigation task has already started for the current user request."
            task.goal_type = goal_type
            if goal_type == "object" and not pit_patrol:
                task.observation_name = observation_name
            task.relative_request = _is_relative_request(self._last_human_input)
            task.relative_steps = _parse_relative_steps(self._last_human_input) or []
            inspection_positive = re.search(r"巡检|巡视|检查|\binspect(?:ion)?\b", text)
            inspection_negative = re.search(
                r"(?:不要|不用|无需|不必|禁止|别|不进行|不做).{0,6}(?:巡检|巡视|检查)|"
                r"(?:do not|don't|never|no|without)\s+(?:an?\s+)?inspect(?:ion)?\b", text
            )
            question_requested = bool(inspection and question)
            question_negative = question_requested and re.search(
                r"(?:不要|不用|无需|不必|禁止|别|不进行|不做).{0,6}(?:看|确认|查看|观察|判断|检查|巡检|巡视)|"
                r"(?:do not|don't|never|no|without)\s+(?:look|check|confirm|inspect|observe)", text
            )
            task.inspection = bool(
                inspection and (inspection_positive or question_requested)
                and not inspection_negative and not question_negative
            )
            task.inspection_question = question if task.inspection and question_requested else ""
            if task.inspection:
                task.goal_type = "place"
            positive = ("探索", "搜寻", "搜索", "寻找", "查找", "找一下", "找找", "没去过",
                        "explore", "search", "find")
            negative = ("不要探索", "不探索", "禁止探索", "不要搜索", "不要寻找", "不要找",
                        "别找", "不要去没去过", "不去没去过", "仅搜索记忆", "search memory only",
                        "do not explore", "do not search", "don't explore", "don't search")
            task.exploration_allowed = any(word in text for word in positive) and not any(
                word in text for word in negative
            )
        image = self._wait_for_post_result_image(task.started, threading.Event())
        with self._task_lock:
            if self._valid_task() is not task:
                return "Error: task cancelled or replaced."
            if image is None:
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "failed", "reason": "no fresh camera image"}
                self._record_terminal(task)
                return f"Task {task.task_id} failed: no fresh camera image."
            observation_id = self._freeze_observation(task, image)
            return {
                "__dimos_tool_image__": True,
                "text": f"Task {task.task_id}, observation_id={observation_id}. No memory search or motion. Select a visible target or search memory if needed.",
                "image": image.agent_encode(),
            }

    @skill
    def start_pit_perimeter(self) -> Any:
        """Travel one lap around the configured operator-surveyed boundary."""
        if os.getenv("DIMOS_NX_PIT_PERIMETER") != "1":
            return "Error: pit perimeter navigation is disabled."
        with self._task_lock:
            text = self._last_human_input.strip()
            generation = self._human_input_count
        named = re.fullmatch(r"绕「([^「」\r\n]{1,100})」外围走一圈", text)
        if not named and text.casefold() not in (
            "基坑周边绕行一圈", "围绕基坑巡检一圈", "绕基坑外围走一圈", "inspect one lap around the pit",
        ):
            return "Error: request the exact perimeter lap command."
        if not self._skill_started or self._odom_error():
            return "Error: navigation and fresh odometry are required."
        try:
            from dimos.navigation.pit_perimeter import perimeter, safe_path
            filename = os.environ["DIMOS_NX_PIT_BOUNDARY_FILE"]
            data = json.loads(Path(filename).read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("boundary configuration must be a JSON object")
            boundary_name = data.get("target_name", "基坑")
            requested_name = named.group(1).strip() if named else "基坑"
            if not requested_name or boundary_name != requested_name:
                raise ValueError("surveyed target does not match the requested object")
            scene_map = os.getenv("DIMOS_NX_SCENE_MAP")
            if not scene_map or data["scene_map"] != scene_map:
                raise ValueError("boundary scene does not match the active saved scene")
            if data["frame_id"] != self._goal_frame_id:
                raise ValueError("boundary frame does not match navigation frame")
            clearance, radius, margin = (float(data[k]) for k in ("clearance_m", "robot_radius_m", "margin_m"))
            if not all(math.isfinite(v) and v > 0 for v in (clearance, radius, margin)) or margin < 0.5:
                raise ValueError("clearance and robot radius must be positive; margin must be at least 0.5 m")
            from dimos.core.global_config import global_config
            radius = max(radius, global_config.robot_rotation_diameter / 2)
            forbidden, lap = perimeter(data["boundary"], clearance + radius, margin)
            odom = self._latest_odom
            if odom is None or odom.frame_id != self._goal_frame_id:
                raise ValueError("odometry frame mismatch")
            points = lap[:-1]
            index = min(range(len(points)), key=lambda i: math.hypot(points[i][0]-odom.position.x, points[i][1]-odom.position.y))
            points = points[index:] + points[:index]
            points.append(points[0])
            if not safe_path(forbidden, [(odom.position.x, odom.position.y), points[0]]):
                raise ValueError("approach to perimeter crosses forbidden region")
        except (KeyError, TypeError, ValueError, OSError, ImportError) as exc:
            return f"Error: surveyed perimeter unavailable: {exc}"
        with self._task_lock:
            if self._turn_fenced or generation != self._human_input_count:
                return "Error: perimeter request changed or was cancelled; no motion sent."
            odom = self._latest_odom
            if (odom is None or self._odom_error() or odom.frame_id != self._goal_frame_id
                    or not safe_path(forbidden, [(odom.position.x, odom.position.y), points[0]])):
                return "Error: no safe surveyed perimeter approach from the current pose."
            task = self._new_task(f"{boundary_name} perimeter", pit_patrol=True)
            if task is None:
                return "Error: task already started for this request."
            task.perimeter_route = points
            task.goal_type = "place"
            task.perimeter_forbidden = list(forbidden.exterior.coords)
            result = self._next_perimeter_segment(task)
            if not (isinstance(result, dict) and result.get("__dimos_yield_segment__")) and task.active:
                self._pit_finish(task, "failed", str(result))
            return result

    def _next_perimeter_segment(self, task: _Task) -> Any:
        if not self._pit_current(task):
            return "Error: perimeter cancelled, expired, or user request changed."
        x, y = task.perimeter_route[task.perimeter_index]
        odom = self._latest_odom
        if odom is None:
            return "Error: odometry unavailable."
        candidate = self._add_candidate(task, "perimeter", 1.0, {"pos_x": x, "pos_y": y,
            "pos_z": odom.position.z, "rot_z": odom.orientation.to_euler().z, "coordinate_frame": self._goal_frame_id})
        result = self._navigate_to_candidate(candidate.candidate_id) if candidate else "Error: invalid perimeter waypoint."
        if isinstance(result, dict) and result.get("__dimos_yield_segment__") and task.pit_mission_segment is None:
            task.pit_mission_segment = result["segment_id"]
        return result

    @skill
    def start_pit_patrol(self) -> Any:
        """Explore frontiers to find a foundation pit and save its observation point."""
        if not self._pit_patrol_enabled:
            return "Error: exploratory pit patrol is disabled."
        text = self._last_human_input.casefold()
        if not re.search(r"基坑|foundation pit", text) or not re.search(r"巡检|巡视|探索|搜寻|寻找|patrol|explor|search|find", text):
            return "Error: an explicit foundation-pit patrol request is required."
        if re.search(r"(?:不要|不用|不必|禁止|别|无需|不进行|不做).{0,8}(?:巡检|巡视|探索|搜寻|寻找)|(?:do not|don't|never)\s+(?:patrol|explore|search|find)", text):
            return "Error: the request excludes exploration."
        result = self._start_navigation_task("foundation pit", "exploration", False, "", pit_patrol=True)
        with self._task_lock:
            task = self._task
            if not isinstance(result, dict) or not result.get("__dimos_tool_image__") or task is None or not task.active:
                return result
            task.exploration_allowed = True
        initial = self._pit_initial_assessment(task)
        if initial is not None:
            return initial
        selected = self._search_frontiers(return_candidates=True)
        if not isinstance(selected, list):
            return selected
        with self._task_lock:
            if not self._pit_current(task):
                return "Error: patrol cancelled or user request changed."
            started = self._navigate_to_candidate(selected[0].candidate_id)
            if isinstance(started, dict) and started.get("__dimos_yield_segment__"):
                task.pit_mission_segment = started["segment_id"]
            return started

    def _observation_pose_is_current(self, pose: dict[str, Any] | None) -> bool:
        odom = self._latest_odom
        if not pose or odom is None or self._odom_error():
            return False
        yaw = odom.orientation.to_euler().z
        return (all(math.isfinite(v) for v in (pose["x"], pose["y"], pose["z"], pose["yaw"],
                                               odom.position.x, odom.position.y, yaw))
                and odom.frame_id == pose["frame_id"]
                and math.hypot(odom.position.x-pose["x"], odom.position.y-pose["y"]) <= 0.1
                and abs(math.atan2(math.sin(yaw-pose["yaw"]), math.cos(yaw-pose["yaw"]))) <= 0.1)

    def _pit_initial_assessment(self, task: _Task) -> str | None:
        from dimos.agents.skills.site_inspection import classify_pit

        with self._task_lock:
            if not self._pit_current(task):
                return "Error: patrol cancelled or user request changed."
            image, pose, observation_id = task.observation, task.observation_pose, task.observation_id
            task.phase = "assessing"
            task.moved_during_assessment = False
            valid = bool(image is not None and pose and observation_id and pose.get("ts") == image.ts
                         and self._observation_pose_is_current(pose))
        if not valid:
            outcome = ("uncertain", "initial observation pose unavailable")
        else:
            try:
                outcome = classify_pit(self._verifier_model, image)
            except Exception:
                outcome = ("uncertain", "initial visual assessment unavailable")
        with self._task_lock:
            if not self._pit_current(task) or task.observation_id != observation_id:
                return "Error: patrol cancelled or user request changed."
            if valid and (task.moved_during_assessment or not self._observation_pose_is_current(pose)):
                outcome = ("uncertain", "robot pose changed during initial assessment")
            status, evidence = outcome
            if status == "not_visible":
                task.phase = "observing"
                return None
            task.active = False
            task.phase = "completed" if status == "confirmed" else "failed"
            text = (f"Pit visible from the starting position: {evidence}. Stopped without moving or saving a location."
                    if status == "confirmed" else f"Pit patrol stopped: {evidence}.")
            task.last_result = {"status": task.phase, "reason": text}
            self._record_terminal(task)
            return text

    @skill
    def start_patrol(self, places: list[str], questions: list[str] | None = None, return_home: str = "") -> Any:
        """Inspect saved places in order; optionally return to an explicitly named saved home.

        Args:
            places: Exact saved place names in the order requested by the user.
            questions: Questions aligned with places; empty entries request the standard report.
            return_home: Exact saved home name only when the user explicitly asks to return there.
        """
        with self._task_lock:
            text = self._last_human_input.casefold()
            input_generation = self._human_input_count
        if _is_relative_request(text):
            return "Error: relative movement cannot be combined with a patrol."
        names = [name.strip() for name in places]
        home = return_home.strip()
        questions = questions or [""] * len(names)
        if (len(questions) != len(names) or any(not isinstance(q, str) for q in questions)):
            return "Error: questions must align with places."
        if any(q and q.casefold() not in text for q in questions):
            return ("Error: use an empty question for a general inspection, or the user's exact question. "
                    "Retry start_patrol with the same ordered places.")
        if (not names or any(not name or name.casefold() not in text for name in names)
                or (any(questions) and re.search(r"(?:不要|不用|无需|禁止|别).{0,6}(?:看|确认|查看|观察|判断|检查)|(?:do not|don't|never|no|without)\s+(?:look|check|confirm|observe)", text))
                or (not re.search(r"巡检|巡视|检查|inspect", text)
                    and (not all(questions) or not re.search(
                        r"看|确认|查看|观察|判断|look|check|confirm|observe", text
                    )))
                or re.search(r"(?:不要|不用|无需|禁止|别).{0,6}(?:巡检|巡视|检查)|(?:do not|don't|never|no|without)\s+(?:an?\s+)?inspect", text)):
            return "Error: provide the explicitly requested ordered places and inspection."
        if home and re.search(
            r"(?:不|不要|不用|无需|禁止|别)\s*(?:再|要)?\s*(?:回|返回|回到)|"
            r"(?:do not|don't|never|no)\s+(?:go\s+back|return)", text
        ):
            return "Error: return home was negated; no motion sent."
        offset = 0
        for name in names:
            position = text.find(name.casefold(), offset)
            if position < 0:
                return "Error: places must follow the order in the user request."
            offset = position + len(name)
        if home and not re.search(
            r"(?:返回|回到|回|return(?:\s+to)?|go\s+back(?:\s+to)?)\s*"
            + re.escape(home.casefold()), text[offset:]
        ):
            return "Error: explicitly request return to the named place after the patrol places."
        question_offset = 0
        for question in questions:
            if question:
                position = text.find(question.casefold(), question_offset)
                if position < 0:
                    return "Error: inspection questions must follow the order in the user request."
                question_offset = position + len(question)
        if len(names) + bool(home) > self._max_steps:
            return "Error: route exceeds the task segment budget."
        if not os.getenv("DIMOS_NX_SCENE_MEMORY") and any(
            name not in getattr(self, "_session_tags", {}) for name in names + ([home] if home else [])
        ):
            return "Error: no selected scene memory for the entire route."
        try:
            rows = self._spatial_memory.get_visualization_snapshot().get("locations", [])
            metadata = []
            for name in names + ([home] if home else []):
                matches = [row for row in rows if isinstance(row, dict) and row.get("name") == name]
                if len(matches) != 1:
                    return f"Error: saved place {name} is missing or ambiguous; no motion sent."
                metadata.append(self._exact_tag_metadata(name, matches[0]))
        except Exception:
            return "Error: could not validate the complete route; no motion sent."
        if not self._skill_started:
            return "Error: navigation is not started."
        error = self._odom_error()
        if error:
            return error
        with self._task_lock:
            if self._turn_fenced or self._human_input_count != input_generation:
                return "Error: patrol request changed or was cancelled; no motion sent."
            task = self._new_task(names[0])
            if task is None:
                return "Error: a navigation task has already started for the current user request."
            task.goal_type = "place"
            task.inspection = True
            task.inspection_question = questions[0]
            candidates = [self._add_candidate(task, "saved_location", 1.0, item) for item in metadata]
            if any(candidate is None for candidate in candidates):
                return self._close_without_motion(task, "Error: route has invalid geometry; no motion sent.")
            task.patrol = list(zip(
                names + ([home] if home else []),
                [candidate.candidate_id for candidate in candidates],
            ))
            task.patrol_questions = questions
            task.patrol_return_home = bool(home)
            result = self._navigate_to_candidate(task.patrol[0][1])
            if isinstance(result, dict) and result.get("__dimos_yield_segment__"):
                result["message"] = f"Validated patrol; first place: {task.query}. " + result["message"]
                return result
            if task.active:
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "failed", "reason": str(result)}
                self._record_terminal(task)
            self._invalidate_callback(task.task_id)
            return {"dimos_terminal": True, "message": f"{task.query}: {result}"}

    @skill
    def navigate_to_visual_point(self, observation_id: str, point: list[float]) -> str | dict[str, Any]:
        """Use a normalized image point from the current observation to approach a visible object.

        Args:
            observation_id: The ID of the current task's frozen image.
            point: Two normalized image coordinates [u, v], each from 0 to 1.
        """
        if _is_relative_request(self._last_human_input):
            return "Error: use move_relative for this request; other navigation is unavailable."
        task = self._valid_task()
        if task is None:
            return "Error: no active navigation task."
        if task.inspection:
            return "Error: inspection requires an exact saved location."
        if task.pit_patrol:
            return "Error: pit patrol uses frontier viewpoints only."
        if task.segment_active or observation_id != task.observation_id:
            return "Error: observation is stale or navigation is active."
        if len(point) != 2 or not all(type(v) in (int, float) and 0 <= v <= 1 for v in point):
            return "Error: point must contain two normalized coordinates."
        sample = (point[0], point[1])
        if sample in task.unsupported_image_points:
            return "Error: this point has no depth support in the current frame. Choose a different safe viewpoint."
        image, pose = task.observation, task.observation_pose
        if image is None or pose is None:
            return "Error: observation lacks image or capture pose; no motion sent."
        try:
            height, width = image.data.shape[:2]
            result = self._visual_goal.locate_visual_goal(
                observation_id, point[0], point[1], image.ts, width, height, pose
            )
        except Exception as exc:
            logging.getLogger(__name__).warning("Visual localization RPC failed (%s)", type(exc).__name__)
            return "Error: visual localization service unavailable; no motion sent."
        if not result.get("ok"):
            with self._task_lock:
                if self._valid_task() is not task or observation_id != task.observation_id or task.segment_active:
                    return "Error: visual observation changed or task ended; no motion sent."
                reason = result.get("reason", "visual localization failed")
                task.attempts.append({"source": "visual", "status": "rejected", "reason": reason,
                                      "observation_id": observation_id, "image_point": sample})
                if reason == "map_stale":
                    return self._close_without_motion(task, "Error: map_stale; no motion sent.")
                if reason == "no_target_surface":
                    task.unsupported_image_points.add(sample)
                    return ("Error: no_target_surface; no motion sent. This frame has insufficient projected "
                            "depth support. Choose a different safe viewpoint within this task or finish unsuccessfully.")
                return f"Error: {reason}; no motion sent."
        try:
            target = result["target_odom"]
            target_x, target_y, standoff = (
                float(target[0]),
                float(target[1]),
                float(result["standoff"]),
            )
            if not all(math.isfinite(v) for v in (target_x, target_y, standoff)) or standoff <= 0:
                raise ValueError("invalid target distance")
        except (KeyError, IndexError, TypeError, ValueError):
            return "Error: visual geometry lacks an observation-distance target; no motion sent."
        with self._task_lock:
            if self._valid_task() is not task or observation_id != task.observation_id or task.segment_active:
                return "Error: visual observation changed or task ended; no motion sent."
            candidate = self._add_candidate(task, "visual", 1.0, {
                "pos_x": result.get("x"), "pos_y": result.get("y"),
                "pos_z": result.get("z", 0.0), "rot_z": result.get("yaw"),
                "coordinate_frame": result.get("frame_id"),
            })
            if candidate is None:
                return "Error: invalid visual goal; no motion sent."
            task.visual_target = (target_x, target_y, standoff)
            return self.navigate_to_candidate(candidate.candidate_id)

    @skill
    def list_saved_places(self) -> str:
        """List named places in the current memory without starting navigation."""
        try:
            rows = self._spatial_memory.get_visualization_snapshot().get("locations", [])
            names = sorted({row["name"] for row in rows if isinstance(row, dict)
                            and isinstance(row.get("name"), str) and row["name"].strip()})
        except Exception:
            return "无法读取当前场景的已保存地点。"
        return "已保存地点\n" + "\n".join(names) if names else "当前场景没有已保存地点。"

    @skill
    def tag_location(self, location_name: str) -> str:
        """Save the current place for this session and the selected scene.

        Args:
            location_name: Name of the current place.
        """
        if _requested_observation_name(self._last_human_input):
            return "Error: a named observation must be saved through finish_navigation_task after verification."
        result = super().tag_location(location_name)
        odom = self._latest_odom
        if result.startswith("Tagged '") and odom is not None:
            if not hasattr(self, "_session_tags"):
                self._session_tags = {}
            self._session_tags[location_name] = {
                "pos_x": odom.position.x,
                "pos_y": odom.position.y,
                "pos_z": odom.position.z,
                "rot_z": odom.orientation.to_euler().z,
                "coordinate_frame": odom.frame_id,
            }
        return result

    @skill
    def navigate_with_text(self, query: str) -> Any:
        """Start a bounded navigation task and retrieve historical robot poses; this never moves the robot.

        Args:
            query: Name of a saved location or a concise visual description.
        """
        if _is_relative_request(self._last_human_input):
            return "Error: use move_relative for this request; other navigation is unavailable."
        if _is_saved_places_request(self._last_human_input):
            return "Error: use list_saved_places for this request."
        if _is_ordered_patrol_request(self._last_human_input):
            return "Error: use start_patrol to keep the requested inspection order."
        if not self._skill_started:
            raise ValueError(f"{self} has not been started.")
        if not query.strip():
            return "Error: query must not be empty."
        odom_error = self._odom_error()
        if odom_error:
            return odom_error
        task = self._new_task(query.strip())
        if task is None:
            return "Error: a navigation task has already started for the current user request. Continue that task or wait for new user input."
        if not os.getenv("DIMOS_NX_SCENE_MEMORY") and task.query not in getattr(
            self, "_session_tags", {}
        ):
            return self._close_without_motion(
                task, "No selected scene memory; historical poses cannot be used."
            )
        try:
            snapshot = self._spatial_memory.get_visualization_snapshot()
        except Exception as exc:
            return self._close_without_motion(task, f"Memory snapshot failed: {exc}")
        locations = snapshot.get("locations", []) if isinstance(snapshot, dict) else []
        exact = [
            row for row in locations if isinstance(row, dict) and row.get("name") == task.query
        ]
        candidates: list[_Candidate] = []
        if exact:
            task.goal_type = "place"
        for row in exact:
            metadata = self._exact_tag_metadata(task.query, row)
            candidate = self._add_candidate(task, "saved_location", 1.0, metadata)
            if candidate:
                candidates.append(candidate)
        if not exact:
            # Legacy entry still starts the task, but visual memories must include
            # their associated images before the model selects a viewpoint.
            return self.search_memory(task.query)
        if not candidates:
            return f"Task {task.task_id} started for '{task.query}', but no valid odom-frame candidates were found. No motion was sent."
        lines = [
            f"Task {task.task_id}; no motion sent. Candidate IDs are valid only for this task:"
        ]
        lines.extend(
            f"{c.candidate_id}: {c.source}, score={c.score:.3f}, observation_pose=({c.x:.2f}, {c.y:.2f}, {c.z:.2f}), frame={c.frame_id}"
            for c in candidates
        )
        return "\n".join(lines)

    def _close_without_motion(self, task: _Task, message: str) -> str:
        with self._task_lock:
            if self._valid_task() is task and not task.segment_active:
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "failed", "reason": message}
                self._record_terminal(task)
        return f"Task {task.task_id} stopped. {message}"

    @skill
    def search_memory(self, query: str) -> Any:
        """Retrieve candidates for the active task without sending a navigation goal.

        Args:
            query: Name of a saved location or a concise visual description.
        """
        task = self._valid_task()
        if task is None:
            return "Error: no active navigation task. Start one with start_navigation_task."
        if not query.strip():
            return "Error: query must not be empty."
        if task.inspection and query.strip() != task.query:
            return "Error: inspection requires the exact requested saved place name."
        # Scene-scoped persistent memory must be explicitly selected by the launcher.
        if not os.getenv("DIMOS_NX_SCENE_MEMORY") and query.strip() not in getattr(
            self, "_session_tags", {}
        ):
            return "Error: no selected scene memory; historical poses cannot be used."
        try:
            snapshot = self._spatial_memory.get_visualization_snapshot()
            locations = snapshot.get("locations", [])
            exact = [
                row
                for row in locations
                if isinstance(row, dict) and row.get("name") == query.strip()
            ]
            if task.inspection and not exact:
                return "Error: requested saved place not found; no motion was sent."
            rows = [] if exact else self._spatial_memory.query_by_text(query.strip(), limit=5)
            previews = (
                {}
                if exact
                else {
                    r.get("id"): r.get("thumbnail")
                    for r in self._spatial_memory.search_visualization(query.strip())
                }
            )
            candidates = []
            candidate_images = []
            for row in exact:
                metadata = self._exact_tag_metadata(query.strip(), row)
                candidate = self._add_candidate(task, "saved_location", 1.0, metadata)
                if candidate:
                    candidates.append(candidate)
            for row in rows or []:
                if isinstance(row, dict):
                    thumbnail = previews.get(row.get("id"))
                    if not thumbnail:
                        continue
                    candidate = self._add_candidate(
                        task, "visual_memory", self._score(row), self._metadata(row)
                    )
                    if candidate:
                        candidates.append(candidate)
                        thumbnail = previews.get(row.get("id"))
                        if thumbnail:
                            candidate_images.extend(
                                [
                                    {
                                        "type": "text",
                                        "text": f"Historical viewpoint candidate_id={candidate.candidate_id}",
                                    },
                                    {"type": "image_url", "image_url": {"url": thumbnail}},
                                ]
                            )
        except Exception as exc:
            return f"Memory search failed: {exc}"
        if not candidates:
            return "No valid candidates found; no motion was sent."
        summary = "\n".join(
            f"{c.candidate_id}: {c.source}, score={c.score:.3f}, observation_pose=({c.x:.2f}, {c.y:.2f}, {c.z:.2f}), frame={c.frame_id}"
            for c in candidates
        )
        if candidate_images:
            return {"__dimos_tool_image__": True, "text": summary, "image": candidate_images}
        return summary

    def _exact_tag_metadata(self, name: str, row: dict[str, Any]) -> dict[str, Any]:
        if name in getattr(self, "_session_tags", {}):
            return dict(self._session_tags[name])
        position = row.get("position", {})
        metadata: dict[str, Any] = {
            "pos_x": position.get("x"),
            "pos_y": position.get("y"),
            "pos_z": position.get("z", 0.0),
            "rot_z": 0.0,
            "coordinate_frame": row.get("coordinate_frame", ""),
        }
        try:
            tagged = self._spatial_memory.query_tagged_location(name)
            if tagged is not None and tagged.name == name:
                metadata.update(
                    pos_x=tagged.position[0],
                    pos_y=tagged.position[1],
                    pos_z=tagged.position[2],
                    rot_z=tagged.rotation[2],
                    coordinate_frame=(tagged.metadata or {}).get(
                        "coordinate_frame", metadata["coordinate_frame"]
                    ),
                )
        except Exception:
            pass
        return metadata

    @skill
    def search_frontiers(self) -> Any:
        """Find reachable unexplored observation points for an explicitly requested exploration or search."""
        return self._search_frontiers()

    def _search_frontiers(self, return_candidates: bool = False) -> Any:
        if _is_relative_request(self._last_human_input):
            return "Error: use move_relative for this request; other navigation is unavailable."
        def terminal(message: str) -> dict[str, Any]:
            return {"dimos_terminal": True, "message": message}

        task = self._valid_task()
        if task is None:
            return terminal("探索任务已结束，请重新发起探索。")
        if task.inspection:
            return "Error: inspection requires an exact saved location."
        if not task.exploration_allowed:
            return "Error: frontier exploration requires an explicit user exploration or search request."

        def fail(reason: str, message: str) -> Any:
            with self._task_lock:
                if self._task is not task or not task.active:
                    return terminal("探索任务已结束。")
                if task.segment_active:
                    return "Error: wait for the current navigation segment."
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "failed", "reason": reason}
                self._record_terminal(task)
            return terminal(message)

        if task.segment_active:
            return "Error: wait for the current navigation segment."
        if task.steps >= self._step_budget(task):
            if task.last_result.get("full_candidate_reached"):
                return "Motion budget reached. Check the latest arrival image and finish the current task."
            return fail("exploration step budget exhausted", "探索已停止：达到步数限制。")
        if self._odom_error() or self._latest_odom is None:
            return fail("fresh odometry unavailable", "探索已停止：定位数据不可用或已过期。")
        odom = self._latest_odom
        try:
            result = (self._visual_goal.frontier_candidates(odom.position.x, odom.position.y, True,
                [list(p) for p in task.visited_frontiers + task.failed_positions]) if task.pit_patrol
                else self._visual_goal.frontier_candidates(odom.position.x, odom.position.y))
            reason = None if result.get("ok") else str(result.get("reason", "unknown"))
        except Exception as exc:
            reason = f"frontier service unavailable: {type(exc).__name__}"
        if reason:
            if reason == "pose_not_safe":
                message = "探索已停止：当前位置周围没有足够的安全空间。"
            elif reason == "map_stale_or_unavailable":
                message = "探索已停止：地图不可用或已过期。"
            else:
                message = f"探索已停止：无法获取安全探索点（{reason}）。"
            return fail(f"frontier search failed: {reason}", message)
        with self._task_lock:
            if self._task is not task or not task.active:
                return terminal("探索任务已结束。")
            if task.segment_active:
                return "Error: wait for the current navigation segment."
            if task.steps >= self._step_budget(task) or time.monotonic() >= task.deadline:
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "timed-out", "reason": "exploration budget exhausted"}
                self._record_terminal(task)
                return terminal("探索已停止：达到时间或步数限制。")
            candidates = []
            for row in result.get("candidates", [])[:10]:
                x, y = row["x"], row["y"]
                excluded = task.visited_frontiers + task.failed_positions + [
                    (candidate.x, candidate.y) for candidate in candidates
                ]
                if any(math.hypot(x - a, y - b) < 0.5 for a, b in excluded):
                    continue
                candidate = self._add_candidate(task, "frontier", 1.0, {
                    "pos_x": x, "pos_y": y, "pos_z": odom.position.z,
                    "rot_z": row["yaw"], "coordinate_frame": self._goal_frame_id,
                })
                if candidate:
                    candidates.append(candidate)
        if not candidates:
            if not task.pit_patrol and task.last_result.get("status") == "partial" and task.candidate_id:
                return (f"No new unvisited frontier. Continue the current candidate {task.candidate_id} "
                        "if safe, or finish unsuccessfully.")
            return fail("no reachable unvisited frontiers", "探索已停止：没有可到达且未访问的探索点。")
        if return_candidates:
            return candidates
        yaw = odom.orientation.to_euler().z
        lines = []
        for candidate in candidates:
            dx, dy = candidate.x - odom.position.x, candidate.y - odom.position.y
            bearing = math.atan2(math.sin(math.atan2(dy, dx) - yaw),
                                 math.cos(math.atan2(dy, dx) - yaw))
            lines.append(
                f"{candidate.candidate_id}: frontier observation point "
                f"({candidate.x:.2f}, {candidate.y:.2f}), distance={math.hypot(dx, dy):.2f} m, "
                f"relative bearing={math.degrees(bearing):.0f} deg (positive left)"
            )
        return "\n".join(lines)

    @skill
    def move_relative(self) -> str | dict[str, Any]:
        """Execute the next explicit relative step from the current user request."""
        task = self._valid_task()
        if task is None:
            return "Error: no active task."
        with self._task_lock:
            if self._turn_fenced or task.input_generation != self._human_input_count:
                return "Error: user request changed or stopped."
            if not task.relative_steps:
                return "Error: unsupported relative command; specify each forward distance in metres and turn angle in degrees."
            if task.segment_active:
                return "Error: wait for the previous segment result."
            if task.relative_index >= len(task.relative_steps):
                return "Error: all requested relative steps are complete."
            if task.steps and task.last_result.get("status") != "arrived":
                return "Error: previous step did not complete; sequence stopped."
            forward, degrees = task.relative_steps[task.relative_index]
            if len(task.relative_steps) > self._max_steps or any(
                (f and not 0.10 <= f <= self._max_segment_distance) or
                (d and not 10 <= abs(d) <= 179) for f, d in task.relative_steps
            ):
                return (f"Error: each forward step must be 0.10–{self._max_segment_distance:g} m, "
                        f"each turn 10–179 degrees, and the sequence at most {self._max_steps} steps.")
            error = self._odom_error()
            if error:
                return error
            odom = self._latest_odom
            if odom is None or odom.frame_id != self._goal_frame_id:
                return "Error: odometry frame mismatch."
            yaw = odom.orientation.to_euler().z
            if not all(math.isfinite(v) for v in (odom.position.x, odom.position.y, yaw)):
                return "Error: non-finite odometry."
            candidate_id = uuid.uuid4().hex
            self._candidates[candidate_id] = _Candidate(candidate_id, task.task_id, "relative", 1.0,
                odom.position.x + forward * math.cos(yaw), odom.position.y + forward * math.sin(yaw),
                odom.position.z, yaw + math.radians(degrees), self._goal_frame_id)
            return self._navigate_to_candidate(candidate_id, relative=True)

    @skill
    def navigate_to_candidate(self, candidate_id: str) -> str | dict[str, Any]:
        """Navigate one bounded segment toward a candidate from the active task.

        Args:
            candidate_id: Opaque ID returned by memory search or frontier search for this active task.
        """
        return self._navigate_to_candidate(candidate_id)

    def _navigate_to_candidate(self, candidate_id: str, *, relative: bool = False) -> str | dict[str, Any]:
        """Navigate one bounded segment toward a candidate from the active task.

        Args:
            candidate_id: Opaque ID returned by memory search or frontier search for this active task.
        """
        task = self._valid_task()
        if task is None:
            return "Error: no active navigation task."
        with self._task_lock:
            if self._task is not task or not task.active:
                return "Error: navigation task cancelled or replaced."
            if self._turn_fenced or task.input_generation != self._human_input_count:
                return "Error: navigation cancelled or user request changed."
            if task.phase == "assessing":
                return "Error: wait for visual verification before moving."
            if task.relative_request and not relative:
                return "Error: other navigation is unavailable during a relative sequence."
            if task.patrol and candidate_id != task.patrol[task.patrol_index][1]:
                return "Error: patrol must follow the validated route."
            if task.inspection_attempted:
                return "Error: inspection has started; navigation is unavailable."
            candidate = self._candidates.get(candidate_id)
            if candidate is None or candidate.task_id != task.task_id:
                return "Error: candidate ID is invalid or belongs to another task."
            if task.pit_patrol and candidate.source != ("perimeter" if task.perimeter_route else "frontier"):
                return "Error: pit patrol uses frontier viewpoints only."
            if task.perimeter_route and (candidate.x, candidate.y) != task.perimeter_route[task.perimeter_index]:
                return "Error: perimeter must follow its surveyed route."
            if task.inspection and candidate.source != "saved_location":
                return "Error: inspection requires an exact saved location."
            if task.segment_active:
                return "Error: a navigation segment is already active."
            if task.steps >= self._step_budget(task):
                if task.last_result.get("full_candidate_reached") and not task.pit_patrol:
                    return "Motion budget reached. Check the latest arrival image and finish the current task."
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "failed", "reason": "step budget exhausted"}
                self._record_terminal(task)
                return f"Task {task.task_id} stopped: step budget ({self._max_steps}) exhausted."
            if time.monotonic() >= task.deadline:
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "timed-out", "reason": "task deadline expired"}
                self._record_terminal(task)
                return f"Task {task.task_id} stopped: task deadline expired."
            odom_error = self._odom_error()
            if odom_error:
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "failed", "reason": odom_error}
                self._record_terminal(task)
                return odom_error
            odom = self._latest_odom
            assert odom is not None
            if odom.frame_id != self._goal_frame_id:
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "failed", "reason": "odometry frame mismatch"}
                self._record_terminal(task)
                return f"Error: odometry frame '{odom.frame_id}' does not match '{self._goal_frame_id}'."
            dx, dy = candidate.x - odom.position.x, candidate.y - odom.position.y
            distance = math.hypot(dx, dy)
            if not math.isfinite(distance):
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "failed", "reason": "non-finite odometry"}
                self._record_terminal(task)
                return "Error: current odometry is non-finite."
            if candidate.source == "frontier" and any(
                math.hypot(candidate.x - x, candidate.y - y) < 0.5
                for x, y in task.visited_frontiers
            ):
                return "Error: this frontier observation point was already visited."
            if candidate_id in task.failed_candidates or any(
                math.hypot(candidate.x - x, candidate.y - y) < 0.25
                for x, y in task.failed_positions
            ):
                return "Error: a failed target cannot be retried unchanged."
            # Planner owns the feasible path. Bound the executed segment by measured progress.
            full = True
            goal = PoseStamped(
                position=make_vector3(candidate.x, candidate.y, odom.position.z),
                orientation=Quaternion.from_euler(Vector3(0.0, 0.0, candidate.yaw)),
                frame_id=self._goal_frame_id,
            )
            task.segment_start = (odom.position.x, odom.position.y)
            task.segment_start_yaw = odom.orientation.to_euler().z
            task.segment_start_sample = self._latest_odom_received_monotonic
            task.last_motion_xy = task.segment_start
            task.last_motion_ts = odom.ts
            task.travelled_distance = 0.0
            task.source = candidate.source
            task.segment_id = uuid.uuid4().hex
            task.phase = "navigating"
            cancel = threading.Event()
            task.cancel = cancel
            task.segment_active = True
            task.candidate_id = candidate_id
            task.steps += 1
            step = task.steps
            try:
                accepted = (self._navigation_spec.set_direct_goal(goal) if candidate.source == "relative"
                            else self._navigation_spec.set_goal(goal, known_free_only=True, forbidden_boundary=task.perimeter_forbidden) if task.perimeter_route
                            else self._navigation_spec.set_goal(goal, known_free_only=True) if task.pit_patrol
                            else self._navigation_spec.set_goal(goal))
            except Exception as exc:
                task.segment_active = False
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "failed", "reason": "navigation interface error"}
                self._record_terminal(task)
                return f"Error: failed to send navigation segment: {exc}"
            if accepted is False:
                task.segment_active = False
                task.active = False
                task.phase = "failed"
                task.last_result = {
                    "status": "failed",
                    "reason": "navigation interface rejected segment",
                }
                self._record_terminal(task)
                return "Error: navigation interface rejected the segment."
            segment_started = time.monotonic()
            remaining = min(self._segment_timeout_sec, task.deadline - segment_started)
            if remaining <= 0:
                try:
                    self._navigation_spec.cancel_goal()
                except Exception:
                    pass
                cancel.set()
                task.segment_active = False
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "timed-out", "reason": "task deadline expired"}
                self._record_terminal(task)
                return f"Task {task.task_id} stopped: task deadline expired during planning."
            worker = threading.Thread(
                target=self._wait_for_segment,
                args=(task, goal, step, full, cancel, segment_started, remaining),
                daemon=True,
            )
            worker.start()
        return {
            "__dimos_yield_segment__": True,
            "task_id": task.task_id,
            "segment_id": task.segment_id,
            "message": (
                f"Task {task.task_id}, step {step} started toward candidate {candidate_id}; "
                f"segment is capped at {self._max_segment_distance:.1f} m. "
                "Await the result before choosing the next step."
            ),
        }

    def _wait_for_segment(
        self,
        task: _Task,
        goal: PoseStamped,
        step: int,
        full: bool,
        cancel: threading.Event,
        started: float,
        timeout: float,
    ) -> None:
        end = started + max(0.0, timeout)
        saw_active = False
        result = "timed-out"
        result_time = end
        terminal_failure = False
        initial = self._latest_odom
        best_distance = (
            math.hypot(initial.position.x - goal.position.x, initial.position.y - goal.position.y)
            if initial
            else float("inf")
        )
        last_progress = started
        turn_yaw = initial.orientation.to_euler().z if initial else None
        turn_progress = 0.0
        travelled = 0.0
        planner_confirmed_arrival = False
        while time.monotonic() < end:
            with self._task_lock:
                if self._task is not task or not task.active:
                    return
            if cancel.is_set():
                result, result_time = "cancelled", time.monotonic()
                break
            odom_error = self._odom_error()
            if odom_error:
                result, result_time = f"failed: {odom_error}", time.monotonic()
                break
            try:
                state = self._navigation_spec.get_state()
                if task.source == "relative":
                    direct_result = self._navigation_spec.get_direct_goal_result()
                    reached = direct_result == "arrived"
                    if direct_result in ("idle", "obstacle_found", "error"):
                        result, result_time = f"failed: {direct_result}", time.monotonic()
                        break
                else:
                    reached = self._navigation_spec.is_goal_reached()
            except Exception:
                result, result_time = "failed: navigation interface error", time.monotonic()
                break
            state = state.value if isinstance(state, NavigationState) else str(state).lower()
            if state not in (NavigationState.IDLE.value, "idle"):
                saw_active = True
            current = self._latest_odom
            if current is not None and not reached:
                start_x, start_y = task.segment_start
                progress = math.hypot(current.position.x - start_x, current.position.y - start_y)
                with self._task_lock:
                    travelled = task.travelled_distance
                distance = math.hypot(
                    current.position.x - goal.position.x, current.position.y - goal.position.y
                )
                if best_distance - distance >= 0.1:
                    best_distance, last_progress = distance, time.monotonic()
                yaw = current.orientation.to_euler().z
                if (state == NavigationState.FOLLOWING_PATH.value or task.source == "relative") and turn_yaw is not None:
                    delta = abs(math.atan2(math.sin(yaw - turn_yaw), math.cos(yaw - turn_yaw)))
                    if delta >= 0.05:
                        turn_yaw = yaw
                        if turn_progress < 2 * math.pi:
                            turn_progress += delta
                            last_progress = time.monotonic()
                if task.source != "relative" and travelled >= self._max_segment_distance:
                    result, result_time = "partial", time.monotonic()
                    break
                if (
                    time.monotonic() - started >= self._turn_grace_sec
                    and time.monotonic() - last_progress >= self._no_progress_sec
                ):
                    result, result_time = "failed: no progress", time.monotonic()
                    break
            if reached:
                result_time = time.monotonic()
                current = self._latest_odom
                if (
                    current is not None
                    and current.frame_id == self._goal_frame_id
                    and all(math.isfinite(v) for v in (current.position.x, current.position.y))
                    and math.hypot(
                        current.position.x - goal.position.x, current.position.y - goal.position.y
                    )
                    <= (0.08 if task.source == "relative" else 0.25)
                    and (task.source != "relative" or abs(math.atan2(
                        math.sin(current.orientation.to_euler().z - goal.orientation.to_euler().z),
                        math.cos(current.orientation.to_euler().z - goal.orientation.to_euler().z))) <= 0.10)
                ):
                    result = "arrived"
                    planner_confirmed_arrival = True
                else:
                    result = "failed: planner reported arrival away from this segment goal"
                break
            if task.source != "relative" and saw_active and state in (NavigationState.IDLE.value, "idle"):
                result_time = time.monotonic()
                current = self._latest_odom
                if (
                    self._odom_error() is None
                    and current is not None
                    and current.frame_id == self._goal_frame_id
                    and all(math.isfinite(v) for v in (current.position.x, current.position.y))
                    and math.hypot(
                        current.position.x - goal.position.x,
                        current.position.y - goal.position.y,
                    )
                    <= 0.25
                ):
                    # The local planner can publish IDLE before its monitor handles "arrived".
                    result = "arrived"
                else:
                    result = "failed"
                break
            cancel.wait(min(0.2, max(0.0, end - time.monotonic())))
        with self._task_lock:
            if self._task is not task or not task.active or cancel.is_set():
                return
            if result == "arrived" and task.source == "frontier":
                task.visited_frontiers.append((goal.position.x, goal.position.y))
            if result != "arrived":
                result_time = time.monotonic()
                try:
                    self._navigation_spec.cancel_goal()
                except Exception:
                    pass
                if result != "partial":
                    task.failed_candidates.append(task.candidate_id or "")
                    task.failed_positions.append((goal.position.x, goal.position.y))
                    if task.perimeter_route:
                        terminal_failure = True
                    elif task.pit_patrol and task.source == "frontier" and result in ("failed", "failed: no progress"):
                        task.phase = "recovering"
                    elif not task.patrol and task.source != "relative" and result == "failed: no progress" and task.recoveries < 1:
                        task.recoveries += 1
                        task.phase = "recovering"
                    else:
                        terminal_failure = True
            if task.phase != "recovering":
                task.phase = "failed" if terminal_failure else "observing"
            current = self._latest_odom
            pose = "unavailable"
            if current is not None and current.frame_id == self._goal_frame_id:
                pose = f"({current.position.x:.2f}, {current.position.y:.2f}, {current.position.z:.2f}) frame={current.frame_id}"
        image = self._wait_for_post_result_image(result_time, cancel)
        if image is None:
            with self._task_lock:
                current_task = self._task is task and not cancel.is_set()
                if current_task:
                    task.active = False
                    task.phase = "failed"
                    result = f"failed: {result}; no fresh post-result camera image"
                    task.last_result = {
                        "segment_id": task.segment_id,
                        "status": "failed",
                        "reason": result,
                    }
                    task.attempts.append(dict(task.last_result))
                    self._record_terminal(task)
                    message = self._result_text(task, step, result, pose, False)
                    self._send_agent_message(message, None)
                    task.segment_active = False
            if not current_task:
                return
            return
        full_reached = bool(result == "arrived" and full)
        with self._task_lock:
            current_task = self._task is task and not cancel.is_set()
            if current_task:
                if terminal_failure:
                    task.active = False
                    task.phase = "failed"
                if time.monotonic() >= task.deadline:
                    task.active = False
                    task.phase = "failed"
                    result = "timed-out: task deadline expired"
                elif task.steps >= self._step_budget(task) and result != "arrived":
                    task.active = False
                    task.phase = "failed"
                    result = f"failed: step budget exhausted after {result}"
                observation_id = self._freeze_observation(task, image)
                current = self._latest_odom
                progress = remaining = None
                if current is not None:
                    progress = math.hypot(
                        current.position.x - task.segment_start[0],
                        current.position.y - task.segment_start[1],
                    )
                    remaining = math.hypot(
                        current.position.x - goal.position.x, current.position.y - goal.position.y
                    )
                actions = (
                    ["select_new_target", "stop"]
                    if task.phase == "recovering"
                    else ["continue", "finish", "stop"] if task.active else ["report"]
                )
                if task.active and task.steps >= self._step_budget(task):
                    actions = ["finish", "stop"]
                travelled = task.travelled_distance
                task.last_result = {
                    "task_id": task.task_id,
                    "segment_id": task.segment_id,
                    "status": result,
                    "full_candidate_reached": full_reached,
                    "planner_confirmed_arrival": planner_confirmed_arrival,
                    "reason": result,
                    "start_pose": task.segment_start,
                    "final_pose": pose,
                    "path_progress": None,
                    "displacement": progress,
                    "yaw_delta_rad": (math.atan2(
                        math.sin(current.orientation.to_euler().z - task.segment_start_yaw),
                        math.cos(current.orientation.to_euler().z - task.segment_start_yaw))
                        if current is not None else None),
                    "travelled_distance": travelled,
                    "remaining_distance": remaining,
                    "allowed_next_actions": actions,
                    "observation_id": observation_id,
                }
                task.attempts.append(dict(task.last_result))
                if task.source == "relative" and result == "arrived":
                    task.relative_index += 1
                if not task.active:
                    self._record_terminal(task)
                message = self._result_text(task, step, result, pose, full_reached)
                message += (
                    f" observation_id={observation_id}, segment_id={task.segment_id}, "
                    f"start_pose={task.segment_start}, displacement={progress}, travelled_distance={travelled}, "
                    f"yaw_delta_rad={task.last_result['yaw_delta_rad']}, "
                    f"path_progress=unavailable, remaining_distance={remaining}, allowed_next_actions={actions}."
                )
                if not task.pit_patrol or not task.active:
                    self._send_agent_message(message, image)
                task.segment_active = False
        if current_task and task.perimeter_route:
            with self._task_lock:
                if task.active and result in ("arrived", "partial"):
                    if result == "arrived":
                        task.perimeter_index += 1
                    if task.perimeter_index == len(task.perimeter_route):
                        self._pit_finish(task, "completed", f"one lap completed in {time.monotonic() - task.started:.1f}s")
                    else:
                        next_result = self._next_perimeter_segment(task)
                        if not (isinstance(next_result, dict) and next_result.get("__dimos_yield_segment__")):
                            reason = str(next_result)
                            if task.active:
                                self._pit_finish(task, "failed", reason)
                            elif (self._task is task and not self._turn_fenced
                                  and task.input_generation == self._human_input_count):
                                self._send_agent_message(
                                    f"Pit perimeter failed after {task.perimeter_index} waypoints "
                                    f"in {time.monotonic() - task.started:.1f}s: {reason}", None)
            return
        if current_task and task.pit_patrol:
            try:
                self._advance_pit_patrol(task, image)
            except Exception as exc:
                self._pit_finish(task, "failed", f"patrol processing error: {type(exc).__name__}")
        if not current_task:
            return

    def _pit_current(self, task: _Task) -> bool:
        return (self._task is task and task.active and not self._turn_fenced
                and task.input_generation == self._human_input_count
                and time.monotonic() < task.deadline
                and not (task.cancel and task.cancel.is_set()))

    def _pit_finish(self, task: _Task, status: str, reason: str) -> None:
        with self._task_lock:
            if not self._pit_current(task):
                return
            task.active = False
            task.phase = status
            task.last_result = {"status": status, "reason": reason}
            self._record_terminal(task)
            self._send_agent_message(f"Pit patrol {status}: {reason}", None)

    def _advance_pit_patrol(self, task: _Task, image: Image) -> None:
        from dimos.agents.skills.site_inspection import classify_pit

        with self._task_lock:
            if not self._pit_current(task):
                return
            observation_id = task.observation_id
            pose = task.observation_pose
            task.phase = "assessing"
            task.moved_during_assessment = False
            result = dict(task.last_result)
            if (not observation_id or result.get("observation_id") != observation_id or task.observation is not image
                    or not pose or pose.get("ts") != image.ts or not self._observation_pose_is_current(pose)):
                self._pit_finish(task, "failed", "observation pose or fresh odometry unavailable")
                return
        try:
            status, evidence = classify_pit(self._verifier_model, image)
        except Exception:
            self._pit_finish(task, "failed", "visual assessment unavailable")
            return
        with self._task_lock:
            if not self._pit_current(task) or task.observation_id != observation_id:
                return
            if task.moved_during_assessment or not self._observation_pose_is_current(pose):
                self._pit_finish(task, "failed", "robot pose changed during visual assessment")
                return
            if status == "uncertain":
                self._pit_finish(task, "failed", "visual evidence is uncertain: " + evidence)
                return
            if status == "confirmed" and result.get("full_candidate_reached"):
                name = f"foundation pit observation {task.task_id[:8]}"
                location = RobotLocation(name=name, position=(pose["x"], pose["y"], pose["z"]),
                    rotation=(0.0, 0.0, pose["yaw"]), metadata={"coordinate_frame": pose["frame_id"],
                    "observation_id": observation_id, "image_ts": image.ts, "evidence": evidence})
                try:
                    saved = self.get_rpc_calls("SpatialMemory.tag_location")(location)
                except Exception:
                    saved = False
                if not saved:
                    self._pit_finish(task, "failed", "could not save observation point")
                    return
                task.pit_recorded = True
                self._pit_finish(task, "completed", f"saved robot observation point {name}; evidence: {evidence}")
                return
            if status == "confirmed":
                self._pit_finish(task, "failed", "pit visible before frontier arrival; stopped without moving closer")
                return
            if task.steps >= self._step_budget(task):
                self._pit_finish(task, "failed", "exploration step budget exhausted")
                return
            task.phase = "observing"
            partial = result.get("status") == "partial"
            candidate_id = task.candidate_id
        if not partial:
            selected = self._search_frontiers(return_candidates=True)
            if not isinstance(selected, list):
                with self._task_lock:
                    if self._task is task and not self._turn_fenced and task.input_generation == self._human_input_count:
                        self._send_agent_message(f"Pit patrol stopped: {selected}", None)
                return
            candidate_id = selected[0].candidate_id
        with self._task_lock:
            if not self._pit_current(task):
                return
            started = self._navigate_to_candidate(candidate_id or "")
            if not isinstance(started, dict) or not started.get("__dimos_yield_segment__"):
                if self._pit_current(task):
                    self._pit_finish(task, "failed", str(started))
                elif self._task is task and not self._turn_fenced and task.input_generation == self._human_input_count:
                    self._send_agent_message(f"Pit patrol stopped: {started}", None)

    def _wait_for_post_result_image(
        self, result_time: float, cancel: threading.Event
    ) -> Image | None:
        deadline = time.monotonic() + self._image_timeout_sec
        result_walltime = time.time() - (time.monotonic() - result_time)
        while time.monotonic() < deadline:
            with self._task_lock:
                image, received = self._latest_image, self._latest_image_received_monotonic
                task = self._task
                previous_ts = getattr(task.observation, "ts", 0.0) if task else 0.0
                source_ts = getattr(image, "ts", None)
                now = time.time()
                if (
                    image is not None
                    and received is not None
                    and received > result_time
                    and isinstance(source_ts, (int, float))
                    and math.isfinite(source_ts)
                    and source_ts > previous_ts
                    and source_ts >= result_walltime - 0.1
                    and source_ts <= now + 0.1
                ):
                    return image
                if cancel.is_set():
                    return None
            cancel.wait(min(0.05, max(0.0, deadline - time.monotonic())))
        return None

    @staticmethod
    def _continue_observation_after_partial(task: _Task) -> str:
        return (
            "The observation viewpoint has not been reached. "
            f"If the current route is safe, call navigate_to_candidate with candidate_id={task.candidate_id}. "
            "If that viewpoint is unsuitable, select a different safe candidate within this task "
            "or finish_navigation_task(success=False). A new image alone cannot complete the arrival."
        )

    def _result_text(self, task: _Task, step: int, result: str, pose: str, full: bool) -> str:
        if task.perimeter_route:
            return (f"Pit perimeter segment {result}; completed waypoints "
                    f"{task.perimeter_index}/{len(task.perimeter_route)}, "
                    f"elapsed {time.monotonic() - task.started:.1f}s; final pose {pose}.")
        remaining_steps = max(0, self._step_budget(task) - task.steps)
        remaining_time = max(0.0, task.deadline - time.monotonic())
        can_continue = task.active and remaining_steps > 0 and remaining_time > 0.0
        if task.pit_patrol:
            return f"Pit patrol segment status={result}, actual_final_pose={pose}."
        if task.patrol:
            if result == "partial" and can_continue:
                action = f"Call navigate_to_candidate with candidate_id={task.candidate_id} to continue this route."
            elif result == "arrived" and full and task.active:
                action = "Call inspect_arrival to advance the validated route."
            else:
                action = "Patrol stopped; report completed inspections and this failure."
            return f"Patrol segment status={result}, place={task.query}. Completed: {task.patrol_reports}. {action}"
        if task.source == "relative":
            remaining = max(0, len(task.relative_steps) - task.relative_index)
            if result == "arrived" and remaining:
                action = f"Call move_relative for the next requested step; {remaining} steps remain."
            elif result == "arrived":
                action = "All requested steps completed; call finish_navigation_task(success=True), then report the image."
            else:
                action = "The sequence stopped; report the outcome."
            return f"Relative segment result: status={result}, actual_final_pose={pose}, remaining_steps={remaining}. {action}"
        if task.active and full and remaining_steps == 0:
            next_action = "Motion budget reached. Verify using this arrival image and call finish_navigation_task."
        elif can_continue and full and task.source == "frontier":
            next_action = "Inspect the image, finish if the target is confirmed, otherwise call search_frontiers for another unvisited point or finish with the coverage and limit reached."
        elif (
            task.active
            and full
            and remaining_time > 0
            and task.goal_type == "object"
            and task.source != "visual"
        ):
            next_action = (
                "Inspect this new image: if the object is reached, finish with success and a reason; "
                "otherwise call navigate_to_visual_point if visible, search another candidate, "
                "or finish unsuccessfully."
            )
        elif task.active and full and remaining_time > 0 and task.inspection and task.source == "saved_location":
            next_action = "Call inspect_arrival now to inspect this saved place."
        elif task.active and full and remaining_time > 0:
            next_action = "Inspect the image and call finish_navigation_task with your decision and reason."
        elif can_continue and task.phase == "recovering":
            next_action = "Use this new image to choose a different target, or finish unsuccessfully; do not repeat the failed target."
        elif can_continue and result == "partial" and task.observation_name:
            next_action = self._continue_observation_after_partial(task)
        elif can_continue and not full:
            next_action = (
                "Inspect the image and choose now: if the object is reached, call finish_navigation_task "
                "with success=True and your reason; otherwise if visible, choose a new "
                "navigate_to_visual_point target; otherwise, if this partial route is safe, call "
                f"navigate_to_candidate with candidate_id={task.candidate_id}. "
                "If unsafe, call stop_navigation or finish_navigation_task(success=False); use "
                "search_memory only if another candidate is needed. Do not wait for user input."
            )
        elif can_continue:
            next_action = (
                "Inspect the image and choose now: finish the task if its goal is confirmed, use "
                "search_memory if another candidate is needed, or finish_navigation_task(success=False) "
                "if the goal cannot be confirmed. Do not wait for user input."
            )
        else:
            next_action = "Report the outcome; this task cannot continue."
        return (
            f"Navigation segment result: task_id={task.task_id}, candidate_id={task.candidate_id}, "
            f"task_frame={self._goal_frame_id}, step={step}, status={result}, "
            f"actual_final_pose={pose}, full_candidate_reached={full}, remaining_steps={remaining_steps}, "
            f"remaining_time_sec={remaining_time:.1f}, can_continue={can_continue}. "
            "Geometric arrival is not visual goal confirmation; inspect the attached post-result image. "
            f"{next_action}"
        )

    def _send_agent_message(self, text: str, image: Image | None) -> None:
        try:
            content: list[dict[str, Any]] = [{"type": "text", "text": text}]
            if image is not None:
                content.extend(image.agent_encode())
            task = self._task
            if task is None:
                return
            self._agent_spec.add_message(
                HumanMessage(
                    content=content,
                    additional_kwargs={
                        "dimos_navigation_task_id": task.task_id,
                        "dimos_navigation_segment_id": task.pit_mission_segment or task.segment_id,
                        "dimos_navigation_generation": task.input_generation,
                        "dimos_navigation_terminal": text if not task.active else None,
                    },
                )
            )
        except Exception:
            # Keep asynchronous worker failures isolated from the navigation thread.
            return

    @skill
    def observe(self) -> Any:
        """Return one new camera frame, with a small per-task call limit."""
        with self._task_lock:
            task = self._valid_task()
            if task is None:
                return "Error: no active navigation task."
            if task.phase == "assessing":
                return "Error: visual verification is already in progress."
            if task.cancel is not None and task.cancel.is_set():
                return "Error: the navigation task was cancelled."
            if task.segment_active:
                return "Error: wait for the navigation segment result before observing."
            if task.observe_calls >= self._max_observations_per_task:
                return "Error: per-task observation limit reached; do not retry."
            task.observe_calls += 1
            image = self._latest_image
            received = self._latest_image_received_monotonic
            if (
                image is None
                or received is None
                or received <= task.started
                or received <= (task.last_observed_image_received_monotonic or 0.0)
                or time.monotonic() - received > self._image_timeout_sec
                or not isinstance(getattr(image, "ts", None), (int, float))
                or not math.isfinite(image.ts)
                or image.ts <= getattr(task.observation, "ts", 0.0)
                or image.ts < time.time() - self._image_timeout_sec
                or image.ts > time.time() + 0.1
            ):
                return "Error: no new camera image is available; do not retry."
            observation_id = self._freeze_observation(task, image)
            return {
                "__dimos_tool_image__": True,
                "text": f"task_id={task.task_id}, observation_id={observation_id}",
                "image": image.agent_encode(),
            }

    def _invalidate_callback(self, task_id: str) -> None:
        try:
            self._agent_spec.invalidate_navigation(task_id)
        except Exception:
            logging.getLogger(__name__).warning("Could not invalidate navigation callback")

    def _saved_place_arrival_error(self, task: _Task) -> str | None:
        if task.last_result.get("status") != "arrived":
            return "Error: success requires geometric arrival at a candidate."
        if task.source != "saved_location":
            return "Error: place completion requires arrival at an exact saved location."
        candidate = self._candidates.get(task.candidate_id or "")
        current = self._latest_odom
        if (self._odom_error() or current is None or candidate is None
                or math.hypot(current.position.x - candidate.x, current.position.y - candidate.y) > 0.25):
            return "Error: fresh odometry does not confirm arrival at the saved place."
        return None

    @skill
    def inspect_arrival(self) -> str | dict[str, Any]:
        """Inspect the fresh post-arrival image at the requested saved place."""
        with self._task_lock:
            task = self._valid_task()
            if (task is None or self._turn_fenced or task.input_generation != self._human_input_count
                    or not task.inspection or task.goal_type != "place"):
                return "Error: no active saved-place inspection task."
            if task.segment_active or task.inspection_attempted:
                return "Error: inspection unavailable or already attempted."
            error = self._saved_place_arrival_error(task)
            if error:
                return error
            if not task.last_result.get("full_candidate_reached"):
                return "Error: full arrival at the saved place is required."
            if task.patrol and task.patrol_return_home and task.patrol_index == len(task.patrol) - 1:
                task.active = False
                task.phase = "completed"
                report = "\n".join(task.patrol_reports + [f"{task.query}: 已返回。"])
                task.last_result = {**task.last_result, "terminal_reason": report}
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return {"dimos_terminal": True, "message": report}
            task.inspection_attempted = True
            cancel = threading.Event()
            task.cancel = cancel
            capture_start = time.monotonic()
        image = self._wait_for_post_result_image(capture_start, cancel)
        with self._task_lock:
            if (self._valid_task() is not task or self._turn_fenced or cancel.is_set()
                    or task.input_generation != self._human_input_count):
                return "Error: inspection cancelled or replaced."
            arrival_error = self._saved_place_arrival_error(task)
            if arrival_error or image is None:
                error = ("Error: fresh odometry does not confirm arrival at the saved place."
                         if arrival_error else "Error: a fresh post-arrival camera image is required.")
                if task.patrol:
                    task.active = False
                    task.phase = "failed"
                    task.last_result = {**task.last_result, "terminal_reason": error}
                    self._record_terminal(task)
                    self._invalidate_callback(task.task_id)
                    return {"dimos_terminal": True, "message": "\n".join(
                        task.patrol_reports + [f"{task.query}: {error}"]
                    )}
                return error
        succeeded = False
        try:
            from dimos.agents.skills.site_inspection import inspect_question, inspect_site
            report = (
                inspect_question(self._verifier_model, image, task.query, task.inspection_question)
                if task.inspection_question
                else inspect_site(self._verifier_model, image, task.query)
            )
            succeeded = True
        except Exception as exc:
            logging.getLogger(__name__).error("Site inspection failed (%s)", type(exc).__name__)
            report = "巡检未完成：模型调用失败或结果格式无效。"
        with self._task_lock:
            if (self._valid_task() is not task or self._turn_fenced
                    or task.input_generation != self._human_input_count):
                return "Error: inspection result discarded because task was cancelled or replaced."
            if task.patrol and succeeded:
                task.patrol_reports.append(f"{task.query}: {report}")
                task.patrol_index += 1
                if task.patrol_index < len(task.patrol):
                    task.query, candidate_id = task.patrol[task.patrol_index]
                    task.inspection_question = (task.patrol_questions[task.patrol_index]
                                                if task.patrol_index < len(task.patrol_questions) else "")
                    task.inspection_attempted = False
                    task.last_result = {}
                    task.phase = "observing"
                    next_result = self._navigate_to_candidate(candidate_id)
                    if isinstance(next_result, dict) and next_result.get("__dimos_yield_segment__"):
                        next_result["message"] = (
                            "\n".join(task.patrol_reports)
                            + f"\nNext validated place: {task.query}. "
                            + next_result["message"]
                        )
                        return next_result
                    if task.active:
                        task.active = False
                        task.phase = "failed"
                        task.last_result = {"status": "failed", "reason": str(next_result)}
                        self._record_terminal(task)
                    self._invalidate_callback(task.task_id)
                    return {"dimos_terminal": True, "message": (
                        "\n".join(task.patrol_reports) + f"\n{task.query}: {next_result}"
                    )}
                report = "\n".join(task.patrol_reports)
            if task.patrol and not succeeded:
                report = "\n".join(task.patrol_reports + [f"{task.query}: {report}"])
            task.active = False
            task.phase = "completed" if succeeded else "failed"
            task.verification = "inspection_reported" if task.phase == "completed" else "inspection_failed"
            task.last_result = {**task.last_result, "terminal_reason": report}
            self._record_terminal(task)
            self._invalidate_callback(task.task_id)
            return {"dimos_terminal": True, "message": report}

    @skill
    def finish_navigation_task(self, reason: str = "", success: bool = False) -> str:
        """Finish an object task based on its latest fresh observation.

        Args:
            reason: Brief explanation of the outcome; required for object success.
            success: Whether the requested goal was reached.
        """
        with self._task_lock:
            task = self._valid_task()
            if task is None:
                return "Error: no active navigation task."
            if not (success and task.observation_name and task.goal_type == "object"):
                return self._finish_navigation_task(task, reason, success)
        return self._finish_named_observation(task)

    def _finish_navigation_task(self, task: _Task, reason: str, success: bool) -> str:
        with self._task_lock:
            if self._valid_task() is not task:
                return "Error: no active navigation task."
            if task.segment_active:
                return "Error: cannot finish while a navigation segment is active."
            if not success:
                try:
                    self._navigation_spec.cancel_goal()
                except Exception:
                    return "Error: could not stop navigation."
                task.active = False
                task.phase = "failed"
                task.last_result = {
                    **task.last_result,
                    "terminal_reason": reason or "not confirmed",
                }
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return f"Task {task.task_id} finished without confirmation. {reason}".strip()
            if task.relative_request:
                if not task.relative_steps or task.relative_index != len(task.relative_steps):
                    return "Error: relative sequence has not completed."
                self._navigation_spec.cancel_goal()
                task.active = False
                task.phase = "completed"
                task.verification = "geometric_confirmed"
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return f"Task {task.task_id} completed; {reason}"
            if task.goal_type == "exploration":
                if not reason.strip():
                    return "Error: exploration completion requires a coverage or limit reason."
                try:
                    self._navigation_spec.cancel_goal()
                except Exception:
                    return "Error: could not stop navigation."
                task.active = False
                task.phase = "completed"
                task.verification = "coverage_reported"
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return f"Task {task.task_id} completed; verification={task.verification}. {reason}"
            if task.goal_type == "place" and not (task.exploration_allowed and task.source == "frontier"):
                if task.inspection:
                    return "Error: this inspection task must call inspect_arrival after arrival."
                error = self._saved_place_arrival_error(task)
                if error:
                    return error
                try:
                    self._navigation_spec.cancel_goal()
                except Exception:
                    return "Error: could not stop navigation."
                task.verification = "geometric_confirmed"
                task.active = False
                task.phase = "completed"
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return f"Task {task.task_id} completed; verification={task.verification}."
            if not reason.strip():
                return "Error: object completion requires a reason based on the latest image."
            if (
                task.observation is None
                or not task.observation_id
                or task.last_observed_image_received_monotonic is None
                or not 0 <= time.monotonic() - task.last_observed_image_received_monotonic <= 15.0
                or not isinstance(getattr(task.observation, "ts", None), (int, float))
                or not math.isfinite(task.observation.ts)
                or not -0.1 <= time.time() - task.observation.ts <= 15.0
            ):
                return "Error: success requires a fresh observation."
            try:
                self._navigation_spec.cancel_goal()
            except Exception:
                return "Error: could not stop navigation."
            task.verification = "agent_confirmed"
            task.active = False
            task.phase = "completed"
            task.last_result = {**task.last_result, "terminal_reason": reason}
            self._record_terminal(task)
            self._invalidate_callback(task.task_id)
            return f"Task {task.task_id} completed; verification={task.verification}."

    def _finish_named_observation(self, task: _Task) -> str:
        from dimos.agents.skills.site_inspection import classify_object

        with self._task_lock:
            if self._valid_task() is not task:
                return "Error: no active navigation task."
            if task.segment_active or task.phase == "assessing":
                return "Error: wait for the current motion or visual verification."
            if task.last_result.get("status") == "partial":
                return f"Error: {self._continue_observation_after_partial(task)}"
            observation_id = task.observation_id
            image, pose = task.observation, task.observation_pose
            received = task.last_observed_image_received_monotonic
            if (not observation_id or image is None or not pose
                    or task.last_result.get("observation_id") != observation_id
                    or not task.last_result.get("full_candidate_reached")
                    or not task.last_result.get("planner_confirmed_arrival")
                    or pose.get("ts") != image.ts or received is None
                    or not 0 <= time.monotonic() - received <= 15.0
                    or not -0.1 <= time.time() - image.ts <= 15.0
                    or not self._observation_pose_is_current(pose)):
                return ("Error: saving requires the fresh image and matching pose from a completed "
                        "arrival. Continue the current search if safe, or finish without saving.")
            task.phase = "assessing"
            task.moved_during_assessment = False

        try:
            status, evidence = classify_object(self._verifier_model, image, task.query)
        except Exception as exc:
            logging.getLogger(__name__).warning("Object verification failed (%s)", type(exc).__name__)
            status, evidence = "uncertain", "视觉核验服务未返回有效结果"

        with self._task_lock:
            if self._valid_task() is not task or task.observation_id != observation_id:
                return "Error: visual verification discarded because the task ended or changed."
            task.phase = "observing"
            if task.moved_during_assessment or not self._observation_pose_is_current(pose):
                return self._finish_navigation_task(task, "核验期间位姿发生变化，未保存观察点。", False)
            if status != "confirmed":
                return self._finish_navigation_task(task, f"未能确认目标，未保存观察点。依据：{evidence}", False)

            location = RobotLocation(
                name=task.observation_name,
                position=(pose["x"], pose["y"], pose["z"]),
                rotation=(0.0, 0.0, pose["yaw"]),
                metadata={"coordinate_frame": pose["frame_id"], "observation_id": observation_id,
                          "image_ts": image.ts, "evidence": evidence},
            )
            try:
                saved = self._spatial_memory.tag_location_if_absent(location)
            except Exception as exc:
                logging.getLogger(__name__).warning("Observation save RPC failed (%s)", type(exc).__name__)
                saved = False
            task.active = False
            task.phase = "completed" if saved is True else "failed"
            task.verification = "visual_confirmed"
            if saved is True:
                if not hasattr(self, "_session_tags"):
                    self._session_tags = {}
                self._session_tags[location.name] = {
                    "pos_x": pose["x"], "pos_y": pose["y"], "pos_z": pose["z"],
                    "rot_z": pose["yaw"], "coordinate_frame": pose["frame_id"],
                }
                result = f"已确认{task.query}并保存「{location.name}」。依据：{evidence}"
            else:
                result = f"已确认{task.query}。依据：{evidence}。未确认保存「{location.name}」，请检查同名地点和记忆服务。"
            task.last_result = {**task.last_result, "terminal_reason": result, "saved": saved is True}
            self._record_terminal(task)
            self._invalidate_callback(task.task_id)
            return result

    @rpc
    def fence_agent_turn(self) -> None:
        with self._task_lock:
            self._turn_fenced = True

    @rpc
    def cancel_agent_navigation(self) -> None:
        self._stop_navigation(strict=True)

    @rpc
    def prepare_agent_turn(self) -> None:
        with self._task_lock:
            self._turn_fenced = False

    def _stop_navigation(
        self, *, strict: bool = False, reason: str = "user cancelled", stop_planner: bool = False,
    ) -> str:
        with self._task_lock:
            task = self._task
            if stop_planner or (task is not None and task.active and task.segment_active):
                try:
                    cancelled = self._navigation_spec.cancel_goal()
                    if cancelled is not True:
                        raise RuntimeError("navigation cancellation was not confirmed")
                except Exception:
                    if strict:
                        raise
                    logging.getLogger(__name__).exception("Navigation cancellation was not confirmed")
                    return "Error: navigation cancellation was not confirmed."
            if task is not None and task.active:
                if task.cancel:
                    task.cancel.set()
                task.active = False
                task.segment_active = False
                task.phase = "cancelled"
                task.last_result = {**task.last_result, "terminal_reason": reason}
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return "Stopped navigation and cancelled the active task."
        return "Stopped navigation."

    @skill
    def stop_navigation(self) -> str:
        """Stop the planner, including map-click goals, and cancel the active task."""
        return self._stop_navigation(stop_planner=True)

    @skill
    def get_navigation_state(self) -> str:
        """Return the navigation state and active task budget."""
        base = super().get_navigation_state()
        with self._task_lock:
            task = self._task
            if task is None or not task.active:
                return base
            return f"{base}; task_id={task.task_id}, steps={task.steps}/{self._step_budget(task)}, deadline_in={max(0.0, task.deadline - time.monotonic()):.1f}s, segment_active={task.segment_active}"

    def _on_odom(self, odom: PoseStamped) -> None:
        with self._task_lock:
            task = self._task
            if task is not None and task.active and task.phase == "assessing" and task.observation_pose:
                pose = task.observation_pose
                yaw = odom.orientation.to_euler().z
                if (not all(math.isfinite(v) for v in (odom.position.x, odom.position.y, yaw))
                        or odom.frame_id != pose["frame_id"] or math.hypot(odom.position.x - pose["x"], odom.position.y - pose["y"]) > 0.1
                        or abs(math.atan2(math.sin(yaw - pose["yaw"]), math.cos(yaw - pose["yaw"]))) > 0.1):
                    task.moved_during_assessment = True
            if (
                task is not None
                and task.active
                and task.segment_active
                and odom.frame_id == self._goal_frame_id
                and odom.ts > task.last_motion_ts
                and all(math.isfinite(v) for v in (odom.position.x, odom.position.y))
            ):
                xy = (odom.position.x, odom.position.y)
                task.travelled_distance += math.hypot(
                    xy[0] - task.last_motion_xy[0], xy[1] - task.last_motion_xy[1]
                )
                task.last_motion_xy, task.last_motion_ts = xy, odom.ts
            super()._on_odom(odom)

    def _on_color_image(self, image: Image) -> None:
        self._latest_image = image
        self._latest_image_received_monotonic = time.monotonic()

    @rpc
    def start(self) -> None:
        self._latest_image_received_monotonic: float | None = None
        super().start()
        self.tf.start()
        self._disposables.add(Disposable(self.human_input.subscribe(self._on_human_input)))

    @rpc
    def stop(self) -> None:
        self.stop_navigation()
        super().stop()


nx_closed_loop_navigation_skill = NXClosedLoopNavigationSkillContainer.blueprint

__all__ = ["NXClosedLoopNavigationSkillContainer", "nx_closed_loop_navigation_skill"]
