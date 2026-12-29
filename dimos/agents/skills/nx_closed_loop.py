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

from collections import Counter, OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Protocol
import uuid

from langchain_core.messages import HumanMessage
from reactivex.disposable import Disposable

from dimos.agents.agent import AgentSpec
from dimos.agents.annotation import skill
from dimos.agents.nx_trace import trace
from dimos.agents.skills import drawer_patrol
from dimos.agents.skills.navigation import NavigationSkillContainer
from dimos.agents.skills.nx_context_commands import (
    borrowed_patrol,
    command,
    context_action,
    is_live_view_request,
    is_search_request,
    recall_facts,
    requested_revisit_object,
    search_subject,
    view_subject,
)
from dimos.core.core import rpc
from dimos.core.module import SkillInfo
from dimos.core.stream import In
from dimos.msgs.geometry_msgs import PoseStamped, Quaternion, Vector3
from dimos.msgs.geometry_msgs.Vector3 import make_vector3
from dimos.msgs.sensor_msgs import Image
from dimos.navigation.base import NavigationState
from dimos.navigation.nx_visual_goal import MAX_PROJECTION_AGE_S, stationary_view_limit
from dimos.spec.utils import Spec
from dimos.types.robot_location import RobotLocation
from dimos.types.spatial_snapshot import MemoryRecord, MemorySnapshot


class NXAgentSpec(AgentSpec, Protocol):
    def invalidate_navigation(self, task_id: str) -> None: ...


class SpatialMemorySpec(Spec, Protocol):
    def get_visualization_snapshot(self) -> MemorySnapshot: ...
    def query_by_text(self, text: str, limit: int = 5) -> list[dict[str, Any]]: ...
    def search_visualization(self, query: str) -> list[MemoryRecord]: ...
    def query_tagged_location(self, query: str) -> RobotLocation | None: ...
    def tag_location_if_absent(
        self, robot_location: RobotLocation, expected_scope: str | None = None
    ) -> bool: ...
    def exact_observation(self, name: str, scope: str) -> RobotLocation | None: ...
    def save_reviewed_observation(self, location: RobotLocation, scope: str) -> str: ...
    def get_task_memory_scope(self) -> str: ...
    def record_task_event(
        self, owner: str, event: dict[str, Any], expected_scope: str | None = None
    ) -> bool: ...
    def recent_task_events(self, owner: str, limit: int = 12) -> list[dict[str, Any]]: ...


class VisualGoalSpec(Spec, Protocol):
    def semantic_areas(self, context: dict[str, Any]) -> dict[str, Any]: ...
    def frontier_candidates(self, x: float, y: float, pit_patrol: bool = False,
                            excluded: list[list[float]] | None = None,
                            semantic: dict[str, Any] | None = None) -> dict[str, Any]: ...
    def locate_visual_goal(
        self,
        observation_id: str,
        u: float,
        v: float,
        image_ts: float,
        image_width: int,
        image_height: int,
        capture_pose: dict[str, Any],
        search_views: bool = False,
        front_view: bool = False,
    ) -> dict[str, Any]: ...


class NavigationSpec(Spec, Protocol):
    def set_goal(
        self, goal: PoseStamped, known_free_only: bool = False,
        forbidden_boundary: Any = None, footprint_radius_m: float | None = None,
        stop_on_blocked: bool = False,
    ) -> bool: ...
    def get_blocked_reason(self) -> str: ...
    def set_direct_goal(self, goal: PoseStamped) -> bool: ...
    def get_direct_goal_result(self) -> str: ...
    def get_state(self) -> NavigationState: ...
    def is_goal_reached(self) -> bool: ...
    def cancel_goal(self) -> bool: ...


_tool_generation: ContextVar[int | None] = ContextVar("nx_tool_generation", default=None)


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
    finished: threading.Event = field(default_factory=threading.Event)
    observe_calls: int = 0
    last_observed_image_received_monotonic: float | None = None
    phase: str = "observing"
    goal_type: str = "object"
    observation_id: str | None = None
    observation: Any = None
    observation_pose: dict[str, Any] | None = None
    observation_name: str = ""
    semantic_hints: list[str] = field(default_factory=list)
    described_id: str | None = None
    describing: bool = False
    moved_during_description: bool = False
    view_requirement: str = ""
    unsupported_image_points: set[tuple[float, float]] = field(default_factory=set)
    depth_refreshed: bool = False
    depth_refresh_frame: str | None = None
    live_search: bool = False
    find_only: bool = False
    sighting_recaptures: int = 0
    point_errors: int = 0
    scan_count: int = 0
    scan_stamp: float = 0.0
    scan_after: float = 0.0
    sighting_stops: int = 0
    reviewed_frame: str | None = None
    visible_frame: str | None = None
    uncertain_frame: str | None = None
    view_failure: str = ""
    survey: dict[str, Any] | None = None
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
    reached_views: list[_Candidate] = field(default_factory=list)
    stop_on_failure: bool = False
    stop_on_localization_failure: bool = False
    exploration_allowed: bool = False
    recoveries: int = 0
    visual_target: tuple[float, float, float] | None = None
    visual_anchor: tuple[float, float] | None = None
    visual_binding: tuple[str, str] | None = None
    visual_radius_m: float | None = None
    verifying_arrival: bool = False
    scene_id: str = "session"
    session_id: str = ""
    input_generation: int = 0
    context_owner: str = ""
    context_scene: str = ""
    context_action: str = ""
    remembered_arrival: bool = False
    stationary_view: bool = False
    id_corrections: int = 0
    observed_at: float | None = None
    evidence: str = ""
    ledger_written: bool = False
    inspection: bool = False
    inspection_question: str = ""
    inspection_attempted: bool = False
    patrol: list[tuple[str, str]] = field(default_factory=list)
    patrol_index: int = 0
    patrol_questions: list[str] = field(default_factory=list)
    patrol_reports: list[str] = field(default_factory=list)
    patrol_return_home: bool = False
    patrol_template: tuple[list[str], list[str], str] | None = None
    patrol_offset: int = 0
    pit_patrol: bool = False
    pit_recorded: bool = False
    moved_during_assessment: bool = False
    pit_mission_segment: str | None = None
    perimeter_route: list[tuple[float, float]] = field(default_factory=list)
    perimeter_index: int = 0
    drawer_lap: drawer_patrol.DrawerLap | None = None
    perimeter_forbidden: list[tuple[float, float]] = field(default_factory=list)
    perimeter_radius_m: float | None = None
    relative_request: bool = False
    relative_steps: list[tuple[float, float]] = field(default_factory=list)
    relative_index: int = 0

    def visual_only(self) -> bool:
        return self.visual_binding is not None or bool(
            self.context_scene and self.goal_type == "object" and self.view_requirement
            and not self.exploration_allowed and not (self.inspection or self.patrol or self.pit_patrol)
        )

    def patrol_progress(self) -> dict[str, int | bool]:
        """Count reports for the original route, including any pre-interruption reports."""
        if not self.patrol_template:
            return {}
        return {
            "patrol_completed": len(self.patrol_reports),
            "patrol_total": len(self.patrol_template[0]),
            "patrol_return_home": self.patrol_return_home,
        }

    def visited_view(self, candidate: _Candidate) -> bool:
        """A new memory search can assign another ID to the same observation pose."""
        if self.find_only and candidate.source == "visual_memory" and self.redundant_view(candidate, self.reached_views):
            return True
        return any(
            candidate.frame_id == old.frame_id
            and math.hypot(candidate.x - old.x, candidate.y - old.y) <= 0.10
            and abs(math.remainder(candidate.yaw - old.yaw, math.tau)) <= 0.10
            for old in self.reached_views
        )

    @staticmethod
    def redundant_view(candidate: _Candidate, views: list[_Candidate]) -> bool:
        """Keep at most two distinct directions per local group of historical poses."""
        nearby = [old for old in views if old.source == "visual_memory"
                  and old.frame_id == candidate.frame_id
                  and math.hypot(candidate.x - old.x, candidate.y - old.y) < 0.35]
        return len(nearby) >= 2 or any(
            abs(math.remainder(candidate.yaw - old.yaw, math.tau)) < math.radians(45) for old in nearby
        )

    def confirmed_arrival(self) -> bool:
        """A nearby idle pose or a partial segment is not a planner acknowledgement."""
        return (
            self.last_result.get("status") == "arrived"
            and self.last_result.get("full_candidate_reached") is True
            and self.last_result.get("planner_confirmed_arrival") is True
        )

    def evidence_flags(self) -> dict[str, bool]:
        """Use the same facts for the operator, trace and scene journal."""
        return {
            "arrived": self.phase != "cancelled" and (
                self.confirmed_arrival() or self.remembered_arrival or self.pit_recorded
                or (self.drawer_lap is not None and self.perimeter_index == len(self.perimeter_route)
                    and 4 in self.drawer_lap.readings)
            ),
            "observed": self.observed_at is not None,
            "saved": self.pit_recorded or self.last_result.get("saved") is True,
        }

    def fresh_observation(self) -> bool:
        stamp = getattr(self.observation, "ts", None)
        received = self.last_observed_image_received_monotonic
        return (
            bool(self.observation_id)
            and isinstance(stamp, (int, float))
            and math.isfinite(stamp)
            and -0.1 <= time.time() - stamp <= 15.0
            and received is not None
            and 0 <= time.monotonic() - received <= 15.0
        )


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


def _matches_station_list(text: str, names: list[str], home: str) -> bool:
    """Check compact ordered station lists in full, not just a subsequence."""
    request = command(text)
    prefix = re.match(
        r"^(?:(?:现在|先|自主|自动)\s*)?(?:(?:依次|按顺序)\s*(?:去|前往)?\s*)?"
        r"(?:巡检|巡视|检查)\s*", request,
    )
    if not prefix:
        return True
    body = request[prefix.end():]
    destination = re.search(
        r"(?:[，,；;。]\s*(?:最后|然后|再)?|最后|然后|再)\s*(?:返回|回到|回)\s*"
        r"(?:「([^「」]+)」|([^，,；;。！!\n]+))(?=[，,；;。！!\n]|$)", body,
    )
    if destination:
        if (destination.group(1) or destination.group(2)).strip() != home.casefold():
            return False
        body = body[:destination.start()]
    def station(name: str) -> str:
        exact = re.escape(name.casefold())
        return rf"(?:「{exact}」|{exact})"

    clauses = re.split(r"[，,；;]\s*(?:巡检|巡视)", body)
    if len(clauses) > 1:
        return len(clauses) == len(names) and all(
            re.fullmatch(station(name) + r"(?:[，,]?\s*(?:检查|看看|确认|查看|判断).+)?", clause.strip())
            for name, clause in zip(names, clauses, strict=True)
        )
    # Commas may separate stations as well as instructions. Only remove a
    # question/report suffix when the next clause is explicitly an instruction.
    stations = re.split(
        r"[，,。；;]\s*(?:并且?|然后|分别)?(?:看看|检查|确认|判断|查看|汇报|报告|告诉我|每站|每一站)",
        body, maxsplit=1,
    )[0].strip()
    pattern = r"\s*(?:[、，,；;]|和|及|与|然后|接着)\s*".join(
        station(name) for name in names
    )
    return re.fullmatch(pattern, stations) is not None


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
    _context_skills = {"recall_task_history", "remember_current_observation", "repeat_previous_patrol"}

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
        context_memory_enabled: bool = False,
        semantic_exploration: bool = False,
        area_directory: str | None = None,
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
        self._scan_lock = threading.Lock()
        self._live_search_enabled = os.getenv("DIMOS_NX_LIVE_SEARCH", "1") == "1"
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
        self._context_memory_enabled = context_memory_enabled
        self._area_memory = None
        if semantic_exploration:
            from dimos.perception.nx_semantic_memory import AreaMemory

            try:
                self._area_memory = AreaMemory(area_directory)
            except (OSError, ValueError, KeyError, TypeError):
                logging.getLogger(__name__).warning("Invalid area memory. Using geometric exploration.")
        self._context_owner = ""
        self._context_scene = ""
        self._context_action = "read"
        self._context_target = ""
        self._context_saved_pose: dict[str, Any] | None = None
        self._context_stop_required = False
        self._context_recent: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
        self._rememberable_task: _Task | None = None

    @rpc
    def get_skills(self) -> list[SkillInfo]:
        skills = super().get_skills()
        if getattr(self, "_area_memory", None) is None:
            skills = [s for s in skills if s.func_name != "query_semantic_map"]
        if not getattr(self, "_context_memory_enabled", False):
            return [skill for skill in skills if skill.func_name not in self._context_skills]
        return skills

    @rpc
    def invoke_context_skill(
        self, generation: int, name: str, args: list[Any], kwargs: dict[str, Any],
    ) -> Any:
        """Carry the originating turn across the RPC and reject stale tool invocations."""
        method = getattr(self, name, None)
        if not self._context_memory_enabled or not getattr(method, "__skill__", False):
            return "Error: invalid NX context skill."
        with self._task_lock:
            if self._turn_fenced or generation != self._human_input_count:
                return "Error: navigation turn was cancelled or superseded."
        token = _tool_generation.set(generation)
        try:
            result = method(*args, **kwargs)
            if (name == "start_pit_perimeter" and isinstance(result, str)
                    and "木质抽屉柜" in self._last_human_input):
                # A rejected lap is final. Never let the model substitute a tag or a separate move.
                if self._last_human_input.strip() != drawer_patrol.COMMAND:
                    result = f"巡检指令与配置不匹配。核对场景及已验收的观察点后，请使用“{drawer_patrol.COMMAND}”。"
                return self._terminal_payload(result.removeprefix("Error: surveyed perimeter unavailable: "), "failed")
            if name == "tag_location" and self._context_action == "tag" and isinstance(result, str):
                # Tagging is a complete standalone operation. No navigation task exists.
                return self._terminal_payload(result, "completed" if result.startswith("Tagged '") else "failed")
            # Some legacy methods return plain text even after recording a terminal failure.
            if isinstance(result, str):
                with self._task_lock:
                    task = self._task
                    if (task is not None and task.input_generation == generation
                            and self._context_turn_current() and not task.active
                            and task.phase == "failed" and name != "stop_navigation"):
                        reason = task.last_result.get("terminal_reason") or task.last_result.get("reason")
                        return self._terminal_payload(
                            f"任务「{task.query}」未完成。{reason or result}", "failed"
                        )
            if isinstance(result, str) and result.startswith((
                "当前指令没有明确授权", "当前指令未授权", "请说明要去哪个已保存的地点",
                "请指定要返回的已保存地点", "请说明要靠近哪个目标",
            )):
                return self._terminal_payload(result, "failed")
            return result
        finally:
            _tool_generation.reset(token)

    def _context_turn_current(self) -> bool:
        generation = _tool_generation.get()
        return not self._turn_fenced and (generation is None or generation == self._human_input_count)

    def _step_budget(self, task: _Task) -> int:
        return self._pit_patrol_max_steps if task.pit_patrol else self._max_steps

    def _valid_task(self) -> _Task | None:
        with self._task_lock:
            task = self._task
            if (task is None or not task.active or time.monotonic() >= task.deadline
                    or not self._context_turn_current() or task.input_generation != self._human_input_count
                    or (task.context_scene and task.context_scene != self._context_scene)):
                return None
            return task

    def _new_task(self, query: str, *, pit_patrol: bool = False) -> _Task | None:
        with self._task_lock:
            if not self._context_turn_current() or self._last_started_input_count == self._human_input_count:
                return None
            if self._last_human_input.strip() == drawer_patrol.COMMAND and not pit_patrol:
                return None
            previous = self._task
            if getattr(self, "_context_stop_required", False):
                return None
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
            if getattr(self, "_context_memory_enabled", False):
                task.context_owner = self._context_owner
                task.context_scene = self._context_scene
                task.context_action = self._context_action
                trace("task_start", task.context_owner, task.input_generation,
                      task_id=task.task_id, goal=query, action=task.context_action)
                self._rememberable_task = None
            self._task = task
            self._candidates = {}
            threading.Thread(target=self._expire_task, args=(task,), daemon=True).start()
            return task

    def _record_terminal(self, task: _Task) -> None:
        """Append one terminal record scoped to the selected scene and process session."""
        task.finished.set()
        if task.ledger_written:
            return
        memory = getattr(self, "_area_memory", None)
        pose = task.observation_pose
        if (memory is not None and self._task is task and task.phase == "completed"
                and not self._turn_fenced and task.input_generation == self._human_input_count
                and pose and task.fresh_observation() and task.observed_at == pose["ts"]
                and task.evidence.startswith("visual_verifier:") and self._scene_current(task.context_scene)):
            # Only retain the verified subject, never the original instruction or private report.
            subject = "基坑" if task.pit_patrol else search_subject(self._last_human_input)
            if ((task.pit_patrol or subject.casefold() == task.query.casefold())
                    and re.fullmatch(r"[\w -]{1,20}", subject)):
                try:
                    memory.record(pose, {"left": [], "center": [], "right": []}, verified=subject)
                except (OSError, ValueError):
                    logging.getLogger(__name__).warning("Verified area observation was not persisted")
        if task.context_scene:
            # Sidecar and legacy navigation ledgers each get one terminal attempt.
            trace("task_end", task.context_owner, task.input_generation, task_id=task.task_id,
                  phase=task.phase, goal=task.query, result=task.last_result,
                  **task.evidence_flags(), **task.patrol_progress(),
                  save_requested=bool(task.observation_name), steps=task.steps,
                  verification=task.verification, elapsed_ms=round((time.monotonic() - task.started) * 1000))
            task.ledger_written = True
            self._record_context_event(task)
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
        if task.drawer_lap:
            record["drawer_report"] = task.drawer_lap.report(task.perimeter_index == len(task.perimeter_route))[1]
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

    def _scene_current(self, expected: str) -> bool:
        if not expected:
            return True  # Legacy tasks do not use the scene journal.
        try:
            return self._spatial_memory.get_task_memory_scope() == expected
        except Exception:
            return False

    def _scene_snapshot(self, expected: str) -> MemorySnapshot:
        snapshot = self._spatial_memory.get_visualization_snapshot()
        if not self._scene_current(expected):
            raise ValueError("scene changed or unavailable")
        return snapshot

    def _record_context_event(self, task: _Task) -> None:
        if not task.context_owner or task.context_scene != self._context_scene:
            return
        if task.input_generation != self._human_input_count:
            return
        if self._turn_fenced and task.phase == "completed":
            return
        if not self._scene_current(task.context_scene):
            trace("memory_write", task.context_owner, task.input_generation, task_id=task.task_id,
                  confirmed=False, reason="scene_changed_or_unavailable")
            return
        result = task.last_result
        flags = task.evidence_flags()
        observed = flags["observed"]
        pose = task.observation_pose
        saved = flags["saved"]
        event: dict[str, Any] = {
            "task_id": task.task_id,
            "phase": task.phase,
            "kind": ("drawer_patrol" if task.drawer_lap else "patrol" if task.patrol else "pit_patrol" if task.pit_patrol else
                     "inspection" if task.inspection else task.goal_type),
            **flags,
            "runtime_id": task.session_id,
            "recorded_at": time.time(),
        }
        if task.goal_type == "object":
            event["object"] = task.query[:256]
        if task.drawer_lap:
            event["object"] = "木质抽屉柜"
            event["location"] = drawer_patrol.SAVED
        elif task.pit_patrol and observed:
            event["object"] = "基坑"
        if task.goal_type == "place" and not task.drawer_lap:
            event["location"] = task.query[:256]
        if task.observation_name and saved:
            event["location"] = task.observation_name[:256]
        if observed and task.stationary_view:
            event["stationary_view"] = True
        if observed:
            event["observed_at"] = task.observed_at
            event["evidence"] = task.evidence[:1200]
            if pose is not None and all(math.isfinite(pose[key]) for key in ("x", "y", "z", "yaw", "ts")):
                event["observation_pose"] = dict(pose)
        if reason := result.get("terminal_reason") or result.get("reason"):
            event["result"] = str(reason)[:1200]
        if task.patrol_template:
            places, questions, home = task.patrol_template
            event["patrol"] = {
                "places": list(places),
                "questions": list(questions),
                "index": min(len(places), task.patrol_offset + task.patrol_index),
                "return_home": home,
                "reports": [report[:1200] for report in task.patrol_reports],
            }
        key = task.context_scene, task.context_owner
        self._context_recent[key] = [event, *self._context_recent.get(key, [])][:12]
        self._context_recent.move_to_end(key)
        if len(self._context_recent) > 32:
            self._context_recent.popitem(last=False)
        try:
            written = self._spatial_memory.record_task_event(
                task.context_owner, event, expected_scope=task.context_scene
            )
            trace("memory_write", task.context_owner, task.input_generation, task_id=task.task_id,
                  confirmed=bool(written), saved=saved, observed=observed, location=event.get("location"))
            if not written:
                logging.getLogger(__name__).warning("Scene task evidence was not confirmed persisted")
        except Exception:
            trace("memory_write", task.context_owner, task.input_generation, task_id=task.task_id,
                  confirmed=False, error=True)
            logging.getLogger(__name__).warning("Could not persist scene task evidence")

    def _context_events(self) -> list[dict[str, Any]]:
        if not self._context_owner:
            return []
        cached = self._context_recent.get((self._context_scene, self._context_owner), [])
        try:
            stored = self._spatial_memory.recent_task_events(self._context_owner)
            trace("memory_read", self._context_owner, self._human_input_count,
                  stored=len(stored), cached=len(cached))
        except Exception:
            trace("memory_read", self._context_owner, self._human_input_count, error=True)
            stored = []
        if not self._scene_current(self._context_scene):
            return []
        events = {event["task_id"]: event for event in [*stored, *cached]}
        return sorted(events.values(), key=lambda event: event["recorded_at"], reverse=True)[:12]

    @rpc
    def begin_context_turn(self, text: str, generation: int, owner: str | None) -> dict[str, Any]:
        """Install the raw request after stopping the preceding task and scope historical facts."""
        with self._task_lock:
            if not self._context_memory_enabled or generation <= self._human_input_count:
                return {"ok": False, "facts": {}, "error": "Navigation context turn is disabled or stale."}
            self._turn_fenced = True
            try:
                self._stop_navigation(
                    strict=True, reason="superseded by a new user request",
                    invalidate_callback=False,
                )
                scene = self._spatial_memory.get_task_memory_scope()
                if not scene:
                    raise ValueError("missing task memory scope")
            except Exception:
                return {"ok": False, "facts": {}, "error": (
                    "无法确认前一轮运动已停止或场景可用，当前指令未执行。"
                )}
            owner = owner if owner and re.fullmatch(r"[0-9a-f]{64}", owner) else ""
            if (scene, owner) != (self._context_scene, self._context_owner):
                self._rememberable_task = None
            if scene != self._context_scene:
                self._session_tags.clear()
            self._context_scene, self._context_owner = scene, owner
            self._last_human_input = text
            self._human_input_count = generation
            self._context_action = context_action(text)
            self._turn_fenced = False
            self._context_target = ""
            self._context_saved_pose = None
            if command(text) == drawer_patrol.REVIEW:
                self._context_action = "remember"
            if self._context_action == "remember" and f"「{drawer_patrol.SAVED}」" in text:
                return {"ok": True, "require_observation_save": True,
                        "facts": {"scene": scene, "requested_action": "remember"}}
            if command(text) == "开始移动":
                return {"ok": False, "error": "未启动导航。请在同一条指令中写明动作和目标，例如「重新寻找扫把」。"}
            if self._context_action == "direct" and (is_search_request(text) or view_subject(text)):
                self._rememberable_task = None
                # The previous result remains in the ledger, not on the new task panel.
                if self._task is not None and not self._task.active:
                    self._task = None
                return {"ok": True, "require_search": True,
                        "facts": {"scene": scene, "requested_action": "fresh_search"}}
            events = self._context_events()
            focus = self._object_focus(events)
            if self._context_action in ("read", "blocked") and is_live_view_request(text):
                reference = bool(re.search(r"它|这个目标|那个目标", text))
                if reference and not focus:
                    return {"ok": False, "facts": {"scene": scene},
                            "error": "请说明要在当前画面中确认哪个物体。"}
                # Only carry the object name, never the previous visual description.
                question = f"目标「{focus}」。{text}" if reference else text
                return {"ok": True, "view_question": question,
                        "facts": {"scene": scene, "requested_action": "live_view"}}
            saved = self._saved_observation_focus(events, focus)
            self._context_saved_pose = saved.get("observation_pose") if saved else None
            saved_name = saved["location"] if saved else ""
            facts: dict[str, Any] = {"scene": scene}
            named_object = requested_revisit_object(text) if self._context_action == "revisit" else ""
            self._context_target = ""
            if self._context_action == "approach" and focus != "基坑":
                self._context_target = focus
            if self._context_action == "revisit" and (not named_object or named_object == focus.casefold()):
                self._context_target = saved_name
            if self._context_action == "home":
                try:
                    rows = self._scene_snapshot(self._context_scene).get("locations", [])
                    self._context_target = self._unique_home_name(rows)
                except Exception:
                    logging.getLogger(__name__).warning("Could not read saved home aliases")
            if self._context_action in ("approach", "revisit", "home", "remember", "patrol"):
                facts["requested_action"] = self._context_action
            if self._context_target:
                facts["resolved_target"] = self._context_target
            if events:
                facts["last_task"] = recall_facts(events[0])
            if focus:
                facts["focus_object"] = focus
            if saved_name:
                facts["saved_observation_place"] = saved_name
            return {"ok": True, "facts": facts}

    @rpc
    def fail_unfinished_search(self, generation: int) -> bool:
        """Release only this turn's abandoned, stationary search. Never stop a newer task."""
        with self._task_lock:
            task = self._valid_task()
            if (task is None or not task.context_scene or task.input_generation != generation
                    or task.segment_active or task.phase == "assessing"
                    or task.context_action != "direct"
                    or not (is_search_request(self._last_human_input) or view_subject(self._last_human_input))):
                return False
            self._close_without_motion(task, "Agent 未完成本轮搜索，缺少执行结果。")
            return True

    @staticmethod
    def _object_focus(events: list[dict[str, Any]]) -> str:
        event = next((event for event in events if event.get("object")), {})
        if event.get("observed") and (
            event["phase"] == "completed" or event.get("evidence", "").startswith("visual_verifier:")
        ):
            return event["object"]
        return ""

    @staticmethod
    def _saved_observation_focus(events: list[dict[str, Any]], focus: str) -> dict[str, Any] | None:
        # A new sighting can be at a different location, even for the same object name.
        event = next((e for e in events if e.get("object")), None)
        if (focus and event and event["object"] == focus and event.get("location")
                and event.get("saved") and event.get("kind") != "pit_patrol"
                and event.get("observed") and event["phase"] == "completed"
                and (event.get("arrived") or event.get("stationary_view") is True)):
            return event
        return None

    @skill
    def recall_task_history(self, query: str = "") -> str:
        """Recall historical evidence in this scene. Pass an exact object or place name, or leave blank."""
        with self._task_lock:
            if not getattr(self, "_context_memory_enabled", False) or not self._context_turn_current():
                return "当前会话的任务记忆不可用。"
            if self._context_action == "direct" and (
                is_search_request(self._last_human_input) or view_subject(self._last_human_input)
            ):
                return "本轮需要重新寻找，请使用本轮相机画面核验目标。历史任务结果不可用。"
            key = query.strip().casefold()
            events = self._context_events()
            matches = [
                recall_facts(event, include_details=True) for event in events if not key or key in (
                    event.get("object", "").casefold(), event.get("location", "").casefold(),
                    *(place.casefold() for place in event.get("patrol", {}).get("places", [])),
                )
            ][:4]
            return json.dumps(matches, ensure_ascii=False) if matches else "当前会话没有匹配的历史记录。"

    def _expire_task(self, task: _Task) -> None:
        # A finished task can hold a large RGB frame. Release the timer's reference now,
        # rather than retaining every frame until its original (possibly hour-long) deadline.
        if task.finished.wait(max(0.0, task.deadline - time.monotonic())):
            return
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
                if not self._try_stop_planner():
                    task.last_result.update(stop_confirmed=False, reason="任务超时且停止未获确认，请现场接管。")
                task.segment_active = False
            self._record_terminal(task)
            self._send_agent_message(f"Task {task.task_id} terminal: {task.last_result['reason']}", None)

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
            owner = getattr(self, "_context_owner", "")
            return self.get_private_navigation_snapshot(owner)

    @rpc
    def get_private_navigation_snapshot(self, owner: str) -> dict[str, Any]:
        """Return the command center state for the authenticated task owner."""
        with self._task_lock:
            task = self._task
            if task is None or (getattr(self, "_context_memory_enabled", False) and (
                not owner or task.context_owner != owner or task.context_scene != self._context_scene
            )):
                return {"task_id": None, "phase": "idle", "active": False}
            return {
                "task_id": task.task_id,
                "goal": task.query,
                "patrol_places": [name for name, _ in task.patrol],
                "patrol_index": task.patrol_index,
                "patrol_reports": list(task.patrol_reports),
                **task.patrol_progress(),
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
                **task.evidence_flags(),
                "save_requested": bool(task.observation_name),
                "observation_id": task.observation_id,
                "attempts": list(task.attempts),
            }

    def _context_goal_error(self, goal: str, goal_type: str, *, pit_patrol: bool = False) -> str | None:
        if not getattr(self, "_context_memory_enabled", False):
            return None
        if not self._context_turn_current() or self._context_stop_required:
            return "Error: navigation turn or planner stop is unconfirmed."
        if self._context_action == "approach":
            if self._context_target and goal_type == "object" and goal == self._context_target:
                return None
            return "请说明要靠近哪个目标。当前会话没有可用于这个请求的唯一目标。"
        if self._context_action in ("revisit", "home"):
            if self._context_target and goal_type == "place" and goal == self._context_target:
                try:
                    rows = self._scene_snapshot(self._context_scene).get("locations", [])
                    if self._exact_context_place_matches(self._context_action, goal, rows):
                        return None
                except Exception:
                    logging.getLogger(__name__).warning("Could not recheck the saved place")
            if self._context_action == "home":
                return "请指定要返回的已保存地点。当前场景无法唯一确认家的地点。"
            return "请说明要去哪个已保存的地点。"
        if self._context_action != "direct":
            return "当前指令没有明确授权这次移动，请说明要执行的动作和目标。"
        if subject := view_subject(self._last_human_input):
            if pit_patrol or goal_type != "object" or goal.casefold() != subject:
                return f"Error: use only the named object {subject!r} with goal_type=object."
        if not pit_patrol and is_search_request(self._last_human_input):
            subject = search_subject(self._last_human_input)
            if goal_type != "object" or not subject or goal.casefold() != subject:
                return ("Error: use start_navigation_task with goal_type=object and the exact "
                        f"search subject {subject!r}, excluding instructions and the save label.")
        if not pit_patrol and not _is_relative_request(self._last_human_input) and (
            goal.casefold() not in self._last_human_input.casefold()
        ):
            return "请使用本轮明确指定的目标或地点原文。"
        return None

    @staticmethod
    def _unique_home_name(locations: list[dict[str, Any]]) -> str:
        names = [row.get("name") for row in locations if isinstance(row, dict)]
        aliases = [name for name in names if isinstance(name, str) and name.casefold() in ("home", "家")]
        return aliases[0] if len(aliases) == 1 else ""

    def _exact_context_place_matches(self, action: str, name: str, locations: list[dict[str, Any]]) -> bool:
        if action == "home":
            return self._unique_home_name(locations) == name
        if action == "revisit":
            return self._remembered_place_matches(name, locations)
        return True

    def _saved_candidate_is_current(self, task: _Task, candidate: _Candidate) -> bool:
        if candidate.source != "saved_location":
            return False
        try:
            rows = self._scene_snapshot(task.context_scene).get("locations", [])
            matches = [row for row in rows if isinstance(row, dict) and row.get("name") == task.query]
            if len(matches) != 1 or not self._exact_context_place_matches(task.context_action, task.query, rows):
                return False
            metadata = self._exact_tag_metadata(task.query, matches[0], prefer_session=False)
            return metadata["coordinate_frame"] == candidate.frame_id and (
                float(metadata["pos_x"]), float(metadata["pos_y"]),
                float(metadata["pos_z"]), float(metadata["rot_z"]),
            ) == (candidate.x, candidate.y, candidate.z, candidate.yaw)
        except Exception:
            return False

    def _remembered_place_matches(self, name: str, locations: list[dict[str, Any]]) -> bool:
        pose = self._context_saved_pose
        matches = [row for row in locations if isinstance(row, dict) and row.get("name") == name]
        if pose is None or len(matches) != 1:
            return False
        current = self._exact_tag_metadata(name, matches[0], prefer_session=False)
        try:
            return (
                current["coordinate_frame"] == pose["frame_id"]
                and math.hypot(float(current["pos_x"]) - pose["x"], float(current["pos_y"]) - pose["y"]) <= 0.1
            )
        except (TypeError, ValueError):
            return False

    def _freeze_observation(self, task: _Task, image: Image) -> str:
        task.observation_id = uuid.uuid4().hex
        task.observation = image
        task.observation_pose = None
        task.unsupported_image_points.clear()
        task.view_failure = ""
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
            if context_error := self._context_goal_error(goal.strip(), goal_type, pit_patrol=pit_patrol):
                return context_error
            if getattr(self, "_context_memory_enabled", False) and (
                (self._context_action in ("approach", "revisit", "home")
                 or is_search_request(text) or view_subject(text))
                and (inspection or question)
            ):
                return "请明确说明要执行的巡检及其问题。"
            if _is_saved_places_request(text):
                return "Error: use list_saved_places for this request."
            if not pit_patrol and _is_ordered_patrol_request(text):
                return "Error: use start_patrol to keep the requested inspection order."
            observation_name = _requested_observation_name(self._last_human_input)
            if observation_name and not pit_patrol and (
                goal_type != "object" or goal.strip().casefold() not in text
            ):
                return "Error: use the requested object's exact description and goal_type=object."
            if observation_name == drawer_patrol.SAVED and goal.strip() != "木质抽屉柜":
                return self._terminal_payload("木质抽屉柜观察点只能保存木质抽屉柜的正面验收结果。", "failed")
            if inspection and question and question.casefold() not in text:
                return ("Error: inspection_question must be an exact contiguous excerpt of "
                        "the user request; correct the arguments.")
            task = self._new_task(goal.strip(), pit_patrol=pit_patrol)
            if task is None:
                return "Error: a navigation task has already started for the current user request."
            task.goal_type = goal_type
            stop_suffix = r"[，,]?\s*(?:就|则|请)?(?:停止|停下)"
            task.stop_on_localization_failure = bool(re.search(r"定位(?:或导航)?失败" + stop_suffix, text))
            task.stop_on_failure = task.stop_on_localization_failure or bool(
                re.search(r"(?:路径受阻|导航失败)" + stop_suffix, text)
            )
            if goal_type == "object" and not pit_patrol:
                task.observation_name = observation_name
                if re.search(r"正面|巡检观察|看清.{0,16}(?:结构|把手|部件)|开合状态", text):
                    task.view_requirement = self._last_human_input[:500]
                elif task.query == "木质抽屉柜" and (view_subject(text) == task.query
                                                  or observation_name == drawer_patrol.SAVED):
                    task.view_requirement = drawer_patrol.FRONT_VIEW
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
            direct_search = task.context_action == "direct" and is_search_request(text)
            task.exploration_allowed = (
                bool(direct_search) or any(word in text for word in positive)
            ) and not any(word in text for word in negative)
            if task.view_requirement and not direct_search and "探索" not in text:
                # "寻找一个观察位置" does not authorize exploring unknown space.
                task.exploration_allowed = False
            task.live_search = bool(
                getattr(self, "_live_search_enabled", False) and task.context_scene
                and direct_search and task.exploration_allowed and task.goal_type == "object"
                and not (task.pit_patrol or task.patrol or task.inspection or task.relative_request)
            )
            task.find_only = bool(
                task.live_search and not task.observation_name and not task.view_requirement
                and not re.search(r"靠近|接近|走到|移动|前往|到达|保存|巡检|绕行|观察点", task.query)
                and re.fullmatch(
                    r"(?:自主|自动)?(?:寻找|搜寻|搜索|查找|找)" + re.escape(task.query.casefold()),
                    command(self._last_human_input),
                )
            )
        image = self._wait_for_post_result_image(task.started, task.finished)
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
            if task.find_only:
                task.phase = "assessing"
                task.moved_during_assessment = False
        if task.find_only:
            terminal = self._review_stationary_sighting(task, image)
            if terminal is not None:
                return terminal
            with self._task_lock:
                if self._valid_task() is not task or task.phase != "observing":
                    return "Error: search cancelled or superseded."
                image, observation_id = task.observation, task.observation_id
        return {
            "__dimos_tool_image__": True,
            "text": f"Task {task.task_id}, observation_id={observation_id}. No memory search or motion. Select a solid target with [u,v] fractions in [0,1] only. Never send pixel or 0-1000 coordinates. Search memory only if needed.",
            "image": image.agent_encode(),
        }

    def _review_stationary_sighting(
        self, task: _Task, image: Image, *, edge: str = "",
    ) -> str | dict[str, Any] | None:
        """Confirm on two distinct stationary frames including the latest, with one tie-break."""
        from dimos.agents.skills.site_inspection import classify_object, visual_error_kind

        cancel = task.cancel

        def current() -> bool:
            return bool(
                self._valid_task() is task and task.phase == "assessing"
                and task.observation is image and not task.finished.is_set()
                and task.cancel is cancel and (cancel is None or not cancel.is_set())
            )

        location = "停稳后" if task.steps else "起点"
        anchor = task.observation_pose
        votes: list[str] = []
        retried = False
        for index in range(3):
            with self._task_lock:
                if not current():
                    return "Error: search cancelled or superseded."
                if not self._stationary_image_matches(task):
                    return self._close_without_motion(task, f"{location}画面、场景或静止位姿无效，未继续移动。")
            error = ""
            started = time.monotonic()
            try:
                status, evidence = classify_object(
                    self._verifier_model, image, task.query, preview=True,
                    **({"edge": edge} if edge else {}),
                )
            except Exception as exc:
                status, evidence = "unavailable", ""
                error = visual_error_kind(exc)
            with self._task_lock:
                if not current():
                    return "Error: search cancelled or superseded."
                # An unavailable frame is never a negative sighting or a vote for motion.
                valid = status in ("confirmed", "not_visible", "uncertain")
                retry = (not retried and index < 2 and not task.steps and not edge
                         and error in ("timeout", "connection", "server", "invalid_response"))
                if valid:
                    votes.append(status)
                confirmations = votes.count("confirmed")
                trace("search_stopped_view", task.context_owner, task.input_generation,
                      task_id=task.task_id, observation_id=task.observation_id, edge=edge,
                      image_ts=image.ts, sample=index + 1, status=status, steps=task.steps,
                      confirmations=confirmations, evidence=evidence[:160], error_kind=error,
                      elapsed_ms=round((time.monotonic() - started) * 1000), retry=retry)
                if not self._stationary_image_matches(task) or not self._observation_pose_is_current(anchor):
                    return self._close_without_motion(task, "复核时画面过期、场景或位姿变化，未继续移动。")
                if not valid:
                    if not retry:
                        cause = {"timeout": "请求超时", "connection": "连接失败", "server": "服务端错误",
                                 "invalid_response": "返回格式无效", "rate_limit": "请求限流",
                                 "authorization": "鉴权失败"}.get(error, "原因未明")
                        return self._close_without_motion(
                            task, f"{location}视觉服务不可用（{cause}），未继续移动。"
                        )
                    retried = True
                if status == "confirmed" and confirmations >= 2:
                    movement = "未到原导航点" if task.steps else "未移动"
                    if task.confirmed_arrival():
                        movement = "已到本段导航点"
                    message = (f"{location}静止复核 {len(votes)} 帧，其中 {confirmations} 帧确认「{task.query}」，"
                               f"{movement}、未保存观察点。依据：{evidence}")
                    task.active = False
                    task.phase = "completed"
                    task.verification = "visual_confirmed"
                    task.observed_at = image.ts
                    task.evidence = "visual_verifier: " + evidence
                    task.last_result.setdefault("status", "observed")
                    task.last_result.update(terminal_reason=message, observation_id=task.observation_id,
                                            allowed_next_actions=[])
                    self._record_terminal(task)
                    return self._terminal_payload(message, task.phase)
                if len(votes) == 2 and not confirmations and not task.steps and not edge:
                    task.phase = "observing"
                    return None
                if index == 2 or (len(votes) == 2 and not confirmations):
                    task.verification = "visual_unconfirmed"
                    detail = "、".join(votes)
                    return self._close_without_motion(
                        task, f"{location}视觉复核不足（{detail}），未继续移动。"
                    )
                # Keep this strictly bounded independently of the observe/depth budget.
                if task.sighting_recaptures >= 2 * (self._step_budget(task) + 1):
                    return self._close_without_motion(task, "静止复核次数已用尽，未继续移动。")
                task.sighting_recaptures += 1
            fresh = self._wait_for_post_result_image(time.monotonic(), task.finished)
            with self._task_lock:
                if not current():
                    return "Error: search cancelled or superseded."
                if not self._replace_stationary_image(task, image, fresh, anchor):
                    return self._close_without_motion(task, "未取得同一静止位置的新帧，未继续移动。")
                image = task.observation
        return None

    def _replace_stationary_image(
        self, task: _Task, previous: Image, fresh: Image | None, anchor: dict[str, Any] | None,
    ) -> bool:
        """Called under the task lock. Compare every recapture with the original stopped pose."""
        if (fresh is None or not fresh.ts > previous.ts or not anchor
                or task.observation is not previous or not self._stationary_image_matches(task)):
            return False
        self._freeze_observation(task, fresh)
        pose = task.observation_pose
        return bool(
            pose and self._stationary_image_matches(task) and self._observation_pose_is_current(anchor)
            and abs(pose["z"] - anchor["z"]) <= 0.1
            and math.hypot(pose["x"] - anchor["x"], pose["y"] - anchor["y"]) <= 0.1
            and abs(math.remainder(pose["yaw"] - anchor["yaw"], math.tau)) <= 0.1
        )

    def _stationary_image_matches(self, task: _Task) -> bool:
        pose = task.observation_pose
        return bool(
            not task.segment_active and not task.moved_during_assessment
            and task.fresh_observation() and pose and pose.get("ts") == task.observation.ts
            and self._stationary_for_save() and self._scene_current(task.context_scene)
            and self._observation_pose_is_current(pose)
        )

    def _drawer_save_guidance(self) -> str:
        if os.getenv("DIMOS_NX_PIT_PERIMETER") == "1":
            return f"加载对应四站配置并在柜前停稳后，单独发送“{drawer_patrol.REVIEW}”。"
        return f"正面观察验收通过后，保持原位和同一会话，发送“记住这里为「{drawer_patrol.SAVED}」”。"

    def _drawer_saved_pose(self, scope: str) -> tuple[float, float, float, str]:
        try:
            place = self._spatial_memory.exact_observation(drawer_patrol.SAVED, scope)
            if (place is not None and place.name == drawer_patrol.SAVED
                    and place.metadata.get("coordinate_frame") == self._goal_frame_id
                    and place.metadata.get("observation_id")):
                return (place.position[0], place.position[1], place.rotation[2], place.location_id)
            rows = [r for r in self._scene_snapshot(scope)["locations"] if r["name"] == drawer_patrol.SAVED]
        except Exception as exc:
            raise ValueError("无法读取本场景的观察点，巡检未启动。请检查记忆服务与当前场景。") from exc
        if len(rows) > 1:
            raise ValueError("本场景的木质抽屉柜观察点不唯一，请核对记忆页，未覆盖或移动。")
        if place is not None or (rows and rows[0].get("observation_verified") is not False):
            raise ValueError("观察点记录或坐标系不匹配，请核对当前场景，巡检未启动。")
        detail = "同名记录仅为普通地点，尚未验收。" if rows else "本场景缺少唯一的木质抽屉柜观察点。"
        raise ValueError(detail + self._drawer_save_guidance())

    @skill
    def start_pit_perimeter(self) -> Any:
        """Travel one lap around the configured operator-surveyed boundary."""
        if os.getenv("DIMOS_NX_PIT_PERIMETER") != "1":
            return "Error: pit perimeter navigation is disabled."
        with self._task_lock:
            text = self._last_human_input.strip()
            generation = self._human_input_count
            if context_error := self._context_goal_error("", "place", pit_patrol=True):
                return context_error
        named = re.fullmatch(r"绕「([^「」\r\n]{1,100})」外围走一圈", text)
        inspect_lap = text == drawer_patrol.COMMAND
        if not inspect_lap and not named and text.casefold() not in (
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
            requested_name = "木质抽屉柜" if inspect_lap else named.group(1).strip() if named else "基坑"
            if not requested_name or boundary_name != requested_name:
                raise ValueError("surveyed target does not match the requested object")
            scene_map = os.getenv("DIMOS_NX_SCENE_MAP")
            if not scene_map or data["scene_map"] != scene_map:
                raise ValueError("boundary scene does not match the active saved scene")
            if data["frame_id"] != self._goal_frame_id:
                raise ValueError("boundary frame does not match navigation frame")
            from dimos.core.global_config import global_config
            if inspect_lap:
                if (data.get("route_mode") != "recorded_stations" or "boundary" in data
                        or "margin_m" in data or "stations" not in data):
                    raise ValueError("柜体巡检需要新版四站位文件，请用实测 robot x y 重新生成")
            elif "stations" in data or "route_mode" in data:
                raise ValueError("四站位文件仅可用于指定的柜体巡检指令")
            distances = [data[k] for k in ("clearance_m", "robot_radius_m")]
            if any(type(v) not in (int, float) for v in distances):
                raise ValueError("survey distances must be JSON numbers")
            clearance, radius = map(float, distances)
            if not all(math.isfinite(v) and v > 0 for v in (clearance, radius)):
                raise ValueError("clearance and robot radius must be positive")
            radius = max(radius, global_config.robot_rotation_diameter / 2)
            odom = self._latest_odom
            if odom is None or odom.frame_id != self._goal_frame_id:
                raise ValueError("odometry frame mismatch")
            inspection = None
            if inspect_lap:
                try:
                    scope = self._spatial_memory.get_task_memory_scope()
                except Exception as exc:
                    raise ValueError("无法核对当前巡检场景") from exc
                forbidden, inspection = drawer_patrol.plan_drawer_lap(
                    scope, self._drawer_saved_pose(scope), (odom.position.x, odom.position.y),
                    data["stations"], data["cabinet_radius_m"], radius, clearance,
                )
                points = inspection.route
                if len(points) > self._pit_patrol_max_steps or not self._stationary_for_save():
                    raise ValueError("巡检步数不足或未确认停稳")
            else:
                margin = data["margin_m"]
                if type(margin) not in (int, float):
                    raise ValueError("survey distances must be JSON numbers")
                if not math.isfinite(margin) or margin < 0.5:
                    raise ValueError("margin must be at least 0.5 m")
                forbidden, lap = perimeter(data["boundary"], clearance + radius, margin)
                if len(lap) > self._pit_patrol_max_steps:
                    raise ValueError("one lap exceeds the waypoint budget before any partial segments")
                points = lap[:-1]
                index = min(range(len(points)), key=lambda i: math.dist(
                    points[i], (odom.position.x, odom.position.y)
                ))
                points = points[index:] + points[:index]
                points.append(points[0])
            if not safe_path(forbidden, [(odom.position.x, odom.position.y), points[0]]):
                raise ValueError("approach to perimeter crosses forbidden region")
        except (KeyError, TypeError, ValueError, OverflowError, OSError, ImportError) as exc:
            return f"Error: surveyed perimeter unavailable: {exc}"
        with self._task_lock:
            if self._turn_fenced or generation != self._human_input_count:
                return "Error: perimeter request changed or was cancelled; no motion sent."
            odom = self._latest_odom
            if (odom is None or self._odom_error() or odom.frame_id != self._goal_frame_id
                    or (inspection is not None and math.dist(
                        (odom.position.x, odom.position.y), inspection.saved[:2]
                    ) > 0.25)
                    or not safe_path(forbidden, [(odom.position.x, odom.position.y), points[0]])):
                return "Error: no safe surveyed perimeter approach from the current pose."
            task = self._new_task(f"{boundary_name} perimeter", pit_patrol=True)
            if task is None:
                return "Error: task already started for this request."
            task.drawer_lap = inspection
            task.perimeter_route = points
            task.goal_type = "place"
            task.perimeter_forbidden = list(forbidden.exterior.coords)
            task.perimeter_radius_m = radius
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
        yaw = odom.orientation.to_euler().z
        if task.drawer_lap:
            lap = task.drawer_lap
            try:
                if self._drawer_saved_pose(lap.scope) != lap.saved:
                    return "Error: 已保存观察点发生变化，停止巡检。"
            except ValueError as exc:
                return f"Error: {exc}"
            yaw = lap.yaw(task.perimeter_index)
        candidate = self._add_candidate(task, "perimeter", 1.0, {"pos_x": x, "pos_y": y,
            "pos_z": odom.position.z, "rot_z": yaw, "coordinate_frame": self._goal_frame_id})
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

    def _stationary_for_save(self) -> bool:
        if getattr(self, "_context_stop_required", False):
            return False
        try:
            return self._navigation_spec.get_state() in (NavigationState.IDLE, NavigationState.IDLE.value)
        except Exception:
            return False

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
            if not self._scene_current(task.context_scene):
                outcome = ("uncertain", "scene changed or unavailable")
            status, evidence = outcome
            if status == "not_visible":
                task.phase = "observing"
                return None
            task.active = False
            task.phase = "completed" if status == "confirmed" else "failed"
            if status == "confirmed" and (task.context_scene or getattr(self, "_area_memory", None)):
                task.observed_at = image.ts
                task.evidence = "visual_verifier: " + evidence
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
        return self._start_patrol(places, questions, return_home)

    @skill
    def repeat_previous_patrol(self) -> Any:
        """Repeat, edit, or resume one exact prior patrol only when this turn explicitly requests it."""
        with self._task_lock:
            if (not getattr(self, "_context_memory_enabled", False)
                    or self._context_action != "patrol" or not self._context_turn_current()):
                return "请明确请求按上次巡检重做、修改一个站点或继续巡检。"
            event = next((e for e in self._context_events() if e.get("patrol")), None)
            if not event:
                return "当前会话没有可确认的巡检路线，请指定地点和巡检内容。"
            previous = event["patrol"]
            resuming = command(self._last_human_input).startswith(("继续", "接着"))
            if resuming and event.get("phase") not in ("cancelled", "failed"):
                return "当前会话没有可确认的待巡检站点。"
            # A return leg is not an inspection station. Resume it only if the interrupted
            # route explicitly requested it and recorded every preceding station.
            pending_return = (
                event.get("phase") in ("cancelled", "failed")
                and isinstance(previous, dict)
                and event.get("location") == previous.get("return_home")
            )
            route = borrowed_patrol(self._last_human_input, previous, pending_return=pending_return)
            if route is None:
                return "当前会话没有可确认的巡检路线或待巡检站点，请指定地点和巡检内容。"
            places, questions, home, offset = route
            if resuming and event.get("location") != (places[offset] if offset < len(places) else home):
                return "上次巡检的站点与进度不一致，请重新指定路线。"
            generation = self._human_input_count
            reports = previous.get("reports", [])[:offset]
        return self._start_patrol(
            places[offset:], questions[offset:], home,
            reference=(generation, places, questions, offset, reports),
        )

    def _start_patrol(
        self, places: list[str], questions: list[str] | None, return_home: str,
        *, reference: tuple[int, list[str], list[str], int, list[str]] | None = None,
    ) -> Any:
        with self._task_lock:
            text = self._last_human_input.casefold()
            input_generation = self._human_input_count
            if getattr(self, "_context_memory_enabled", False) and (
                not self._context_turn_current() or self._context_stop_required
                or self._context_action != ("patrol" if reference else "direct")
                or (reference is not None and reference[0] != input_generation)
            ):
                return "当前指令未授权这个巡检，请明确指定路线或按上次巡检。"
        if reference is None and is_search_request(text):
            return "Error: an object search cannot be replaced by a patrol."
        if not isinstance(places, list) or not all(isinstance(name, str) for name in places):
            return "Error: patrol places must be a list of exact names."
        if not isinstance(return_home, str) or not (questions is None or isinstance(questions, list)):
            return "Error: invalid patrol return or questions."
        if _is_relative_request(text):
            return "Error: relative movement cannot be combined with a patrol."
        names = [name.strip() for name in places]
        home = return_home.strip()
        questions = questions or [""] * len(names)
        if (len(questions) != len(names) or any(not isinstance(q, str) for q in questions)):
            return "Error: questions must align with places."
        if reference is None and any(q and q.casefold() not in text for q in questions):
            return ("Error: use an empty question for a general inspection, or the user's exact question. "
                    "Retry start_patrol with the same ordered places.")
        if reference is None and (
                not names or any(not name or name.casefold() not in text for name in names)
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
        if reference is None:
            offset = 0
            for name in names:
                position = text.find(name.casefold(), offset)
                if position < 0:
                    return "Error: places must follow the order in the user request."
                offset = position + len(name)
            if home and not re.search(
                r"(?:返回|回到|回|return(?:\s+to)?|go\s+back(?:\s+to)?)\s*「?"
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
        if reference is None and not _matches_station_list(text, names, home):
            return "Error: retry start_patrol with the complete ordered station list and requested return."
        if len(names) + bool(home) > self._max_steps:
            return "Error: route exceeds the task segment budget."
        route = names + ([home] if home else [])
        if not route:
            return "Error: no remaining patrol destination."
        original_route = reference[1] + ([home] if home else []) if reference else route
        if not os.getenv("DIMOS_NX_SCENE_MEMORY") and any(
            name not in getattr(self, "_session_tags", {}) for name in original_route
        ):
            return "Error: no selected scene memory for the entire route."
        try:
            rows = self._scene_snapshot(getattr(self, "_context_scene", "")).get("locations", [])
            metadata_by_name = {}
            for name in original_route:
                matches = [row for row in rows if isinstance(row, dict) and row.get("name") == name]
                if len(matches) != 1:
                    return f"Error: saved place {name} is missing or ambiguous; no motion sent."
                metadata_by_name[name] = self._exact_tag_metadata(
                    name, matches[0], prefer_session=not getattr(self, "_context_memory_enabled", False)
                )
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
            task = self._new_task(route[0])
            if task is None:
                return "Error: a navigation task has already started for the current user request."
            task.goal_type = "place"
            task.inspection = True
            task.inspection_question = questions[0] if questions else ""
            candidates = [
                self._add_candidate(task, "saved_location", 1.0, metadata_by_name[name]) for name in route
            ]
            if any(candidate is None for candidate in candidates):
                return self._close_without_motion(task, "Error: route has invalid geometry; no motion sent.")
            task.patrol = list(zip(
                route,
                [candidate.candidate_id for candidate in candidates],
            ))
            task.patrol_questions = questions
            task.patrol_return_home = bool(home)
            if reference:
                _, full_places, full_questions, task.patrol_offset, previous_reports = reference
                task.patrol_template = (full_places, full_questions, home)
                task.patrol_reports = list(previous_reports)
            else:
                task.patrol_template = (names, list(questions), home)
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
            return self._terminal_payload(f"{task.query}: {result}", task.phase)

    def _refresh_depth_observation(
        self, task: _Task, previous_id: str, reason: str = "no_target_surface",
    ) -> str | dict[str, Any]:
        """Wait outside the task lock. A new frame grants no motion or arrival."""
        image = self._wait_for_post_result_image(time.monotonic(), task.finished)
        with self._task_lock:
            if (self._valid_task() is not task or task.observation_id != previous_id
                    or task.phase != "assessing" or task.segment_active or task.finished.is_set()):
                return "Error: visual observation changed or task ended; no motion sent."
            previous_pose = task.observation_pose
            if (image is None or task.observation is None or not image.ts > task.observation.ts
                    or task.moved_during_assessment or not self._stationary_for_save()
                    or not previous_pose or not self._observation_pose_is_current(previous_pose)
                    or not self._scene_current(task.context_scene)):
                return self._close_without_motion(
                    task, f"{reason}：未获得同场景、同位姿的新画面，未下发移动。"
                )
            observation_id = self._freeze_observation(task, image)
            if (not task.fresh_observation() or not task.observation_pose
                    or abs(task.observation_pose["z"] - previous_pose["z"]) > 0.1
                    or not self._observation_pose_is_current(task.observation_pose)):
                return self._close_without_motion(task, f"{reason}：新画面或位姿无效，未下发移动。")
            task.phase = "observing"
            task.depth_refresh_frame = observation_id
            if reason in ("observation_pose_not_free", "observation_pose_unreachable"):
                task.view_failure = reason
            trace("visual_depth_refresh", task.context_owner, task.input_generation,
                  task_id=task.task_id, previous_id=previous_id, observation_id=observation_id, reason=reason)
            return {
                "__dimos_tool_image__": True,
                "text": f"{reason}. New observation_id={observation_id}. No motion sent. "
                        "Use only this new frame. Reselect a solid part of the same visible object "
                        "with navigate_to_visual_point or finish unsuccessfully. No further refresh.",
                "image": image.agent_encode(),
            }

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
        if task.context_action in ("revisit", "home"):
            return "Error: this request requires an exact saved place. Use search_memory."
        if task.pit_patrol:
            return "Error: pit patrol uses frontier viewpoints only."
        with self._task_lock:
            if self._valid_task() is not task or task.phase == "assessing" or task.segment_active:
                return "Error: observation is stale or navigation is active."
            if observation_id != task.observation_id:
                # Never repair an ID by guessing. Resend the exact frozen image and ID once.
                if (task.context_scene and task.phase == "observing" and task.fresh_observation()
                        and task.observation is not None and not task.id_corrections
                        and isinstance(observation_id, str) and len(observation_id) != 32
                        and self._stationary_image_matches(task)):
                    task.id_corrections += 1
                    trace("visual_id_retry", task.context_owner, task.input_generation,
                          task_id=task.task_id, observation_id=task.observation_id,
                          supplied_length=len(observation_id))
                    return {
                        "__dimos_tool_image__": True,
                        "text": (f"Malformed observation ID. Copy observation_id={task.observation_id} "
                                 "exactly. Reselect on this image. No motion sent."),
                        "image": task.observation.agent_encode(),
                    }
                return "Error: observation is stale or navigation is active."
        valid = (isinstance(point, (list, tuple)) and len(point) == 2
                 and all(type(v) in (int, float) and 0 <= v <= 1 for v in point))
        with self._task_lock:
            if (self._valid_task() is not task or task.segment_active or task.phase == "assessing"
                    or observation_id != task.observation_id):
                return "Error: observation is stale or navigation is active."
            if not valid or tuple(point) in task.unsupported_image_points:
                task.point_errors += 1
                reason = "invalid_point_format" if not valid else "repeated_rejected_point"
                trace("visual_input_rejected", task.context_owner, task.input_generation,
                      task_id=task.task_id, observation_id=observation_id, reason=reason,
                      count=task.point_errors)
                if task.point_errors >= 2:
                    return self._close_without_motion(
                        task, f"{reason}：选点格式错误或重复提交已拒绝的点，未继续移动。"
                    )
                if valid:
                    return "Error: rejected point. Choose a different solid part of the same target. No motion sent."
                return ("Error: point must contain two normalized coordinates. Retry once with NEW "
                        "fractions [u,v] in [0,1] from the current full image (top left = [0,0]). "
                        "No pixels or 0-1000 units. Never repeat a rejected point. No motion sent.")
        sample = (point[0], point[1])
        recover_depth = bool(
            task.visual_anchor is None and task.context_scene
            and task.context_action == "direct" and task.exploration_allowed
            and task.goal_type == "object" and is_search_request(self._last_human_input)
        )
        if recover_depth and len(task.unsupported_image_points) >= 2:
            return "Error: no_target_surface. Use a safe frontier candidate or finish unsuccessfully."
        image, pose = task.observation, task.observation_pose
        if image is None or pose is None:
            return "Error: observation lacks image or capture pose; no motion sent."
        if task.find_only and (point[0] < 0.08 or point[0] > 0.92):
            # A clipped silhouette does not authorize translation or a blind turn.
            with self._task_lock:
                if (self._valid_task() is not task or task.observation is not image
                        or task.phase == "assessing" or task.segment_active):
                    return "Error: search changed; no motion sent."
                task.phase = "assessing"
                task.moved_during_assessment = False
            side = "left" if point[0] < 0.5 else "right"
            return self._review_stationary_sighting(task, image, edge=side)
        front_view = bool(
            task.context_scene and task.context_action == "direct" and task.goal_type == "object"
            and task.view_requirement and not task.exploration_allowed and not task.patrol
            and not task.relative_request and not task.pit_patrol
        )
        try:
            height, width = image.data.shape[:2]
            result = self._visual_goal.locate_visual_goal(
                observation_id, point[0], point[1], image.ts, width, height, pose,
                bool(task.context_scene and task.goal_type == "object" and not task.patrol),
                front_view,
            )
        except Exception as exc:
            logging.getLogger(__name__).warning("Visual localization RPC failed (%s)", type(exc).__name__)
            return "Error: visual localization service unavailable; no motion sent."
        # The RPC reply itself may have been delayed after path validation.
        if result.get("ok") and task.context_scene:
            age = time.time() - image.ts
            if not -0.1 <= age < MAX_PROJECTION_AGE_S:
                result = {"ok": False, "reason": "projection_frame_expired",
                          "timing": {"image_age_s": round(age, 3)}}
        if not result.get("ok"):
            with self._task_lock:
                if (self._valid_task() is not task or observation_id != task.observation_id
                        or task.segment_active or task.phase == "assessing"):
                    return "Error: visual observation changed or task ended; no motion sent."
                reason = result.get("reason", "visual localization failed")
                task.attempts.append({"source": "visual", "status": "rejected", "reason": reason,
                                      "observation_id": observation_id, "image_point": sample})
                if isinstance(result.get("depth_support"), dict):
                    task.attempts[-1]["depth_support"] = result["depth_support"]
                if isinstance(result.get("timing"), dict):
                    task.attempts[-1]["timing"] = result["timing"]
                if isinstance(result.get("view_checks"), dict):
                    task.attempts[-1]["view_checks"] = result["view_checks"]
                hint = result.get("retry_hint")
                proposal = ""
                if (reason == "no_target_surface" and isinstance(hint, list) and len(hint) == 2
                        and all(type(v) in (float, int) and 0 < v < 1 for v in hint)
                        and tuple(hint) != sample and tuple(hint) not in task.unsupported_image_points):
                    task.attempts[-1]["retry_hint"] = hint
                    proposal = (f" Depth-only proposal {hint} in this image. Check it visually. "
                                "If clearly inside the same solid target, retry with these EXACT "
                                "coordinates without rounding. Otherwise discard the proposal.")
                trace("visual_rejected", task.context_owner, task.input_generation,
                      task_id=task.task_id, attempt=task.attempts[-1])
                if reason == "surface_history_unavailable":
                    return self._close_without_motion(task, "缺少连续两次有效点云地图更新，未移动。")
                if reason == "visual_range":
                    task.unsupported_image_points.add(sample)
                    if len(task.unsupported_image_points) < 2 and not task.stop_on_localization_failure:
                        return ("Error: visual_range. Point beyond 4 m, possibly background. Retry once "
                                "on a different solid part of this target or finish unsuccessfully. No motion sent.")
                    return self._close_without_motion(task, "visual_range：投影超过 4 米，未采用远处目标。")
                if reason in ("map_stale", "current_tf_unavailable"):
                    return self._close_without_motion(task, f"Error: {reason}; no motion sent.")
                if reason == "target_within_standoff" and task.context_scene:
                    return self._close_without_motion(
                        task, "target_within_standoff：已在预留间距内，未继续靠近，尚未确认正面到达。"
                    )
                if task.stop_on_localization_failure or (
                    task.stop_on_failure and reason in ("observation_pose_not_free", "observation_pose_unreachable")
                ):
                    checks = result.get("view_checks") or {}
                    detail = "目标定位或路径检查失败"
                    if checks.get("start_blocked"):
                        detail = "起点未通过足迹净空检查，未尝试移动"
                    elif checks.get("stationary_checks"):
                        detail = (f"已在近距离，原地检查的 {checks['stationary_checks']} 条视线受阻，"
                                  "不继续靠近或侧移")
                    elif reason == "observation_pose_not_free":
                        detail = (f"无安全观察位，足迹受阻 {checks.get('footprint_blocked', '?')} 个，"
                                  f"视线受阻 {checks.get('sight_blocked', '?')} 个")
                        if checks.get("sight_near_target"):
                            detail += f"（其中 {checks['sight_near_target']} 个在目标前 35 厘米内遇到占用栅格）"
                        if checks.get("turn_blocked"):
                            detail += f"，需要大角度转向 {checks['turn_blocked']} 个"
                    elif reason == "observation_pose_unreachable":
                        detail = (f"候选观察位未找到安全路径，不连通 {checks.get('disconnected', '?')} 个，"
                                  f"A* 尝试 {checks.get('astar_calls', '?')} 次，"
                                  f"超出预算未尝试 {checks.get('astar_skipped', '?')} 个")
                    if checks.get("start_blocked"):
                        detail += self._start_clearance_detail(checks)
                    elif checks.get("sight_near_target") and checks.get("sight_last_distance_mm"):
                        detail += (f"，最后一条阻塞距目标 {checks['sight_last_distance_mm']} 毫米"
                                   f"（代价值 {checks.get('sight_last_cost', '?')}），无法确认障碍属于柜体")
                    elif reason == "no_target_surface":
                        detail = self._depth_detail(result)
                    return self._close_without_motion(task, f"{reason}：{detail}，已按要求停止。")
                if (reason == "observation_pose_unreachable" and task.view_requirement
                        and (result.get("view_checks") or {}).get("start_blocked")):
                    return self._close_without_motion(
                        task, "起点未通过足迹净空检查，未移动" + self._start_clearance_detail(result["view_checks"])
                    )
                if (task.context_scene and task.goal_type == "object"
                        and reason in ("observation_pose_not_free", "observation_pose_unreachable")):
                    task.view_failure = reason
                if task.view_failure and reason in ("observation_pose_not_free",
                        "observation_pose_unreachable", "no_target_surface"):
                    task.unsupported_image_points.add(sample)
                    if len(task.unsupported_image_points) < 2:
                        return (f"Error: {reason}; no motion sent. Retry once on a different solid "
                                "part of this object or finish unsuccessfully. Do not leave for memory.")
                    if reason == "no_target_surface" and task.depth_refreshed:
                        return self._close_without_motion(
                            task, f"no_target_surface：换帧后仍缺少可靠深度。此前观察位检查失败"
                                  f"（{task.view_failure}），未继续移动。"
                        )
                    reason = task.view_failure
                if reason in ("image_time_tf_unavailable", "projection_frame_expired",
                              "observation_pose_not_free", "observation_pose_unreachable"):
                    # Never extrapolate an expired transform or retry repeatedly
                    # against a rejected pose and the same observation.
                    if not (task.context_scene and task.context_action == "direct"
                            and task.goal_type == "object" and (task.live_search or task.view_requirement)
                            and task.visual_binding is None and not task.depth_refreshed
                            and task.observe_calls < self._max_observations_per_task
                            and task.fresh_observation() and self._stationary_for_save()
                            and self._observation_pose_is_current(pose)):
                        detail = ("没有通过地图和视线检查的观察位" if reason.startswith("observation_pose_")
                                  else "选点图像或对应位姿已过期")
                        return self._close_without_motion(task, f"{reason}：{detail}，已停止。")
                    task.depth_refreshed = True
                    task.observe_calls += 1
                    task.phase = "assessing"
                    task.moved_during_assessment = False
                elif reason == "no_target_surface":
                    task.unsupported_image_points.add(sample)
                    if len(task.unsupported_image_points) < 2:
                        return ("Error: no_target_surface; no motion sent. Retry once on a different solid "
                                "part of this object, away from floor, seams, handles, edges and occluders. "
                                "For cabinets prefer the interior of an upper or middle panel. Never repeat "
                                "an arrived viewpoint. If uncertain, finish_navigation_task(success=False)."
                                + proposal)
                    if task.depth_refresh_frame == observation_id:
                        return self._close_without_motion(
                            task, "no_target_surface：换帧后两次选点仍无可靠深度，未继续移动。"
                            + self._depth_detail(result)
                        )
                    if not recover_depth:
                        if not (task.context_scene and task.context_action == "direct"
                                and task.goal_type == "object" and task.view_requirement
                                and not task.exploration_allowed and not task.depth_refreshed
                                and task.observe_calls < self._max_observations_per_task
                                and task.steps == 0 and task.phase == "observing"
                                and task.fresh_observation() and self._stationary_for_save()
                                and self._observation_pose_is_current(pose)):
                            return self._close_without_motion(
                                task, "no_target_surface：同帧两个选点均缺少可靠深度，未下发移动。"
                                + self._depth_detail(result)
                            )
                        task.depth_refreshed = True
                        task.observe_calls += 1
                        task.phase = "assessing"
                        task.moved_during_assessment = False
                else:
                    return f"Error: {reason}; no motion sent."
            if reason != "no_target_surface" or not recover_depth:
                return self._refresh_depth_observation(task, observation_id, reason)
            if task.live_search:
                # A missing depth return does not mean the object disappeared.
                refusal = self._review_before_search_move(task)
                if refusal:
                    return refusal
            # Fetch candidates outside the task lock. Never move automatically on a depth failure.
            alternatives = self._search_frontiers(expected_task=task)
            if isinstance(alternatives, str):
                return ("no_target_surface twice; no motion sent. Do not retry this frame. "
                        "Choose a safe viewpoint with navigate_to_candidate or finish unsuccessfully. "
                        + alternatives)
            return alternatives
        if result.get("stationary"):
            if not front_view:
                return self._close_without_motion(task, "当前任务不允许原地验收。")
            return self._verify_stationary_view(task, image, observation_id, result)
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
            if (self._valid_task() is not task or observation_id != task.observation_id
                    or task.segment_active or task.phase == "assessing"):
                return "Error: visual observation changed or task ended; no motion sent."
            if task.context_scene and (not task.fresh_observation() or not self._observation_pose_is_current(pose)):
                return self._close_without_motion(task, "视觉定位期间画面已过期或位姿已变化，未移动。")
            guarded = bool(task.context_scene and task.goal_type == "object")
            if guarded:
                # A dense wall can pass local depth support. Compare new projections
                # to the FIRST stationary target, never a drifting rolling reference.
                distance = math.hypot(target_x - pose["x"], target_y - pose["y"])
                anchor = task.visual_anchor or (target_x, target_y)
                drift = math.hypot(target_x - anchor[0], target_y - anchor[1])
                if distance > 4.0 or drift > 0.60:
                    reason = "visual_range" if distance > 4.0 else "visual_target_shift"
                    attempt = {"source": "visual", "status": "rejected", "reason": reason,
                               "observation_id": observation_id, "image_point": sample,
                               "distance_m": distance, "drift_m": drift}
                    task.attempts.append(attempt)
                    trace("visual_rejected", task.context_owner, task.input_generation,
                          task_id=task.task_id, attempt=attempt)
                    task.unsupported_image_points.add(sample)
                    if len(task.unsupported_image_points) < 2 and not task.stop_on_localization_failure:
                        return (f"Error: {reason}; no motion sent. Retry once only on the center "
                                "of the SAME solid object in this frame, or finish unsuccessfully.")
                    return self._close_without_motion(
                        task, f"{reason}：目标距离 {distance:.2f} 米，偏移 {drift:.2f} 米，定位不可靠，已停止。"
                    )
            candidate = self._add_candidate(task, "visual", 1.0, {
                "pos_x": result.get("x"), "pos_y": result.get("y"),
                "pos_z": result.get("z", 0.0), "rot_z": result.get("yaw"),
                "coordinate_frame": result.get("frame_id"),
            })
            if candidate is None:
                return "Error: invalid visual goal; no motion sent."
            task.visual_target = (target_x, target_y, standoff)
            if guarded:
                radius = result.get("footprint_radius_m")
                actual = math.hypot(candidate.x - target_x, candidate.y - target_y)
                if (type(radius) not in (float, int) or not math.isfinite(radius) or radius <= 0
                        or abs(actual - standoff) > 0.01 or distance <= standoff):
                    self._candidates.pop(candidate.candidate_id, None)
                    return self._close_without_motion(task, "视觉目标的安全间距或足迹参数无效，未移动。")
                task.visual_radius_m = radius
                if task.visual_anchor is None:
                    task.visual_anchor = (target_x, target_y)
                task.visual_binding = (candidate.candidate_id, observation_id)
            trace("visual_viewpoint", task.context_owner, task.input_generation, task_id=task.task_id,
                  observation_id=observation_id, image_point=sample, target_xy=[target_x, target_y],
                  view_xy=[candidate.x, candidate.y], standoff=standoff,
                  view_checks=result.get("view_checks"))
            return self._navigate_to_candidate(candidate.candidate_id)

    @staticmethod
    def _start_clearance_detail(checks: dict[str, Any]) -> str:
        if not checks.get("start_guard_cells") or not all(
            key in checks for key in ("start_cost_cells", "start_unknown_cells", "start_outside_cells")
        ):
            return ""
        return (f"。起点保护区内非零代价格 {checks['start_cost_cells']} 个、"
                f"未知格 {checks['start_unknown_cells']} 个、越界格 {checks['start_outside_cells']} 个。"
                "请核对机身周边与地图定位，重复点击柜面无法改变起点净空。")

    @staticmethod
    def _depth_detail(result: dict[str, Any]) -> str:
        support = result.get("depth_support") or {}
        if support.get("scan_nonplanar"):
            return (f"柜面拟合未通过，最大残差 {support.get('scan_panel_residual_mm', '?')} 毫米。"
                    "请优先选择面板内部，避开把手、边缘和缝隙。")
        if support.get("scan_map_disagreement"):
            return "近期扫描与两张点云地图未共同支持同一目标点。请核对地图与实物是否对齐。"
        if support.get("scan_floor_click") or support.get("map_floor_click") or (
            support.get("height_rejected") and support.get("height_rejected") == support.get("projected")
        ):
            return "选点靠近地面或高度不合格，请选择中上层面板。"
        if any(support.get(k) for k in ("nearer_points", "scan_foreground", "map_foreground", "scan_mixed_depth")):
            return "选点周围存在更近的点或多层回波，未采用背景深度。"
        if "supported" in support:
            return f"附近同层支持点仅 {support['supported']} 个，未采用该深度。"
        return "当前选点缺少可靠表面。"

    def _verify_stationary_view(
        self, task: _Task, image: Image, observation_id: str, result: dict[str, Any],
    ) -> str | dict[str, Any]:
        """Require a safe current viewpoint and two suitable images, never infer travel."""
        with self._task_lock:
            if (self._valid_task() is not task or task.phase != "observing" or task.segment_active
                    or task.observation_id != observation_id or task.observation is not image):
                return "Error: visual observation changed or task ended; no motion sent."
            anchor = task.observation_pose
            if (not anchor or task.steps or task.observation_name or task.visual_binding
                    or not task.view_requirement or not self._stationary_image_matches(task)):
                return self._close_without_motion(task, "无法在当前位姿验收，未移动。")
            try:
                tx, ty = result["target_odom"][:2]
                dx, dy = tx - anchor["x"], ty - anchor["y"]
                distance = math.hypot(dx, dy)
                minimum = float(result["min_standoff"])
                checks = result["view_checks"]
                safe = (
                    result["frame_id"] == anchor["frame_id"] and checks["map_samples"] == 2
                    and checks["start_blocked"] == 0 and checks["sight_occupied"] == 0
                    and checks["sight_unknown"] == 0 and checks["sight_outside"] == 0
                    and 0 < minimum <= distance <= stationary_view_limit(minimum, checks)
                    and abs(math.remainder(math.atan2(dy, dx) - anchor["yaw"], math.tau)) <= math.radians(15)
                    and math.hypot(result["x"] - anchor["x"], result["y"] - anchor["y"]) <= 0.05
                )
            except (KeyError, TypeError, ValueError, ArithmeticError):
                safe = False
            if not safe:
                return self._close_without_motion(task, "原地观察距离、朝向或地图检查未通过，未移动。")
            task.phase = "assessing"
            task.moved_during_assessment = False
        return self._assess_stationary_pair(task, image, observation_id, anchor, distance, checks)

    def _assess_stationary_pair(
        self, task: _Task, image: Image, observation_id: str, anchor: dict[str, Any],
        distance: float, checks: dict[str, Any],
    ) -> str | dict[str, Any]:
        from dimos.agents.skills.site_inspection import classify_object

        try:
            status, _ = classify_object(
                self._verifier_model, image, task.query, view_requirement=task.view_requirement
            )
        except Exception:
            status = "unavailable"
        with self._task_lock:
            if self._valid_task() is not task or task.phase != "assessing" or task.observation is not image:
                return "Error: stationary review cancelled or superseded."
            trace("stationary_view_check", task.context_owner, task.input_generation, task_id=task.task_id,
                  observation_id=observation_id, status=status, target_distance_m=distance, view_checks=checks)
            if status != "confirmed" or not self._stationary_image_matches(task):
                return self._close_without_motion(task, "当前位置未确认满足正面观察要求，未移动或保存。")
        fresh = self._wait_for_post_result_image(time.monotonic(), task.finished)
        with self._task_lock:
            if self._valid_task() is not task or task.phase != "assessing":
                return "Error: stationary review cancelled or superseded."
            if not self._replace_stationary_image(task, image, fresh, anchor):
                return self._close_without_motion(task, "原地复核缺少同位姿新帧，未移动或保存。")
            task.last_result = {"status": "stationary_review", "observation_id": task.observation_id}
        reply = self._finish_object_observation(task, in_place=True)
        with self._task_lock:
            if self._valid_task() is task:
                reply = self._close_without_motion(task, "原地复核未完成，未移动或保存。")
            return self._finished_result(task, reply)

    @skill
    def list_saved_places(self) -> str:
        """List named places in the current memory without starting navigation."""
        try:
            rows = self._scene_snapshot(getattr(self, "_context_scene", "")).get("locations", [])
            names = sorted(row["name"].strip() for row in rows if isinstance(row, dict)
                           and isinstance(row.get("name"), str) and row["name"].strip())
        except Exception:
            return "无法读取当前场景的已保存地点。"
        if not names:
            return "当前场景没有已保存地点。"
        counts = Counter("家" if name.casefold() == "home" else name.casefold() for name in names)
        conflicts = [f"「{name}」{n} 条" for name, n in counts.items() if n > 1]
        warning = "（重名或别名冲突，请先核对 " + "、".join(conflicts) + "）" if conflicts else ""
        labels = dict.fromkeys(names, "")
        if drawer_patrol.SAVED in labels and counts[drawer_patrol.SAVED] == 1:
            row = next(r for r in rows if isinstance(r, dict)
                       and str(r.get("name", "")).strip() == drawer_patrol.SAVED)
            labels[drawer_patrol.SAVED] = {
                True: "（有观察验收记录）", False: "（普通地点，尚未验收）"
            }.get(row.get("observation_verified"), "（验收状态未知）")
        return "已保存地点" + warning + "\n" + "\n".join(k + v for k, v in labels.items())

    @skill
    def tag_location(self, location_name: str) -> str:
        """Save the current place for this session and the selected scene.

        Args:
            location_name: Name of the current place.
        """
        if location_name.strip() == drawer_patrol.SAVED and getattr(self, "_context_memory_enabled", False):
            return "木质抽屉柜观察点须经视觉验收，未写入普通标签。" + self._drawer_save_guidance()
        if _requested_observation_name(self._last_human_input):
            return "Error: a named observation must be saved through finish_navigation_task after verification."
        if getattr(self, "_context_memory_enabled", False):
            with self._task_lock:
                if self._context_action == "remember":
                    return "请用 remember_current_observation 核验当前观察点。"
                if (not self._context_turn_current() or self._context_stop_required or self._context_action != "tag"
                        or not location_name.strip()
                        or location_name.strip().casefold() not in self._last_human_input.casefold()):
                    return "请在当前指令中明确指定要保存的地点名称。"
                if not self._context_scene or not self._stationary_for_save():
                    return "无法确认当前场景或静止状态，未标记地点。"
                name = location_name.strip()
                try:
                    rows = self._scene_snapshot(self._context_scene)["locations"]
                    aliases = {"家", "home"} if name.casefold() in ("家", "home") else {name.casefold()}
                    matches = sum(str(row["name"]).strip().casefold() in aliases for row in rows)
                except Exception:
                    return "无法核对已保存地点，未写入。"
                if matches:
                    return f"当前场景已有 {matches} 个「{name}」或同义地点，未重复保存，请核对记忆页。"
                return self._tag_current_location(name)
        return self._tag_current_location(location_name)

    def _store_named_location(self, location: RobotLocation) -> bool:
        scope = getattr(self, "_context_scene", "")
        if not scope:
            return super()._store_named_location(location)
        try:
            return self._spatial_memory.tag_location_if_absent(location, expected_scope=scope) is True
        except Exception:
            return False

    def _tag_current_location(self, location_name: str) -> str:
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
        with self._task_lock:
            if getattr(self, "_context_memory_enabled", False) and self._context_action == "approach":
                return "请用 start_navigation_task 获取新画面后再接近目标。"
            if context_error := self._context_goal_error(query.strip(), "place"):
                return context_error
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
            snapshot = self._scene_snapshot(task.context_scene)
        except Exception as exc:
            return self._close_without_motion(task, f"Memory snapshot failed: {exc}")
        locations = snapshot.get("locations", []) if isinstance(snapshot, dict) else []
        exact = [
            row for row in locations if isinstance(row, dict) and row.get("name") == task.query
        ]
        candidates: list[_Candidate] = []
        if not self._exact_context_place_matches(task.context_action, task.query, locations):
            return self._close_without_motion(task, "当前场景已无法唯一确认目标，请指定已保存地点。")
        if exact:
            task.goal_type = "place"
        for row in exact:
            metadata = self._exact_tag_metadata(task.query, row, prefer_session=task.context_action not in ("revisit", "home"))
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
        if task.context_action == "approach":
            return "靠近所指目标需要当前画面中的目标和新鲜深度信息。"
        if task.visual_only():
            return "Error: visual approach needs a new target point in the current frame, not memory."
        fresh_search = task.context_action == "direct" and (
            is_search_request(self._last_human_input) or bool(task.view_requirement)
        )
        if fresh_search and query.strip().casefold() != task.query.casefold():
            return "Error: search_memory must use the current search target."
        if task.context_scene and task.goal_type == "place" and query.strip() != task.query:
            return "请使用已经确认的已保存地点名称。"
        if task.context_action in ("revisit", "home") and query.strip() != task.query:
            return "请使用已经确认的已保存地点名称。"
        # Scene-scoped persistent memory must be explicitly selected by the launcher.
        if not os.getenv("DIMOS_NX_SCENE_MEMORY") and query.strip() not in getattr(
            self, "_session_tags", {}
        ):
            return "Error: no selected scene memory; historical poses cannot be used."
        try:
            snapshot = self._scene_snapshot(task.context_scene)
            locations = snapshot.get("locations", [])
            exact = [
                row
                for row in locations
                if isinstance(row, dict) and row.get("name") == query.strip()
            ]
            if not self._exact_context_place_matches(task.context_action, task.query, locations):
                return self._close_without_motion(task, "当前场景已无法唯一确认目标，请指定已保存地点。")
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
            if not self._scene_current(task.context_scene):
                return self._close_without_motion(task, "场景已改变或无法确认，未采用历史图像。")
            candidates = []
            candidate_images = []
            for row in exact:
                metadata = self._exact_tag_metadata(query.strip(), row, prefer_session=task.context_action not in ("revisit", "home"))
                candidate = self._add_candidate(task, "saved_location", 1.0, metadata)
                if candidate and not task.visited_view(candidate):
                    candidates.append(candidate)
            for row in rows or []:
                if isinstance(row, dict):
                    thumbnail = previews.get(row.get("id"))
                    if not thumbnail:
                        continue
                    candidate = self._add_candidate(
                        task, "visual_memory", self._score(row), self._metadata(row)
                    )
                    if candidate and not task.visited_view(candidate):
                        if task.find_only and task.redundant_view(candidate, candidates + task.reached_views):
                            with self._task_lock:
                                self._candidates.pop(candidate.candidate_id, None)
                            continue
                        candidates.append(candidate)
                        thumbnail = previews.get(row.get("id"))
                        if thumbnail and not fresh_search:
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
            if task.find_only:
                return "No distinct historical views. Use search_frontiers within budget or finish unsuccessfully."
            return "No valid candidates found; no motion was sent."
        summary = "\n".join(
            f"{c.candidate_id}: {c.source}, score={c.score:.3f}, observation_pose=({c.x:.2f}, {c.y:.2f}, {c.z:.2f}), frame={c.frame_id}"
            for c in candidates
        )
        if candidate_images:
            return {"__dimos_tool_image__": True, "text": summary, "image": candidate_images}
        if fresh_search:
            if task.find_only:
                summary = "\n".join(
                    f"{c.candidate_id}: {c.source}, score={c.score:.3f}, "
                    f"observation_pose=({c.x:.2f}, {c.y:.2f}, {c.z:.2f}), yaw_deg={math.degrees(c.yaw):.0f}, "
                    f"frame={c.frame_id}" for c in candidates
                )
            return "Historical viewpoints only. Verify with a new live image after arrival.\n" + summary
        return summary

    def _exact_tag_metadata(self, name: str, row: dict[str, Any], *, prefer_session: bool = True) -> dict[str, Any]:
        if prefer_session and name in getattr(self, "_session_tags", {}):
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
    def query_semantic_map(self, term: str = "") -> str:
        """Look up scene visual labels, returning historical observer poses only. Empty = recent."""
        with self._task_lock:
            if self._area_memory is None:
                return "Semantic exploration disabled."
            records = self._area_memory.lookup(term)
            views = self._area_memory.nodes
        try:
            areas = self._visual_goal.semantic_areas({"views": views, "query": term})
        except Exception:
            areas = {"areas": [], "reason": "map unavailable"}
        return json.dumps({**areas, "historical_views": records,
                           "note": "观察位姿和区域中心非目标坐标。历史标签不代表已巡检或当前仍可见。"},
                          ensure_ascii=False)

    def _exploration_context(self, task: _Task) -> dict[str, Any]:
        from dimos.agents.skills.site_inspection import describe_exploration_view

        memory = self._area_memory
        with self._task_lock:
            pose, image, key = task.observation_pose, task.observation, task.observation_id
            describe = (
                self._valid_task() is task and not task.segment_active and pose and image is not None
                and task.described_id != key and task.fresh_observation()
                and pose["ts"] == image.ts and self._observation_pose_is_current(pose)
                and self._stationary_for_save() and not memory.recent(pose)
            )
            if describe:
                task.described_id = key
                task.describing = True
                task.moved_during_description = False
        if describe:
            try:
                sectors, hints = describe_exploration_view(self._verifier_model, image, task.query)
                with self._task_lock:
                    if (self._valid_task() is task and not task.segment_active
                            and not task.moved_during_description
                            and task.observation_id == key and task.fresh_observation()
                            and self._observation_pose_is_current(pose) and self._stationary_for_save()
                            and self._scene_current(task.context_scene)):
                        memory.record(pose, sectors)
                        task.semantic_hints = hints
            except Exception as exc:
                logging.getLogger(__name__).warning("View labels unavailable (%s)", type(exc).__name__)
            finally:
                with self._task_lock:
                    task.describing = False
        with self._task_lock:
            return {"query": task.query, "views": memory.nodes, "hints": task.semantic_hints}

    @skill
    def search_frontiers(self) -> Any:
        """Find reachable unexplored observation points for an explicitly requested exploration or search."""
        return self._search_frontiers()

    def _search_frontiers(self, return_candidates: bool = False, *, expected_task: _Task | None = None) -> Any:
        if _is_relative_request(self._last_human_input):
            return "Error: use move_relative for this request; other navigation is unavailable."
        def terminal(message: str) -> dict[str, Any]:
            return self._terminal_payload(message, "failed")

        task = self._valid_task()
        if expected_task is not None and task is not expected_task:
            return "Error: original search no longer active."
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
        semantic = None
        if getattr(self, "_area_memory", None) is not None:
            if task.describing:
                return "Error: wait for the current area assessment."
            semantic = self._exploration_context(task)
            if self._valid_task() is not task or task.segment_active or not self._scene_current(task.context_scene):
                return "Error: search changed during area assessment."
            if task.moved_during_description:
                return fail("pose changed during area assessment", "探索已停止：观察期间位姿变化。")
            if self._odom_error() or self._latest_odom is None:
                return fail("fresh odometry unavailable", "探索已停止：定位数据不可用或已过期。")
        odom = self._latest_odom
        try:
            lookup = self._visual_goal.frontier_candidates
            x, y = odom.position.x, odom.position.y
            if task.pit_patrol or semantic:
                excluded = [list(p) for p in task.visited_frontiers + task.failed_positions]
                result = (lookup(x, y, task.pit_patrol, excluded, semantic) if semantic
                          else lookup(x, y, True, excluded))
            else:
                result = lookup(x, y)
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
            annotations = {}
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
                    if row.get("semantic"):
                        annotations[candidate.candidate_id] = row["semantic"]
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
            if candidate.candidate_id in annotations:
                lines[-1] += " historical clues=" + json.dumps(
                    annotations[candidate.candidate_id], ensure_ascii=False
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

    def _review_before_search_move(self, task: _Task) -> str | dict[str, Any] | None:
        """A good live view takes priority over leaving for a historical pose."""
        from dimos.agents.skills.site_inspection import classify_object

        with self._task_lock:
            if (self._valid_task() is not task or task.segment_active or task.phase == "assessing"
                    or not self._stationary_for_save() or not self._scene_current(task.context_scene)):
                return "Error: search is not stationary or no longer current; no motion sent."
            image, pose, obs = task.observation, task.observation_pose, task.observation_id
            if (not obs or image is None or not task.fresh_observation()
                    or not self._observation_pose_is_current(pose)):
                return "Error: obtain a fresh stationary observation before moving; no motion sent."
            if task.view_failure or task.depth_refresh_frame == obs:
                return self._visible_search_instruction(task)
            review = task.reviewed_frame != obs
            if review:
                previous = task.phase
                task.phase = "assessing"
                task.moved_during_assessment = False
        if review:
            try:
                status, _ = classify_object(self._verifier_model, image, task.query, preview=True)
            except Exception:
                status = "unavailable"
            with self._task_lock:
                if (self._valid_task() is not task or task.observation_id != obs
                        or task.phase != "assessing" or task.segment_active):
                    return "Error: search superseded; no motion sent."
                task.phase = previous
                trace("search_view_check", task.context_owner, task.input_generation,
                      task_id=task.task_id, observation_id=obs, status=status)
                if (task.moved_during_assessment or not self._stationary_for_save()
                        or not task.fresh_observation() or not self._observation_pose_is_current(pose)
                        or not self._scene_current(task.context_scene) or status == "unavailable"):
                    return self._close_without_motion(task, "出发前画面核验失败或位姿改变，未下发移动。")
                task.reviewed_frame = obs
                if status == "confirmed":
                    task.visible_frame = obs
                elif status == "uncertain":
                    task.uncertain_frame = obs
        with self._task_lock:
            if (self._valid_task() is not task or task.observation_id != obs
                    or task.phase == "assessing" or task.segment_active):
                return "Error: search superseded; no motion sent."
            # A failed depth lookup followed by an inconclusive review is not
            # evidence that the object is absent. Do not depart for a memory.
            if (task.visible_frame != obs and task.uncertain_frame != obs
                    or len(task.unsupported_image_points) < 2):
                return self._visible_search_instruction(task)
            if task.depth_refreshed or task.observe_calls >= self._max_observations_per_task:
                return self._close_without_motion(
                    task, "no_target_surface：当前目标缺少可靠深度，已停止，未前往其他探索点。"
                )
            task.depth_refreshed = True
            task.observe_calls += 1
            task.phase = "assessing"
            task.moved_during_assessment = False
        return self._refresh_depth_observation(task, obs)

    @staticmethod
    def _visible_search_instruction(task: _Task) -> str | None:
        if task.view_failure or (task.depth_refresh_frame and task.depth_refresh_frame == task.observation_id):
            return (f"{task.view_failure or 'Depth refresh'}: no motion sent. "
                    "Use navigate_to_visual_point on this same object or finish unsuccessfully.")
        if (task.uncertain_frame and task.uncertain_frame == task.observation_id
                and task.unsupported_image_points):
            return ("Target uncertain after depth rejection. No motion sent. "
                    "Recheck the same object with navigate_to_visual_point or finish unsuccessfully.")
        if task.visible_frame and task.visible_frame == task.observation_id:
            if task.find_only and not task.unsupported_image_points:
                return (f"Target visible in observation_id={task.observation_id}. No motion sent. "
                        "Use finish_navigation_task(success=True, reason=...) for stopped verification. "
                        "Do not approach or travel to a memory or frontier.")
            return (f"Target visible in observation_id={task.observation_id}. No motion sent. "
                    "Use navigate_to_visual_point on the visible object, not a memory or frontier. "
                    "If localization is unsafe, finish unsuccessfully.")
        return None

    @skill
    def navigate_to_candidate(self, candidate_id: str) -> str | dict[str, Any]:
        """Navigate one bounded segment toward a candidate from the active task.

        Args:
            candidate_id: Opaque ID returned by memory search or frontier search for this active task.
        """
        with self._task_lock:
            task = self._valid_task()
            candidate = self._candidates.get(candidate_id)
            if task and task.visual_binding is not None:
                return "Error: visual goal is single-use. Recheck the stopped frame with navigate_to_visual_point."
        if (task and task.live_search and candidate and candidate.task_id == task.task_id
                and candidate.source in ("visual_memory", "saved_location", "frontier")):
            refusal = self._review_before_search_move(task)
            if refusal:
                return refusal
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
            if task.visual_binding is not None:
                if (task.visual_binding != (candidate_id, task.observation_id)
                        or task.confirmed_arrival() or task.candidate_id == candidate_id):
                    return "Error: visual goal expired; use navigate_to_visual_point on the stopped frame."
                if not self._stationary_for_save() or not task.fresh_observation():
                    return self._close_without_motion(task, "无法确认静止或画面时效，未下发移动。")
            if getattr(self, "_context_stop_required", False) and not task.segment_active:
                return "Error: planner stop has not been confirmed; no motion sent."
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
            if task.drawer_lap and (
                candidate.yaw != task.drawer_lap.yaw(task.perimeter_index)
                or not self._scene_current(task.drawer_lap.scope)
            ):
                return "Error: cabinet patrol heading or scene changed."
            if task.perimeter_route and (candidate.x, candidate.y) != task.perimeter_route[task.perimeter_index]:
                return "Error: perimeter must follow its surveyed route."
            if task.inspection and candidate.source != "saved_location":
                return "Error: inspection requires an exact saved location."
            if task.context_action == "revisit" and candidate.source != "saved_location":
                return "Error: revisit requires the exact saved observation place."
            if (task.context_action == "approach" or task.visual_only()) and candidate.source != "visual":
                return "Error: approach requires new visual localization."
            if task.segment_active:
                return "Error: a navigation segment is already active."
            if task.view_failure and candidate.source != "visual":
                return "Error: rejected observation pose; no motion sent. Recheck the same target or stop."
            if task.live_search and candidate.source in ("visual_memory", "saved_location", "frontier"):
                refusal = self._visible_search_instruction(task)
                if refusal:
                    return refusal
                if (not task.reviewed_frame or task.reviewed_frame != task.observation_id
                        or not task.fresh_observation() or not self._stationary_for_save()
                        or not self._observation_pose_is_current(task.observation_pose)
                        or not self._scene_current(task.context_scene)):
                    return "Error: search observation changed; review again before moving."
            if candidate.source in ("visual_memory", "saved_location", "visual") and task.visited_view(candidate):
                trace("viewpoint_rejected", task.context_owner, task.input_generation,
                      task_id=task.task_id, candidate_id=candidate_id, reason="already_reached")
                return ("Error: already_reached; no motion sent. This viewpoint was reached in this task. "
                        "Use a different supported visual point or another unvisited viewpoint, "
                        "or finish_navigation_task(success=False). Do not cancel to switch viewpoints.")
            if task.context_action in ("home", "revisit") or (
                task.context_scene and (task.patrol or candidate.source == "saved_location")
            ):
                if not self._saved_candidate_is_current(task, candidate):
                    return self._close_without_motion(task, "已保存地点有变化，请重新指定地点。")
            if not self._scene_current(task.context_scene):
                return self._close_without_motion(task, "场景已改变或无法确认，未下发目标。")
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
            if task.context_scene:
                self._context_stop_required = True
            try:
                if candidate.source == "relative":
                    accepted = self._navigation_spec.set_direct_goal(goal)
                elif task.perimeter_route:
                    accepted = self._navigation_spec.set_goal(
                        goal, known_free_only=True, forbidden_boundary=task.perimeter_forbidden,
                        footprint_radius_m=task.perimeter_radius_m,
                        **({"stop_on_blocked": True} if task.drawer_lap else {}),
                    )
                elif task.pit_patrol:
                    accepted = self._navigation_spec.set_goal(goal, known_free_only=True)
                elif task.visual_binding is not None:
                    accepted = self._navigation_spec.set_goal(
                        goal, known_free_only=True, footprint_radius_m=task.visual_radius_m,
                        stop_on_blocked=task.stop_on_failure,
                    )
                elif task.stop_on_failure:
                    accepted = self._navigation_spec.set_goal(goal, stop_on_blocked=True)
                else:
                    accepted = self._navigation_spec.set_goal(goal)
                if accepted is not True and accepted is not False:
                    raise RuntimeError("missing planner acknowledgement")
            except Exception as exc:
                # Dispatch may have reached the planner even if its RPC response was lost.
                stopped = self._try_stop_planner()
                task.segment_active = False
                task.active = False
                task.phase = "failed"
                task.last_result = {
                    "status": "failed", "stop_confirmed": stopped,
                    "reason": "navigation interface error" if stopped else "导航停止未获确认，请现场接管。",
                }
                self._record_terminal(task)
                return f"Error: failed to send navigation segment ({type(exc).__name__}). {task.last_result['reason']}"
            if accepted is False:
                stopped = self._try_stop_planner()
                task.segment_active = False
                task.active = False
                task.phase = "failed"
                task.last_result = {
                    "status": "failed", "stop_confirmed": stopped,
                    "reason": ("navigation interface rejected segment" if stopped
                               else "导航拒绝目标且停止未获确认，请现场接管。"),
                }
                self._record_terminal(task)
                return "Error: " + task.last_result["reason"]
            segment_started = time.monotonic()
            remaining = min(self._segment_timeout_sec, task.deadline - segment_started)
            if remaining <= 0:
                stopped = self._try_stop_planner()
                cancel.set()
                task.segment_active = False
                task.active = False
                task.phase = "failed"
                task.last_result = {"status": "timed-out", "reason": "task deadline expired"}
                if not stopped:
                    task.last_result.update(stop_confirmed=False, reason="规划超时且停止未获确认，请现场接管。")
                self._record_terminal(task)
                if not stopped:
                    return task.last_result["reason"]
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
                f"distance checkpoint at {self._segment_limit(task):.1f} m. "
                "Await the result before choosing the next step."
            ),
        }

    def _segment_limit(self, task: _Task) -> float:
        if task.visual_binding is not None:
            # A stopped VLM check is required after each bounded section. Keep
            # every visual section within one metre even when the generic route
            # cap is configured higher.
            return min(1.0, self._max_segment_distance)
        return self._max_segment_distance

    def _current_segment(self, task: _Task, cancel: threading.Event) -> bool:
        """The segment's cancellation token changes even for a retry of the same waypoint."""
        return (
            self._task is task and task.active and task.segment_active
            and task.cancel is cancel and not cancel.is_set()
            and task.input_generation == self._human_input_count and not self._turn_fenced
        )

    def _sample_search_frame(
        self, task: _Task, cancel: threading.Event, hit: threading.Event, started: float,
    ) -> None:
        """At most one inference in flight. No queued frames or robot calls in the worker."""
        with self._task_lock:
            now = time.monotonic()
            tracking = task.source == "visual" and task.visual_anchor is not None
            if (not self._current_segment(task, cancel)
                    or not (tracking or (task.live_search and task.source in (
                        "visual_memory", "saved_location", "frontier"
                    )))
                    or task.patrol or task.pit_patrol or task.perimeter_route or task.inspection
                    or task.sighting_stops >= 2 or task.scan_count >= 18
                    or task.steps >= self._step_budget(task) or now < task.scan_after
                    or now >= task.deadline or hit.is_set()):
                return
            image, received = self._latest_image, self._latest_image_received_monotonic
            stamp = getattr(image, "ts", None)
            if (received is None or received <= started or not 0 <= now - received <= 0.8
                    or not isinstance(stamp, (float, int)) or not -0.1 <= time.time() - stamp <= 0.8
                    or stamp <= max(task.scan_stamp, getattr(task.observation, "ts", 0.0))
                    or not self._scan_lock.acquire(blocking=False)):
                return
            task.scan_after, task.scan_stamp = now + 1.5, stamp
            task.scan_count += 1
            segment = task.segment_id

        def check() -> None:
            try:
                from dimos.agents.skills.site_inspection import classify_object

                try:
                    status, _ = classify_object(self._verifier_model, image, task.query, preview=True)
                except Exception:
                    status = "unavailable"
                with self._task_lock:
                    valid = (self._current_segment(task, cancel) and task.phase == "navigating"
                             and task.segment_id == segment and time.monotonic() < task.deadline
                             and -0.1 <= time.time() - stamp <= 4.0)
                    trace("search_scan", task.context_owner, task.input_generation,
                          task_id=task.task_id, segment_id=segment, image_ts=stamp,
                          status=status, valid=valid, latency_ms=int((time.monotonic() - now) * 1000))
                    if valid and (status == "not_visible" if tracking else status == "confirmed"):
                        hit.set()
            finally:
                self._scan_lock.release()

        try:
            threading.Thread(target=check, name="nx-search-preview", daemon=True).start()
        except RuntimeError:
            self._scan_lock.release()
            logging.getLogger(__name__).warning("Could not start search preview")

    def _settle_search_pause(self, task: _Task, cancel: threading.Event, stopped: float) -> bool:
        """Require independent post-cancel odometry before requesting a stopped image."""
        deadline = min(task.deadline, stopped + 1.5)
        anchor: tuple[float, float, float, float, float] | None = None
        last_ts = task.last_motion_ts
        while time.monotonic() < deadline:
            with self._task_lock:
                if not self._current_segment(task, cancel):
                    return False
                odom = self._latest_odom
                received = self._latest_odom_received_monotonic
                if (odom is not None and received is not None and received > stopped
                        and odom.ts > last_ts and not self._odom_error()):
                    x, y, z = odom.position.x, odom.position.y, odom.position.z
                    yaw = odom.orientation.to_euler().z
                    if not all(math.isfinite(v) for v in (x, y, z, yaw, odom.ts)):
                        return False
                    last_ts = odom.ts
                    if (anchor is None or math.hypot(x - anchor[0], y - anchor[1]) > 0.04
                            or abs(z - anchor[2]) > 0.04
                            or abs(math.remainder(yaw - anchor[3], math.tau)) > 0.06):
                        anchor = (x, y, z, yaw, received)
                    elif received - anchor[4] >= 0.2 and self._stationary_for_save():
                        return True
            cancel.wait(0.05)
        return False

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
        best_final_yaw_error: float | None = None
        travelled = 0.0
        planner_confirmed_arrival = False
        hit = threading.Event()
        sighting = False
        tracking = task.source == "visual" and task.visual_anchor is not None
        strict = task.drawer_lap is not None or (
            task.stop_on_failure and not task.pit_patrol and task.source != "relative"
        )
        limit = self._segment_limit(task)
        while time.monotonic() < end:
            with self._task_lock:
                if not self._current_segment(task, cancel):
                    return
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
                    reached = self._navigation_spec.is_goal_reached() is True
            except Exception:
                result, result_time = "failed: navigation interface error", time.monotonic()
                break
            state = state.value if isinstance(state, NavigationState) else str(state).lower()
            if state not in (NavigationState.IDLE.value, "idle"):
                saw_active = True
            if not reached and (task.live_search or (
                tracking and getattr(self, "_live_search_enabled", False)
            )) and state == NavigationState.FOLLOWING_PATH.value:
                self._sample_search_frame(task, cancel, hit, started)
                if hit.is_set() and not tracking:
                    result, sighting = "partial", True
                    break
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
                if task.source != "relative" and distance <= 0.25:
                    # Near the destination, count convergence, not repeated yaw oscillations.
                    error = abs(math.remainder(goal.orientation.to_euler().z - yaw, math.tau))
                    if best_final_yaw_error is None or best_final_yaw_error - error >= 0.03:
                        best_final_yaw_error = error
                        last_progress = time.monotonic()
                    turn_yaw = yaw
                elif (state == NavigationState.FOLLOWING_PATH.value or task.source == "relative") and turn_yaw is not None:
                    delta = abs(math.atan2(math.sin(yaw - turn_yaw), math.cos(yaw - turn_yaw)))
                    if delta >= 0.05:
                        turn_yaw = yaw
                        if turn_progress < 2 * math.pi:
                            turn_progress += delta
                            last_progress = time.monotonic()
                # Do not cancel the final turn at the distance checkpoint. Keep
                # timeout, no-progress and an absolute overrun guard in effect.
                near_turn = (tracking or task.drawer_lap is not None) and distance <= 0.25 and travelled < limit + 0.30
                if (task.source != "relative" and not near_turn
                        and (travelled >= limit or (tracking and hit.is_set()))):
                    result, result_time = "partial", time.monotonic()
                    break
                if (
                    time.monotonic() - started >= self._turn_grace_sec
                    and time.monotonic() - last_progress >= self._no_progress_sec
                ):
                    result, result_time = "failed: no progress", time.monotonic()
                    yaw_change = math.remainder(yaw - task.segment_start_yaw, math.tau)
                    stalled = progress < 0.02 and travelled < 0.05 and abs(yaw_change) < 0.03 and turn_progress < 0.05
                    if stalled and task.context_scene and (tracking or task.drawer_lap is not None):
                        result += "。里程计未检测到有效平移或转向，请检查站立状态、Relay、Gateway 和速度输出。"
                    trace("progress_timeout", task.context_owner, task.input_generation,
                          task_id=task.task_id, segment_id=task.segment_id, planner_state=state,
                          distance_m=distance, best_final_yaw_error_rad=best_final_yaw_error,
                          stalled=stalled, displacement_m=progress, travelled_m=travelled,
                          yaw_delta_rad=yaw_change, turn_progress_rad=turn_progress)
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
            if task.source != "relative" and (saw_active or strict) and state in (NavigationState.IDLE.value, "idle"):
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
                    # The monitor can set the arrival flag between the state and pose reads.
                    # Surveyed laps also run without conversation memory.
                    if task.context_scene or task.pit_patrol or task.inspection:
                        try:
                            planner_confirmed_arrival = self._navigation_spec.is_goal_reached() is True
                        except Exception:
                            result = "failed: navigation interface error"
                            break
                        if not planner_confirmed_arrival:
                            result = "failed: idle without confirmed arrival"
                            break
                    result = "arrived"
                else:
                    result = "failed"
                break
            cancel.wait(min(0.2, max(0.0, end - time.monotonic())))
        with self._task_lock:
            if not self._current_segment(task, cancel):
                return
            if result == "arrived" and task.source == "frontier":
                task.visited_frontiers.append((goal.position.x, goal.position.y))
            if result != "arrived":
                result_time = time.monotonic()
                if not self._try_stop_planner():
                    # No observation, retry or next waypoint until the planner acknowledges stop.
                    cancel.set()
                    task.active = task.segment_active = False
                    task.phase = "failed"
                    task.last_result = {
                        "status": "failed", "segment_id": task.segment_id, "stop_confirmed": False,
                        "reason": f"{result}。导航停止未获确认，请现场接管。",
                    }
                    task.attempts.append(dict(task.last_result))
                    self._record_terminal(task)
                    self._send_agent_message(task.last_result["reason"], None)
                    return
                if strict:
                    # A local stop may race the measured-distance checkpoint.
                    try:
                        blocked = self._navigation_spec.get_blocked_reason()
                    except Exception:
                        blocked = "planner_status_unavailable"
                    if blocked != "":
                        if isinstance(blocked, str) and blocked.startswith("arrival_"):
                            result = f"failed: 到达复核未通过（{blocked}），已停下，未验收观察位。"
                        else:
                            result = f"failed: 路径受阻或规划异常（{blocked}），已停止，不再重试。"
                        sighting = False
                if sighting:
                    task.sighting_stops += 1
                    result_time = time.monotonic()
                    trace("search_pause", task.context_owner, task.input_generation,
                          task_id=task.task_id, segment_id=task.segment_id, image_ts=task.scan_stamp)
                if result != "partial":
                    task.failed_candidates.append(task.candidate_id or "")
                    task.failed_positions.append((goal.position.x, goal.position.y))
                    if task.perimeter_route or task.stop_on_failure or tracking:
                        terminal_failure = True
                    elif task.pit_patrol and task.source == "frontier" and result in ("failed", "failed: no progress"):
                        task.phase = "recovering"
                    elif not task.patrol and task.source != "relative" and result == "failed: no progress" and task.recoveries < 1:
                        task.recoveries += 1
                        task.phase = "recovering"
                    else:
                        terminal_failure = True
            elif task.context_scene:
                self._context_stop_required = False
            if task.phase != "recovering":
                task.phase = "failed" if terminal_failure else "observing"
            current = self._latest_odom
            pose = "unavailable"
            if current is not None and current.frame_id == self._goal_frame_id:
                pose = f"({current.position.x:.2f}, {current.position.y:.2f}, {current.position.z:.2f}) frame={current.frame_id}"
        drawer_stop = task.drawer_lap is not None and result == "arrived"
        check_stop = drawer_stop or sighting or (tracking and result in ("partial", "arrived"))
        settled = not check_stop or self._settle_search_pause(task, cancel, time.monotonic())
        if check_stop and settled:
            result_time = time.monotonic()
        image = self._wait_for_post_result_image(result_time, cancel) if settled else None
        if image is None:
            with self._task_lock:
                current_task = self._current_segment(task, cancel)
                if current_task:
                    task.active = False
                    task.phase = "failed"
                    result = (f"failed: {result}; no fresh post-result camera image" if settled
                              else "failed: search pause not stable; 未确认停稳，请现场检查。")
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
            current_task = self._current_segment(task, cancel)
            if current_task:
                if result == "arrived" and (task.pit_patrol or task.inspection or tracking):
                    latest = self._latest_odom
                    still_at_goal = (
                        latest is not None and latest.frame_id == self._goal_frame_id
                        and math.hypot(latest.position.x - goal.position.x,
                                       latest.position.y - goal.position.y) <= 0.25
                    )
                    if not planner_confirmed_arrival or not full or self._odom_error() or not still_at_goal:
                        terminal_failure = True
                        full_reached = False
                        result = "failed: arrival pose no longer confirmed after camera capture"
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
                if check_stop and task.active and (
                    not self._stationary_for_save() or not task.fresh_observation()
                    or not self._observation_pose_is_current(task.observation_pose)
                    or not self._scene_current(task.context_scene)
                ):
                    task.active = False
                    task.phase = "failed"
                    result = "failed: search pause image or pose changed"
                current = self._latest_odom
                if check_stop and current is not None and current.frame_id == self._goal_frame_id:
                    # The robot may have coasted after the cancellation acknowledgement.
                    p = current.position
                    pose = f"({p.x:.2f}, {p.y:.2f}, {p.z:.2f}) frame={current.frame_id}"
                if (full_reached and planner_confirmed_arrival and task.goal_type == "object"
                        and not task.pit_patrol and not task.patrol and not task.relative_request
                        and task.source in ("visual_memory", "saved_location", "visual")):
                    candidate = self._candidates.get(task.candidate_id or "")
                    if candidate is not None:
                        task.reached_views.append(candidate)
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
                if (tracking or (sighting and task.find_only)) and task.active:
                    actions = ["verify", "stop"] if full_reached or task.find_only else ["relocalize", "stop"]
                travelled = task.travelled_distance
                task.last_result = {
                    "task_id": task.task_id,
                    "segment_id": task.segment_id,
                    "status": result,
                    "full_candidate_reached": full_reached,
                    "search_sighting": sighting,
                    "visual_checkpoint": tracking and result == "partial",
                    "planner_confirmed_arrival": planner_confirmed_arrival,
                    "reason": result,
                    "start_pose": task.segment_start,
                    "final_pose": pose,
                    "goal_yaw_error_rad": (
                        math.remainder(goal.orientation.to_euler().z - current.orientation.to_euler().z,
                                       math.tau) if current is not None else None
                    ),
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
                trace("segment_end", task.context_owner, task.input_generation,
                      task_id=task.task_id, result=task.last_result)
                message += (
                    f" observation_id={observation_id}, segment_id={task.segment_id}, "
                    f"start_pose={task.segment_start}, displacement={progress}, travelled_distance={travelled}, "
                    f"yaw_delta_rad={task.last_result['yaw_delta_rad']}, "
                    f"path_progress=unavailable, remaining_distance={remaining}, allowed_next_actions={actions}."
                )
                if (tracking or (sighting and task.find_only)) and task.active:
                    task.phase = "assessing"
                    task.moved_during_assessment = False
                    task.verifying_arrival = full_reached
                elif not task.pit_patrol or not task.active:
                    self._send_agent_message(message, image)
                task.segment_active = False
        if current_task and (sighting or tracking) and task.find_only and task.active:
            self._review_stationary_sighting(task, image)
            with self._task_lock:
                if (self._task is not task or self._turn_fenced or task.cancel is not cancel
                        or cancel.is_set() or task.input_generation != self._human_input_count):
                    return
                task.verifying_arrival = False
                if task.phase in ("completed", "failed"):
                    reason = task.last_result.get("terminal_reason") or task.last_result.get("reason")
                    self._send_agent_message(reason or "视觉复核已结束。", None)
            return
        if current_task and tracking and task.active:
            self._review_visual_segment(task, cancel, image, full_reached)
            return
        if current_task and task.perimeter_route:
            if drawer_stop and not self._inspect_drawer_stop(task, cancel, image):
                return
            with self._task_lock:
                if (self._pit_current(task) and task.cancel is cancel
                        and result in ("arrived", "partial")):
                    if result == "arrived":
                        task.perimeter_index += 1
                    if task.perimeter_index == len(task.perimeter_route):
                        if task.drawer_lap:
                            complete, report = task.drawer_lap.report(True)
                            self._pit_finish(task, "completed" if complete else "failed", report)
                        else:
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

    def _inspect_drawer_stop(self, task: _Task, cancel: threading.Event, image: Image) -> bool:
        """Inspect only stopped, inward-facing arrivals. A model never chooses the next goal."""
        lap = task.drawer_lap
        if lap is None:
            return False
        index = task.perimeter_index

        def aligned() -> bool:
            pose = task.observation_pose
            if (not pose or task.observation is not image or not self._stationary_image_matches(task)
                    or not task.last_result.get("full_candidate_reached")
                    or not task.last_result.get("planner_confirmed_arrival")
                    or not image.ts > lap.last_image_ts):
                return False
            x, y = pose["x"], pose["y"]
            bearing = math.atan2(lap.center[1] - y, lap.center[0] - x)
            return (math.dist((x, y), lap.route[index]) <= 0.25
                    and abs(math.remainder(pose["yaw"] - lap.yaw(index), math.tau)) <= math.radians(12)
                    and abs(math.remainder(pose["yaw"] - bearing, math.tau))
                    <= math.radians(25 if lap.labels[index] == "S" else 15))

        with self._task_lock:
            if not self._pit_current(task) or task.cancel is not cancel:
                return False
            task.phase = "assessing"
            task.moved_during_assessment = False
            if not aligned():
                self._pit_finish(task, "failed", "停稳画面、位置或朝向不符合柜体巡检要求。")
                return False
        error_kind = ""
        try:
            reading = drawer_patrol.inspect_drawers(self._verifier_model, image)
        except Exception as exc:
            from dimos.agents.skills.site_inspection import visual_error_kind
            error_kind = visual_error_kind(exc)
            reading = drawer_patrol.Reading("未确认", ("未知", "未知", "未知"), "视觉服务异常或返回格式无效")
        with self._task_lock:
            if not self._pit_current(task) or task.cancel is not cancel or task.perimeter_index != index:
                return False
            try:
                unchanged = self._drawer_saved_pose(lap.scope) == lap.saved
            except ValueError:
                unchanged = False
            if not unchanged or not aligned():
                self._pit_finish(task, "failed", "巡检过程中观察点、画面或位姿已变化。")
                return False
            lap.readings[index] = reading
            lap.last_image_ts = image.ts
            trace("drawer_inspection", task.context_owner, task.input_generation, task_id=task.task_id,
                  waypoint=index, station=lap.labels[index], center_xy=lap.center, goal_yaw=lap.yaw(index),
                  image_ts=image.ts, view=reading.view, drawers=list(reading.drawers), error_kind=error_kind,
                  sweep_deg=round(math.degrees(lap.sweep), 1), pose=task.observation_pose)
            task.attempts.append({"drawer_index": index, "station": lap.labels[index],
                                  "image_ts": image.ts, "view": reading.view,
                                  "drawers": reading.drawers, "evidence": reading.evidence,
                                  "pose": task.observation_pose})
            task.phase = "observing"
            return True

    def _pit_current(self, task: _Task) -> bool:
        return (self._task is task and task.active and not self._turn_fenced
                and task.input_generation == self._human_input_count
                and time.monotonic() < task.deadline
                and not (task.cancel and task.cancel.is_set()))

    def _checkpoint_image_current(self, task: _Task, cancel: threading.Event, image: Image) -> bool:
        """Check the stopped image under the task lock after any blocking call."""
        return bool(
            self._valid_task() is task and task.cancel is cancel and not cancel.is_set()
            and task.phase == "assessing" and task.observation is image
            and not task.moved_during_assessment and task.fresh_observation()
            and self._stationary_for_save() and self._scene_current(task.context_scene)
            and self._observation_pose_is_current(task.observation_pose)
        )

    def _review_visual_segment(
        self, task: _Task, cancel: threading.Event, image: Image, full: bool,
    ) -> None:
        """Keep motion fenced while reviewing the stopped frame outside the RPC lock."""
        from dimos.agents.skills.site_inspection import classify_object

        with self._task_lock:
            if self._valid_task() is not task or task.cancel is not cancel or cancel.is_set():
                return
        if full:
            result = self._finish_object_observation(task, from_segment=True)
            with self._task_lock:
                task.verifying_arrival = False
                if (self._task is not task or task.cancel is not cancel or cancel.is_set()
                        or task.input_generation != self._human_input_count or self._turn_fenced):
                    return
                if task.active:
                    result = self._close_without_motion(task, "到达后未能核验观察位置。" + result)
                if task.phase in ("completed", "failed"):
                    self._send_agent_message(result, None)
            return
        anchor = task.observation_pose

        def current() -> bool:
            return bool(
                self._valid_task() is task and task.cancel is cancel and not cancel.is_set()
                and task.observation is image and task.phase == "assessing"
            )

        # Require two consecutive confirmations before reissuing a stopped goal.
        # No model call or camera wait may hold the lock needed for cancellation.
        history: list[str] = []
        consecutive_confirmations = 0
        for sample in range(1, 4):
            try:
                status, _ = classify_object(self._verifier_model, image, task.query, preview=True)
            except Exception:
                status = "unavailable"
            with self._task_lock:
                if not current():
                    return
                history.append(status)
                consecutive_confirmations = consecutive_confirmations + 1 if status == "confirmed" else 0
                trace("visual_recheck", task.context_owner, task.input_generation, task_id=task.task_id,
                      observation_id=task.observation_id, image_ts=image.ts, sample=sample, status=status)
                if (not self._checkpoint_image_current(task, cancel, image)
                        or not self._observation_pose_is_current(anchor)
                        or status not in ("confirmed", "uncertain", "not_visible")
                        or (sample > 1 and status != "confirmed")):
                    message = self._close_without_motion(
                        task, f"途中停稳复核未通过（{'、'.join(history)}），无法可靠跟踪同一目标，已停止接近。"
                    )
                    self._send_agent_message(message, image)
                    return
                if consecutive_confirmations >= 2:
                    break
            fresh = self._wait_for_post_result_image(time.monotonic(), cancel)
            with self._task_lock:
                if not current():
                    return
                if not self._replace_stationary_image(task, image, fresh, anchor):
                    message = self._close_without_motion(task, "途中未取得同一静止位置的新帧，已停止接近。")
                    self._send_agent_message(message, None)
                    return
                image = task.observation
        with self._task_lock:
            if not current():
                return
            if (not self._checkpoint_image_current(task, cancel, image)
                    or not self._observation_pose_is_current(anchor)):
                message = self._close_without_motion(task, "停看后画面、场景或位姿已变化，已停止接近。")
                self._send_agent_message(message, None)
                return
            # Keep validation, binding and dispatch under the same task lock.
            # The model checks visibility only. Never change the original goal.
            original = self._candidates.get(task.candidate_id or "")
            if (original is None or original.source != "visual" or original.task_id != task.task_id
                    or not task.visual_binding or task.visual_binding[0] != original.candidate_id):
                message = self._close_without_motion(task, "停看后无法恢复本轮视觉目标，已停止接近。")
                self._send_agent_message(message, image)
                return
            continued = self._add_candidate(task, "visual", original.score, {
                "pos_x": original.x, "pos_y": original.y, "pos_z": original.z,
                "rot_z": original.yaw, "coordinate_frame": original.frame_id,
            })
            if continued is None:
                if self._valid_task() is task:
                    message = self._close_without_motion(task, "停看后无法重建有效视觉目标，已停止接近。")
                    self._send_agent_message(message, image)
                return
            task.phase = "observing"
            # Only the navigation entry point may mark the new candidate as used.
            task.visual_binding = (continued.candidate_id, task.observation_id)
            resumed = self._navigate_to_candidate(continued.candidate_id)
            if isinstance(resumed, dict) and resumed.get("__dimos_yield_segment__"):
                return

            # Dispatch may have replaced the cancel token and recorded failure.
            # No worker owns the callback in that case. Preserve its stop warning.
            if (self._task is not task or self._turn_fenced
                    or task.input_generation != self._human_input_count):
                return
            if task.active:
                self._close_without_motion(task, f"停看后继续接近失败，已停止。{resumed}")
            if not task.active and task.phase == "failed":
                self._send_agent_message(task.last_result.get("reason", str(resumed)), None)

    def _pit_finish(self, task: _Task, status: str, reason: str) -> None:
        with self._task_lock:
            if not self._pit_current(task):
                return
            task.active = False
            task.phase = status
            task.last_result = {"status": status, "reason": reason}
            if task.drawer_lap and task.perimeter_index == len(task.perimeter_route):
                final = task.drawer_lap.readings.get(4)
                if final and final.view == "正面":
                    task.observed_at = task.drawer_lap.last_image_ts
                    task.evidence = final.evidence
                    task.verification = "visual_confirmed" if status == "completed" else "visual_unconfirmed"
            self._record_terminal(task)
            if task.drawer_lap:
                self._send_agent_message(("巡检完成。" if status == "completed" else "巡检未通过。") + reason, None)
            else:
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
            if not self._scene_current(task.context_scene):
                self._pit_finish(task, "failed", "scene changed or unavailable")
                return
            if status == "uncertain":
                self._pit_finish(task, "failed", "visual evidence is uncertain: " + evidence)
                return
            if status == "confirmed" and (task.context_scene or getattr(self, "_area_memory", None)):
                task.observed_at = image.ts
                task.evidence = "visual_verifier: " + evidence
            if status == "confirmed" and result.get("full_candidate_reached"):
                name = f"foundation pit observation {task.task_id[:8]}"
                location = RobotLocation(name=name, position=(pose["x"], pose["y"], pose["z"]),
                    rotation=(0.0, 0.0, pose["yaw"]), metadata={"coordinate_frame": pose["frame_id"],
                    "observation_id": observation_id, "image_ts": image.ts, "evidence": evidence})
                try:
                    saved = self._store_named_location(location)
                except Exception:
                    saved = False
                if not saved:
                    self._pit_finish(task, "failed", "could not save observation point")
                    return
                task.pit_recorded = True
                if task.context_scene:
                    task.observation_name = name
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
        if task.visual_binding is not None:
            return ("Visual checkpoint only, NOT arrival. Previous candidate expired. "
                    "If the same object is clear, call navigate_to_visual_point on its solid center "
                    "using ONLY the new observation_id. Otherwise finish_navigation_task(success=False).")
        return (
            "The observation viewpoint has not been reached. "
            f"If the current route is safe, call navigate_to_candidate with candidate_id={task.candidate_id}. "
            "If that viewpoint is unsuitable, select a different safe candidate within this task "
            "or finish_navigation_task(success=False). A new image alone cannot complete the arrival."
        )

    def _result_text(self, task: _Task, step: int, result: str, pose: str, full: bool) -> str:
        if task.drawer_lap and not task.active:
            return f"柜体巡检中断，{result}"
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
        if can_continue and result == "partial" and task.visual_binding is not None:
            next_action = self._continue_observation_after_partial(task)
        elif can_continue and task.last_result.get("search_sighting"):
            next_action = (
                "Paused for a possible sighting, NOT arrival. Inspect only the attached stopped frame. "
                "If visible call navigate_to_visual_point on the same target now. Do not claim success. "
                "If absent, choose another safe search view or finish unsuccessfully."
            )
        elif task.active and full and remaining_steps == 0:
            next_action = "Motion budget reached. Verify using this arrival image and call finish_navigation_task."
        elif task.active and full and task.view_requirement:
            next_action = (
                "Check the requested viewing angle and visible details on this arrival image. "
                "Visibility alone is insufficient. If inadequate, use navigate_to_visual_point "
                "on a solid part of the object or another unvisited viewpoint if safe. "
                "Never retry a reached pose. If blocked, finish_navigation_task(success=False)."
            )
        elif can_continue and full and task.find_only:
            next_action = (
                "Only a search viewpoint was reached. If the object is clear, call "
                "finish_navigation_task(success=True, reason=...) for stopped verification. "
                "If absent, prefer an unvisited frontier over nearby repeated views. "
                "Never use an image edge for translation."
            )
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
        elif can_continue and result == "partial" and task.context_action in (
            "approach", "revisit", "home"
        ):
            condition = (
                "the target is still visible in the new image and the route is safe"
                if task.context_action == "approach"
                else "the route to the saved place is still safe"
            )
            next_action = (
                f"Full arrival is still required. If {condition}, call navigate_to_candidate "
                f"with candidate_id={task.candidate_id}. Otherwise call finish_navigation_task(success=False)."
            )
        elif can_continue and result == "partial" and (
            task.observation_name or (task.context_scene and task.goal_type == "object")
        ):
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
            if task is None or (task.context_scene and self._turn_fenced):
                return
            if task.drawer_lap and not task.active and task.perimeter_index < len(task.perimeter_route):
                text += "\n" + task.drawer_lap.report(False)[1]
                content[0]["text"] = text
            self._agent_spec.add_message(
                HumanMessage(
                    content=content,
                    additional_kwargs={
                        "dimos_navigation_task_id": task.task_id,
                        "dimos_navigation_segment_id": task.pit_mission_segment or task.segment_id,
                        "dimos_navigation_generation": task.input_generation,
                        "dimos_navigation_terminal": text if not task.active else None,
                        "dimos_navigation_status": task.phase if not task.active else None,
                        "dimos_navigation_scene": task.context_scene or None,
                    },
                )
            )
        except Exception as exc:
            logging.getLogger(__name__).warning("Could not deliver navigation feedback (%s)", type(exc).__name__)
            if self._task and self._task.context_scene:
                trace("feedback_error", self._task.context_owner, self._task.input_generation,
                      task_id=self._task.task_id, error_type=type(exc).__name__)

    def _terminal_payload(self, message: str, status: str) -> dict[str, Any]:
        payload = {"dimos_terminal": True, "message": message}
        if getattr(self, "_context_memory_enabled", False):
            payload["status"] = status
        return payload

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
            if task.visual_binding is not None:
                return "Error: use the verified stopped frame; do not replace it via observe."
            if task.view_failure or (task.live_search and (
                task.unsupported_image_points or task.depth_refresh_frame == task.observation_id
            )):
                return "Error: use the current visual retry instructions or finish unsuccessfully."
            if task.view_requirement and task.steps == 0 and (
                task.depth_refreshed or task.unsupported_image_points
            ):
                return "Error: use the current visual retry instructions or finish unsuccessfully."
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
        # Automatic visual completion must deliver its own terminal callback.
        if (self._task and self._task.task_id == task_id and self._task.verifying_arrival
                and self._task.phase in ("completed", "failed")):
            return
        try:
            self._agent_spec.invalidate_navigation(task_id)
        except Exception:
            logging.getLogger(__name__).warning("Could not invalidate navigation callback")

    def _saved_place_arrival_error(self, task: _Task) -> str | None:
        if task.last_result.get("status") != "arrived":
            return "Error: success requires geometric arrival at a candidate."
        if task.source != "saved_location":
            return "Error: place completion requires arrival at an exact saved location."
        if task.context_scene and not task.confirmed_arrival():
            return "Error: place completion requires planner-confirmed full arrival."
        candidate = self._candidates.get(task.candidate_id or "")
        current = self._latest_odom
        if (self._odom_error() or current is None or candidate is None
                or current.frame_id != self._goal_frame_id
                or not all(math.isfinite(v) for v in (current.position.x, current.position.y))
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
                station = self._candidates.get(task.candidate_id or "")
                if task.context_scene and (
                    station is None or not self._saved_candidate_is_current(task, station)
                    or self._saved_place_arrival_error(task)
                ):
                    message = self._close_without_motion(task, "返程地点或场景已变化，未确认返回。")
                    self._invalidate_callback(task.task_id)
                    return self._terminal_payload(message, task.phase)
                task.active = False
                task.phase = "completed"
                report = "\n".join(task.patrol_reports + [f"{task.query}: 已返回。"])
                task.last_result = {**task.last_result, "terminal_reason": report}
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return self._terminal_payload(report, task.phase)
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
                    return self._terminal_payload("\n".join(task.patrol_reports + [f"{task.query}: {error}"]), task.phase)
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
            # The verifier can take seconds. A moved robot or changed station must not
            # advance the patrol cursor or dispatch the next leg.
            if succeeded:
                station = self._candidates.get(task.candidate_id or "")
                current = not task.context_scene or (
                    station is not None and self._saved_candidate_is_current(task, station)
                )
                arrival_error = self._saved_place_arrival_error(task)
                if arrival_error or not current:
                    succeeded = False
                    report = arrival_error or "巡检期间站点发生变化，请重新核对地点。"
            if succeeded and task.context_scene:
                task.observed_at = image.ts
                task.evidence = "site_inspection: " + report
                self._freeze_observation(task, image)
            if task.patrol and succeeded:
                task.patrol_reports.append(f"{task.query}: {report}")
                task.patrol_index += 1
                if task.patrol_index < len(task.patrol):
                    task.query, candidate_id = task.patrol[task.patrol_index]
                    task.inspection_question = (task.patrol_questions[task.patrol_index]
                                                if task.patrol_index < len(task.patrol_questions) else "")
                    task.inspection_attempted = False
                    task.observed_at = None
                    task.evidence = ""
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
                    return self._terminal_payload(
                        "\n".join(task.patrol_reports) + f"\n{task.query}: {next_result}", task.phase
                    )
                report = "\n".join(task.patrol_reports)
            if task.patrol and not succeeded:
                report = "\n".join(task.patrol_reports + [f"{task.query}: {report}"])
            task.active = False
            task.phase = "completed" if succeeded else "failed"
            task.verification = "inspection_reported" if task.phase == "completed" else "inspection_failed"
            task.last_result = {**task.last_result, "terminal_reason": report}
            self._record_terminal(task)
            self._invalidate_callback(task.task_id)
            return self._terminal_payload(report, task.phase)

    @skill
    def finish_navigation_task(self, reason: str = "", success: bool = False) -> Any:
        """Finish an object task based on its latest fresh observation.

        Args:
            reason: Brief explanation of the outcome; required for object success.
            success: Whether the requested goal was reached.
        """
        with self._task_lock:
            task = self._valid_task()
            if task is None:
                return "Error: no active navigation task."
            if task.phase == "assessing":
                return "Error: wait for current verification or cancel the task."
            verify = (success and task.goal_type == "object" and not task.relative_request
                      and not task.pit_patrol and (task.context_scene or task.observation_name))
            if not verify:
                result = self._finish_navigation_task(task, reason, success)
                return self._finished_result(task, result)
            if not task.observation_name and not reason.strip():
                return "Error: object completion requires a reason based on the latest image."
            image = task.observation if task.find_only else None
            if task.find_only:
                if task.unsupported_image_points or task.depth_refresh_frame == task.observation_id:
                    return "Error: use the current visual retry instructions or finish unsuccessfully."
                if task.segment_active or image is None or task.phase != "observing":
                    return "Error: pure search success requires two fresh stopped images."
                task.phase = "assessing"
                task.moved_during_assessment = False
        if image is not None:
            reviewed = self._review_stationary_sighting(task, image)
            if reviewed is None:
                with self._task_lock:
                    if self._valid_task() is not task or task.phase != "observing":
                        return "Error: search cancelled or superseded."
                    return {
                        "__dimos_tool_image__": True,
                        "text": (f"Two-frame verification not confirmed. New observation_id={task.observation_id}. "
                                 "Search distinct historical or frontier viewpoints or finish unsuccessfully."),
                        "image": task.observation.agent_encode(),
                    }
            return reviewed
        result = self._finish_object_observation(task)
        return self._finished_result(task, result)

    def _finished_result(self, task: _Task, result: str) -> Any:
        if task.context_scene and not task.active and not result.startswith("Error:"):
            return self._terminal_payload(result, task.phase)
        return result

    def _finish_stop_error(self, task: _Task) -> str | None:
        """Never report completion when the planner did not acknowledge cancellation."""
        if self._try_stop_planner():
            return None
        message = "导航停止未获确认，请现场接管并检查运动状态。"
        task.phase = "failed"
        task.active = False
        task.last_result = {**task.last_result, "terminal_reason": message, "stop_confirmed": False}
        self._record_terminal(task)
        self._invalidate_callback(task.task_id)
        return message

    def _finish_navigation_task(self, task: _Task, reason: str, success: bool) -> str:
        with self._task_lock:
            if self._valid_task() is not task:
                return "Error: no active navigation task."
            if task.segment_active:
                return "Error: cannot finish while a navigation segment is active."
            if success and not self._scene_current(task.context_scene):
                success, reason = False, "场景已改变或无法确认，未采纳任务结果。"
            if not success:
                if stop_error := self._finish_stop_error(task):
                    return stop_error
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
                if stop_error := self._finish_stop_error(task):
                    return stop_error
                task.active = False
                task.phase = "completed"
                task.verification = "geometric_confirmed"
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return f"Task {task.task_id} completed; {reason}"
            if task.goal_type == "exploration":
                if not reason.strip():
                    return "Error: exploration completion requires a coverage or limit reason."
                if stop_error := self._finish_stop_error(task):
                    return stop_error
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
                if stop_error := self._finish_stop_error(task):
                    return stop_error
                task.verification = "geometric_confirmed"
                task.active = False
                task.phase = "completed"
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return f"Task {task.task_id} completed; verification={task.verification}."
            if not reason.strip():
                return "Error: object completion requires a reason based on the latest image."
            if task.context_scene and task.goal_type == "object":
                return "Error: contextual object success requires visual verification."
            if not task.fresh_observation():
                return "Error: success requires a fresh observation."
            if stop_error := self._finish_stop_error(task):
                return stop_error
            task.verification = "agent_confirmed"
            task.active = False
            task.phase = "completed"
            task.observed_at = task.observation.ts
            task.evidence = "agent_confirmed_from_fresh_image: " + reason
            task.last_result = {**task.last_result, "terminal_reason": reason}
            self._record_terminal(task)
            self._invalidate_callback(task.task_id)
            return f"Task {task.task_id} completed; verification={task.verification}."

    def _review_drawer_station(self) -> Any:
        """Verify the operator-positioned S in a surveyed scene. Never send a goal."""
        from dimos.core.global_config import global_config

        with self._task_lock:
            if (command(self._last_human_input) != drawer_patrol.REVIEW
                    or not self._context_memory_enabled or not self._context_owner
                    or not self._context_turn_current() or self._context_action != "remember"
                    or not self._context_scene or not self._scene_current(self._context_scene)
                    or os.getenv("DIMOS_NX_PIT_PERIMETER") != "1"
                    or not self._stationary_for_save() or self._odom_error()
                    or (self._task and self._task.active)):
                return "请在已加载四站配置的场景内停稳后原地复核，未移动、未保存。"
            task = self._new_task("木质抽屉柜")
            if task is None:
                return "原地复核未启动。"
            task.phase = "assessing"
            task.observation_name = drawer_patrol.SAVED
            task.view_requirement = drawer_patrol.FRONT_VIEW
        image = self._wait_for_post_result_image(task.started, task.finished)
        with self._task_lock:
            if self._valid_task() is not task:
                return "原地验收已取消。"
            if image is None:
                return self._close_without_motion(task, "无新画面，未保存。")
            observation_id = self._freeze_observation(task, image)
            pose = task.observation_pose
            if not pose or not self._stationary_image_matches(task):
                return self._close_without_motion(task, "缺少与画面同步的静止位姿，未保存。")
            try:
                data = json.loads(Path(os.environ["DIMOS_NX_PIT_BOUNDARY_FILE"]).read_text(encoding="utf-8"))
                scene_map = os.getenv("DIMOS_NX_SCENE_MAP")
                if (not isinstance(data, dict) or not scene_map or data.get("scene_map") != scene_map
                        or data.get("frame_id") != self._goal_frame_id
                        or data.get("target_name") != task.query or data.get("route_mode") != "recorded_stations"
                        or "boundary" in data or "margin_m" in data):
                    raise ValueError("四站配置与当前场景不符")
                radius = data["robot_radius_m"]
                if type(radius) not in (float, int) or not math.isfinite(radius) or radius <= 0:
                    raise ValueError("旋转半径无效")
                xy = pose["x"], pose["y"]
                task.survey = data
                _, lap = drawer_patrol.plan_drawer_lap(
                    task.context_scene, (*xy, pose["yaw"], observation_id), xy,
                    data["stations"], data["cabinet_radius_m"],
                    max(radius, global_config.robot_rotation_diameter / 2), data["clearance_m"],
                )
            except (KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
                return self._close_without_motion(task, f"无法验收当前正面站位，未保存。{exc}")
        return self._assess_stationary_pair(
            task, image, observation_id, pose, math.dist(xy, lap.center), {"surveyed_station": True}
        )

    @skill
    def remember_current_observation(self) -> Any:
        """Reverify an arrived or independently validated stationary viewpoint without motion."""
        if command(self._last_human_input) == drawer_patrol.REVIEW:
            return self._review_drawer_station()
        with self._task_lock:
            previous = getattr(self, "_rememberable_task", None)
            if (not getattr(self, "_context_memory_enabled", False) or not self._context_turn_current()
                    or self._context_action != "remember" or not self._context_owner
                    or previous is None or previous.context_owner != self._context_owner
                    or previous.context_scene != self._context_scene
                    or previous.session_id != self._session_id
                    or not self._observation_pose_is_current(previous.observation_pose)):
                tip = self._drawer_save_guidance() if drawer_patrol.SAVED in self._last_human_input else ""
                return "当前没有仍在原观察位姿的完整到达或原地验收证据，无法保存。" + tip
            if not self._stationary_for_save():
                return "机器人尚未确认静止，无法保存观察点。"
            named = re.search(r"为「([^「」\r\n]{1,100})」", self._last_human_input)
            name = named.group(1).strip() if named else f"{previous.query}观察点"
            if not name:
                return "请提供非空的观察点名称。"
            if name == drawer_patrol.SAVED and previous.query != "木质抽屉柜":
                return "上一轮目标与木质抽屉柜不符，未保存。"
            task = self._new_task(previous.query)
            if task is None:
                return "当前任务已启动、取消或未确认停止。"
            task.observation_name = name
            task.view_requirement = previous.view_requirement
            if name == drawer_patrol.SAVED:
                task.view_requirement = drawer_patrol.FRONT_VIEW
            task.remembered_arrival = previous.confirmed_arrival()
            task.stationary_view = previous.stationary_view
            task.observation_pose = previous.observation_pose
            task.phase = "assessing"
            cancel = threading.Event()
            task.cancel = cancel
        image = self._wait_for_post_result_image(task.started, cancel)
        with self._task_lock:
            if self._valid_task() is not task or cancel.is_set():
                return "Error: observation save request cancelled or replaced."
            task.phase = "observing"
            if (
                image is None or task.moved_during_assessment
                or not self._observation_pose_is_current(previous.observation_pose)
            ):
                result = self._finish_navigation_task(task, "没有新的同位姿画面，未保存观察点。", False)
                return self._finished_result(task, result)
            self._freeze_observation(task, image)
        return self._finished_result(task, self._finish_object_observation(task))

    def _finish_object_observation(
        self, task: _Task, *, from_segment: bool = False, in_place: bool = False,
    ) -> str:
        """Recheck a frozen frame without supplying the agent's conclusion or history."""
        from dimos.agents.skills.site_inspection import classify_object

        with self._task_lock:
            if self._valid_task() is not task:
                return "Error: no active navigation task."
            if in_place and (task.phase != "assessing" or task.moved_during_assessment
                             or task.last_result.get("status") != "stationary_review"
                             or task.last_result.get("observation_id") != task.observation_id):
                return self._close_without_motion(task, "原地复核已中断，未移动或保存。")
            if task.segment_active or (task.phase == "assessing" and not (from_segment or in_place)):
                return "Error: wait for the current motion or visual verification."
            if from_segment and (not task.verifying_arrival or task.moved_during_assessment):
                return "Error: arrival verification interrupted."
            if task.observation_name and task.last_result.get("status") == "partial":
                return f"Error: {self._continue_observation_after_partial(task)}"
            observation_id = task.observation_id
            image, pose = task.observation, task.observation_pose
            if task.unsupported_image_points:
                return "Error: no_target_surface. Obtain a new observation or finish unsuccessfully."
            if (not in_place and not task.remembered_arrival and not task.stationary_view
                    and (task.context_action == "approach" or task.visual_only()) and task.source != "visual"):
                return "Error: full arrival required at a visual goal before confirming the approach."
            requires_arrival = (
                task.observation_name or task.steps or task.view_requirement or task.context_action == "approach"
                or re.search(r"到达|靠近|接近|移动到|前往|走到", self._last_human_input)
            )
            if requires_arrival and not (task.remembered_arrival or in_place or task.stationary_view) and (
                not task.confirmed_arrival() or task.last_result.get("observation_id") != observation_id
            ):
                return ("Error: full arrival required with the fresh image from that segment. "
                        "Continue only if safe or finish unsuccessfully.")
            if (not task.fresh_observation() or not pose or pose.get("ts") != image.ts
                    or not self._stationary_for_save() or not self._observation_pose_is_current(pose)):
                return "Error: verification requires a fresh image and matching stationary pose."
            if not self._scene_current(task.context_scene):
                return self._finish_navigation_task(task, "场景已改变，未核验目标。", False)
            task.phase = "assessing"
            task.moved_during_assessment = False

        try:
            if task.view_requirement:
                status, evidence = classify_object(
                    self._verifier_model, image, task.query, view_requirement=task.view_requirement
                )
            else:
                status, evidence = classify_object(self._verifier_model, image, task.query)
        except Exception as exc:
            logging.getLogger(__name__).warning("Object verification failed (%s)", type(exc).__name__)
            status, evidence = "uncertain", "视觉核验服务未返回有效结果"

        with self._task_lock:
            if self._valid_task() is not task or task.observation_id != observation_id:
                return "Error: visual verification discarded because the task ended or changed."
            task.phase = "observing"
            if not self._scene_current(task.context_scene):
                return self._finish_navigation_task(task, "场景已改变或无法确认，未保存观察点。", False)
            if not task.fresh_observation() or not self._stationary_for_save():
                return self._finish_navigation_task(task, "核验画面已过期或无法确认静止，未保存观察点。", False)
            if task.moved_during_assessment or not self._observation_pose_is_current(pose):
                return self._finish_navigation_task(task, "核验期间位姿发生变化，未保存观察点。", False)
            trace("object_verification", task.context_owner, task.input_generation,
                  task_id=task.task_id, observation_id=observation_id, status=status,
                  view_required=bool(task.view_requirement), save_requested=bool(task.observation_name))
            if status != "confirmed":
                task.verification = "visual_unconfirmed"
                detail = "正面观察验收未通过" if task.view_requirement else "未能确认目标"
                return self._finish_navigation_task(task, f"{detail}，未保存观察点。依据：{evidence}", False)

            if not task.observation_name:
                if stop_error := self._finish_stop_error(task):
                    return stop_error
                task.active = False
                task.phase = "completed"
                task.verification = "visual_confirmed"
                task.observed_at = image.ts
                task.evidence = "visual_verifier: " + evidence
                if in_place:
                    task.stationary_view = True
                    task.last_result["status"] = "stationary_view_verified"
                if task.context_owner and (task.confirmed_arrival() or task.stationary_view):
                    self._rememberable_task = task
                result = (f"当前位置已通过「{task.query}」正面双帧复核，未移动、未保存。依据：{evidence}"
                          if in_place else f"本轮已根据新画面确认「{task.query}」。识别依据：{evidence}")
                task.last_result = {**task.last_result, "terminal_reason": result}
                self._record_terminal(task)
                self._invalidate_callback(task.task_id)
                return result

            if in_place:
                task.stationary_view = True
            if task.survey is not None:
                from dimos.core.global_config import global_config

                try:
                    data = json.loads(Path(os.environ["DIMOS_NX_PIT_BOUNDARY_FILE"]).read_text(encoding="utf-8"))
                    if (data != task.survey or os.getenv("DIMOS_NX_PIT_PERIMETER") != "1"
                            or data["scene_map"] != os.getenv("DIMOS_NX_SCENE_MAP")):
                        raise ValueError("四站配置已改变")
                    xy = pose["x"], pose["y"]
                    drawer_patrol.plan_drawer_lap(
                        task.context_scene, (*xy, pose["yaw"], observation_id), xy,
                        data["stations"], data["cabinet_radius_m"],
                        max(data["robot_radius_m"], global_config.robot_rotation_diameter / 2),
                        data["clearance_m"],
                    )
                except (KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
                    return self._finish_navigation_task(task, f"最终站位复核失败，未保存。{exc}", False)
            location = RobotLocation(
                name=task.observation_name,
                position=(pose["x"], pose["y"], pose["z"]),
                rotation=(0.0, 0.0, pose["yaw"]),
                metadata={"coordinate_frame": pose["frame_id"], "observation_id": observation_id,
                          "image_ts": image.ts, "evidence": evidence},
            )
            reason = "请检查同名地点和记忆服务"
            outcome = ""
            try:
                if (location.name == drawer_patrol.SAVED and task.context_action == "remember"
                        and task.query == "木质抽屉柜" and task.context_scene):
                    outcome = self._spatial_memory.save_reviewed_observation(location, task.context_scene)
                    saved = outcome in ("created", "upgraded", "verified")
                    reason = {
                        "unconfirmed": "写后读回不一致，请检查记忆服务，勿重复标记",
                        "ambiguous": "同名地点不唯一，未覆盖",
                        "different_pose": "原地点和新位姿不一致，未覆盖",
                    }.get(outcome, reason)
                else:
                    saved = self._spatial_memory.tag_location_if_absent(
                        location, expected_scope=task.context_scene or None
                    )
            except Exception as exc:
                logging.getLogger(__name__).warning("Observation save RPC failed (%s)", type(exc).__name__)
                saved = False
            task.active = False
            task.phase = "completed" if saved is True else "failed"
            task.verification = "visual_confirmed"
            task.observed_at = image.ts
            task.evidence = "visual_verifier: " + evidence
            if outcome == "verified":
                result = f"同位姿「{location.name}」已有验收记录，本轮复核通过，沿用原记录，未重复写入。"
            elif saved is True:
                if not hasattr(self, "_session_tags"):
                    self._session_tags = {}
                self._session_tags[location.name] = {
                    "pos_x": pose["x"], "pos_y": pose["y"], "pos_z": pose["z"],
                    "rot_z": pose["yaw"], "coordinate_frame": pose["frame_id"],
                }
                result = f"已确认{task.query}并保存「{location.name}」。依据：{evidence}"
            else:
                result = f"已确认{task.query}。依据：{evidence}。未确认保存「{location.name}」，{reason}。"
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
        self._stop_navigation(
            strict=True, invalidate_callback=not getattr(self, "_context_memory_enabled", False)
        )

    @rpc
    def prepare_agent_turn(self) -> None:
        with self._task_lock:
            if not getattr(self, "_context_memory_enabled", False):
                self._turn_fenced = False

    def _try_stop_planner(self) -> bool:
        try:
            return self._cancel_goal() is True
        except Exception as exc:
            logging.getLogger(__name__).warning("Planner stop failed (%s)", type(exc).__name__)
            return False

    def _cancel_goal(self) -> bool:
        # A missed stop matters even with Agent memory disabled (e.g. perimeter mode).
        self._context_stop_required = True
        cancelled = self._navigation_spec.cancel_goal() is True
        self._context_stop_required = not cancelled
        return cancelled

    def _stop_navigation(
        self, *, strict: bool = False, reason: str = "user cancelled", stop_planner: bool = False,
        invalidate_callback: bool = True,
    ) -> str:
        with self._task_lock:
            task = self._task
            if getattr(self, "_context_memory_enabled", False) and (stop_planner or (task and task.active)):
                trace("stop_request", self._context_owner, self._human_input_count,
                      task_id=task.task_id if task and task.active else None, reason=reason,
                      via_agent_tool=_tool_generation.get() is not None, stop_planner=stop_planner)
            active = task is not None and task.active
            if task is not None and active and task.cancel:
                task.cancel.set()
            needs_stop = stop_planner or getattr(self, "_context_stop_required", False) or (
                task is not None and active and task.segment_active
            )
            confirmed = not needs_stop or self._try_stop_planner()
            warning = "导航停止未获确认，请现场接管并检查运动状态。"
            if task is not None and task.active:
                # End the software task even when the physical stop is unconfirmed.
                # No delayed success may unlock a new command or advance the patrol.
                task.active = False
                task.segment_active = False
                task.phase = "cancelled"
                task.last_result = {**task.last_result, "terminal_reason": reason}
                if not confirmed:
                    task.last_result.update(stop_confirmed=False, terminal_reason=warning)
                self._record_terminal(task)
                if invalidate_callback:
                    self._invalidate_callback(task.task_id)
            if not confirmed:
                if strict:
                    raise RuntimeError(warning)
                return f"Error: navigation cancellation was not confirmed. {warning}"
            if active:
                return "Stopped navigation and cancelled the active task."
        return "Stopped navigation."

    @skill
    def stop_navigation(self) -> str:
        """Terminal cancellation, including map clicks. Never use to change viewpoint or retry."""
        with self._task_lock:
            if _tool_generation.get() is not None and not self._context_turn_current():
                return "Error: navigation turn was cancelled or superseded."
            reason = "agent cancelled" if _tool_generation.get() is not None else "user cancelled"
            return self._stop_navigation(stop_planner=True, reason=reason)

    @skill
    def get_navigation_state(self) -> str:
        """Return the navigation state and active task budget."""
        base = super().get_navigation_state()
        with self._task_lock:
            task = self._task
            if task is None or not task.active or (task.context_scene and (
                not self._context_owner or task.context_owner != self._context_owner
                or task.context_scene != self._context_scene
            )):
                return base
            return f"{base}; task_id={task.task_id}, steps={task.steps}/{self._step_budget(task)}, deadline_in={max(0.0, task.deadline - time.monotonic()):.1f}s, segment_active={task.segment_active}"

    def _on_odom(self, odom: PoseStamped) -> None:
        with self._task_lock:
            task = self._task
            if (task is not None and task.active and task.observation_pose
                    and (task.phase == "assessing" or task.describing)):
                pose = task.observation_pose
                yaw = odom.orientation.to_euler().z
                if (not all(math.isfinite(v) for v in (odom.position.x, odom.position.y, odom.position.z, yaw))
                        or abs(odom.position.z - pose["z"]) > 0.1
                        or odom.frame_id != pose["frame_id"] or math.hypot(odom.position.x - pose["x"], odom.position.y - pose["y"]) > 0.1
                        or abs(math.atan2(math.sin(yaw - pose["yaw"]), math.cos(yaw - pose["yaw"]))) > 0.1):
                    if task.describing:
                        task.moved_during_description = True
                    if task.phase == "assessing":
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
                if task.drawer_lap:
                    task.drawer_lap.track(task.last_motion_xy, xy)
                task.travelled_distance += math.hypot(
                    xy[0] - task.last_motion_xy[0], xy[1] - task.last_motion_xy[1]
                )
                task.last_motion_xy, task.last_motion_ts = xy, odom.ts
            super()._on_odom(odom)
            previous = getattr(self, "_rememberable_task", None)
            if previous is not None and not self._observation_pose_is_current(previous.observation_pose):
                self._rememberable_task = None

    def _on_color_image(self, image: Image) -> None:
        received = time.monotonic()
        with self._task_lock:
            self._latest_image = image
            self._latest_image_received_monotonic = received

    @rpc
    def start(self) -> None:
        self._latest_image_received_monotonic: float | None = None
        super().start()
        self.tf.start()
        if not self._context_memory_enabled:
            self._disposables.add(Disposable(self.human_input.subscribe(self._on_human_input)))

    @rpc
    def stop(self) -> None:
        self.stop_navigation()
        super().stop()


nx_closed_loop_navigation_skill = NXClosedLoopNavigationSkillContainer.blueprint

__all__ = ["NXClosedLoopNavigationSkillContainer", "nx_closed_loop_navigation_skill"]
