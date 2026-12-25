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
from collections import OrderedDict
from collections.abc import Iterator
import re
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from typing import Any

from dimos.agents.skills.nx_closed_loop import NXClosedLoopNavigationSkillContainer
from dimos.agents.skills.site_inspection import _parse_visual_classification
from dimos.msgs.geometry_msgs import PoseStamped, Quaternion, Vector3
from dimos.navigation.base import NavigationState


@pytest.fixture(autouse=True)
def _scene(monkeypatch: Any, tmp_path: Any) -> Iterator[None]:
    # Only deterministic verifier responses in offline tests. Failure cases override this.
    monkeypatch.setattr(
        "dimos.agents.skills.site_inspection.classify_object",
        lambda model, image, target: ("confirmed", "本帧清楚显示" + target),
    )
    monkeypatch.setenv("DIMOS_NX_SCENE_MEMORY", str(tmp_path / "scene"))
    monkeypatch.setenv("DIMOS_NX_NAVIGATION_LOG_DIR", str(tmp_path / "navlogs"))
    # Some tests intentionally finish with a task awaiting user input. Release
    # only their deadline waiters after assertions, keeping real expiry behavior.
    waiters: list[tuple[threading.Event, threading.Thread]] = []
    expire = NXClosedLoopNavigationSkillContainer._expire_task

    def tracked_expiry(skill: NXClosedLoopNavigationSkillContainer, task: Any) -> None:
        waiters.append((task.finished, threading.current_thread()))
        expire(skill, task)

    segments: list[threading.Thread] = []
    wait_for_segment = NXClosedLoopNavigationSkillContainer._wait_for_segment

    def tracked_segment(skill: NXClosedLoopNavigationSkillContainer, *args: Any) -> None:
        segments.append(threading.current_thread())
        wait_for_segment(skill, *args)

    monkeypatch.setattr(NXClosedLoopNavigationSkillContainer, "_expire_task", tracked_expiry)
    monkeypatch.setattr(NXClosedLoopNavigationSkillContainer, "_wait_for_segment", tracked_segment)
    yield
    # A cancellation acknowledgement or callback may precede the worker's return.
    for worker in segments:
        if worker is not threading.current_thread():
            worker.join(timeout=1)
            assert not worker.is_alive()
    for finished, thread in waiters:
        finished.set()
        thread.join(timeout=1)


class FakeImage:
    def __init__(self, ts: float | None = None) -> None:
        self.ts = time.time() if ts is None else ts

    def agent_encode(self) -> list[dict[str, Any]]:
        return [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ZmFrZQ=="}}]


class FakeSnapshot:
    def __init__(self, locations: list[dict[str, Any]] | None = None) -> None:
        self.locations = locations or []
        self.saved_observations: list[Any] = []
        self.scene = "selected-scene"
        self.task_events: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def get_task_memory_scope(self) -> str:
        return self.scene

    def record_task_event(self, owner: str, event: dict[str, Any], expected_scope=None) -> bool:
        if expected_scope is not None and expected_scope != self.get_task_memory_scope():
            return False
        self.task_events.setdefault((self.scene, owner), []).insert(0, event)
        return True

    def recent_task_events(self, owner: str, limit: int = 12) -> list[dict[str, Any]]:
        return self.task_events.get((self.scene, owner), [])[:limit]

    def get_visualization_snapshot(self) -> dict[str, Any]:
        return {"locations": self.locations}

    def save_reviewed_observation(self, location: Any, scope: str) -> str:
        return "created" if self.tag_location_if_absent(location, scope) else "invalid"

    def tag_location_if_absent(self, robot_location: Any, expected_scope=None) -> bool:
        if expected_scope is not None and expected_scope != self.get_task_memory_scope():
            return False
        self.saved_observations.append(robot_location)
        return True


class FakeNavigation:
    def __init__(self, *, reached: bool = True) -> None:
        self.goals: list[PoseStamped] = []
        self.known_free_flags: list[bool] = []
        self.reached = reached
        self.cancelled = False
        self.cancel_count = 0
        self.on_goal: Any = None

    def set_goal(self, goal: PoseStamped, known_free_only: bool = False,
                 stop_on_blocked: bool = False, footprint_radius_m: float | None = None) -> bool:
        self.radius = footprint_radius_m
        self.stop_on_blocked = stop_on_blocked
        self.goals.append(goal)
        self.known_free_flags.append(known_free_only)
        if self.on_goal:
            self.on_goal(goal)
        return True

    def get_blocked_reason(self) -> str:
        return ""

    def get_direct_goal_result(self) -> str:
        return "arrived" if self.reached else "running"

    def get_state(self) -> NavigationState:
        return NavigationState.FOLLOWING_PATH if not self.reached else NavigationState.IDLE

    def is_goal_reached(self) -> bool:
        return self.reached

    def cancel_goal(self) -> bool:
        self.cancelled = True
        self.cancel_count += 1
        return True


class ArrivedIdleRaceNavigation(FakeNavigation):
    def __init__(self) -> None:
        super().__init__(reached=False)
        self.state_calls = 0

    def get_state(self) -> NavigationState:
        self.state_calls += 1
        return NavigationState.FOLLOWING_PATH if self.state_calls == 1 else NavigationState.IDLE


class FakeAgent:
    def __init__(self) -> None:
        self.messages: list[Any] = []
        self.event = threading.Event()

    def invalidate_navigation(self, task_id: str) -> None:
        pass

    def add_message(self, message: Any) -> None:
        self.messages.append(message)
        self.event.set()


def _skill(
    *,
    locations: list[dict[str, Any]] | None = None,
    memory_rows: list[dict[str, Any]] | None = None,
    nav: FakeNavigation | None = None,
    image_timeout: float = 0.2,
) -> NXClosedLoopNavigationSkillContainer:
    skill = NXClosedLoopNavigationSkillContainer.__new__(NXClosedLoopNavigationSkillContainer)
    skill._goal_frame_id = "odom"
    skill._max_odom_age_sec = 1.0
    skill._require_coordinate_frame = True
    skill._similarity_threshold = 0.23
    skill._latest_odom = PoseStamped(
        frame_id="odom", position=Vector3(0.0, 0.0, 0.0), orientation=Quaternion()
    )
    skill._latest_odom_received_monotonic = time.monotonic()
    skill._latest_image = None
    # Unit tests must not lazily start the real LCM transform listener.
    skill._tf = SimpleNamespace(get=lambda *_args, **_kwargs: None)
    skill._latest_image_received_monotonic = None
    skill._skill_started = True
    skill._spatial_memory = FakeSnapshot(locations)
    skill._agent_spec = FakeAgent()
    skill._max_steps = 6
    skill._max_segment_distance = 2.0
    skill._segment_timeout_sec = 0.1
    skill._task_timeout_sec = 10.0
    skill._image_timeout_sec = image_timeout
    skill._task_lock = threading.RLock()
    skill._task = None
    skill._candidates = {}
    skill._human_input_count = 0
    skill._last_human_input = ""
    skill._last_started_input_count = None
    skill._turn_fenced = False
    nav = nav or FakeNavigation()
    skill._navigation_spec = nav
    nav.on_goal = lambda goal: (
        setattr(skill, "_latest_odom", goal),
        setattr(skill, "_latest_odom_received_monotonic", time.monotonic()),
    )
    rows = memory_rows or []
    for i, row in enumerate(rows):
        row.setdefault("id", str(i))
    skill._spatial_memory.query_by_text = lambda query, limit=5: rows  # type: ignore[method-assign]
    skill._spatial_memory.search_visualization = lambda query: [
        {"id": row["id"], "thumbnail": "data:image/jpeg;base64,ZmFrZQ=="} for row in rows
    ]  # type: ignore[method-assign]
    handlers = {
        "SpatialMemory.tag_location": lambda location, **kwargs: True,
    }
    skill.get_rpc_calls = lambda *methods: (  # type: ignore[method-assign]
        handlers[methods[0]] if len(methods) == 1 else tuple(handlers[name] for name in methods)
    )
    return skill


def _feed_images(skill: NXClosedLoopNavigationSkillContainer, stop: threading.Event) -> None:
    while not stop.is_set():
        skill._on_color_image(FakeImage())  # type: ignore[arg-type]
        time.sleep(0.005)


def _context_skill(*, locations=None, nav=None):
    skill = _skill(locations=locations, nav=nav)
    skill._context_memory_enabled = True
    skill._context_owner = ""
    skill._context_scene = ""
    skill._context_stop_required = False
    skill._context_recent = OrderedDict()
    skill._session_tags = {}
    skill._rememberable_task = None
    skill._expire_task = lambda task: None
    skill._verifier_model = "mock"
    skill._tf = SimpleNamespace(get=lambda *args, **kwargs: SimpleNamespace(
        translation=skill._latest_odom.position, rotation=skill._latest_odom.orientation,
    ))

    # Two simulated frames may share a Windows clock tick. Give each a distinct capture time.
    last_stamp = 0.0

    def fresh_image(*args):
        nonlocal last_stamp
        last_stamp = max(time.time(), last_stamp + 0.000001)
        image = FakeImage(last_stamp)
        image.data = SimpleNamespace(shape=(20, 30, 3))
        skill._on_color_image(image)
        return image

    skill._wait_for_post_result_image = fresh_image
    return skill


@pytest.mark.parametrize("text", [
    "找黑色扶手椅，到达能够清晰观察它的位置后停下，并告诉我识别依据。",
    "重新寻找扫把，必须通过本次实时相机画面确认目标，到达能够清晰观察的位置后停下，禁止直接使用历史任务的成功结果。",
    "找扫把，到达后告诉我结果。",
])
def test_explicit_search_with_qualifiers(text: str) -> None:
    skill = _context_skill()
    prepared = skill.begin_context_turn(text, 1, "a" * 64)
    assert prepared["require_search"]
    goal = "扫把" if "扫把" in text else "黑色扶手椅"
    assert skill.start_navigation_task(goal)["__dimos_tool_image__"]
    assert "Error:" in skill.finish_navigation_task("看见了", True)
    assert skill._task.active and not skill._navigation_spec.goals
    assert skill.fail_unfinished_search(0) is False
    assert skill._task.active
    assert skill.fail_unfinished_search(1)
    assert skill._task.phase == "failed"


@pytest.mark.parametrize("text", [
    "找扫把，保持原地不动", "找扫把，不移动",
    "找它", "找扫把的结果", "找扫把有结果吗？", "找扫把，别移动", "找扫把，只查记忆",
    "找它，到达能够清晰观察它的位置后停下", "开始移动", "找扫把，停下", "找扫把，先不要移动",
])
def test_search_does_not_infer_motion(text: str) -> None:
    skill = _context_skill()
    assert not skill.begin_context_turn(text, 1, "a" * 64).get("require_search")
    assert isinstance(skill.start_navigation_task("扫把"), str)
    assert not skill._navigation_spec.goals and skill._task is None


@pytest.mark.parametrize("text", [
    "找", "重新寻找", "找，到了停下", "找一下", "找扫把，只看当前画面",
    "找扫把，只观察不走动", "找扫把，原地观察", "找扫把，禁止导航",
    "找扫把，先不走", "找扫把，保持不动", "找扫把，只查询历史记录",
    "找扫把，确认一下了吗？", "找扫把，只拍照", "找扫把，暂时不动",
])
def test_search_without_specific_motion_intent(text: str) -> None:
    skill = _context_skill()
    assert not skill.begin_context_turn(text, 1, "a" * 64).get("require_search")
    assert isinstance(skill.start_navigation_task("扫把"), str)
    assert skill._task is None and not skill._navigation_spec.goals


def test_search_binds_object_to_request_not_location_or_qualifier() -> None:
    skill = _context_skill()
    text = "自主寻找黑色扶手椅，到达后自动保存名为「走廊观察点」的地点。"
    assert skill.begin_context_turn(text, 1, "a" * 64)["require_search"]
    for wrong in ("走廊观察点", "椅", "观察点", "地点", "到达"):
        assert isinstance(skill.start_navigation_task(wrong), str)
        assert skill._task is None
    assert isinstance(skill.start_navigation_task("黑色扶手椅", inspection=True, inspection_question="到达"), str)
    assert skill._task is None
    assert skill.start_navigation_task("黑色扶手椅")["__dimos_tool_image__"]
    assert skill._task.observation_name == "走廊观察点"
    assert not skill._navigation_spec.goals


@pytest.mark.parametrize("request_text, goal", [
    ("请找一下黑色扶手椅，到达后停下", "黑色扶手椅"),
    ("再找一把扫把", "扫把"),
    ("重新找「红色纸箱」并保存名为「纸箱观察点」的地点", "红色纸箱"),
    ("Please search for the chair", "chair"),
])
def test_explicit_search_retains_supported_target_forms(request_text: str, goal: str) -> None:
    skill = _context_skill()
    assert skill.begin_context_turn(request_text, 1, "a" * 64)["require_search"]
    assert skill.start_navigation_task(goal)["__dimos_tool_image__"]
    assert skill._task.exploration_allowed


def test_new_search_may_use_positions_but_never_old_task_claims_or_images(monkeypatch: Any) -> None:
    monkeypatch.setattr(
        "dimos.agents.skills.site_inspection.classify_object",
        lambda *_: ("confirmed", "旧画面中扫把的橙色刷头"),
    )
    owner = "a" * 64
    skill = _context_skill()
    memory = skill._spatial_memory
    skill.begin_context_turn("找扫把", 1, owner)
    skill.start_navigation_task("扫把")
    skill.finish_navigation_task("旧画面有橙色扫把", True)
    skill.begin_context_turn("重新找扫把", 2, owner)
    assert "旧画面" not in skill.recall_task_history()
    skill.start_navigation_task("扫把")
    memory.query_by_text = lambda *args, **kwargs: [{
        "id": "old", "similarity": 0.98,
        "metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"},
    }]
    memory.search_visualization = lambda _: [{"id": "old", "thumbnail": "old_snapshot"}]
    assert "Error:" in skill.search_memory("椅子")
    assert not skill._candidates
    candidates = skill.search_memory("扫把")
    assert isinstance(candidates, str) and "old_snapshot" not in candidates
    assert "visual_memory" in candidates and "Historical" in candidates
    assert not skill._navigation_spec.goals
    skill.begin_context_turn("上次找扫把的结果如何？", 3, owner)
    assert "旧画面" in skill.recall_task_history()


def test_direct_saved_place_rechecked_before_sending_goal() -> None:
    place = {"name": "门口", "position": {"x": 1, "y": 0}, "coordinate_frame": "odom"}
    skill = _context_skill(locations=[place])
    skill.begin_context_turn("前往门口", 1, "a" * 64)
    skill.start_navigation_task("门口", "place")
    candidate = _candidate_id(skill.search_memory("门口"))
    place["position"]["x"] = 2
    assert "变化" in skill.navigate_to_candidate(candidate)
    assert not skill._task.active and not skill._navigation_spec.goals


@pytest.mark.parametrize(("text", "goal"), [
    ("请自主移动到木质抽屉柜正面附近，寻找一个能够清晰观察三层抽屉及把手的位置。"
     "尽量使抽屉柜完整地位于相机画面中央，避免桌椅遮挡。到达后停下，"
     "使用最新相机画面评估当前位置是否适合检查每层抽屉的开合状态。暂时不要保存观察点。",
     "木质抽屉柜"),
    ("请自主寻找扫把，到达能够清晰观察扫把的位置后停下，使用到达后的最新相机画面确认目标，"
     "并告诉我识别依据。如果定位或导航失败，请停止并报告具体原因。", "扫把"),
    ("靠近木质抽屉柜，若导航失败，请停下。本轮不要保存观察点。", "木质抽屉柜"),
])
def test_object_action_scopes_save_and_conditional_stop(text: str, goal: str) -> None:
    skill = _context_skill()
    skill.begin_context_turn(text, 1, "a" * 64)
    assert skill._context_action == "direct"
    assert skill.start_navigation_task(goal)["__dimos_tool_image__"]
    assert not skill._task.observation_name
    assert not skill._navigation_spec.goals
    skill.tag_location("观察点")
    assert not skill._spatial_memory.saved_observations


@pytest.mark.parametrize("text", [
    "靠近木质抽屉柜，请停止。暂时不要保存观察点。",
    "寻找木质抽屉柜，禁止移动。若导航失败，请停止并报告具体原因。",
    "靠近木质抽屉柜，不要保存观察点，也不要动。",
    "前往木质抽屉柜，保持原地不动。暂时不要保存观察点。",
    "寻找木质抽屉柜，取消。若导航失败，请停止。",
    "暂时不要保存观察点。",
    "靠近，暂时不要保存观察点。",
    "靠近木质抽屉柜，若导航失败，请停止，然后前往大厅。",
])
def test_explicit_stop_is_never_a_navigation_modifier(text: str) -> None:
    skill = _context_skill()
    skill.begin_context_turn(text, 1, "a" * 64)
    assert "明确授权" in skill.start_navigation_task("木质抽屉柜")
    assert not skill._navigation_spec.goals


def test_current_view_is_separate_from_search_or_historical_recall() -> None:
    skill = _context_skill()
    owner = "a" * 64
    question = "当前实时画面里有黑色扶手椅吗？只检查画面，保持原地不动。"
    assert skill.begin_context_turn(question, 1, owner)["view_question"] == question
    assert not skill.begin_context_turn("它还在吗？", 2, owner)["ok"]
    assert "view_question" not in skill.begin_context_turn("总结上次看到的画面", 3, owner)
    assert skill.begin_context_turn("找扫把，用当前画面确认", 4, owner)["require_search"]
    assert not skill._navigation_spec.goals


def test_repeat_search_clears_old_status_and_offers_depth_recovery() -> None:
    owner = "b" * 64
    skill = _context_skill()
    skill.begin_context_turn("找扫把", 1, owner)
    skill.start_navigation_task("扫把")
    assert skill.finish_navigation_task("看到扫把", True)["status"] == "completed"
    assert skill.get_private_navigation_snapshot(owner)["phase"] == "completed"
    skill.begin_context_turn("重新寻找扫把，用本次相机画面确认，到达后停下。", 2, owner)
    assert skill.get_private_navigation_snapshot(owner)["phase"] == "idle"
    skill.start_navigation_task("扫把")
    skill._visual_goal = SimpleNamespace(
        locate_visual_goal=lambda *_: {"ok": False, "reason": "no_target_surface"},
        frontier_candidates=lambda *_: {"ok": True, "candidates": [{"x": 1.0, "y": 0.0, "yaw": 0.0}]},
    )
    obs = skill._task.observation_id
    assert "no_target_surface" in skill.navigate_to_visual_point(obs, [0.5, 0.45])
    result = skill.navigate_to_visual_point(obs, [0.5, 0.6])
    assert "(1.00, 0.00)" in result and "no_target_surface" in result
    assert "no_target_surface" in skill.finish_navigation_task("已到达", True)
    assert not skill._navigation_spec.goals
    assert skill._task.active


def test_denied_navigation_is_terminal_and_bare_confirmation_cannot_move() -> None:
    skill = _context_skill()
    owner = "a" * 64
    skill.begin_context_turn("找扫把，仅搜索记忆", 1, owner)
    reply = skill.invoke_context_skill(1, "start_navigation_task", ["扫把"], {})
    assert reply["dimos_terminal"] and reply["status"] == "failed"
    assert not skill.begin_context_turn("开始移动", 2, owner)["ok"]
    assert not skill._navigation_spec.goals


def test_context_broom_lifecycle_uses_fresh_goals_and_scoped_historical_evidence(monkeypatch):
    owner = "a" * 64
    skill = _context_skill(locations=[
        {"name": "home", "position": {"x": 0, "y": 0}, "coordinate_frame": "odom"},
    ])
    nav, memory, agent = skill._navigation_spec, skill._spatial_memory, skill._agent_spec
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *args: {
        "ok": True, "x": 1.0, "y": 0.0, "z": 0.0, "yaw": 0.0,
        "target_odom": [1.5, 0.0], "standoff": 0.5, "frame_id": "odom", "footprint_radius_m": 0.35,
    })
    verified = []
    monkeypatch.setattr(
        "dimos.agents.skills.site_inspection.classify_object",
        lambda model, image, query: (verified.append((image.ts, query)) or ("confirmed", "红色扫把")),
    )

    assert skill.begin_context_turn("找扫把", 1, owner)["ok"]
    assert skill.start_navigation_task("扫把")["__dimos_tool_image__"]
    found_image = skill._task.observation_id
    assert skill.finish_navigation_task("看到红色扫把", True)["status"] == "completed"
    assert not nav.goals
    for generation, text in [(2, "它什么颜色？"), (3, "不要靠近它"), (4, "靠近它了吗")]:
        facts = skill.begin_context_turn(text, generation, owner)["facts"]
        assert facts["focus_object"] == "扫把" and "resolved_target" not in facts
        assert "明确授权" in skill.start_navigation_task("扫把")
        assert "扫把" in skill.recall_task_history("扫把")
        assert not nav.goals

    assert skill.begin_context_turn("  靠近它一点。 ", 5, owner)["facts"]["resolved_target"] == "扫把"
    assert skill._last_human_input == "  靠近它一点。 "
    assert "唯一目标" in skill.start_navigation_task("水桶")
    assert skill.start_navigation_task("扫把")["__dimos_tool_image__"]
    observation_id = skill._task.observation_id
    assert found_image != observation_id
    assert "新鲜深度" in skill.search_memory("扫把")
    assert "stale" in skill.navigate_to_visual_point(found_image, [0.5, 0.5])
    skill._settle_search_pause = lambda *_: True
    assert skill.navigate_to_visual_point(observation_id, [0.5, 0.5])["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    agent.event.clear()
    arrival_ts = skill._task.observation.ts
    assert agent.messages[-1].additional_kwargs["dimos_navigation_status"] == "completed"
    assert skill._task.verification == "visual_confirmed" and not skill._task.active

    assert skill.begin_context_turn("记住这里", 6, owner)["ok"]
    assert "核验" in skill.tag_location("扫把观察点")
    assert skill.remember_current_observation()["status"] == "completed"
    assert len(verified) == 3
    assert verified[1:] == [(arrival_ts, "扫把"), (memory.saved_observations[0].metadata["image_ts"], "扫把")]
    assert verified[2][0] > arrival_ts
    assert memory.saved_observations[0].position == (1.0, 0.0, 0.0)
    assert isinstance(skill.remember_current_observation(), str)
    assert len(memory.saved_observations) == 1 and len(nav.goals) == 1
    memory.locations.append({"name": "扫把观察点", "position": {"x": 1, "y": 0}, "coordinate_frame": "odom"})

    assert skill.begin_context_turn("回家", 7, owner)["facts"]["resolved_target"] == "home"
    assert skill.start_navigation_task("home", "place")["__dimos_tool_image__"]
    assert skill.navigate_to_candidate(_candidate_id(skill.search_memory("home")))["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    agent.event.clear()
    assert skill.finish_navigation_task(success=True)["status"] == "completed"
    assert "resolved_target" not in skill.begin_context_turn("再去刚才找到水桶的地方", 8, owner)["facts"]
    assert "已保存的地点" in skill.start_navigation_task("扫把观察点", "place")
    assert skill.begin_context_turn("再去刚才找到扫把的地方", 9, owner)["facts"]["resolved_target"] == "扫把观察点"
    assert skill.start_navigation_task("扫把观察点", "place")["__dimos_tool_image__"]
    assert skill.navigate_to_candidate(_candidate_id(skill.search_memory("扫把观察点")))["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    assert skill.finish_navigation_task(success=True)["status"] == "completed"
    assert [goal.position.x for goal in nav.goals] == [1, 0, 1]
    for generation, text in [(10, "它还在吗"), (11, "总结")]:
        assert skill.begin_context_turn(text, generation, owner)["ok"]
        assert "historical_robot_observation_pose" in skill.recall_task_history("扫把")
        assert "明确授权" in skill.start_navigation_task("扫把", "object")
    assert len(nav.goals) == 3 and len(memory.saved_observations) == 1


def test_context_home_requires_one_fresh_exact_saved_alias():
    owner = "a" * 64
    main = {"name": "Home", "position": {"x": 1, "y": 0}, "coordinate_frame": "odom"}
    alias = {"name": "家", "position": {"x": 0, "y": 0}, "coordinate_frame": "odom"}
    skill = _context_skill(locations=[main, alias])
    nav, memory = skill._navigation_spec, skill._spatial_memory

    facts = skill.begin_context_turn("请帮我回到家。", 1, owner)["facts"]
    assert facts["requested_action"] == "home" and "resolved_target" not in facts
    assert "无法唯一确认" in skill.start_navigation_task("Home", "place")
    memory.locations = []
    assert "resolved_target" not in skill.begin_context_turn("回家", 2, owner)["facts"]
    assert "无法唯一确认" in skill.start_navigation_task("Home", "place")

    memory.locations = [main]
    for generation, text in [(3, "请你不要回家"), (4, "回家了吗？")]:
        assert "resolved_target" not in skill.begin_context_turn(text, generation, owner)["facts"]
        assert "明确授权" in skill.start_navigation_task("Home", "place")
    assert not nav.goals

    facts = skill.begin_context_turn("请帮我回家。", 5, owner)["facts"]
    assert facts["resolved_target"] == "Home"
    assert "无法唯一确认" in skill.start_navigation_task("home", "place")
    assert "无法唯一确认" in skill.start_navigation_task("Home", "object")
    assert skill.start_navigation_task("Home", "place")["__dimos_tool_image__"]
    assert "已保存地点名称" in skill.search_memory("家")
    candidate = _candidate_id(skill.search_memory("Home"))
    main["position"]["x"] = 2
    assert "地点有变化" in skill.navigate_to_candidate(candidate)
    assert not nav.goals

    memory.locations = [main, alias]
    assert skill.begin_context_turn("前往「Home」", 6, owner)["ok"]
    assert skill.start_navigation_task("Home", "place")["__dimos_tool_image__"]
    assert skill.navigate_to_candidate(_candidate_id(skill.search_memory("Home")))["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(1)
    assert len(nav.goals) == 1 and nav.goals[0].position.x == 2


def test_context_rejects_partial_save_and_owner_scene_crossover():
    owner = "a" * 64
    skill = _context_skill()
    memory = skill._spatial_memory
    assert skill.begin_context_turn("找扫把", 1, owner)["ok"]
    skill.start_navigation_task("扫把")
    skill._task.last_result = {"status": "partial", "full_candidate_reached": False}
    assert skill.finish_navigation_task("看到了红色扫把", True)["status"] == "completed"
    event = memory.recent_task_events(owner)[0]
    assert event["observed"] and not event["arrived"] and not event["saved"]
    assert skill.begin_context_turn("记住这里", 2, owner)["ok"]
    assert "无法保存" in skill.remember_current_observation()
    assert memory.saved_observations == []
    assert "resolved_target" not in skill.begin_context_turn("再去刚才找到扫把的地方", 3, owner)["facts"]

    another_owner = "b" * 64
    assert skill.get_private_navigation_snapshot(another_owner)["task_id"] is None
    assert skill.begin_context_turn("靠近它", 4, another_owner)["facts"] == {
        "scene": "selected-scene", "requested_action": "approach",
    }
    assert skill.get_navigation_snapshot()["task_id"] is None
    assert "唯一目标" in skill.start_navigation_task("扫把")
    memory.scene = "blank-scene"
    assert "focus_object" not in skill.begin_context_turn("靠近它", 5, owner)["facts"]

    restarted = _context_skill()
    restarted._spatial_memory = memory
    memory.scene = "selected-scene"
    facts = restarted.begin_context_turn("上次在哪里看到扫把", 1, owner)["facts"]
    assert facts["focus_object"] == "扫把"
    assert "task_id" not in facts["last_task"] and "observation_pose" not in facts["last_task"]
    assert "historical_robot_observation_pose" in restarted.recall_task_history("扫把")
    assert not restarted._navigation_spec.goals


def test_context_patrol_revises_questions_and_resumes_only_remaining_stations(monkeypatch):
    owner = "a" * 64
    locations = [
        {"name": name, "position": {"x": index, "y": 0}, "coordinate_frame": "odom"}
        for index, name in enumerate(("甲", "乙", "丁", "家"))
    ]
    skill = _context_skill(locations=locations)
    nav, agent, memory = skill._navigation_spec, skill._agent_spec, skill._spatial_memory
    request = "依次巡检甲和乙，看看阀门颜色，看看门是否关闭，最后返回家"
    assert skill.begin_context_turn(request, 1, owner)["ok"]
    assert "exact question" in skill.start_patrol(["甲", "乙"], ["看看表盘", ""], "家")
    assert skill.start_patrol(["甲", "乙"], ["看看阀门颜色", "看看门是否关闭"], "家")["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    agent.event.clear()
    question_calls = []
    monkeypatch.setattr("dimos.agents.skills.site_inspection.inspect_question", lambda _, image, place, question: (
        question_calls.append((place, question)) or "良好"
    ))
    assert skill.inspect_arrival()["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    assert [goal.position.x for goal in nav.goals] == [0, 1]

    assert skill.begin_context_turn("上次巡检的结果如何？", 2, owner)["ok"]
    assert "未完成站点" not in skill.recall_task_history("甲") and "甲: 良好" in skill.recall_task_history("甲")
    assert "请明确" in skill.repeat_previous_patrol()
    assert memory.recent_task_events(owner)[0]["phase"] == "cancelled"
    assert memory.recent_task_events(owner)[0]["patrol"]["index"] == 1
    assert len(nav.goals) == 2

    assert skill.begin_context_turn("继续巡检", 3, owner)["ok"]
    agent.event.clear()
    assert skill.repeat_previous_patrol()["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    assert skill._task.query == "乙" and skill._task.inspection_question == "看看门是否关闭"
    agent.event.clear()
    assert skill.inspect_arrival()["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    assert skill._task.query == "家"
    assert skill.inspect_arrival()["status"] == "completed"
    assert question_calls == [("甲", "看看阀门颜色"), ("乙", "看看门是否关闭")]
    assert memory.recent_task_events(owner)[0]["patrol"]["index"] == 2

    assert skill.begin_context_turn("继续巡检", 4, owner)["ok"]
    assert "没有可确认" in skill.repeat_previous_patrol()
    assert skill.begin_context_turn("按上次巡检，把「甲」换成「丁」", 5, owner)["ok"]
    agent.event.clear()
    assert skill.repeat_previous_patrol()["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    assert skill._task.query == "丁" and skill._task.inspection_question == "看看阀门颜色"
    assert skill.begin_context_turn("按上次巡检，把「丁」的问题改为「看看阀门是否打开」", 6, owner)["ok"]
    assert skill.repeat_previous_patrol()["__dimos_yield_segment__"]
    assert skill._task.query == "丁" and skill._task.inspection_question == "看看阀门是否打开"
    assert skill.begin_context_turn("按照上次的方式再巡检一次", 7, owner)["ok"]
    assert skill.repeat_previous_patrol()["__dimos_yield_segment__"]
    assert skill._task.query == "丁" and skill._task.inspection_question == "看看阀门是否打开"
    assert skill.begin_context_turn("不要按照上次的方式再巡检一次", 8, owner)["ok"]
    assert "请明确" in skill.repeat_previous_patrol()


@pytest.mark.parametrize("text", ["找扫把，仅搜索记忆", "找扫把，只查记忆", "find broom, search memory only"])
def test_context_memory_only_queries_cannot_start_a_search(text: str) -> None:
    skill = _context_skill()
    owner = "a" * 64
    assert skill.begin_context_turn(text, 1, owner)["ok"]
    goal = "扫把" if "扫把" in text else "broom"
    assert "没有明确授权" in skill.start_navigation_task(goal)
    assert "没有明确授权" in skill.navigate_with_text(goal)
    assert not skill._navigation_spec.goals and skill._task is None


@pytest.mark.parametrize("action", ["approach", "revisit", "home"])
def test_context_partial_feedback_requires_full_arrival(action: str) -> None:
    skill = _context_skill()
    assert skill.begin_context_turn("找扫把", 1, "a" * 64)["ok"]
    task = skill._new_task("扫把")
    task.context_action = action
    task.goal_type = "object" if action == "approach" else "place"
    task.source = "visual" if action == "approach" else "saved_location"
    task.candidate_id = "current"
    task.steps = 1
    task.last_result = {"status": "partial", "full_candidate_reached": False}
    feedback = skill._result_text(task, 1, "partial", "pose", False)
    assert "success=True" not in feedback
    assert "candidate_id=current" in feedback and "success=False" in feedback
    assert "search_memory" not in feedback and "navigate_to_visual_point" not in feedback
    assert "Error:" in skill.finish_navigation_task("看到了", True)
    assert task.active and not skill._navigation_spec.goals


def test_context_patrol_rechecks_next_station_after_first_report(monkeypatch: Any) -> None:
    skill = _context_skill(locations=[
        {"name": name, "position": {"x": index, "y": 0}, "coordinate_frame": "odom"}
        for index, name in enumerate(("甲", "乙"))
    ])
    monkeypatch.setattr("dimos.agents.skills.site_inspection.inspect_site", lambda *_: "正常")
    assert skill.begin_context_turn("依次巡检甲和乙", 1, "a" * 64)["ok"]
    assert skill.start_patrol(["甲", "乙"])["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(1)
    skill._spatial_memory.locations.pop()
    assert skill.inspect_arrival()["status"] == "failed"
    assert skill._task.patrol_reports == ["甲: 正常"]
    assert len(skill._navigation_spec.goals) == 1


def test_context_resume_interrupted_return_only_once(monkeypatch: Any) -> None:
    owner = "a" * 64
    skill = _context_skill(locations=[
        {"name": name, "position": {"x": index, "y": 0}, "coordinate_frame": "odom"}
        for index, name in enumerate(("甲", "家"))
    ])
    monkeypatch.setattr("dimos.agents.skills.site_inspection.inspect_site", lambda *_: "正常")
    agent = skill._agent_spec
    assert skill.begin_context_turn("巡检甲，最后返回家", 1, owner)["ok"]
    assert skill.start_patrol(["甲"], return_home="家")["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    agent.event.clear()
    skill._navigation_spec.reached = False
    skill._segment_timeout_sec = 5
    assert skill.inspect_arrival()["__dimos_yield_segment__"]
    assert skill._task.query == "家"
    assert "cancelled" in skill.stop_navigation()
    skill._navigation_spec.reached = True
    assert skill.begin_context_turn("继续巡检", 2, owner)["ok"]
    resumed = skill.repeat_previous_patrol()
    assert isinstance(resumed, dict) and resumed["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    assert skill._task.query == "家"
    assert skill._task.patrol_reports == ["甲: 正常"]
    progress = skill.get_private_navigation_snapshot(owner)
    assert progress["patrol_completed"] == progress["patrol_total"] == 1
    assert progress["patrol_return_home"] is True
    assert "patrol_completed" not in skill.get_private_navigation_snapshot("b" * 64)
    assert skill.inspect_arrival()["status"] == "completed"
    assert skill.begin_context_turn("继续巡检", 3, owner)["ok"]
    assert "没有可确认" in skill.repeat_previous_patrol()
    assert [goal.position.x for goal in skill._navigation_spec.goals] == [0, 1, 1]


@pytest.mark.parametrize("fault", ["unavailable", "same_point_new_scene"])
def test_scene_must_still_match_before_dispatch(fault):
    owner = "a" * 64
    skill = _context_skill(locations=[
        {"name": "家", "position": {"x": 1, "y": 0}, "coordinate_frame": "odom"},
    ])
    assert skill.begin_context_turn("回家", 1, owner)["ok"]
    skill.start_navigation_task("家", "place")
    candidate = _candidate_id(skill.search_memory("家"))
    memory = skill._spatial_memory
    if fault == "unavailable":
        memory.get_task_memory_scope = lambda: (_ for _ in ()).throw(TimeoutError())
    else:
        memory.scene = "another-scene"
    assert "stopped" in skill.navigate_to_candidate(candidate)
    assert not skill._navigation_spec.goals and not skill._task.active
    assert not memory.task_events and not skill._context_recent


def test_scene_change_during_inspection_discards_report_and_next_leg(monkeypatch):
    skill = _context_skill(locations=[
        {"name": name, "position": {"x": index, "y": 0}, "coordinate_frame": "odom"}
        for index, name in enumerate(("甲", "乙"))
    ])
    def inspect(*args):
        skill._spatial_memory.scene = "another-scene"
        return "正常"

    monkeypatch.setattr("dimos.agents.skills.site_inspection.inspect_site", inspect)
    assert skill.begin_context_turn("巡检甲、乙", 1, "a" * 64)["ok"]
    assert skill.start_patrol(["甲", "乙"])["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(1)
    assert skill.inspect_arrival()["status"] == "failed"
    assert not skill._task.patrol_reports and not skill._spatial_memory.task_events
    assert len(skill._navigation_spec.goals) == 1


def test_return_needs_same_scene_even_with_identical_coordinates(monkeypatch):
    skill = _context_skill(locations=[
        {"name": name, "position": {"x": index, "y": 0}, "coordinate_frame": "odom"}
        for index, name in enumerate(("甲", "家"))
    ])
    monkeypatch.setattr("dimos.agents.skills.site_inspection.inspect_site", lambda *_: "正常")
    assert skill.begin_context_turn("巡检甲，最后返回家", 1, "a" * 64)["ok"]
    assert skill.start_patrol(["甲"], return_home="家")["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(1)
    skill._agent_spec.event.clear()
    assert skill.inspect_arrival()["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(1)
    skill._spatial_memory.scene = "another-scene"
    result = skill.inspect_arrival()
    assert result["status"] == "failed" and "未确认返回" in result["message"]
    assert not skill._spatial_memory.task_events
    assert len(skill._navigation_spec.goals) == 2


@pytest.mark.parametrize("fault", ["edge", "missing", "timeout", "drift", "cancel"])
def test_plain_object_cannot_confirm_without_independent_evidence(monkeypatch: Any, fault: str) -> None:
    skill = _context_skill()
    owner = "a" * 64
    skill.begin_context_turn("寻找紫色沙发，到达后停下", 1, owner)
    skill.start_navigation_task("紫色沙发")
    task = skill._task
    task.last_result = {
        "status": "arrived", "full_candidate_reached": True,
        "planner_confirmed_arrival": True, "observation_id": task.observation_id,
    }

    def classify(model: str, image: Any, query: str) -> tuple[str, str]:
        assert image is task.observation and query == "紫色沙发"
        if fault == "timeout":
            raise TimeoutError
        if fault == "edge":
            return "uncertain", "只有右侧局部轮廓"
        if fault == "missing":
            return "not_visible", "只有墙角"
        if fault == "cancel":
            skill.stop_navigation()
        if fault == "drift":
            task.moved_during_assessment = True
        return "confirmed", "不可采纳的迟到结果"

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", classify)
    skill.finish_navigation_task("右侧紫色轮廓肯定是沙发", True)
    assert task.phase == ("cancelled" if fault == "cancel" else "failed")
    event = skill._spatial_memory.recent_task_events(owner)[0]
    assert not event["observed"] and not event["saved"]
    assert not skill._rememberable_task and not skill._navigation_spec.goals
    assert "resolved_target" not in skill.begin_context_turn("靠近它一点", 2, owner)["facts"]


@pytest.mark.parametrize("suitable", [True, False, None, "true", 1])
def test_requested_front_view_requires_explicit_evidence(monkeypatch: Any, suitable: Any) -> None:
    skill = _context_skill()
    text = "请靠近木质抽屉柜，移动到能看清三层抽屉和把手的正面位置后停下。本轮不保存观察点。"
    skill.begin_context_turn(text, 1, "a" * 64)
    skill.start_navigation_task("木质抽屉柜")
    task = skill._task
    assert not task.exploration_allowed
    assert "full arrival" in skill.finish_navigation_task("已看到", True)
    task.source = "visual"
    task.last_result = {
        "status": "arrived", "full_candidate_reached": True,
        "planner_confirmed_arrival": True, "observation_id": task.observation_id,
    }
    seen = []

    def verify(model: str, image: Any, target: str, *, view_requirement: str) -> tuple[str, str]:
        seen.append((target, view_requirement))
        data = {"status": "confirmed", "evidence": "复核画面依据"}
        if suitable is not None:
            data["view_suitable"] = suitable
        return _parse_visual_classification(json.dumps(data), require_view=True)

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", verify)
    result = skill.finish_navigation_task("Agent 的猜测", True)
    assert seen == [("木质抽屉柜", text)]
    assert result["status"] == ("completed" if suitable is True else "failed")
    assert "复核画面依据" in result["message"] and "Agent 的猜测" not in result["message"]
    assert task.evidence_flags()["observed"] == (suitable is True)
    assert not skill._spatial_memory.saved_observations


def test_scene_change_during_named_verification_cannot_write_observation(monkeypatch):
    skill = _named_arrival()

    def classify(*args):
        skill._spatial_memory.scene = "another-scene"
        return "confirmed", "深色编织靠背和扶手"

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", classify)
    result = skill.finish_navigation_task("椅子在画面中", True)
    assert result["status"] == "failed" and "场景" in result["message"]
    assert not skill._spatial_memory.saved_observations and not skill._spatial_memory.task_events


def test_scene_change_during_recall_does_not_merge_histories():
    skill = _context_skill()
    memory = skill._spatial_memory
    owner = "a" * 64
    assert skill.begin_context_turn("上次做了什么", 1, owner)["ok"]

    def switch(*args):
        memory.scene = "another-scene"
        return [{"task_id": "other", "recorded_at": 1}]

    skill._context_recent[(memory.scene, owner)] = [{"task_id": "cached", "recorded_at": 1}]
    memory.recent_task_events = switch
    assert skill._context_events() == []
    assert "无法读取" in skill.list_saved_places()


def test_context_revisit_rechecks_saved_geometry_before_motion() -> None:
    owner = "a" * 64
    point = {"name": "扫把观察点", "position": {"x": 1, "y": 0}, "coordinate_frame": "odom"}
    skill = _context_skill(locations=[point])
    skill._spatial_memory.record_task_event(owner, {
        "task_id": "saved", "object": "扫把", "phase": "completed", "kind": "object",
        "observed": True, "arrived": True, "saved": True, "location": point["name"],
        "observation_pose": {"frame_id": "odom", "x": 1, "y": 0, "z": 0, "yaw": 0, "ts": 1},
        "recorded_at": 1,
    })
    assert skill.begin_context_turn("回到刚才那里", 1, owner)["facts"]["resolved_target"] == point["name"]
    assert skill.start_navigation_task(point["name"], "place")["__dimos_tool_image__"]
    candidate = _candidate_id(skill.search_memory(point["name"]))
    point["position"]["x"] = 2
    assert "地点有变化" in skill.navigate_to_candidate(candidate)
    assert not skill._navigation_spec.goals


def test_context_unsaved_new_sighting_does_not_borrow_old_viewpoint() -> None:
    owner = "a" * 64
    skill = _context_skill()
    memory = skill._spatial_memory
    memory.record_task_event(owner, {
        "task_id": "saved", "object": "扫把", "phase": "completed", "kind": "object",
        "observed": True, "arrived": True, "saved": True, "location": "旧扫把观察点",
        "observation_pose": {"frame_id": "odom", "x": 1, "y": 0, "z": 0, "yaw": 0, "ts": 1},
        "recorded_at": 1,
    })
    for index, name in enumerate(("冰箱", "扫把"), 2):
        memory.record_task_event(owner, {
            "task_id": str(index), "object": name, "phase": "completed", "kind": "object",
            "observed": True, "arrived": False, "saved": False, "recorded_at": index,
        })
        facts = skill.begin_context_turn("再去刚才找到扫把的地方", index, owner)["facts"]
        assert facts["focus_object"] == name
        assert "resolved_target" not in facts
        assert "旧扫把观察点" in skill.recall_task_history("扫把")


def test_context_turn_keeps_previous_scope_and_rejects_late_segment_until_stop_confirmed():
    previous_owner, next_owner = "a" * 64, "b" * 64
    nav = FakeNavigation(reached=False)
    skill = _context_skill(locations=[
        {"name": "家", "position": {"x": 1, "y": 0}, "coordinate_frame": "odom"},
    ], nav=nav)
    assert skill.begin_context_turn("回家", 1, previous_owner)["ok"]
    skill.start_navigation_task("家", "place")
    assert skill.navigate_to_candidate(_candidate_id(skill.search_memory("家")))["__dimos_yield_segment__"]
    task = skill._task
    nav.cancel_goal = lambda: False
    assert not skill.begin_context_turn("靠近它", 2, next_owner)["ok"]
    assert skill._context_owner == previous_owner and skill._human_input_count == 1
    assert skill._last_human_input == "回家" and skill._turn_fenced
    assert type(skill.start_navigation_task("家", "place")) is str
    nav.cancel_goal = lambda: True
    assert skill.begin_context_turn("靠近它", 3, next_owner)["ok"]
    assert task.phase == "cancelled" and skill._context_owner == next_owner
    assert not skill._agent_spec.event.wait(0.15)
    assert len(nav.goals) == 1
    assert skill._spatial_memory.recent_task_events(next_owner) == []
    assert skill._spatial_memory.recent_task_events(previous_owner)[0]["phase"] == "cancelled"


def test_context_rpc_rechecks_generation_at_the_tool_motion_boundary(monkeypatch):
    owner = "a" * 64
    skill = _context_skill()
    assert skill.begin_context_turn("找扫把", 1, owner)["ok"]
    original = skill.start_navigation_task

    def delayed_start(*args, **kwargs):
        assert skill.begin_context_turn("找扫把", 2, owner)["ok"]
        return original(*args, **kwargs)

    delayed_start.__skill__ = True
    monkeypatch.setattr(skill, "start_navigation_task", delayed_start)
    assert "turn" in skill.invoke_context_skill(1, "start_navigation_task", ["扫把"], {})
    assert skill._task is None
    assert "superseded" in skill.invoke_context_skill(1, "stop_navigation", [], {})
    assert skill._navigation_spec.cancel_count == 0


def _candidate_id(message: Any) -> str:
    if isinstance(message, dict):
        message = message["text"]
    match = re.search(r"(?:^|\n)([0-9a-f]{32}):", message)
    assert match
    return match.group(1)


def test_exact_tag_retrieval_does_not_move_and_precedes_clip() -> None:
    nav = FakeNavigation()
    skill = _skill(
        locations=[
            {
                "name": "kitchen",
                "position": {"x": 1.0, "y": 0.0, "z": 0.0},
                "coordinate_frame": "odom",
            }
        ],
        memory_rows=[
            {"metadata": {"pos_x": 8, "pos_y": 8, "coordinate_frame": "odom"}, "similarity": 0.9}
        ],
        nav=nav,
    )
    queried: list[str] = []
    skill._spatial_memory.query_by_text = lambda query, limit=5: queried.append(query) or []  # type: ignore[method-assign]
    result = skill.navigate_with_text("kitchen")
    assert "no motion sent" in result
    assert "frame=odom" in result
    assert not queried
    assert not nav.goals


def test_full_planner_goal_is_not_a_straight_line_intermediate() -> None:
    nav = FakeNavigation(reached=True)
    skill = _skill(
        memory_rows=[
            {"metadata": {"pos_x": 3.5, "pos_y": 0, "coordinate_frame": "odom"}, "similarity": 0.9}
        ],
        nav=nav,
    )
    candidate_id = _candidate_id(skill.navigate_with_text("desk"))
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
        assert skill._agent_spec.event.wait(1.0)
        assert nav.goals[0].position.x == 3.5
        assert "full_candidate_reached=True" in skill._agent_spec.messages[-1].content[0]["text"]
        assert skill.get_navigation_snapshot()["last_result"]["status"] == "arrived"
    finally:
        stop.set()
        thread.join(timeout=1)


def test_start_uses_fresh_image_without_memory_or_motion() -> None:
    skill = _skill()
    skill._spatial_memory.get_visualization_snapshot = lambda: pytest.fail("unexpected search")
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        result = skill.start_navigation_task("refrigerator")
        assert result["__dimos_tool_image__"]
        assert skill._task.observation_id in result["text"]
        assert not skill._navigation_spec.goals
        assert skill.get_navigation_snapshot()["phase"] == "observing"
    finally:
        stop.set()
        thread.join(timeout=1)


def test_object_success_requires_reason_and_post_result_observation() -> None:
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("chair")
    assert "requires a reason" in skill.finish_navigation_task(success=True)
    assert "fresh observation" in skill.finish_navigation_task("visible", True)
    task.segment_active = True
    assert "segment is active" in skill.finish_navigation_task("visible", True)


def test_stale_frame_fails_terminally_and_stop_cancels_task() -> None:
    skill = _skill(
        memory_rows=[
            {
                "metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"},
                "similarity": 0.9,
            }
        ],
        image_timeout=0.03,
    )
    skill._on_color_image(FakeImage())  # type: ignore[arg-type]
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
    assert skill._agent_spec.event.wait(1.0)
    assert "no fresh post-result camera image" in skill._agent_spec.messages[-1].content[0]["text"]
    assert "no active navigation task" in skill.finish_navigation_task("visually confirmed", True)

    nav = FakeNavigation(reached=False)
    skill = _skill(
        nav=nav,
        memory_rows=[
            {
                "metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"},
                "similarity": 0.9,
            }
        ],
    )
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
    assert "cancelled the active task" in skill.stop_navigation()
    assert nav.cancel_count == 1
    assert "no active navigation task" in skill.finish_navigation_task()


def test_observe_is_task_scoped_new_frame_only_and_bounded() -> None:
    skill = _skill(
        memory_rows=[
            {"metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"}, "similarity": 0.9}
        ]
    )
    skill._on_color_image(FakeImage())  # type: ignore[arg-type]
    _candidate_id(skill.navigate_with_text("chair"))
    assert "no new camera image" in skill.observe()

    skill._task.started = time.monotonic() - 0.01
    skill._on_color_image(FakeImage())  # type: ignore[arg-type]
    assert skill.observe()["__dimos_tool_image__"]
    assert "observation limit reached" in skill.observe()


def test_cancel_during_post_result_image_wait_suppresses_result_callback() -> None:
    skill = _skill(
        nav=FakeNavigation(reached=True),
        memory_rows=[
            {"metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"}, "similarity": 0.9}
        ],
        image_timeout=0.2,
    )
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
    time.sleep(0.03)  # Let the worker reach its post-result image wait.
    assert "cancelled the active task" in skill.stop_navigation()
    skill._on_color_image(FakeImage())  # type: ignore[arg-type]
    time.sleep(0.05)
    assert not skill._agent_spec.messages


def test_segment_timeout_without_camera_image_reports_one_terminal_failure() -> None:
    skill = _skill(
        nav=FakeNavigation(reached=False),
        memory_rows=[
            {"metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"}, "similarity": 0.9}
        ],
        image_timeout=0.03,
    )
    skill._segment_timeout_sec = 0.03
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
    assert skill._agent_spec.event.wait(1.0)
    assert len(skill._agent_spec.messages) == 1
    text = skill._agent_spec.messages[0].content[0]["text"]
    assert "status=failed: timed-out; no fresh post-result camera image" in text
    assert "can_continue=False" in text


def test_idle_before_arrived_signal_accepts_fresh_odom_at_segment_goal() -> None:
    nav = ArrivedIdleRaceNavigation()
    skill = _skill(
        nav=nav,
        memory_rows=[
            {"metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"}, "similarity": 0.9}
        ],
    )
    skill._segment_timeout_sec = 0.5
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    stop_images = threading.Event()
    image_thread = threading.Thread(target=_feed_images, args=(skill, stop_images), daemon=True)
    image_thread.start()
    try:
        assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
        assert skill._agent_spec.event.wait(1.0)
        text = skill._agent_spec.messages[-1].content[0]["text"]
        assert "status=arrived" in text
        assert "full_candidate_reached=True" in text
        assert nav.state_calls >= 2
        assert nav.cancel_count == 0
    finally:
        stop_images.set()
        image_thread.join(timeout=1.0)


def test_budget_stale_odom_and_task_scoped_candidate_ids() -> None:
    skill = _skill(
        memory_rows=[
            {
                "metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"},
                "similarity": 0.9,
            }
        ]
    )
    first_id = _candidate_id(skill.navigate_with_text("chair"))
    assert "another task" in skill.navigate_to_candidate("invalid")
    assert "already started" in skill.navigate_with_text("chair")
    skill._on_human_input("please continue to the chair")
    second_id = _candidate_id(skill.navigate_with_text("chair"))
    assert first_id != second_id
    assert "another task" in skill.navigate_to_candidate(first_id)
    skill._latest_odom_received_monotonic = time.monotonic() - 2.0
    assert "stale" in skill.navigate_to_candidate(second_id).lower()


def test_replaced_task_cannot_cancel_or_message_for_new_task() -> None:
    nav = FakeNavigation(reached=False)
    skill = _skill(
        nav=nav,
        memory_rows=[
            {
                "metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"},
                "similarity": 0.9,
            }
        ],
    )
    skill._segment_timeout_sec = 0.5
    old_candidate = _candidate_id(skill.navigate_with_text("first goal"))
    old_task_id = skill._task.task_id
    assert "started" in skill.navigate_to_candidate(old_candidate)["message"]

    skill._on_human_input("replace the destination")
    nav.reached = True
    new_candidate = _candidate_id(skill.navigate_with_text("second goal"))
    new_task_id = skill._task.task_id
    assert new_task_id != old_task_id
    assert nav.cancel_count == 1

    stop_images = threading.Event()
    image_thread = threading.Thread(target=_feed_images, args=(skill, stop_images), daemon=True)
    image_thread.start()
    try:
        assert "started" in skill.navigate_to_candidate(new_candidate)["message"]
        assert skill._agent_spec.event.wait(1.0)
        time.sleep(0.05)
        assert len(skill._agent_spec.messages) == 1
        message = skill._agent_spec.messages[0].content[0]["text"]
        assert new_task_id in message
        assert old_task_id not in message
        assert nav.cancel_count == 1
    finally:
        stop_images.set()
        image_thread.join(timeout=1.0)


def test_step_budget_and_segment_timeout_are_terminal() -> None:
    skill = _skill(
        memory_rows=[
            {
                "metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"},
                "similarity": 0.9,
            }
        ]
    )
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    skill._task.steps = skill._max_steps
    assert "step budget" in skill.navigate_to_candidate(candidate_id)

    nav = FakeNavigation(reached=False)
    skill = _skill(
        nav=nav,
        memory_rows=[
            {
                "metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"},
                "similarity": 0.9,
            }
        ],
    )
    skill._segment_timeout_sec = 0.03
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    stop_images = threading.Event()
    image_thread = threading.Thread(target=_feed_images, args=(skill, stop_images), daemon=True)
    image_thread.start()
    try:
        assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
        assert skill._agent_spec.event.wait(1.0)
        text = skill._agent_spec.messages[-1].content[0]["text"]
        assert "timed-out" in text
        assert "can_continue=False" in text
        assert nav.cancelled
    finally:
        stop_images.set()
        image_thread.join(timeout=1.0)


def test_deadline_sends_one_terminal_callback_without_motion() -> None:
    skill = _skill()
    skill._task_timeout_sec = 0.04
    task = skill._new_task("chair")
    assert skill._agent_spec.event.wait(1)
    time.sleep(0.04)
    assert len(skill._agent_spec.messages) == 1
    assert "deadline expired" in skill._agent_spec.messages[0].content[0]["text"]
    assert not task.active
    assert skill.get_navigation_snapshot()["phase"] == "failed"


def test_arrived_memory_view_blocks_replay_after_no_depth_but_not_partial() -> None:
    skill = _context_skill()
    skill.begin_context_turn("请靠近木质抽屉柜，若路径受阻则停下。本轮不保存观察点。", 1, "a" * 64)
    skill.start_navigation_task("木质抽屉柜")
    task = skill._task
    pose = {"pos_x": 1, "pos_y": 0, "rot_z": 3.13, "coordinate_frame": "odom"}
    candidate = skill._add_candidate(task, "visual_memory", 1.0, pose)
    task.last_result = {"status": "partial"}
    assert skill.navigate_to_candidate(candidate.candidate_id)["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(1)
    assert task.confirmed_arrival()
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *_: {
        "ok": False, "reason": "no_target_surface", "depth_support": {"supported": 1},
    })
    obs = task.observation_id
    assert "no_target_surface" in skill.navigate_to_visual_point(obs, [0.78, 0.55])
    assert task.attempts[-1]["depth_support"]["supported"] == 1
    assert "already_reached" in skill.navigate_to_candidate(candidate.candidate_id)
    clone = skill._add_candidate(task, "visual_memory", 1.0, dict(pose, rot_z=-3.13))
    assert "already_reached" in skill.navigate_to_candidate(clone.candidate_id)
    assert "no_target_surface" in skill.navigate_to_visual_point(obs, [0.79, 0.59])
    assert task.phase == "failed" and not task.active
    assert task.steps == len(skill._navigation_spec.goals) == 1
    assert not skill._spatial_memory.saved_observations


def _live_drawer(source: str = "visual_memory") -> tuple[NXClosedLoopNavigationSkillContainer, str]:
    skill = _context_skill()
    skill._scan_lock = threading.Lock()
    skill._live_search_enabled = True
    skill._segment_timeout_sec = 3.0
    skill._max_odom_age_sec = 4.0
    nav = skill._navigation_spec
    nav.on_goal = lambda _: setattr(nav, "reached", False)
    skill.begin_context_turn("请自主寻找木质抽屉柜", 1, "a" * 64)
    with patch("dimos.agents.skills.site_inspection.classify_object",
               return_value=("not_visible", "未见")):
        assert skill.start_navigation_task("木质抽屉柜")["__dimos_tool_image__"]
    assert skill._task.live_search
    candidate = skill._add_candidate(skill._task, source, 0.267, {
        "pos_x": 1.99, "pos_y": -1.32, "rot_z": 0.52, "coordinate_frame": "odom",
    })
    assert candidate
    return skill, candidate.candidate_id


@pytest.mark.parametrize("source", ["visual_memory", "saved_location", "frontier"])
def test_search_live_view_precedes_history_and_frontier(monkeypatch: Any, source: str) -> None:
    skill, cid = _live_drawer(source)
    with patch("dimos.agents.skills.site_inspection.classify_object", return_value=("uncertain", "不清楚")):
        reply = skill.finish_navigation_task("已经找到", True)
        assert reply["__dimos_tool_image__"] and skill._task.observation_id in reply["text"]
        assert reply["image"] == skill._task.observation.agent_encode()
    reviews = []

    def visible(model: str, image: Any, target: str, *, preview: bool) -> tuple[str, str]:
        assert preview and target == "木质抽屉柜"
        reviews.append(image)
        return "confirmed", "三层抽屉和把手"

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", visible)
    for _ in range(2):
        result = skill.navigate_to_candidate(cid)
        assert "finish_navigation_task" in result and skill._task.observation_id in result
    assert reviews == [skill._task.observation]
    assert not skill._navigation_spec.goals and not skill._task.steps
    assert not skill._spatial_memory.saved_observations


@pytest.mark.parametrize("manual", [False, True])
def test_find_only_two_different_stopped_images_without_projection(manual: bool) -> None:
    skill = _context_skill()
    skill._live_search_enabled = True
    skill.begin_context_turn("请自主寻找木质抽屉柜。", 1, "a" * 64)
    confirmations = [("confirmed", "抽屉与把手")] * 2
    if manual:
        confirmations[:0] = [("not_visible", "未见")] * 2
    with patch("dimos.agents.skills.site_inspection.classify_object", side_effect=confirmations) as verify:
        reply = skill.invoke_context_skill(1, "start_navigation_task", ["木质抽屉柜"], {})
        if manual:
            assert reply["__dimos_tool_image__"]
            reply = skill.finish_navigation_task("看见柜子", True)
    first, second = verify.call_args_list[-2:]
    assert first.args[1].ts < second.args[1].ts
    assert reply["status"] == "completed" and skill._task.steps == 0
    assert skill._task.evidence_flags() == {"arrived": False, "observed": True, "saved": False}
    assert not skill._rememberable_task and not skill._navigation_spec.goals
    assert not skill._spatial_memory.saved_observations


@pytest.mark.parametrize("fault", ["duplicate", "cancel", "motion", "scene", "lost", "timeout", "budget"])
def test_find_only_stopped_review_fails_closed(fault: str) -> None:
    skill, _ = _live_drawer()
    task = skill._task
    if fault == "budget":
        task.sighting_recaptures = 2 * (skill._step_budget(task) + 1)
    if fault == "duplicate":
        skill._wait_for_post_result_image = lambda *_: task.observation

    def verify(*args: Any, **kwargs: Any) -> tuple[str, str]:
        if task.sighting_recaptures > 1:
            if fault == "cancel":
                skill.stop_navigation()
            elif fault == "motion":
                task.moved_during_assessment = True
            elif fault == "scene":
                skill._spatial_memory.scene = "new"
            elif fault == "lost":
                return "not_visible", "未见"
            elif fault == "timeout":
                raise TimeoutError
        return "confirmed", "柜体"

    with patch("dimos.agents.skills.site_inspection.classify_object", verify):
        skill.finish_navigation_task("已看到", True)
    assert not task.active and not any(task.evidence_flags().values())
    assert not skill._navigation_spec.goals and not skill._spatial_memory.saved_observations


@pytest.mark.parametrize("first", ["no_target_surface", "observation_pose_unreachable"])
def test_pose_failure_and_depth_retries_share_bounded_budget(first: str) -> None:
    skill, cid = _live_drawer()
    task = skill._task
    replies = iter([
        {"ok": False, "reason": first},
        {"ok": False, "reason": "observation_pose_not_free",
         "view_checks": {"footprint_blocked": 3, "sight_blocked": 7, "path_checks": 0}},
        {"ok": False, "reason": "no_target_surface"},
        {"ok": False, "reason": "no_target_surface"},
    ])
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *_: next(replies))
    old = task.observation_id
    assert "Retry once" in skill.navigate_to_visual_point(old, [0.54, 0.48])
    assert "retry instructions" in skill.observe()
    second = skill.navigate_to_visual_point(old, [0.53, 0.52])
    new = task.observation_id
    assert second["__dimos_tool_image__"] and new != old
    assert task.attempts[-1]["view_checks"]["sight_blocked"] == 7
    assert "retry instructions" in skill.observe()
    assert "no motion" in skill.navigate_to_candidate(cid).lower()
    assert "Retry once" in skill.navigate_to_visual_point(new, [0.535, 0.50])
    failed = skill.invoke_context_skill(1, "navigate_to_visual_point", [new, [0.53, 0.48]], {})
    assert failed["status"] == "failed" and "observation_pose_not_free" in failed["message"]
    assert "no_target_surface" in failed["message"]
    assert not skill._navigation_spec.goals and not task.active and len(task.attempts) == 4


@pytest.mark.parametrize("suffix", ["，到达后告诉我结果。", "，移动到正面后停下。", "，并保存观察点。"])
def test_explicit_goals_do_not_use_sighting_only(suffix: str) -> None:
    skill = _context_skill()
    skill._live_search_enabled = True
    skill.begin_context_turn("请自主寻找木质抽屉柜" + suffix, 1, "a" * 64)
    with patch("dimos.agents.skills.site_inspection.classify_object") as verifier:
        result = skill.start_navigation_task("木质抽屉柜")
    assert not verifier.called and not skill._navigation_spec.goals
    if skill._task is not None:
        assert not skill._task.find_only and skill._task.observed_at is None
    else:
        assert isinstance(result, str) and result


def test_explicit_blocked_stop_disallows_viewpoint_retry() -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    assert not task.find_only
    skill._visual_goal.locate_visual_goal = lambda *_: {"ok": False, "reason": "observation_pose_not_free"}
    skill.navigate_to_visual_point(task.observation_id, [0.5, 0.5])
    assert not task.active and not task.depth_refreshed and not skill._navigation_spec.goals


@pytest.mark.parametrize("fault", ["cancel", "timeout", "scene", "motion"])
def test_search_review_never_dispatches_after_change(monkeypatch: Any, fault: str) -> None:
    skill, cid = _live_drawer()

    def changed(*args: Any, **kwargs: Any) -> tuple[str, str]:
        if fault == "cancel":
            skill.stop_navigation()
        if fault == "timeout":
            raise TimeoutError()
        if fault == "scene":
            skill._spatial_memory.scene = "new"
        if fault == "motion":
            skill._task.moved_during_assessment = True
        return "not_visible", "未见"

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", changed)
    skill.navigate_to_candidate(cid)
    assert not skill._navigation_spec.goals and not skill._task.active


@pytest.mark.parametrize("source", ["visual_memory", "frontier"])
def test_search_mid_segment_sighting_requires_stopped_frame(monkeypatch: Any, source: str) -> None:
    skill, cid = _live_drawer(source)
    task, nav = skill._task, skill._navigation_spec
    frames = []

    def classify(model: str, image: Any, target: str, **kwargs: Any) -> tuple[str, str]:
        frames.append(image)
        return ("not_visible", "未见") if len(frames) == 1 else ("confirmed", "柜体")

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", classify)
    original = task.observation
    assert skill.navigate_to_candidate(cid)["__dimos_yield_segment__"]
    time.sleep(0.03)
    passing = FakeImage()
    skill._on_color_image(passing)
    deadline = time.monotonic() + 2
    while not nav.cancelled and time.monotonic() < deadline:
        time.sleep(0.01)
    assert nav.cancelled
    nav.reached = True
    while not skill._agent_spec.event.wait(0.03) and time.monotonic() < deadline:
        skill._on_odom(PoseStamped(frame_id="odom", position=Vector3(0.06, 0, 0), orientation=Quaternion()))
    assert skill._agent_spec.event.is_set()
    assert len(frames) == 4 and frames[:2] == [original, passing]
    assert passing.ts < frames[2].ts < frames[3].ts
    assert task.last_result["final_pose"].startswith("(0.06,")
    assert task.last_result["search_sighting"] and task.last_result["status"] == "partial"
    assert not task.active and task.phase == "completed"
    assert task.evidence_flags() == {"observed": True, "arrived": False, "saved": False}
    assert nav.cancel_count == 1 and len(nav.goals) == 1
    assert not task.failed_positions and not task.visited_frontiers
    assert not skill._spatial_memory.saved_observations
    assert "no active" in skill.finish_navigation_task("到了", True)
    assert not skill._rememberable_task
    assert len(nav.goals) == 1 and frames[-1] is task.observation


def test_search_pause_rejects_missing_odometry(monkeypatch: Any) -> None:
    skill, cid = _live_drawer("frontier")
    nav, task = skill._navigation_spec, skill._task
    initial = task.observation
    monkeypatch.setattr(
        "dimos.agents.skills.site_inspection.classify_object",
        lambda model, image, target, **kw: ("not_visible" if image is initial else "confirmed", "柜体"),
    )
    assert skill.navigate_to_candidate(cid)["__dimos_yield_segment__"]
    time.sleep(0.03)
    skill._on_color_image(FakeImage())
    assert skill._agent_spec.event.wait(3)
    assert nav.cancel_count == 1 and not task.active and task.observation is initial
    assert "not stable" in task.last_result["reason"] and not task.confirmed_arrival()


@pytest.mark.parametrize("change", ["cancel", "segment", "generation", "expired", "stale"])
def test_search_late_preview_cannot_stop_another_segment(monkeypatch: Any, change: str) -> None:
    skill, _ = _live_drawer()
    task = skill._task
    task.segment_active, task.phase, task.source = True, "navigating", "frontier"
    task.segment_id, task.cancel = "first", threading.Event()
    entered, release, hit = threading.Event(), threading.Event(), threading.Event()

    def delayed(*args: Any, **kwargs: Any) -> tuple[str, str]:
        entered.set()
        release.wait(2)
        return "confirmed", "柜体"

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", delayed)
    time.sleep(0.02)
    skill._on_color_image(FakeImage())
    skill._sample_search_frame(task, task.cancel, hit, task.started)
    try:
        assert entered.wait(1)
        task.scan_after = 0
        skill._on_color_image(FakeImage(time.time() + 0.01))
        skill._sample_search_frame(task, task.cancel, hit, task.started)
        assert task.scan_count == 1
        if change == "cancel":
            task.cancel.set()
        elif change == "segment":
            task.segment_id = "next"
        elif change == "generation":
            skill._human_input_count += 1
        elif change == "expired":
            task.deadline = time.monotonic() - 1
        else:
            stamp = time.time()
            monkeypatch.setattr(time, "time", lambda: stamp + 5)
    finally:
        release.set()
        assert skill._scan_lock.acquire(timeout=1)
        skill._scan_lock.release()
    assert not hit.is_set() and not skill._navigation_spec.cancelled


@pytest.mark.parametrize("flag", ["pit_patrol", "perimeter_route", "inspection", "patrol"])
def test_search_preview_excludes_surveyed_and_patrol_tasks(flag: str) -> None:
    skill, _ = _live_drawer()
    task = skill._task
    task.segment_active, task.phase, task.source = True, "navigating", "frontier"
    task.cancel = threading.Event()
    setattr(task, flag, True)
    skill._on_color_image(FakeImage(time.time() + 0.01))
    skill._sample_search_frame(task, task.cancel, threading.Event(), task.started)
    assert task.scan_count == 0


def test_visible_search_with_missing_depth_refreshes_once_then_stops(monkeypatch: Any) -> None:
    skill, cid = _live_drawer()
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *_: {
        "ok": False, "reason": "no_target_surface",
    })
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object",
                        lambda *a, **kw: ("confirmed", "三层抽屉"))
    task = skill._task
    for attempt in range(2):
        obs = task.observation_id
        assert "no_target_surface" in skill.navigate_to_visual_point(obs, [0.5, 0.45])
        result = skill.invoke_context_skill(1, "navigate_to_visual_point", [obs, [0.55, 0.52]], {})
        if not attempt:
            assert result["__dimos_tool_image__"] and task.observation_id != obs
            assert "navigate_to_visual_point" in skill.navigate_to_candidate(cid)
        else:
            assert result["status"] == "failed" and "no_target_surface" in result["message"]
    assert not task.active and task.depth_refreshed and not skill._navigation_spec.goals
    assert not skill._spatial_memory.saved_observations


def test_uncertain_after_depth_rejection_does_not_leave_for_memory(monkeypatch: Any) -> None:
    skill, cid = _live_drawer()
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *_: {
        "ok": False, "reason": "no_target_surface",
    })
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object",
                        lambda *a, **kw: ("uncertain", "无法确认"))
    task = skill._task
    old = task.observation_id
    skill.navigate_to_visual_point(old, [0.52, 0.50])
    assert "no motion" in skill.navigate_to_candidate(cid).lower()
    result = skill.navigate_to_visual_point(old, [0.52, 0.45])
    assert result["__dimos_tool_image__"] and task.observation_id != old
    assert "no motion" in skill.navigate_to_candidate(cid).lower()
    assert "retry instructions" in skill.observe()
    skill.navigate_to_visual_point(task.observation_id, [0.53, 0.48])
    skill.navigate_to_visual_point(task.observation_id, [0.51, 0.52])
    assert not task.active and not skill._navigation_spec.goals


@pytest.mark.parametrize("count,pauses", [(18, 0), (3, 2)])
def test_live_search_limits_preview_work(count: int, pauses: int) -> None:
    skill, _ = _live_drawer()
    task = skill._task
    task.segment_active, task.phase, task.source = True, "navigating", "frontier"
    task.cancel = threading.Event()
    task.scan_count, task.sighting_stops = count, pauses
    skill._on_color_image(FakeImage(time.time() + 0.01))
    skill._sample_search_frame(task, task.cancel, threading.Event(), task.started)
    assert task.scan_count == count


def test_drawer_saved_point_inspection_is_not_live_search() -> None:
    skill = _context_skill()
    skill._live_search_enabled = True
    skill.begin_context_turn("去木质抽屉柜观察点，检查三层抽屉是否关闭", 1, "a" * 64)
    result = skill.start_navigation_task(
        "木质抽屉柜观察点", "place", inspection=True, inspection_question="检查三层抽屉是否关闭"
    )
    assert isinstance(result, dict) and result["__dimos_tool_image__"]
    assert skill._task.inspection and not skill._task.live_search
    assert not skill._navigation_spec.goals


def _drawer_depth_failure() -> NXClosedLoopNavigationSkillContainer:
    skill = _context_skill()
    skill.begin_context_turn(
        "请靠近木质抽屉柜，移动到能看清三层抽屉和把手的正面位置后停下。若路径受阻则停下。本轮不保存观察点。",
        1, "a" * 64,
    )
    assert skill.start_navigation_task("木质抽屉柜")["__dimos_tool_image__"]
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *_: {
        "ok": False, "reason": "no_target_surface", "retry_hint": [0.5844, 0.4486],
    })
    return skill


@pytest.mark.parametrize("reason", ["image_time_tf_unavailable", "current_tf_unavailable", "projection_frame_expired"])
def test_transform_recovery_never_substitutes_current_pose(reason: str) -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    old = task.observation_id
    skill._visual_goal.locate_visual_goal = lambda *_: {
        "ok": False, "reason": reason, "timing": {"image_age_s": 12.5},
    }
    reply = skill.navigate_to_visual_point(old, [0.32, 0.36])
    assert task.attempts[-1]["timing"]["image_age_s"] == 12.5
    if reason != "current_tf_unavailable":
        assert reply["__dimos_tool_image__"] and reason in reply["text"]
        assert task.observation_id != old and task.depth_refreshed
        assert "stale" in skill.navigate_to_visual_point(old, [0.32, 0.36])
        reply = skill.navigate_to_visual_point(task.observation_id, [0.32, 0.36])
    assert reason in reply and not task.active and not skill._navigation_spec.goals


def _drawer_projection(x: float, y: float = 0.0) -> dict[str, Any]:
    return {"ok": True, "target_odom": [x, y], "standoff": 1.0, "frame_id": "odom",
            "x": x - 1.0, "y": y, "yaw": 0.0, "footprint_radius_m": 0.35}


def test_delayed_projection_reply_requires_a_new_image() -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    old = task.observation_id
    task.observation.ts = task.observation_pose["ts"] = time.time() - 9
    skill._visual_goal.locate_visual_goal = lambda *_: _drawer_projection(2.0)
    result = skill.navigate_to_visual_point(old, [0.5, 0.5])
    assert result["__dimos_tool_image__"] and task.observation_id != old
    assert task.attempts[-1]["reason"] == "projection_frame_expired"
    assert not task.steps and not skill._navigation_spec.goals


def test_wall_projection_after_sparse_click_never_starts_motion() -> None:
    skill = _drawer_depth_failure()
    obs = skill._task.observation_id
    skill._latest_odom.position.x = skill._task.observation_pose["x"] = -0.58655
    skill._latest_odom.position.y = skill._task.observation_pose["y"] = 0.68987
    assert "no_target_surface" in skill.navigate_to_visual_point(obs, [0.48, 0.45])
    skill._visual_goal.locate_visual_goal = lambda *_: _drawer_projection(5.3, -2.8)
    reply = skill.invoke_context_skill(1, "navigate_to_visual_point", [obs, [0.47, 0.42]], {})
    assert reply["status"] == "failed" and "visual_range" in reply["message"]
    assert skill._task.attempts[-1]["distance_m"] == pytest.approx(6.84, abs=0.02)
    assert not skill._navigation_spec.goals


def _visual_checkpoint(
    monkeypatch: Any, status: str = "confirmed", blocked: str = "", *, resume_error: str = "",
    stop_ack: bool = True, recovery: str = "",
) -> NXClosedLoopNavigationSkillContainer:
    skill = _drawer_depth_failure()
    task, nav = skill._task, skill._navigation_spec
    skill._visual_goal.locate_visual_goal = lambda *_: _drawer_projection(2.90)
    skill._settle_search_pause = lambda *_: True

    nav.reached = False
    nav.get_state = lambda: (NavigationState.IDLE if nav.cancelled or nav.reached or not nav.goals
                             else NavigationState.FOLLOWING_PATH)
    nav.get_blocked_reason = lambda: blocked

    candidate_ids: list[str] = []

    def drive(goal: PoseStamped) -> None:
        candidate_ids.append(task.candidate_id)
        nav.cancelled = False
        if len(nav.goals) == 1:
            nav.reached = False
            skill._latest_odom.position.x = task.travelled_distance = 1.02
        else:
            nav.reached = True
            skill._latest_odom = goal

    nav.on_goal = drive
    if resume_error:
        first_goal = nav.set_goal

        def dispatch(goal: PoseStamped, **kwargs: Any) -> bool:
            if not nav.goals:
                return first_goal(goal, **kwargs)
            nav.cancel_goal = lambda: stop_ack
            if resume_error == "rpc":
                raise TimeoutError
            return False

        nav.set_goal = dispatch
    frames: list[float] = []
    arrivals: list[float] = []

    def review(model: str, image: FakeImage, target: str, **kw: Any) -> tuple[str, str]:
        if kw.get("view_requirement"):
            arrivals.append(image.ts)
            return "confirmed", "三层抽屉及把手"
        frames.append(image.ts)
        if recovery and len(frames) == 2 and recovery == "movement":
            task.moved_during_assessment = True
        if recovery and len(frames) > 1:
            return ("not_visible" if recovery == "miss" and len(frames) == 3 else "confirmed", "柜体")
        return status, "stopped frame"

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", review)
    assert skill.navigate_to_visual_point(task.observation_id, [0.48, 0.55])["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(2), task.last_result
    assert nav.stop_on_blocked and nav.radius == 0.35
    if recovery:
        assert len(set(frames)) == len(frames) == {"ok": 3, "movement": 2, "miss": 3}[recovery]
    if (status == "confirmed" or recovery == "ok") and not blocked and not resume_error:
        assert len(arrivals) == 1 and arrivals[0] > frames[-1]
        assert len(frames) == (3 if recovery else 2)
        assert nav.known_free_flags == [True, True] and len(nav.goals) == 2
        assert len(set(candidate_ids)) == 2
    else:
        assert nav.known_free_flags == [True] and len(nav.goals) == 1 and nav.cancelled
    return skill


@pytest.mark.parametrize("status", ["not_visible", "uncertain", "unavailable"])
def test_lost_visual_target_fails_closed_at_first_checkpoint(monkeypatch, status):
    skill = _visual_checkpoint(monkeypatch, status)
    task = skill._task
    assert task.phase == "failed" and status in task.last_result["reason"]
    assert "Error" in skill.navigate_to_candidate(task.candidate_id)
    assert len(skill._navigation_spec.goals) == 1 and not task.observed_at


@pytest.mark.parametrize("first,quality", [
    ("confirmed", "confirmed"), ("not_visible", "confirmed"), ("not_visible", "uncertain"),
    ("uncertain", "not_visible"), ("confirmed", "unavailable"), ("uncertain", "confirmed"),
])
def test_plain_find_stopped_view_is_not_arrival_or_permission_to_save(
    monkeypatch: Any, first: str, quality: str,
) -> None:
    skill, _ = _live_drawer()
    task, nav = skill._task, skill._navigation_spec
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *_: _drawer_projection(2.90))
    skill._settle_search_pause = lambda *_: True
    skill._sample_search_frame = lambda *_: None
    nav.reached = False
    nav.get_state = lambda: (NavigationState.IDLE if nav.cancelled or not nav.goals
                             else NavigationState.FOLLOWING_PATH)

    def drive(goal: PoseStamped) -> None:
        skill._latest_odom.position.x = task.travelled_distance = 1.02

    nav.on_goal = drive
    frames = []

    def assess(model: str, image: Any, query: str, **kwargs: Any) -> tuple[str, str]:
        frames.append(image)
        return (first if len(frames) == 1 else quality), "抽屉和把手"

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", assess)
    assert skill.navigate_to_visual_point(task.observation_id, [0.57, 0.48])["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(2), task.last_result
    assert len(frames) == (3 if first != "confirmed" and quality == "confirmed" else 2)
    assert all(a.ts < b.ts for a, b in zip(frames, frames[1:]))
    observed = quality == "confirmed"
    assert task.phase == ("completed" if observed else "failed")
    assert task.evidence_flags() == {"observed": observed, "arrived": False, "saved": False}
    assert not skill._rememberable_task and not skill._spatial_memory.saved_observations
    assert len(nav.goals) == 1 and nav.cancelled


def test_obstacle_at_checkpoint_cannot_be_replayed(monkeypatch):
    skill = _visual_checkpoint(monkeypatch, blocked="obstacle_found")
    assert skill._task.phase == "failed" and "obstacle_found" in skill._task.last_result["reason"]


def test_checkpoint_missing_pose_stops_before_visual_review(monkeypatch: Any) -> None:
    skill = _drawer_depth_failure()
    nav, task = skill._navigation_spec, skill._task
    skill._visual_goal.locate_visual_goal = lambda *_: _drawer_projection(2.9)
    skill._settle_search_pause = lambda *_: True
    checks = []

    def drive(goal: PoseStamped) -> None:
        skill._tf = SimpleNamespace(get=lambda *args, **kwargs: None)
        nav.reached = False
        skill._latest_odom.position.x = task.travelled_distance = 1.02

    nav.on_goal = drive
    nav.get_state = lambda: (NavigationState.IDLE if nav.cancelled or not nav.goals
                             else NavigationState.FOLLOWING_PATH)
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object",
                        lambda *args, **kwargs: checks.append(args))
    assert skill.navigate_to_visual_point(task.observation_id, [0.48, 0.55])["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(2)
    assert not checks and nav.cancelled and len(nav.goals) == 1
    assert task.phase == "failed" and "pose changed" in task.last_result["reason"]


@pytest.mark.parametrize("error", ["rejected", "rpc"])
@pytest.mark.parametrize("stop_ack", [True, False])
def test_checkpoint_dispatch_failure_reports_once(monkeypatch: Any, error: str, stop_ack: bool) -> None:
    skill = _visual_checkpoint(monkeypatch, resume_error=error, stop_ack=stop_ack)
    task = skill._task
    assert task.phase == "failed" and not task.active and not task.segment_active
    assert task.steps == 2 and task.last_result["stop_confirmed"] is stop_ack
    assert skill._context_stop_required is not stop_ack
    assert len(skill._agent_spec.messages) == 1
    feedback = skill._agent_spec.messages[0].additional_kwargs
    assert feedback["dimos_navigation_status"] == "failed"
    assert task.last_result["reason"] in feedback["dimos_navigation_terminal"]
    if not stop_ack:
        assert "现场接管" in feedback["dimos_navigation_terminal"]
    assert not task.observed_at and not skill._spatial_memory.saved_observations


def test_confirmed_checkpoint_automatically_resumes_same_safe_visual_goal(monkeypatch):
    skill = _visual_checkpoint(monkeypatch)
    nav, task = skill._navigation_spec, skill._task
    assert task.last_result["status"] == "arrived" and not task.active
    assert len(nav.goals) == 2 and nav.known_free_flags == [True, True]
    assert nav.goals[0].position.x == nav.goals[1].position.x
    assert nav.goals[0].position.y == nav.goals[1].position.y
    assert nav.stop_on_blocked and task.confirmed_arrival()
    assert task.verification == "visual_confirmed" and not task.observed_at is None
    assert len(skill._agent_spec.messages) == 1
    assert skill._agent_spec.messages[0].additional_kwargs["dimos_navigation_status"] == "completed"


@pytest.mark.parametrize("confirmed", [True, False])
def test_verify_arrival_once_before_any_more_motion(monkeypatch, confirmed):
    skill = _drawer_depth_failure()
    nav, task, agent = skill._navigation_spec, skill._task, skill._agent_spec
    previous_id = task.observation_id
    skill._visual_goal.locate_visual_goal = lambda *_: _drawer_projection(3.40)
    skill._settle_search_pause = lambda *_: True
    skill._wait_for_post_result_image = lambda *_: FakeImage(time.time() + 0.01)
    nav.reached = True
    nav.on_goal = lambda goal: setattr(skill, "_latest_odom", goal)
    checked = []

    def verify(model, image, query, *, view_requirement):
        checked.append((image, query, view_requirement))
        assert "Error" in skill.navigate_to_candidate(task.candidate_id)
        return ("confirmed", "正面三层把手") if confirmed else ("uncertain", "柜体被挡")

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", verify)
    assert skill.navigate_to_visual_point(previous_id, [0.49, 0.52])["__dimos_yield_segment__"]
    assert agent.event.wait(1)
    assert task.observation_id != previous_id and task.confirmed_arrival()
    assert checked == [(task.observation, "木质抽屉柜", skill._last_human_input)]
    assert len(nav.goals) == 1 and not task.active and not skill._spatial_memory.saved_observations
    assert agent.messages[-1].additional_kwargs["dimos_navigation_status"] == (
        "completed" if confirmed else "failed"
    )
    assert task.evidence_flags() == {"arrived": True, "observed": confirmed, "saved": False}


def test_front_approach_cannot_substitute_history_or_force_a_closer_view():
    skill = _drawer_depth_failure()
    task = skill._task
    candidate = skill._add_candidate(task, "visual_memory", 1.0, {
        "pos_x": 1, "pos_y": 0, "rot_z": 0, "coordinate_frame": "odom",
    })
    assert "Error" in skill.navigate_to_candidate(candidate.candidate_id)
    skill._visual_goal.locate_visual_goal = lambda *_: {"ok": False, "reason": "target_within_standoff"}
    assert "target_within_standoff" in skill.navigate_to_visual_point(task.observation_id, [0.5, 0.5])
    assert not task.active and not task.observed_at and not skill._navigation_spec.goals


def test_visual_arrival_waits_for_final_turn_and_real_stationary_samples(monkeypatch):
    skill = _drawer_depth_failure()
    nav, task = skill._navigation_spec, skill._task
    skill._segment_timeout_sec = 2.0
    skill._visual_goal.locate_visual_goal = lambda *_: _drawer_projection(2.1)
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object",
                        lambda *args, **kw: ("confirmed", "三层抽屉"))

    def near_turn(goal):
        nav.reached = False
        skill._latest_odom = goal
        task.travelled_distance = 1.09

    nav.on_goal = near_turn
    assert skill.navigate_to_visual_point(task.observation_id, [0.5, 0.5])["__dimos_yield_segment__"]
    assert not skill._agent_spec.event.wait(0.08) and not nav.cancelled
    nav.reached = True
    for _ in range(30):
        if skill._agent_spec.event.wait(0.05):
            break
        skill._on_odom(PoseStamped(frame_id="odom", position=(1.1, 0, 0), ts=time.time()))
    assert skill._agent_spec.event.is_set() and task.phase == "completed"
    assert task.confirmed_arrival() and task.verification == "visual_confirmed"


def test_cancel_during_visual_verification_never_publishes_success(monkeypatch):
    skill = _drawer_depth_failure()
    task = skill._task
    skill._visual_goal.locate_visual_goal = lambda *_: _drawer_projection(2.1)
    skill._settle_search_pause = lambda *_: True
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    review = skill._review_visual_segment

    def delayed(*args, **kwargs):
        entered.set()
        release.wait(2)
        return "confirmed", "late"

    def reviewed(*args):
        review(*args)
        done.set()

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", delayed)
    skill._review_visual_segment = reviewed
    skill.navigate_to_visual_point(task.observation_id, [0.5, 0.5])
    try:
        assert entered.wait(1)
        skill.stop_navigation()
    finally:
        release.set()
    assert done.wait(1) and task.phase == "cancelled" and not task.observed_at
    assert not skill._agent_spec.messages and not skill._spatial_memory.saved_observations


@pytest.mark.parametrize("ack", [True, False])
def test_rejected_visual_dispatch_releases_motion_lock_only_with_ack(ack):
    skill = _drawer_depth_failure()
    skill._visual_goal.locate_visual_goal = lambda *_: _drawer_projection(2.1)
    skill._navigation_spec.set_goal = lambda *args, **kwargs: False
    skill._navigation_spec.cancel_goal = lambda: ack
    skill.navigate_to_visual_point(skill._task.observation_id, [0.5, 0.5])
    assert skill._task.phase == "failed" and skill._task.last_result["stop_confirmed"] is ack
    assert skill._context_stop_required is not ack


@pytest.mark.parametrize("status,pause", [("not_visible", True), ("confirmed", False)])
def test_approach_preview_pauses_on_loss_only(monkeypatch, status, pause):
    skill = _drawer_depth_failure()
    skill._scan_lock = threading.Lock()
    task = skill._task
    task.visual_anchor = (2, 0)
    task.segment_active, task.phase, task.source = True, "navigating", "visual"
    task.segment_id, task.cancel = "track", threading.Event()
    hit = threading.Event()
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object",
                        lambda *args, **kwargs: (status, "preview"))
    time.sleep(0.02)  # Distinct receive tick on Windows.
    skill._on_color_image(FakeImage(time.time() + 0.01))
    skill._sample_search_frame(task, task.cancel, hit, task.started)
    assert skill._scan_lock.acquire(timeout=1)
    skill._scan_lock.release()
    assert task.scan_count == 1 and hit.is_set() is pause
    assert not task.observed_at and not skill._navigation_spec.goals


def test_drawer_only_one_stationary_refresh_no_automatic_approach() -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    old = task.observation_id
    first = skill.navigate_to_visual_point(old, [0.57, 0.48])
    assert "Depth-only proposal [0.5844, 0.4486]" in first
    assert "retry instructions" in skill.observe()
    assert "different" in skill.navigate_to_visual_point(old, [0.57, 0.48])
    assert not task.depth_refreshed
    result = skill.invoke_context_skill(1, "navigate_to_visual_point", [old, [0.57, 0.53]], {})
    assert result["__dimos_tool_image__"] and task.depth_refreshed
    assert task.observe_calls == 1 and "retry instructions" in skill.observe()
    new = task.observation_id
    assert new != old and new in result["text"] and not task.unsupported_image_points
    assert "stale" in skill.navigate_to_visual_point(old, [0.58, 0.44])
    assert "full arrival required" in skill.finish_navigation_task("已到达", True)
    assert "no_target_surface" in skill.navigate_to_visual_point(new, [0.57, 0.48])
    failure = skill.invoke_context_skill(1, "navigate_to_visual_point", [new, [0.57, 0.53]], {})
    assert failure["status"] == "failed" and not task.active
    assert not skill._navigation_spec.goals and not skill._spatial_memory.saved_observations


def test_drawer_refresh_respects_existing_observation_budget() -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    task.observe_calls = skill._max_observations_per_task
    old = task.observation_id
    skill.navigate_to_visual_point(old, [0.57, 0.48])
    result = skill.navigate_to_visual_point(old, [0.57, 0.53])
    assert "no_target_surface" in result and not task.active and not task.depth_refreshed
    assert not skill._navigation_spec.goals


@pytest.mark.parametrize("condition", ["timeout", "old", "movement", "height", "scene", "cancel", "no_tf"])
def test_drawer_refresh_fails_closed(condition: str) -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    obs = task.observation_id
    skill.navigate_to_visual_point(obs, [0.57, 0.48])
    capture = skill._wait_for_post_result_image

    def changed(*args: Any) -> Any:
        if condition == "timeout":
            return None
        if condition == "old":
            return task.observation
        if condition == "movement":
            task.moved_during_assessment = True
        if condition == "height":
            skill._on_odom(PoseStamped(frame_id="odom", position=Vector3(0, 0, -0.18),
                                       orientation=Quaternion()))
        if condition == "scene":
            skill._spatial_memory.scene = "different"
        if condition == "cancel":
            skill.stop_navigation()
        if condition == "no_tf":
            skill._tf = SimpleNamespace(get=lambda *_args, **_kw: None)
        return capture(*args)

    skill._wait_for_post_result_image = changed
    assert isinstance(skill.navigate_to_visual_point(obs, [0.57, 0.53]), str)
    assert not task.active and not skill._navigation_spec.goals
    assert not skill._spatial_memory.saved_observations


def test_stop_on_localization_failure_never_explores() -> None:
    skill = _context_skill()
    skill.begin_context_turn("找扫把，如果定位或导航失败，请停止并报告具体原因。", 1, "a" * 64)
    skill.start_navigation_task("扫把")
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *_: {
        "ok": False, "reason": "no_target_surface",
    })
    args = [skill._task.observation_id, [0.5, 0.5]]
    reply = skill.invoke_context_skill(1, "navigate_to_visual_point", args, {})
    assert reply["status"] == "failed" and "no_target_surface" in reply["message"]
    assert not skill._navigation_spec.goals


@pytest.mark.parametrize("lead", ["请靠近木质抽屉柜", "请自主移动到木质抽屉柜正面附近"])
def test_view_request_binds_target_and_stops_on_blocked_route(lead: str) -> None:
    skill = _context_skill()
    text = lead + "，寻找能看清三层抽屉和把手的正面位置。若路径受阻则停下。暂时不要保存观察点。"
    assert skill.begin_context_turn(text, 1, "a" * 64)["require_search"]
    assert "Error:" in skill.start_navigation_task("把手")
    assert "Error:" in skill.start_navigation_task("观察点", "place")
    assert isinstance(skill.start_navigation_task("木质抽屉柜", inspection=True), str)
    assert skill._task is None
    assert skill.start_navigation_task("木质抽屉柜")["__dimos_tool_image__"]
    assert skill._task.stop_on_failure and not skill._task.exploration_allowed
    assert "Error:" in skill.search_memory("把手")
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *_: {
        "ok": False, "reason": "observation_pose_unreachable",
    })
    args = [skill._task.observation_id, [0.5, 0.5]]
    reply = skill.invoke_context_skill(1, "navigate_to_visual_point", args, {})
    assert reply["status"] == "failed" and "unreachable" in reply["message"]
    assert not skill._task.active and not skill._navigation_spec.goals


def test_stale_pose_after_projection_sends_no_motion() -> None:
    skill = _context_skill()
    skill.begin_context_turn("寻找椅子", 1, "a" * 64)
    skill.start_navigation_task("椅子")

    def project(*args: Any) -> dict[str, Any]:
        skill._latest_odom.position.x += 0.25
        return {"ok": True, "x": 1, "y": 0, "yaw": 0, "frame_id": "odom",
                "target_odom": [2, 0], "standoff": 1}

    skill._visual_goal = SimpleNamespace(locate_visual_goal=project)
    assert "位姿" in skill.navigate_to_visual_point(skill._task.observation_id, [0.5, 0.5])
    assert not skill._task.active and not skill._navigation_spec.goals


def test_agent_stop_is_terminal_and_attributed() -> None:
    skill = _context_skill()
    skill.begin_context_turn("找扫把", 1, "a" * 64)
    skill.start_navigation_task("扫把")
    result = skill.invoke_context_skill(1, "stop_navigation", [], {})
    assert "cancelled" in result and not skill._task.active
    assert skill._task.last_result["terminal_reason"] == "agent cancelled"
    assert skill._navigation_spec.cancel_count == 1


@pytest.mark.parametrize("converging", [True, False])
def test_final_turn_watchdog_requires_reduced_angle_error(monkeypatch: Any, converging: bool) -> None:
    skill = _context_skill(nav=FakeNavigation(reached=False))
    skill.begin_context_turn("find chair", 1, "a" * 64)
    task = skill._new_task("chair")
    task.deadline = 20.0
    task.segment_active = True
    clock = [0.0]
    skill._turn_grace_sec = skill._no_progress_sec = 1.0
    skill._odom_error = lambda: None
    monkeypatch.setattr("dimos.agents.skills.nx_closed_loop.time.monotonic", lambda: clock[0])
    goal = PoseStamped(frame_id="odom", position=Vector3(0, 0, 0),
                       orientation=Quaternion.from_euler(Vector3(0, 0, 1.0)))

    def advance(seconds: float) -> None:
        clock[0] += seconds
        yaw = clock[0] * 0.06 if converging else (0.1 if round(clock[0] * 5) % 2 else 0.0)
        skill._latest_odom.orientation = Quaternion.from_euler(Vector3(0, 0, yaw))

    task.cancel = threading.Event()
    monkeypatch.setattr(task.cancel, "wait", advance)
    skill._wait_for_segment(task, goal, 1, True, task.cancel, 0.0, 3.0)
    assert (clock[0] >= 3.0) == converging
    assert not task.confirmed_arrival()


def test_no_progress_recovers_once_with_new_goal_and_original_budget() -> None:
    nav = FakeNavigation(reached=False)
    skill = _skill(
        memory_rows=[
            {"metadata": {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"}, "similarity": 0.9}
        ],
        nav=nav,
    )
    nav.on_goal = None
    skill._segment_timeout_sec = 1
    skill._turn_grace_sec = 0.01
    skill._no_progress_sec = 0.01
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
        assert skill._agent_spec.event.wait(1)
        assert skill._task.active and skill._task.phase == "recovering"
        assert "cannot be retried" in skill.navigate_to_candidate(candidate_id)
        alternative = skill._add_candidate(
            skill._task, "visual", 1.0, {"pos_x": 0, "pos_y": 1, "coordinate_frame": "odom"}
        )
        skill._agent_spec.event.clear()
        assert "started" in skill.navigate_to_candidate(alternative.candidate_id)["message"]
        assert skill._agent_spec.event.wait(1)
        assert not skill._task.active
        assert skill._task.steps == 2 and skill._task.recoveries == 1
    finally:
        stop.set()
        thread.join(timeout=1)


def test_partial_object_completion_uses_agent_observation_and_stops() -> None:
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("chair")
    task.observation = FakeImage()
    task.observation_id = "fresh"
    task.last_observed_image_received_monotonic = time.monotonic()
    task.last_result = {"status": "partial", "observation_id": "fresh"}
    task.last_observed_image_received_monotonic -= 16
    assert "fresh observation" in skill.finish_navigation_task("chair reached", True)
    task.last_observed_image_received_monotonic = time.monotonic()
    assert "agent_confirmed" in skill.finish_navigation_task("chair reached in image", True)
    assert task.phase == "completed" and not task.active
    assert task.last_result["terminal_reason"] == "chair reached in image"
    assert skill._navigation_spec.cancel_count == 1


def test_terminal_ledger_once_per_task_and_session(tmp_path: Any) -> None:
    first = _skill()
    task = first._new_task("chair")
    task.attempts.append({"status": "arrived", "observation_id": "frame"})
    first.stop_navigation()
    first.stop_navigation()
    second = _skill()
    other = second._new_task("table")
    second.stop_navigation()
    paths = list((tmp_path / "navlogs").rglob("*.jsonl"))
    assert len(paths) == 2
    records = [
        json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert {r["task_id"] for r in records} == {task.task_id, other.task_id}
    assert len({r["scene_id"] for r in records}) == 1
    assert len({r["session_id"] for r in records}) == 2
    assert (
        next(r for r in records if r["task_id"] == task.task_id)["attempts"][0]["observation_id"]
        == "frame"
    )
    assert all("base64" not in json.dumps(record) for record in records)


def test_place_confirmation_rechecks_current_odom() -> None:
    skill = _skill()
    task = skill._new_task("home")
    candidate = skill._add_candidate(
        task, "saved_location", 1.0, {"pos_x": 1, "pos_y": 0, "coordinate_frame": "odom"}
    )
    task.goal_type = "place"
    task.candidate_id = candidate.candidate_id
    task.source = "saved_location"
    task.last_result = {"status": "arrived"}
    assert "fresh odometry" in skill.finish_navigation_task(success=True)
    skill._on_odom(
        PoseStamped(frame_id="odom", position=Vector3(1, 0, 0), orientation=Quaternion())
    )
    assert "geometric_confirmed" in skill.finish_navigation_task(success=True)


def test_detour_travelled_distance_bounds_segment() -> None:
    nav = FakeNavigation(reached=False)
    skill = _skill(
        memory_rows=[
            {"metadata": {"pos_x": 3, "pos_y": 0, "coordinate_frame": "odom"}, "similarity": 0.9}
        ],
        nav=nav,
    )
    nav.on_goal = None
    skill._max_segment_distance = 1.8
    skill._segment_timeout_sec = 2
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
        stamp = time.time()
        skill._on_odom(
            PoseStamped(ts=stamp + 0.001, frame_id="odom", position=Vector3(0, 1.1, 0), orientation=Quaternion())
        )
        skill._on_odom(
            PoseStamped(ts=stamp + 0.002, frame_id="odom", position=Vector3(0, 0.2, 0), orientation=Quaternion())
        )
        assert skill._agent_spec.event.wait(1)
        result = skill._task.last_result
        assert result["status"] == "partial"
        assert result["travelled_distance"] >= 1.8
        assert result["displacement"] < 0.3
        assert result["path_progress"] is None
    finally:
        stop.set()
        thread.join(timeout=1)


def test_last_partial_segment_immediately_exhausts_task_budget() -> None:
    nav = FakeNavigation(reached=False)
    skill = _skill(
        memory_rows=[
            {"metadata": {"pos_x": 3, "pos_y": 0, "coordinate_frame": "odom"}, "similarity": 0.9}
        ],
        nav=nav,
    )
    nav.on_goal = None
    skill._max_steps = 1
    skill._max_segment_distance = 0.5
    skill._segment_timeout_sec = 1
    candidate_id = _candidate_id(skill.navigate_with_text("chair"))
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        assert "started" in skill.navigate_to_candidate(candidate_id)["message"]
        skill._on_odom(
            PoseStamped(frame_id="odom", position=Vector3(0.6, 0, 0), orientation=Quaternion(),
                        ts=skill._task.last_motion_ts + 0.01)
        )
        assert skill._agent_spec.event.wait(1)
        assert not skill._task.active
        assert skill._task.phase == "failed"
        assert "step budget exhausted" in skill._task.last_result["status"]
        assert len(skill._agent_spec.messages) == 1
    finally:
        stop.set()
        thread.join(timeout=1)


def test_old_camera_frame_delivered_late_is_not_new_observation() -> None:
    skill = _skill(image_timeout=0.08)
    task = skill._new_task("chair")
    task.observation = FakeImage(time.time() - 2.0)
    old = FakeImage(task.observation.ts)
    result_time = time.monotonic()
    skill._on_color_image(old)
    assert skill._wait_for_post_result_image(result_time, threading.Event()) is None
    skill._on_color_image(FakeImage(time.time() + 10.0))
    assert skill._wait_for_post_result_image(result_time, threading.Event()) is None

def test_map_stale_terminates_task_without_motion() -> None:
    from types import SimpleNamespace
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task('fridge')
    task.observation_id = 'frame'
    task.observation = SimpleNamespace(data=SimpleNamespace(shape=(360, 640, 3)), ts=time.time())
    task.observation_pose = {'frame_id': 'odom'}
    skill._visual_goal = SimpleNamespace(locate_visual_goal=lambda *args: {'ok': False, 'reason': 'map_stale'})
    assert 'map_stale' in skill.navigate_to_visual_point('frame', [.5, .5])
    assert not task.active and task.phase == 'failed'
    assert not skill._navigation_spec.goals
    assert skill._new_task('fridge') is None
    skill._on_human_input('new task')
    assert skill._new_task('fridge') is not None


def test_object_finish_accepts_new_observe_after_partial() -> None:
    from types import SimpleNamespace
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._tf = SimpleNamespace(get=lambda *args, **kwargs: None)
    task = skill._new_task("chair")
    task.started = time.monotonic() - 1
    task.last_result = {"status": "partial", "observation_id": "old"}
    task.observation_id = "old"
    task.observation = FakeImage(time.time() - 1)
    task.last_observed_image_received_monotonic = task.started
    skill._latest_image = FakeImage()
    skill._latest_image_received_monotonic = time.monotonic()
    assert skill.observe()["__dimos_tool_image__"]
    assert task.observation_id != "old"
    assert "agent_confirmed" in skill.finish_navigation_task("chair reached", True)
    assert skill._navigation_spec.cancel_count == 1


def test_object_finish_accepts_initial_image_and_failure_stops() -> None:
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("chair")
    task.observation_id = "initial"
    task.observation = FakeImage()
    task.last_observed_image_received_monotonic = time.monotonic()
    assert "agent_confirmed" in skill.finish_navigation_task("already next to chair", True)
    assert skill._navigation_spec.cancel_count == 1
    skill._on_human_input("new goal")
    task = skill._new_task("desk")
    assert "without confirmation" in skill.finish_navigation_task("not visible", False)
    assert skill._navigation_spec.cancel_count == 2 and not task.active


def test_planning_delay_does_not_consume_motion_grace(monkeypatch) -> None:
    nav = FakeNavigation(reached=False)
    skill = _skill(nav=nav)
    skill._expire_task = lambda task: None
    task = skill._new_task('chair')
    candidate = skill._add_candidate(task, 'visual', 1.0, {
        'pos_x': 1, 'pos_y': 0, 'coordinate_frame': 'odom',
    })
    clock = [100.0]
    task.deadline = 200.0
    monkeypatch.setattr('dimos.agents.skills.nx_closed_loop.time.monotonic', lambda: clock[0])
    skill._latest_odom_received_monotonic = 100.0
    nav.set_goal = lambda goal: clock.__setitem__(0, 113.0) or True
    captured = []
    class FakeThread:
        def __init__(self, target, args, daemon): captured.append(args)
        def start(self): pass
    monkeypatch.setattr('dimos.agents.skills.nx_closed_loop.threading.Thread', FakeThread)
    assert "started" in skill.navigate_to_candidate(candidate.candidate_id)["message"]
    assert captured[0][-2] == 113.0
    assert captured[0][-1] == skill._segment_timeout_sec
    assert task.segment_active


def test_planning_exhausts_task_deadline_and_cancels(monkeypatch) -> None:
    nav = FakeNavigation(reached=False)
    skill = _skill(nav=nav)
    skill._expire_task = lambda task: None
    task = skill._new_task('chair')
    candidate = skill._add_candidate(task, 'visual', 1.0, {
        'pos_x': 1, 'pos_y': 0, 'coordinate_frame': 'odom',
    })
    clock = [100.0]
    task.deadline = 110.0
    monkeypatch.setattr('dimos.agents.skills.nx_closed_loop.time.monotonic', lambda: clock[0])
    skill._latest_odom_received_monotonic = 100.0
    nav.set_goal = lambda goal: clock.__setitem__(0, 111.0) or True
    assert 'deadline expired during planning' in skill.navigate_to_candidate(candidate.candidate_id)
    assert nav.cancel_count == 1 and not task.active and not task.segment_active
    assert task.last_result['status'] == 'timed-out'


@pytest.mark.parametrize('turning', [False, True])
def test_no_progress_watchdog_counts_bounded_turning(monkeypatch, turning) -> None:
    nav = FakeNavigation(reached=False)
    skill = _skill(nav=nav)
    skill._expire_task = lambda task: None
    task = skill._new_task('chair')
    task.deadline = 100.0
    task.segment_start = (0.0, 0.0)
    task.segment_active = True
    clock = [0.0]
    skill._turn_grace_sec = 1.0
    skill._no_progress_sec = 1.0
    skill._odom_error = lambda: None
    monkeypatch.setattr('dimos.agents.skills.nx_closed_loop.time.monotonic', lambda: clock[0])
    goal = PoseStamped(frame_id='odom', position=Vector3(2, 0, 0), orientation=Quaternion())
    class Cancel:
        def is_set(self): return False
        def wait(self, seconds):
            clock[0] += seconds
            if turning:
                skill._latest_odom.orientation = Quaternion.from_euler(Vector3(0, 0, clock[0] * 0.4))
            if clock[0] >= 2.0:
                task.active = False
    cancel = Cancel()
    task.cancel = cancel
    skill._wait_for_post_result_image = lambda *args: None
    skill._wait_for_segment(task, goal, 1, True, cancel, 0.0, 5.0)
    if turning:
        assert clock[0] >= 2.0 and nav.cancel_count == 0
    else:
        assert clock[0] < 2.0 and nav.cancel_count == 1


def test_turn_progress_budget_cannot_allow_unlimited_spinning(monkeypatch) -> None:
    nav = FakeNavigation(reached=False)
    skill = _skill(nav=nav)
    skill._expire_task = lambda task: None
    task = skill._new_task('chair')
    task.deadline = 100.0
    task.segment_start = (0.0, 0.0)
    task.segment_active = True
    clock = [0.0]
    skill._turn_grace_sec = 1.0
    skill._no_progress_sec = 1.0
    skill._odom_error = lambda: None
    monkeypatch.setattr('dimos.agents.skills.nx_closed_loop.time.monotonic', lambda: clock[0])
    goal = PoseStamped(frame_id='odom', position=Vector3(2, 0, 0), orientation=Quaternion())
    class Cancel:
        def is_set(self): return False
        def wait(self, seconds):
            clock[0] += seconds
            skill._latest_odom.orientation = Quaternion.from_euler(Vector3(0, 0, clock[0] * 2.0))
    skill._wait_for_post_result_image = lambda *args: None
    task.cancel = Cancel()
    skill._wait_for_segment(task, goal, 1, True, task.cancel, 0.0, 15.0)
    assert nav.cancel_count == 1 and clock[0] < 6.0


def test_frontier_search_requires_explicit_intent_and_respects_visited():
    from types import SimpleNamespace
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("find target")
    assert task is not None
    skill._visual_goal = SimpleNamespace(frontier_candidates=lambda x, y: {
        "ok": True, "candidates": [{"x": 1.0, "y": 0.0, "yaw": 0.0}, {"x": 2.0, "y": 0.0, "yaw": 0.0}]})
    assert "explicit" in skill.search_frontiers()
    task.exploration_allowed = True
    task.visited_frontiers.append((1.0, 0.0))
    result = skill.search_frontiers()
    assert "(2.00, 0.00)" in result and "(1.00, 0.00)" not in result
    task.steps = skill._max_steps
    assert skill.search_frontiers()["dimos_terminal"] is True


def test_stop_cancels_before_failing_invalidation_and_finish_survives():
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("explore")
    task.segment_active = True
    task.cancel = threading.Event()
    class FailingAgent:
        def invalidate_navigation(self, task_id):
            assert task.cancel.is_set() and skill._navigation_spec.cancelled
            raise RuntimeError("offline")
    skill._agent_spec = FailingAgent()
    assert skill.stop_navigation().startswith("Stopped")
    assert task.phase == "cancelled" and not task.active
    skill._human_input_count += 1
    task = skill._new_task("explore")
    task.goal_type = "exploration"
    result = skill.finish_navigation_task("partial coverage", success=True)
    assert "completed" in result and task.phase == "completed" and not task.active


def test_frontier_rpc_rechecks_cancellation_and_segment():
    from types import SimpleNamespace
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("find target")
    task.exploration_allowed = True
    def lookup(x, y):
        task.segment_active = True
        return {"ok": True, "candidates": [{"x": 1, "y": 0, "yaw": 0}]}
    skill._visual_goal = SimpleNamespace(frontier_candidates=lookup)
    assert "wait" in skill.search_frontiers()
    assert not skill._candidates


@pytest.mark.parametrize("text,expected", [
    ("找一下杯子", True), ("找找椅子", True), ("去没去过的地方", True),
    ("不要找杯子", False), ("不去没去过的地方", False), ("仅搜索记忆", False),
])
def test_frontier_intent_from_user_request(text, expected):
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._wait_for_post_result_image = lambda *args: None
    skill._last_human_input = text
    skill.start_navigation_task(text)
    assert skill._task.exploration_allowed is expected


def test_frontier_failure_is_terminal_and_cannot_retry():
    from types import SimpleNamespace
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("explore")
    task.exploration_allowed = True
    calls = []
    def lookup(x, y):
        calls.append(1)
        return {"ok": True, "candidates": []}
    skill._visual_goal = SimpleNamespace(frontier_candidates=lookup)
    assert skill.search_frontiers()["dimos_terminal"] is True
    assert not task.active and task.last_result["status"] == "failed"
    skill.search_frontiers()
    assert len(calls) == 1


def test_frontier_failure_does_not_terminate_new_active_segment():
    from types import SimpleNamespace
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("explore")
    task.exploration_allowed = True
    def lookup(x, y):
        task.segment_active = True
        return {"ok": False, "reason": "pose_not_safe"}
    skill._visual_goal = SimpleNamespace(frontier_candidates=lookup)
    assert "wait" in skill.search_frontiers()
    assert task.active


def test_navigation_fence_blocks_old_turn_until_prepared() -> None:
    skill = _skill()
    finished = threading.Event()
    skill._expire_task = lambda task: finished.set()
    skill.fence_agent_turn()
    assert skill._new_task("old") is None
    skill.prepare_agent_turn()
    assert skill._new_task("new") is not None
    assert finished.wait(1)


def _inspection_task() -> tuple[Any, Any]:
    from dimos.agents.skills.nx_closed_loop import _Task
    skill = _skill(image_timeout=3.0)
    skill._verifier_model = "test-model"
    skill._wait_for_post_result_image = lambda start, cancel: FakeImage()
    task = _Task("inspect-task", "机房", time.monotonic(), time.monotonic() + 20)
    task.goal_type = "place"
    task.inspection = True
    task.source = "saved_location"
    skill._task = task
    candidate = skill._add_candidate(task, "saved_location", 1.0, {
        "pos_x": 0, "pos_y": 0, "coordinate_frame": "odom"
    })
    assert candidate is not None
    task.candidate_id = candidate.candidate_id
    image = FakeImage()
    skill._latest_image_received_monotonic = time.monotonic()
    observation_id = "arrival-frame"
    task.observation_id = observation_id
    task.observation = image
    task.last_observed_image_received_monotonic = time.monotonic()
    task.last_result = {"status": "arrived", "full_candidate_reached": True,
                        "observation_id": observation_id}
    return skill, task


def test_inspection_requires_arrival_and_correct_purpose(monkeypatch: Any) -> None:
    from dimos.agents.skills import site_inspection
    calls: list[Any] = []
    monkeypatch.setattr(site_inspection, "inspect_site", lambda *args: calls.append(args))
    skill, task = _inspection_task()
    task.last_result["status"] = "partial"
    assert "Error:" in skill.inspect_arrival()
    task.last_result["status"] = "arrived"
    task.inspection = False
    assert "Error:" in skill.inspect_arrival()
    assert not calls


def test_inspection_reports_once_and_blocks_early_finish(monkeypatch: Any) -> None:
    from dimos.agents.skills import site_inspection
    calls: list[Any] = []
    monkeypatch.setattr(site_inspection, "inspect_site", lambda *args: calls.append(args) or "巡检结果")
    skill, task = _inspection_task()
    assert "inspect_arrival" in skill.finish_navigation_task(success=True)
    assert skill.inspect_arrival() == {"dimos_terminal": True, "message": "巡检结果"}
    assert len(calls) == 1
    assert "Error:" in skill.inspect_arrival()
    assert task.phase == "completed"


def test_cancel_during_inspection_discards_late_report(monkeypatch: Any) -> None:
    from dimos.agents.skills import site_inspection
    entered, release = threading.Event(), threading.Event()
    def inspect(*args: Any) -> str:
        entered.set()
        assert release.wait(2)
        return "late report"
    monkeypatch.setattr(site_inspection, "inspect_site", inspect)
    skill, task = _inspection_task()
    output: list[Any] = []
    thread = threading.Thread(target=lambda: output.append(skill.inspect_arrival()))
    thread.start()
    assert entered.wait(2)
    skill.stop_navigation()
    release.set()
    thread.join(2)
    assert task.phase == "cancelled"
    assert "discarded" in output[0]


def test_inspection_memory_requires_exact_task_name_without_visual_fallback() -> None:
    skill, task = _inspection_task()
    queried: list[str] = []
    skill._spatial_memory.query_by_text = lambda query, limit=5: queried.append(query) or []
    assert "exact" in skill.search_memory("other")
    assert "not found" in skill.search_memory(task.query)
    assert not queried


def test_inspection_uses_new_frame_after_arrival(monkeypatch: Any) -> None:
    from dimos.agents.skills import site_inspection
    skill, task = _inspection_task()
    arrival_image = task.observation
    new_image = FakeImage()
    skill._wait_for_post_result_image = lambda start, cancel: new_image
    used: list[Any] = []
    monkeypatch.setattr(site_inspection, "inspect_site", lambda model, image, location: used.append(image) or "ok")
    assert skill.inspect_arrival()["message"] == "ok"
    assert used == [new_image] and used[0] is not arrival_image


def test_inspection_blocks_motion_and_frontier_after_start() -> None:
    skill, task = _inspection_task()
    task.inspection_attempted = True
    task.exploration_allowed = True
    assert "navigation is unavailable" in skill.navigate_to_candidate(task.candidate_id)
    assert "exact saved location" in skill.search_frontiers()
    assert not skill._navigation_spec.goals

@pytest.mark.parametrize("text,question,enabled", [
    ("去巡检点 A，看看冰箱门是否关闭", "看看冰箱门是否关闭", True),
    ("去巡检点 A 巡检", "", True),
    ("去巡检点 A，不要检查冰箱", "检查冰箱", False),
    ("去巡检点 A，不要看看冰箱", "看看冰箱", False),
])
def test_inspection_question_intent(text, question, enabled):
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._wait_for_post_result_image = lambda *args: None
    skill._last_human_input = text
    skill.start_navigation_task("巡检点 A", "place", True, question)
    assert skill._task.inspection is enabled
    assert skill._task.inspection_question == (question if enabled else "")


def test_inspection_question_dispatch(monkeypatch):
    from dimos.agents.skills import site_inspection
    skill, task = _inspection_task()
    task.inspection_question = "检查冰箱门是否关闭"
    calls = []
    monkeypatch.setattr(site_inspection, "inspect_question", lambda *args: calls.append(args) or "回答")
    assert skill.inspect_arrival()["message"] == "回答"
    assert calls[0][2:] == (task.query, task.inspection_question)


def test_invalid_inspection_question_does_not_start_task():
    skill = _skill()
    skill._last_human_input = "去巡检点 A 检查"
    result = skill.start_navigation_task("巡检点 A", "place", True, "检查冰箱")
    assert "exact contiguous excerpt" in result
    assert skill._task is None


def test_relative_sequence_is_frozen_and_requires_verified_steps() -> None:
    from dimos.agents.skills.nx_closed_loop import _parse_relative_steps
    assert _parse_relative_steps("前进1米，左转45°，再前进半米") == [(1, 0), (0, 45), (0.5, 0)]
    assert _parse_relative_steps("前进1米，左转45°，不要前进1米") is None
    assert _parse_relative_steps("前进1米，再随便走走") is None
    nav = FakeNavigation(reached=True)
    nav.set_direct_goal = nav.set_goal
    skill = _skill(nav=nav)
    task = skill._new_task("relative")
    task.relative_steps = _parse_relative_steps("前进1米，左转45°，再前进半米")
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        for index in range(3):
            skill._agent_spec.event.clear()
            assert "started" in skill.move_relative()["message"]
            assert skill._agent_spec.event.wait(1)
            assert task.last_result["status"] == "arrived"
            assert task.relative_index == index + 1
        assert "all requested" in skill.move_relative()
        assert len(nav.goals) == 3
        assert nav.goals[2].position.x == pytest.approx(1 + 0.5 / 2**0.5)
        assert nav.goals[2].position.y == pytest.approx(0.5 / 2**0.5)
    finally:
        stop.set()
        thread.join(timeout=1)


def test_relative_turn_does_not_accept_xy_only_arrival() -> None:
    nav = FakeNavigation(reached=True)
    nav.set_direct_goal = nav.set_goal
    skill = _skill(nav=nav)
    task = skill._new_task("relative")
    task.relative_steps = [(0, 45)]
    nav.on_goal = lambda goal: None
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        assert "started" in skill.move_relative()["message"]
        assert skill._agent_spec.event.wait(1)
        assert task.last_result["status"].startswith("failed")
        assert task.relative_index == 0
        assert nav.cancelled
    finally:
        stop.set()
        thread.join(timeout=1)


def test_relative_sequence_rejects_invalid_last_step_before_motion() -> None:
    from dimos.agents.skills.nx_closed_loop import _parse_relative_steps, _is_relative_request
    assert _parse_relative_steps("前进1米，原地左转45°") == [(1, 0), (0, 45)]
    assert _parse_relative_steps("前进半米") == [(0.5, 0)]
    assert _parse_relative_steps("向前1米") == [(1, 0)]
    assert not _is_relative_request("去前方的冰箱")
    assert _is_relative_request("不要前进1米")
    nav = FakeNavigation()
    nav.set_direct_goal = nav.set_goal
    skill = _skill(nav=nav)
    task = skill._new_task("relative")
    task.relative_steps = [(1, 0), (0, 5)]
    assert "10–179 degrees" in skill.move_relative()
    task.relative_steps = [(1, 0), (0, 179.9)]
    assert "10–179 degrees" in skill.move_relative()
    assert not nav.goals
    skill._last_human_input = "前进1米，再随便走走"
    assert "move_relative" in skill.navigate_with_text("冰箱")
    assert not nav.goals


def test_relative_direct_obstacle_stops_without_waiting_for_timeout() -> None:
    nav = FakeNavigation(reached=False)
    nav.set_direct_goal = nav.set_goal
    nav.get_direct_goal_result = lambda: "obstacle_found"
    skill = _skill(nav=nav)
    skill._segment_timeout_sec = 5
    task = skill._new_task("relative")
    task.relative_steps = [(1, 0)]
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        assert "started" in skill.move_relative()["message"]
        assert skill._agent_spec.event.wait(1)
        assert task.last_result["status"] == "failed: obstacle_found"
        assert nav.cancelled and task.relative_index == 0
    finally:
        stop.set()
        thread.join(timeout=1)


def test_relative_skill_with_real_planner_simulation() -> None:
    import math
    import numpy as np
    from dimos.core.global_config import GlobalConfig
    from dimos.msgs.geometry_msgs import Pose
    from dimos.msgs.nav_msgs import OccupancyGrid
    from dimos.navigation.replanning_a_star.global_planner import GlobalPlanner

    planner = GlobalPlanner(GlobalConfig())
    skill = _skill()
    skill._segment_timeout_sec = 8.0
    class Adapter:
        def set_direct_goal(self, goal):
            return planner.handle_direct_goal(goal)
        def get_direct_goal_result(self):
            return planner.get_direct_goal_result()
        def get_state(self):
            return planner.get_state()
        def cancel_goal(self):
            planner.cancel_goal()
            return True
    skill._navigation_spec = Adapter()
    current = [0.0, 0.0, 0.0]
    grid = OccupancyGrid(np.zeros((100, 100), dtype=np.int8), resolution=0.05,
                         origin=Pose(position=(-2, -2, 0)), frame_id="odom")
    def update(cmd):
        current[0] += cmd.linear.x * math.cos(current[2]) * 0.1
        current[1] += cmd.linear.x * math.sin(current[2]) * 0.1
        current[2] += cmd.angular.z * 0.1
        pose = PoseStamped(frame_id="odom", position=Vector3(current[0], current[1], 0),
                           orientation=Quaternion.from_euler(Vector3(0, 0, current[2])))
        planner.handle_odom(pose)
        skill._on_odom(pose)
        grid.ts = time.time()
        planner.handle_global_costmap(grid)
    planner.start()
    planner.handle_global_costmap(grid)
    planner.handle_odom(skill._latest_odom)
    commands = []
    planner.cmd_vel.subscribe(lambda cmd: (commands.append(cmd), update(cmd)))
    task = skill._new_task("relative")
    task.relative_request = True
    task.relative_steps = [(0.2, 0), (0, 20)]
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        for _ in range(2):
            skill._agent_spec.event.clear()
            assert "started" in skill.move_relative()["message"]
            assert skill._agent_spec.event.wait(8)
            assert task.last_result["status"] == "arrived"
        assert task.relative_index == 2
        assert abs(current[0] - 0.2) <= 0.08
        assert abs(current[2] - math.radians(20)) <= 0.10
    finally:
        planner.stop()
        stop.set()
        thread.join(timeout=1)
    assert commands[-1].linear.x == 0 and commands[-1].angular.z == 0


def test_relative_direct_idle_stops_sequence() -> None:
    nav = FakeNavigation(reached=False)
    nav.set_direct_goal = nav.set_goal
    nav.get_direct_goal_result = lambda: "idle"
    skill = _skill(nav=nav)
    task = skill._new_task("relative")
    task.relative_steps = [(1, 0)]
    stop = threading.Event()
    thread = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    thread.start()
    try:
        assert "started" in skill.move_relative()["message"]
        assert skill._agent_spec.event.wait(1)
        assert task.last_result["status"] == "failed: idle"
        assert nav.cancelled and task.relative_index == 0
    finally:
        stop.set()
        thread.join(timeout=1)


@pytest.mark.parametrize("places,home", [
    (["甲", "丙"], "家门"), (["甲", "乙", "丙"], ""), (["甲", "乙", "丙"], "家"),
])
def test_ordered_patrol_rejects_incomplete_route_before_motion(places, home):
    skill = _skill()
    skill._last_human_input = "依次巡检甲、乙和丙，最后返回家门"
    assert "complete ordered" in skill.start_patrol(places, return_home=home)
    assert skill._task is None and not skill._navigation_spec.goals


@pytest.mark.parametrize("x", [1.0, float("nan")])
def test_patrol_does_not_advance_after_pose_change_during_verification(monkeypatch, x):
    from dimos.agents.skills import site_inspection
    skill, task = _inspection_task()
    task.patrol = [("机房", task.candidate_id), ("乙", "next")]

    def verify(*args):
        skill._latest_odom.position.x = x
        return "正常"

    monkeypatch.setattr(site_inspection, "inspect_site", verify)
    result = skill.inspect_arrival()
    assert "odometry" in result["message"] and task.phase == "failed"
    assert not task.patrol_reports and not skill._navigation_spec.goals


@pytest.mark.parametrize("text,places,home", [
    ("请帮我依次巡检甲和乙，最后返回家", ["甲"], ""),
    ("依次巡检甲，乙，最后返回家", ["甲"], "家"),
    ("巡检甲，最后返回家", ["甲"], ""),
    ("请依次巡检甲和乙最后回到家", ["甲", "乙"], ""),
    ("请依次巡检甲和乙，最后返回家门", ["甲", "乙"], "家"),
    ("依次巡检甲和乙，看看门是否关闭", ["甲"], ""),
    ("找扫把，到达后检查甲", ["甲"], ""),
])
def test_no_dropped_patrol_stop_or_substituted_search(text: str, places: list[str], home: str) -> None:
    skill = _context_skill(locations=[
        {"name": name, "position": {"x": 0, "y": 0}, "coordinate_frame": "odom"}
        for name in ("甲", "乙", "家")
    ])
    assert skill.begin_context_turn(text, 1, "a" * 64)["ok"]
    assert "Error:" in skill.start_patrol(places, return_home=home)
    assert not skill._navigation_spec.goals and skill._task is None


@pytest.mark.parametrize("text", [
    "请帮我依次巡检甲和乙，最后返回家", "依次巡检甲，乙，最后返回家",
    "按顺序巡检「甲」、「乙」，最后回到「家」。", "依次巡检甲和乙最后回到家",
])
def test_accept_full_station_list_with_home(text: str) -> None:
    skill = _context_skill(locations=[
        {"name": name, "position": {"x": 0, "y": 0}, "coordinate_frame": "odom"}
        for name in ("甲", "乙", "家")
    ])
    assert skill.begin_context_turn(text, 1, "a" * 64)["ok"]
    assert skill.start_patrol(["甲", "乙"], return_home="家")["__dimos_yield_segment__"]
    assert [name for name, _ in skill._task.patrol] == ["甲", "乙", "家"]
    skill.stop_navigation()


@pytest.mark.parametrize("phase,location,index,reports", [
    ("completed", "乙", 1, ["甲: ok"]), ("cancelled", "乙", 1, []),
    ("failed", "甲", 1, ["甲: ok"]), ("failed", "家", 2, ["甲: ok"]),
    ("cancelled", "乙", 1, [""]), ("cancelled", "乙", True, ["甲: ok"]),
])
def test_reject_inconsistent_patrol_resume(
    phase: str, location: str, index: int, reports: list[str],
) -> None:
    skill = _context_skill(locations=[
        {"name": name, "position": {"x": 0, "y": 0}, "coordinate_frame": "odom"}
        for name in ("甲", "乙", "家")
    ])
    owner = "a" * 64
    skill._spatial_memory.record_task_event(owner, {
        "task_id": "old", "recorded_at": 1, "kind": "patrol", "location": location,
        "phase": phase, "patrol": {"places": ["甲", "乙"], "questions": ["", ""],
                                  "reports": reports, "index": index, "return_home": "家"},
    })
    assert skill.begin_context_turn("继续巡检", 1, owner)["ok"]
    assert isinstance(skill.repeat_previous_patrol(), str)
    assert skill._task is None and not skill._navigation_spec.goals


def test_patrol_validates_route_and_advances_in_order(monkeypatch):
    from dimos.agents.skills import site_inspection
    locations = [{"name": name, "position": {"x": 0, "y": 0}, "coordinate_frame": "odom"}
                 for name in ("甲", "乙")]
    skill = _skill(locations=locations)
    skill._verifier_model = "model"
    skill._wait_for_post_result_image = lambda *args: FakeImage()
    skill._last_human_input = "巡检甲和乙，检查门是否关闭"
    missing = skill.start_patrol(["甲", "不存在"])
    assert "Error" in missing and skill._task is None
    result = skill.start_patrol(["甲", "乙"], ["", "检查门是否关闭"])
    assert result["__dimos_yield_segment__"]
    task = skill._task
    assert len(skill._navigation_spec.goals) == 1
    assert "Error" in skill.navigate_to_candidate(task.patrol[1][1])
    assert skill._agent_spec.event.wait(2)
    with skill._task_lock:
        assert task.last_result["status"] == "arrived" and not task.segment_active
    monkeypatch.setattr(site_inspection, "inspect_site", lambda *args: "正常")
    sent = []
    monkeypatch.setattr(skill, "_navigate_to_candidate", lambda candidate_id: (
        sent.append(candidate_id) or {"__dimos_yield_segment__": True, "message": "started"}
    ))
    advanced = skill.inspect_arrival()
    assert advanced["__dimos_yield_segment__"] and "乙" in advanced["message"]
    assert sent == [task.patrol[1][1]]
    assert task.query == "乙" and task.inspection_question == "检查门是否关闭"
    assert skill.get_navigation_snapshot()["patrol_reports"] == ["甲: 正常"]
    task.candidate_id = task.patrol[1][1]
    task.last_result = {"status": "arrived", "full_candidate_reached": True}
    monkeypatch.setattr(site_inspection, "inspect_question", lambda *args: "已关闭")
    final = skill.inspect_arrival()
    assert final["dimos_terminal"] and "甲: 正常" in final["message"] and "乙: 已关闭" in final["message"]


def test_patrol_rejects_negated_home_and_relative_request():
    skill = _skill()
    skill._last_human_input = "巡检甲，不要返回家"
    assert "negated" in skill.start_patrol(["甲"], return_home="家")
    skill._last_human_input = "巡检甲，don't return home"
    assert "negated" in skill.start_patrol(["甲"], return_home="home")
    skill._last_human_input = "前进一米再巡检甲"
    assert "relative" in skill.start_patrol(["甲"])
    assert skill._task is None


def test_patrol_does_not_advance_after_cancel_during_inspection(monkeypatch):
    from dimos.agents.skills import site_inspection
    skill, task = _inspection_task()
    task.patrol = [("机房", task.candidate_id), ("乙", "next")]
    task.patrol_questions = ["", ""]
    called = []
    def inspect(*args):
        skill._stop_navigation()
        return "正常"
    monkeypatch.setattr(site_inspection, "inspect_site", inspect)
    monkeypatch.setattr(skill, "_navigate_to_candidate", lambda *args: called.append(args))
    assert "cancelled" in skill.inspect_arrival()
    assert not called and not task.active


def test_patrol_records_failure_and_completed_reports(monkeypatch, tmp_path):
    import json
    from dimos.agents.skills import site_inspection
    skill, task = _inspection_task()
    task.patrol = [("机房", task.candidate_id), ("乙", "next")]
    task.patrol_questions = ["", ""]
    monkeypatch.setattr(site_inspection, "inspect_site", lambda *args: "正常")
    monkeypatch.setattr(skill, "_navigate_to_candidate", lambda *args: "Error: planner rejected")
    result = skill.inspect_arrival()
    assert result["dimos_terminal"] and "planner rejected" in result["message"]
    assert not task.active and task.phase == "failed"
    record = json.loads(next((tmp_path / "navlogs").rglob("*.jsonl")).read_text(encoding="utf-8"))
    assert record["patrol"]["current_place"] == "乙"
    assert record["patrol"]["reports"] == ["机房: 正常"]


def test_patrol_automatically_navigates_next_place_and_home(monkeypatch):
    from dimos.agents.skills import site_inspection
    skill, task = _inspection_task()
    second = skill._add_candidate(task, "saved_location", 1.0, {
        "pos_x": 0, "pos_y": 0, "coordinate_frame": "odom"
    })
    home = skill._add_candidate(task, "saved_location", 1.0, {
        "pos_x": 0, "pos_y": 0, "coordinate_frame": "odom"
    })
    task.patrol = [("机房", task.candidate_id), ("乙", second.candidate_id), ("家", home.candidate_id)]
    task.patrol_questions = ["", ""]
    task.patrol_return_home = True
    monkeypatch.setattr(site_inspection, "inspect_site", lambda model, image, place: f"{place}正常")
    result = skill.inspect_arrival()
    assert result["__dimos_yield_segment__"] and len(skill._navigation_spec.goals) == 1
    assert skill._agent_spec.event.wait(2)
    with skill._task_lock:
        assert task.last_result["status"] == "arrived" and not task.segment_active
    skill._agent_spec.event.clear()
    result = skill.inspect_arrival()
    assert result["__dimos_yield_segment__"] and len(skill._navigation_spec.goals) == 2
    assert skill._agent_spec.event.wait(2)
    with skill._task_lock:
        assert task.last_result["status"] == "arrived" and not task.segment_active
    result = skill.inspect_arrival()
    assert result["dimos_terminal"] and "机房正常" in result["message"]
    assert "乙正常" in result["message"] and "家: 已返回" in result["message"]


def test_patrol_rejects_reordered_questions():
    skill = _skill()
    skill._last_human_input = "巡检甲检查门，巡检乙检查灯"
    assert "complete ordered" in skill.start_patrol(["甲"], ["检查门"])
    assert "order" in skill.start_patrol(["甲", "乙"], ["检查灯", "检查门"])
    assert skill._task is None and not skill._navigation_spec.goals


def test_patrol_visual_questions_and_return_home_phrase():
    locations = [{"name": name, "position": {"x": 0, "y": 0}, "coordinate_frame": "odom"}
                 for name in ("A", "B", "home")]
    skill = _skill(locations=locations)
    skill._wait_for_post_result_image = lambda *args: FakeImage()
    skill._last_human_input = "先去A看看门，再去B看看通道，完成后回 home"
    result = skill.start_patrol(["A", "B"], ["看看门", "看看通道"], "home")
    assert result["__dimos_yield_segment__"]
    assert [name for name, _ in skill._task.patrol] == ["A", "B", "home"]


def test_pit_budget_and_disabled_isolation() -> None:
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._pit_patrol_enabled = False
    skill._pit_patrol_max_steps = 60
    assert "disabled" in skill.start_pit_patrol()
    task = skill._new_task("ordinary")
    assert task is not None
    assert skill._step_budget(task) == 6
    task.pit_patrol = True
    assert skill._step_budget(task) == 60
    assert "frontier viewpoints only" in skill.navigate_to_visual_point("x", [0.5, 0.5])


@pytest.mark.parametrize("update,limit,reason", [
    ({"robot_radius_m": True}, 60, "JSON numbers"),
    ({"clearance_m": "0.5"}, 60, "JSON numbers"),
    ({}, 4, "waypoint budget"),
])
def test_surveyed_perimeter_rejects_bad_parameters_before_dispatch(
    monkeypatch, tmp_path, update, limit, reason,
):
    skill = _skill()
    skill._pit_patrol_max_steps = limit
    path = tmp_path / "survey.json"
    path.write_text(json.dumps({
        "frame_id": "odom", "scene_map": "scene", "boundary": [[2, 2], [4, 2], [4, 4], [2, 4]],
        "clearance_m": 0.5, "robot_radius_m": 0.3, "margin_m": 0.5, **update,
    }))
    monkeypatch.setenv("DIMOS_NX_PIT_BOUNDARY_FILE", str(path))
    monkeypatch.setenv("DIMOS_NX_SCENE_MAP", "scene")
    monkeypatch.setenv("DIMOS_NX_PIT_PERIMETER", "1")
    skill._last_human_input = "基坑周边绕行一圈"
    assert reason in skill.start_pit_perimeter()
    assert skill._task is None and not skill._navigation_spec.goals


def test_surveyed_perimeter_requires_enabled_explicit_command_and_matching_frame(monkeypatch, tmp_path):
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._pit_patrol_timeout_sec = 60
    skill._pit_patrol_max_steps = 60
    path = tmp_path / "survey.json"
    path.write_text(json.dumps({"frame_id": "odom", "scene_map": "survey-scene", "boundary": [[2, 2], [4, 2], [4, 4], [2, 4]],
                                "clearance_m": 0.5, "robot_radius_m": 0.3, "margin_m": 0.5}))
    monkeypatch.setenv("DIMOS_NX_PIT_BOUNDARY_FILE", str(path))
    monkeypatch.setenv("DIMOS_NX_SCENE_MAP", "survey-scene")
    assert "disabled" in skill.start_pit_perimeter()
    monkeypatch.setenv("DIMOS_NX_PIT_PERIMETER", "1")
    skill._last_human_input = "基坑在哪里"
    assert "exact" in skill.start_pit_perimeter()
    skill._last_human_input = "基坑周边绕行一圈"
    data = json.loads(path.read_text())
    data["frame_id"] = "wrong"
    path.write_text(json.dumps(data))
    assert "frame" in skill.start_pit_perimeter()
    assert skill._task is None
    data["frame_id"] = "odom"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(skill, "_navigate_to_candidate", lambda candidate: {"__dimos_yield_segment__": True, "segment_id": candidate})
    assert skill.start_pit_perimeter()["__dimos_yield_segment__"]
    assert skill._task.perimeter_route[0] == skill._task.perimeter_route[-1]
    assert skill._task.perimeter_forbidden
    assert skill._task.pit_mission_segment
    task = skill._task
    for index in range(1, len(task.perimeter_route)):
        task.perimeter_index = index
        assert skill._next_perimeter_segment(task)["__dimos_yield_segment__"]
    assert task.pit_mission_segment != task.candidate_id
    skill._turn_fenced = True
    assert "cancelled" in skill._next_perimeter_segment(task)


@pytest.fixture
def perimeter_worker_threads(monkeypatch):
    threads = []
    thread_type = threading.Thread
    def make_thread(*args, **kwargs):
        thread = thread_type(*args, **kwargs)
        threads.append(thread)
        return thread
    monkeypatch.setattr("dimos.agents.skills.nx_closed_loop.threading.Thread", make_thread)
    yield
    for thread in threads:
        if thread.ident is not None:
            thread.join(timeout=5)


@pytest.mark.parametrize("measured", [0.1, 0.6])
def test_surveyed_perimeter_worker_completes_lap(monkeypatch, tmp_path, perimeter_worker_threads, measured):
    from types import SimpleNamespace
    from dimos.core.global_config import global_config

    skill = _skill()
    skill._tf = SimpleNamespace(get=lambda *args, **kwargs: None)
    skill._expire_task = lambda task: None
    skill._pit_patrol_timeout_sec = 60
    skill._pit_patrol_max_steps = 60
    skill._segment_timeout_sec = 2
    path = tmp_path / "survey.json"
    path.write_text(json.dumps({"frame_id": "odom", "scene_map": "survey-scene", "boundary": [[2, 2], [4, 2], [4, 4], [2, 4]],
                                "clearance_m": 0.5, "robot_radius_m": measured, "margin_m": 0.5}))
    monkeypatch.setenv("DIMOS_NX_PIT_BOUNDARY_FILE", str(path))
    monkeypatch.setenv("DIMOS_NX_SCENE_MAP", "survey-scene")
    monkeypatch.setenv("DIMOS_NX_PIT_PERIMETER", "1")
    skill._last_human_input = "基坑周边绕行一圈"
    nav = skill._navigation_spec
    original = nav.set_goal
    radii = []

    def dispatch(goal, known_free_only=False, forbidden_boundary=None, footprint_radius_m=None):
        radii.append(footprint_radius_m)
        return original(goal, known_free_only)

    nav.set_goal = dispatch
    skill._wait_for_post_result_image = lambda *args: FakeImage()
    result = skill.start_pit_perimeter()
    assert result["__dimos_yield_segment__"]
    deadline = time.monotonic() + 5
    while skill._task.active and time.monotonic() < deadline:
        time.sleep(0.01)
    assert skill._task.phase == "completed"
    assert len(nav.goals) == len(skill._task.perimeter_route)
    assert all(nav.known_free_flags)
    assert radii == [max(measured, global_config.robot_rotation_diameter / 2)] * len(nav.goals)


def test_surveyed_perimeter_second_goal_rejection_notifies_once(monkeypatch, tmp_path, perimeter_worker_threads):
    from types import SimpleNamespace
    skill = _skill()
    skill._tf = SimpleNamespace(get=lambda *args, **kwargs: None)
    skill._expire_task = lambda task: None
    skill._pit_patrol_timeout_sec = 60
    skill._pit_patrol_max_steps = 60
    skill._segment_timeout_sec = 2
    path = tmp_path / "survey.json"
    path.write_text(json.dumps({"frame_id": "odom", "scene_map": "survey-scene",
        "boundary": [[2, 2], [4, 2], [4, 4], [2, 4]], "clearance_m": 0.5,
        "robot_radius_m": 0.3, "margin_m": 0.5}))
    monkeypatch.setenv("DIMOS_NX_PIT_BOUNDARY_FILE", str(path))
    monkeypatch.setenv("DIMOS_NX_SCENE_MAP", "survey-scene")
    monkeypatch.setenv("DIMOS_NX_PIT_PERIMETER", "1")
    skill._last_human_input = "基坑周边绕行一圈"
    nav = skill._navigation_spec
    original = nav.set_goal
    def dispatch(goal, known_free_only=False, forbidden_boundary=None, footprint_radius_m=None):
        return False if nav.goals else original(goal, known_free_only)
    nav.set_goal = dispatch
    skill._wait_for_post_result_image = lambda *args: FakeImage()
    result = skill.start_pit_perimeter()
    assert result["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(5)
    assert not skill._task.active and skill._task.phase == "failed"
    assert len(skill._agent_spec.messages) == 1
    message = skill._agent_spec.messages[0]
    assert "rejected" in str(message.content)
    assert message.additional_kwargs["dimos_navigation_segment_id"] == result["segment_id"]


def test_pit_patrol_runs_two_frontiers_and_records_arrival(monkeypatch: Any) -> None:
    from types import SimpleNamespace
    skill = _skill(image_timeout=1)
    skill._expire_task = lambda task: None
    skill._pit_patrol_enabled = True
    skill._pit_patrol_max_steps = 10
    skill._pit_patrol_timeout_sec = 100
    skill._verifier_model = "mock"
    skill._on_human_input("自主巡检并寻找基坑")
    skill._visual_goal = SimpleNamespace(frontier_candidates=lambda x, y, pit, excluded: {
        "ok": True, "candidates": [{"x": 1.0, "y": 0.0, "yaw": 0.0}, {"x": 2.0, "y": 0.0, "yaw": 0.0}]})
    states = iter([("not_visible", "initial view"), ("not_visible", "no excavation"), ("confirmed", "excavated edge")])
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_pit", lambda model, image: next(states))
    saved = []
    skill.get_rpc_calls = lambda name: lambda location: saved.append(location) or True
    def freeze(task: Any, image: Any) -> str:
        task.observation_id = str(image.ts)
        task.observation = image
        task.observation_pose = {"x": skill._latest_odom.position.x, "y": 0.0, "z": 0.0,
                                 "yaw": 0.0, "frame_id": "odom", "ts": image.ts}
        return task.observation_id
    skill._freeze_observation = freeze
    stop = threading.Event()
    feeder = threading.Thread(target=_feed_images, args=(skill, stop), daemon=True)
    feeder.start()
    try:
        started = skill.start_pit_patrol()
        assert started["__dimos_yield_segment__"]
        assert skill._agent_spec.event.wait(3)
        assert len(skill._navigation_spec.goals) == 2
        assert skill._navigation_spec.known_free_flags == [True, True]
        assert len(saved) == 1 and saved[0].position[0] == 2.0
        assert skill._task.phase == "completed"
        assert skill._agent_spec.messages[-1].additional_kwargs["dimos_navigation_segment_id"] == started["segment_id"]
    finally:
        stop.set()
        feeder.join(timeout=1)


def test_pit_cancel_during_classification_never_saves(monkeypatch: Any) -> None:
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._pit_patrol_max_steps = 10
    skill._verifier_model = "mock"
    task = skill._new_task("pit")
    task.pit_patrol = True
    image = FakeImage()
    task.observation = image
    task.observation_id = "frame"
    task.observation_pose = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "frame_id": "odom", "ts": image.ts}
    task.last_result = {"observation_id": "frame", "full_candidate_reached": True}
    saved = []
    skill.get_rpc_calls = lambda name: lambda location: saved.append(location) or True
    def classify(model: Any, frame: Any) -> tuple[str, str]:
        skill.stop_navigation()
        return "confirmed", "excavation edge"
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_pit", classify)
    skill._advance_pit_patrol(task, image)
    assert not saved and task.phase == "cancelled"


def test_pit_uncertain_image_stops_without_saving(monkeypatch: Any) -> None:
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._pit_patrol_max_steps = 10
    skill._verifier_model = "mock"
    task = skill._new_task("pit")
    task.pit_patrol = True
    image = FakeImage()
    task.observation = image
    task.observation_id = "frame"
    task.observation_pose = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "frame_id": "odom", "ts": image.ts}
    task.last_result = {"observation_id": "frame", "full_candidate_reached": True}
    saved = []
    skill.get_rpc_calls = lambda name: lambda location: saved.append(location) or True
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_pit", lambda model, image: ("uncertain", "obstructed"))
    skill._advance_pit_patrol(task, image)
    assert not saved and not task.active and task.phase == "failed"


def test_initial_pit_sighting_stops_before_motion(monkeypatch: Any) -> None:
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._verifier_model = "mock"
    task = skill._new_task("pit")
    task.pit_patrol = True
    image = FakeImage()
    task.observation = image
    task.observation_id = "initial"
    task.observation_pose = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "frame_id": "odom", "ts": image.ts}
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_pit", lambda model, image: ("confirmed", "excavated edge"))
    assert "without moving or saving" in skill._pit_initial_assessment(task)
    assert not skill._navigation_spec.goals and not task.active


def test_initial_assessment_discards_result_after_user_cancel(monkeypatch: Any) -> None:
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._verifier_model = "mock"
    task = skill._new_task("pit")
    task.pit_patrol = True
    image = FakeImage()
    task.observation = image
    task.observation_id = "initial"
    task.observation_pose = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "frame_id": "odom", "ts": image.ts}
    def cancelled(model: Any, image: Any) -> tuple[str, str]:
        skill.stop_navigation()
        return "not_visible", "no pit"
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_pit", cancelled)
    assert "cancelled" in skill._pit_initial_assessment(task)
    assert not skill._navigation_spec.goals and task.phase == "cancelled"


@pytest.mark.parametrize("user_text", ["不用寻找基坑", "不要巡检基坑", "不必探索基坑"])
def test_pit_patrol_rejects_explicit_negative_request(user_text: str) -> None:
    skill = _skill()
    skill._pit_patrol_enabled = True
    skill._last_human_input = user_text
    assert "excludes exploration" in skill.start_pit_patrol()
    assert not skill._navigation_spec.goals and skill._task is None


def test_listing_saved_places_does_not_start_navigation():
    skill = _skill(locations=[{"name": "乙"}, {"name": "甲"}, {"name": "甲"}])
    skill._on_human_input("请列出所有已保存的地点")
    assert skill.start_navigation_task("saved places list") == "Error: use list_saved_places for this request."
    assert {"甲", "乙"} == set(skill.list_saved_places().splitlines()[1:])
    assert skill._task is None and not skill._navigation_spec.goals


def test_stop_cancels_planner_goal_without_agent_task():
    skill = _skill()
    assert skill.stop_navigation() == "Stopped navigation."
    assert skill._navigation_spec.cancel_count == 1


def test_ordered_patrol_cannot_fall_back_after_invented_questions():
    skill = _skill()
    skill._on_human_input("请依次巡检甲、乙，最后回到甲，并汇报每一站的检查结果。")
    response = skill.start_patrol(["甲", "乙"], ["设备是否正常？", ""], "甲")
    assert "empty question" in response
    assert "use start_patrol" in skill.start_navigation_task("甲", goal_type="place")
    assert skill._task is None and not skill._navigation_spec.goals


@pytest.mark.parametrize("confirmed", [True, False])
def test_named_observation_only_saves_after_verified_arrival(monkeypatch, confirmed):
    from types import SimpleNamespace

    skill = _skill()
    skill._verifier_model = "mock"
    skill._expire_task = lambda task: None
    skill._tf = SimpleNamespace(get=lambda *args, **kwargs: None)
    skill._wait_for_post_result_image = lambda *args: FakeImage()
    skill._on_human_input("请自主寻找长方体设备箱，到达后自动保存一个名为「设备箱观察点」的地点。")
    assert skill.start_navigation_task("长方体设备箱")["__dimos_tool_image__"]
    task = skill._task
    assert task.observation_name == "设备箱观察点"
    assert "fresh image" in skill.finish_navigation_task("箱体清晰", True)
    assert "through finish_navigation_task" in skill.tag_location("设备箱观察点")
    task.steps = skill._max_steps
    task.last_result = {
        "status": "arrived",
        "full_candidate_reached": True, "planner_confirmed_arrival": True,
        "observation_id": task.observation_id,
    }
    task.observation_pose = {
        "x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0,
        "frame_id": "odom", "ts": task.observation.ts,
    }
    task.last_observed_image_received_monotonic = time.monotonic()
    saved = skill._spatial_memory.saved_observations
    monkeypatch.setattr(
        "dimos.agents.skills.site_inspection.classify_object",
        lambda model, image, target: ("confirmed" if confirmed else "uncertain", "箱体特征"),
    )
    result = skill.finish_navigation_task("箱体清晰", True)
    assert task.active is False
    if confirmed:
        assert "已确认长方体设备箱并保存「设备箱观察点」" in result
        assert saved[0].name == "设备箱观察点"
        assert saved[0].metadata["observation_id"] == task.observation_id
    else:
        assert "未保存观察点" in result and saved == []


def _named_arrival() -> NXClosedLoopNavigationSkillContainer:
    skill = _context_skill()
    text = "自主寻找黑色扶手椅，到达后停下，并自动保存名为「椅子观察点」的地点。"
    assert skill.begin_context_turn(text, 1, "a" * 64)["require_search"]
    assert skill.start_navigation_task("黑色扶手椅")["__dimos_tool_image__"]
    task = skill._task
    task.last_result = {
        "status": "arrived", "full_candidate_reached": True,
        "planner_confirmed_arrival": True, "observation_id": task.observation_id,
    }
    return skill


@pytest.mark.parametrize("fault", [
    "failed", "wrong_frame", "no_planner_confirmation", "no_depth", "not_idle",
])
def test_no_save_without_matching_arrival_evidence(monkeypatch: Any, fault: str) -> None:
    skill = _named_arrival()
    task = skill._task
    if fault == "failed":
        task.last_result["status"] = "failed"
    elif fault == "wrong_frame":
        task.last_result["observation_id"] = "old"
    elif fault == "no_planner_confirmation":
        task.last_result["planner_confirmed_arrival"] = False
    elif fault == "no_depth":
        task.unsupported_image_points.add((0.3, 0.4))
    else:
        skill._navigation_spec.reached = False
    monkeypatch.setattr(
        "dimos.agents.skills.site_inspection.classify_object",
        lambda *_: pytest.fail("invalid arrival must not reach model verification"),
    )
    assert skill.finish_navigation_task("已看到椅子", True).startswith("Error:")
    assert not skill._spatial_memory.saved_observations


@pytest.mark.parametrize("fault", ["none", "stale", "moving", "drift", "duplicate", "disconnect"])
def test_context_named_save_rechecks_after_model_reply(monkeypatch: Any, fault: str) -> None:
    skill = _named_arrival()
    task = skill._task

    def classify(*args: Any) -> tuple[str, str]:
        if fault == "stale":
            task.last_observed_image_received_monotonic = time.monotonic() - 16
        elif fault == "moving":
            skill._navigation_spec.reached = False
        elif fault == "drift":
            task.moved_during_assessment = True
        elif fault == "duplicate":
            skill._spatial_memory.tag_location_if_absent = lambda _, **kwargs: False
        elif fault == "disconnect":
            skill._navigation_spec.get_state = lambda: (_ for _ in ()).throw(TimeoutError())
        return "confirmed", "深色编织靠背和扶手"

    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_object", classify)
    result = skill.finish_navigation_task("椅子在画面中", True)
    assert result["status"] == ("completed" if fault == "none" else "failed")
    events = skill._spatial_memory.recent_task_events("a" * 64)
    assert len(events) == 1 and events[0]["saved"] == (fault == "none")
    assert events[0]["observed"] == (fault in {"none", "duplicate"})
    assert len(skill._spatial_memory.saved_observations) == (1 if fault == "none" else 0)
    assert not task.active and not skill._navigation_spec.goals


@pytest.mark.parametrize("success", [True, False])
def test_unconfirmed_stop_blocks_completion_and_next_request(success: bool) -> None:
    skill = _context_skill()
    owner = "a" * 64
    skill.begin_context_turn("找扫把", 1, owner)
    skill.start_navigation_task("扫把")
    skill._navigation_spec.cancel_goal = lambda: False
    result = skill.finish_navigation_task("测试", success)
    assert result["status"] == "failed" and "未获确认" in result["message"]
    assert skill._context_stop_required
    assert not skill.begin_context_turn("找扫把", 2, owner)["ok"]
    skill._navigation_spec.cancel_goal = lambda: True
    assert skill.begin_context_turn("找扫把", 3, owner)["ok"]
    assert not skill._navigation_spec.goals


def test_context_short_search_cannot_claim_success_mid_segment() -> None:
    skill = _context_skill()
    skill.begin_context_turn("找扫把", 1, "a" * 64)
    skill.start_navigation_task("扫把")
    task = skill._task
    task.steps = 1
    task.candidate_id = "partial-point"
    task.last_result = {"status": "partial", "observation_id": task.observation_id}
    assert "partial-point" in skill._result_text(task, 1, "partial", "pose", False)
    assert "full arrival" in skill.finish_navigation_task("已找到", True)
    assert task.active and not skill._spatial_memory.saved_observations


@pytest.mark.parametrize("timeout", [False, True])
def test_missing_dispatch_acknowledgement_requests_stop(timeout: bool) -> None:
    skill = _context_skill(locations=[
        {"name": "家", "position": {"x": 1, "y": 0}, "coordinate_frame": "odom"},
    ])
    skill.begin_context_turn("回家", 1, "a" * 64)
    skill.start_navigation_task("家", "place")
    cid = _candidate_id(skill.search_memory("家"))

    def lost_response(goal: PoseStamped) -> None:
        if timeout:
            raise TimeoutError("no acknowledgement")

    skill._navigation_spec.set_goal = lost_response
    result = skill.invoke_context_skill(1, "navigate_to_candidate", [cid], {})
    assert result["dimos_terminal"] and result["status"] == "failed"
    assert skill._navigation_spec.cancel_count == 1
    assert skill._task.last_result["stop_confirmed"] is True
    assert not skill._task.active


def test_failed_start_reports_terminal_reason_without_retrying() -> None:
    skill = _context_skill()
    skill.begin_context_turn("找扫把", 1, "a" * 64)
    skill._wait_for_post_result_image = lambda *_: None
    reply = skill.invoke_context_skill(1, "start_navigation_task", ["扫把"], {})
    assert reply["dimos_terminal"] and reply["status"] == "failed"
    assert "no fresh camera image" in reply["message"]
    assert not skill._task.active


def test_finished_task_releases_deadline_waiter() -> None:
    skill = _context_skill()
    skill.begin_context_turn("找扫把", 1, "a" * 64)
    skill.start_navigation_task("扫把")
    task = skill._task
    waiter = threading.Thread(
        target=NXClosedLoopNavigationSkillContainer._expire_task, args=(skill, task), daemon=True
    )
    waiter.start()
    assert skill.finish_navigation_task("扫把可见", True)["status"] == "completed"
    waiter.join(timeout=1)
    assert not waiter.is_alive() and task.finished.is_set()
    assert not skill._agent_spec.messages


def test_segment_stop_failure_ends_search_before_next_image() -> None:
    skill = _context_skill(nav=FakeNavigation(reached=False))
    skill.begin_context_turn("找扫把", 1, "a" * 64)
    skill.start_navigation_task("扫把")
    task = skill._task
    original_id = task.observation_id
    skill._segment_timeout_sec = 0.05
    skill._navigation_spec.cancel_goal = lambda: False
    candidate = skill._add_candidate(task, "visual", 1.0, {
        "pos_x": 1.0, "pos_y": 0.0, "coordinate_frame": "odom",
    })
    assert skill.navigate_to_candidate(candidate.candidate_id)["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(1)
    assert task.phase == "failed" and task.last_result["stop_confirmed"] is False
    assert task.observation_id == original_id and skill._context_stop_required
    assert "现场接管" in skill._agent_spec.messages[-1].content[0]["text"]
    assert len(skill._navigation_spec.goals) == 1


@pytest.mark.parametrize("context", [True, False])
@pytest.mark.parametrize("timeout", [True, False])
def test_stop_rejection_fences_late_arrival_and_holds_next_task(context: bool, timeout: bool) -> None:
    nav = FakeNavigation(reached=False)
    skill = _context_skill(nav=nav) if context else _skill(nav=nav)
    if context:
        assert skill.begin_context_turn("找扫把", 1, "a" * 64)["ok"]
    task = skill._new_task("扫把")
    task.segment_active = True
    task.cancel = threading.Event()
    token = task.cancel

    def reject() -> bool:
        assert token.is_set()
        if timeout:
            raise TimeoutError
        return False

    nav.cancel_goal = reject
    assert "未获确认" in skill.stop_navigation()
    assert task.finished.is_set() and not task.active
    assert task.last_result["stop_confirmed"] is False
    nav.reached = True
    skill._wait_for_segment(task, skill._latest_odom, 1, True, token, time.monotonic(), 1)
    assert not skill._agent_spec.messages and skill._context_stop_required
    skill._human_input_count += 1
    assert skill._new_task("other") is None
    nav.cancel_goal = lambda: True
    skill.stop_navigation()
    assert not skill._context_stop_required


def test_replaced_segment_token_cannot_stop_or_finish_new_leg() -> None:
    skill = _context_skill()
    assert skill.begin_context_turn("前往甲", 1, "a" * 64)["ok"]
    task = skill._new_task("甲")
    task.segment_active = True
    task.cancel = threading.Event()
    stale = threading.Event()
    skill._wait_for_segment(task, skill._latest_odom, 1, True, stale, time.monotonic(), 0)
    assert not skill._navigation_spec.cancel_count and task.active and task.segment_active
    assert not task.last_result and not skill._agent_spec.messages


@pytest.mark.parametrize("fault", ["idle", "moved", "stale_frame"])
def test_perimeter_arrival_requires_planner_and_post_capture_pose(fault: str) -> None:
    nav = ArrivedIdleRaceNavigation() if fault == "idle" else FakeNavigation()
    skill = _skill(nav=nav)
    skill._pit_patrol_max_steps = 60
    skill._pit_patrol_timeout_sec = 10
    task = skill._new_task("lap", pit_patrol=True)
    task.perimeter_route = [(0.0, 0.0)]
    task.segment_active = True
    task.source = "perimeter"
    task.cancel = threading.Event()

    def image(*args: Any) -> FakeImage:
        if fault == "moved":
            skill._latest_odom.position.x = 1.0
        elif fault == "stale_frame":
            skill._latest_odom.frame_id = "other"
        return FakeImage()

    skill._wait_for_post_result_image = image
    skill._wait_for_segment(task, PoseStamped(frame_id="odom"), 1, True, task.cancel, time.monotonic(), 1)
    assert task.phase == "failed" and task.perimeter_index == 0
    assert not task.evidence_flags()["arrived"] and not nav.goals


def test_idle_without_confirmation_does_not_advance_context_route() -> None:
    skill = _context_skill(
        nav=ArrivedIdleRaceNavigation(),
        locations=[{"name": "家", "position": {"x": 1, "y": 0}, "coordinate_frame": "odom"}],
    )
    skill._segment_timeout_sec = 2
    skill.begin_context_turn("回家", 1, "a" * 64)
    skill.start_navigation_task("家", "place")
    cid = _candidate_id(skill.search_memory("家"))
    assert skill.navigate_to_candidate(cid)["__dimos_yield_segment__"]
    assert skill._agent_spec.event.wait(2)
    assert skill._task.phase == "failed"
    assert "idle without confirmed arrival" in skill._task.last_result["reason"]
    assert not skill._spatial_memory.recent_task_events("a" * 64)[0]["arrived"]


def test_partial_arrival_redirects_named_observation_to_safe_continuation():
    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("扫把")
    task.observation_name = "扫把观察点"
    task.candidate_id = "valid-candidate"
    task.steps = 1
    task.last_result = {"status": "partial", "full_candidate_reached": False}
    status = skill._result_text(task, 1, "partial", "current pose", False)
    rejected = skill.finish_navigation_task("画面已经能看清扫把", True)

    for text in (status, rejected):
        assert "has not been reached" in text
        assert "navigate_to_candidate with candidate_id=valid-candidate" in text
        assert "finish_navigation_task(success=False)" in text
        assert "success=True" not in text
    assert task.active
    assert not skill._spatial_memory.saved_observations


def test_discard_visual_projection_after_new_user_request():
    from types import SimpleNamespace

    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("旧目标")
    task.observation_id = "old"
    task.observation = SimpleNamespace(data=SimpleNamespace(shape=(10, 10, 3)), ts=time.time())
    task.observation_pose = {"frame_id": "odom"}

    def project(*args):
        skill._on_human_input("新的任务")
        return {"ok": True, "x": 1, "y": 0, "yaw": 0, "frame_id": "odom",
                "target_odom": [2, 0], "standoff": 1}

    skill._visual_goal = SimpleNamespace(locate_visual_goal=project)
    assert "task ended" in skill.navigate_to_visual_point("old", [0.5, 0.5])
    assert task.phase == "cancelled" and not skill._navigation_spec.goals


def test_no_new_frontier_preserves_partial_candidate():
    from types import SimpleNamespace

    skill = _skill()
    skill._expire_task = lambda task: None
    task = skill._new_task("设备箱")
    task.exploration_allowed = True
    task.candidate_id = "current"
    task.last_result = {"status": "partial"}
    skill._visual_goal = SimpleNamespace(frontier_candidates=lambda *args: {"ok": True, "candidates": []})
    assert "Continue the current candidate current" in skill.search_frontiers()
    assert task.active


def test_named_perimeter_requires_operator_survey_for_the_same_target(monkeypatch, tmp_path):
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._pit_patrol_timeout_sec = 60
    skill._pit_patrol_max_steps = 60
    path = tmp_path / "survey.json"
    path.write_text(json.dumps({
        "frame_id": "odom", "scene_map": "scene", "target_name": "设备箱",
        "boundary": [[2, 2], [4, 2], [4, 4], [2, 4]],
        "clearance_m": 0.5, "robot_radius_m": 0.3, "margin_m": 0.5,
    }))
    monkeypatch.setenv("DIMOS_NX_PIT_BOUNDARY_FILE", str(path))
    monkeypatch.setenv("DIMOS_NX_SCENE_MAP", "scene")
    monkeypatch.setenv("DIMOS_NX_PIT_PERIMETER", "1")
    skill._on_human_input("绕「其他物体」外围走一圈")
    assert "surveyed target does not match" in skill.start_pit_perimeter()
    assert skill._task is None
    skill._on_human_input("绕「设备箱」外围走一圈")
    monkeypatch.setattr(skill, "_navigate_to_candidate", lambda candidate: {
        "__dimos_yield_segment__": True, "segment_id": candidate,
    })
    assert skill.start_pit_perimeter()["__dimos_yield_segment__"]
    assert skill._task.perimeter_forbidden


@pytest.mark.parametrize("votes,success", [
    (["confirmed", "not_visible", "confirmed"], True),
    (["confirmed", "uncertain", "confirmed"], True),
    (["not_visible", "confirmed", "confirmed"], True),
    (["confirmed", "uncertain", "not_visible"], False),
    (["confirmed", "not_visible", "unavailable"], False),
])
def test_static_sighting_deciding_vote(votes: list[str], success: bool) -> None:
    skill = _context_skill()
    skill._live_search_enabled = True
    skill.begin_context_turn("请自主寻找木质抽屉柜", 1, "a" * 64)
    with patch("dimos.agents.skills.site_inspection.classify_object",
               side_effect=[(v, "结构") for v in votes]) as verify:
        response = skill.invoke_context_skill(1, "start_navigation_task", ["木质抽屉柜"], {})
    assert response["status"] == ("completed" if success else "failed")
    assert len({call.args[1].ts for call in verify.call_args_list}) == 3
    assert all("view_requirement" not in call.kwargs for call in verify.call_args_list)
    assert skill._task.observe_calls == 0 and not skill._navigation_spec.goals
    assert skill._task.evidence_flags() == {"observed": success, "arrived": False, "saved": False}


@pytest.mark.parametrize("point", [[331, 468], [1.01, 0], [False, 0], [0.5], [float("nan"), 0], None])
def test_invalid_point_never_reaches_geometry_and_stops_repetition(point: Any) -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    with patch.object(skill._visual_goal, "locate_visual_goal") as project:
        for n in range(2):
            result = skill.invoke_context_skill(1, "navigate_to_visual_point", [task.observation_id, point], {})
            if not n:
                assert "[0,1]" in result and task.active
        assert result["status"] == "failed" and "invalid_point_format" in result["message"]
        assert not project.called and not task.active and not skill._navigation_spec.goals


def test_point_can_be_corrected_without_guessing_pixel_scale() -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    skill.navigate_to_visual_point(task.observation_id, [331, 468])
    assert "Retry once" in skill.navigate_to_visual_point(task.observation_id, [0.33, 0.46])
    result = skill.invoke_context_skill(1, "navigate_to_visual_point", [task.observation_id, [0.33, 0.46]], {})
    assert "repeated_rejected_point" in result["message"]
    assert not task.active and len(task.attempts) == 1


@pytest.mark.parametrize("x,edge,status", [(0.05, "left", "uncertain"), (0.97, "right", "confirmed")])
def test_edge_reviews_without_translation(x: float, edge: str, status: str) -> None:
    skill, _ = _live_drawer()
    task = skill._task
    with patch("dimos.agents.skills.site_inspection.classify_object",
               return_value=(status, "局部")) as check:
        result = skill.invoke_context_skill(1, "navigate_to_visual_point", [task.observation_id, [x, 0.5]], {})
    assert result["status"] == ("failed" if status == "uncertain" else "completed")
    assert check.call_count == 2 and all(c.kwargs["edge"] == edge for c in check.call_args_list)
    assert not skill._navigation_spec.goals and not task.attempts and not task.active


@pytest.mark.parametrize("existing", [[], ["Home"], ["家", "家"]])
def test_tag_home_ends_turn_and_never_duplicates(existing: list[str]) -> None:
    skill = _context_skill(locations=[{"name": n} for n in existing])
    skill.begin_context_turn("标记当前位置为家", 1, "a" * 64)
    reply = skill.invoke_context_skill(1, "tag_location", [], {"location_name": "家"})
    assert reply["dimos_terminal"] and reply["status"] == ("failed" if existing else "completed")
    assert len(skill._spatial_memory.saved_observations) == int(not existing)
    assert not skill._navigation_spec.goals and skill._task is None


def test_memory_selection_retains_distinct_views_and_limits_local_turns() -> None:
    skill, _ = _live_drawer()
    task = skill._task
    rows = [{"id": str(n), "similarity": 0.27, "metadata": {
        "pos_x": x, "pos_y": -1.2, "rot_z": yaw, "coordinate_frame": "odom",
    }} for n, (x, yaw) in enumerate([(1.01, 3.12), (0.91, -3.12), (1.02, 0), (1, 1.6), (2, 0)])]
    skill._spatial_memory.query_by_text = lambda *a, **kw: rows
    skill._spatial_memory.search_visualization = lambda *_: [dict(r, thumbnail="preview") for r in rows]
    result = skill.search_memory(task.query)
    assert result.count("yaw_deg=") == 3
    assert "1.01," in result and "1.02," in result and "2.00," in result
    assert not skill._navigation_spec.goals


@pytest.mark.parametrize("status", ["not_visible", "uncertain"])
@pytest.mark.parametrize("recovery", ["ok", "movement", "miss"])
def test_checkpoint_recovery_requires_two_fresh_confirmations(monkeypatch: pytest.MonkeyPatch, status: str, recovery: str) -> None:
    skill = _visual_checkpoint(monkeypatch, status, recovery=recovery)
    task = skill._task
    assert not task.active and not skill._spatial_memory.saved_observations
    if recovery == "ok":
        first, second = skill._navigation_spec.goals
        assert first.position.x == second.position.x and first.position.y == second.position.y
        assert task.confirmed_arrival() and task.phase == "completed"
    else:
        assert task.phase == "failed" and not task.observed_at


@pytest.mark.parametrize("alias", ["家", "HOME"])
def test_list_exposes_ambiguous_home_without_modifying_records(alias: str) -> None:
    skill = _context_skill(locations=[{"name": "家"}, {"name": alias}])
    skill.begin_context_turn("列出已保存的地点", 1, "a" * 64)
    assert "「家」2 条" in skill.list_saved_places()
    assert not skill._spatial_memory.saved_observations and not skill._navigation_spec.goals


def test_truncated_id_resends_current_frame_once_without_moving() -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    original = task.observation_id
    with patch.object(skill._visual_goal, "locate_visual_goal") as project:
        response = skill.navigate_to_visual_point(original[:-4], [0.82, 0.45])
        assert original in response["text"] and response["image"] == task.observation.agent_encode()
        assert "stale" in skill.navigate_to_visual_point(original[:-4], [0.82, 0.45])
        assert "stale" in skill.navigate_to_visual_point("f" * 32, [0.82, 0.45])
        assert not project.called and not skill._navigation_spec.goals and not task.attempts


def _stationary_projection() -> dict[str, Any]:
    return {**_drawer_projection(1.15), "x": 0.0, "stationary": True, "min_standoff": 1.0,
            "standoff": 1.15, "view_checks": {"map_samples": 2, "start_blocked": 0,
            "sight_occupied": 0, "sight_unknown": 0, "sight_outside": 0}}


@pytest.mark.parametrize("fault", ["ok", "stale", "scene", "move", "duplicate", "uncertain", "yaw", "survey"])
def test_named_drawer_review_never_commands_motion(monkeypatch, tmp_path, fault):
    from dimos.agents.skills import drawer_patrol as dp

    skill = _context_skill()
    path = tmp_path / "survey.json"
    path.write_text(json.dumps({
        "frame_id": "odom", "scene_map": "scene", "target_name": "木质抽屉柜",
        "route_mode": "recorded_stations", "cabinet_radius_m": .35,
        "stations": [[.3, -1.5], [3.3, -1.5], [3.3, 1.5], [.3, 1.5]],
        "clearance_m": .15, "robot_radius_m": .4,
    }))
    monkeypatch.setenv("DIMOS_NX_PIT_BOUNDARY_FILE", str(path))
    monkeypatch.setenv("DIMOS_NX_SCENE_MAP", "scene")
    monkeypatch.setenv("DIMOS_NX_PIT_PERIMETER", "1")
    assert skill.begin_context_turn(dp.REVIEW, 1, "a" * 64)["require_observation_save"]
    if fault == "stale":
        skill._wait_for_post_result_image = lambda *_: FakeImage(time.time() - 40)
    if fault == "yaw":
        skill._latest_odom.orientation = Quaternion.from_euler(Vector3(0, 0, 1))
    if fault == "duplicate":
        skill._spatial_memory.save_reviewed_observation = lambda *_: "ambiguous"
    stamps = []

    def check(model, image, query, *, view_requirement):
        assert "三层" in view_requirement and query == "木质抽屉柜"
        stamps.append(image.ts)
        if fault == "scene":
            skill._spatial_memory.scene = "changed"
        if fault == "move":
            skill._latest_odom.position.x += .2
        if fault == "survey" and len(stamps) == 2:
            path.write_text("{}")
        if fault == "uncertain" and len(stamps) == 2:
            return "uncertain", "遮挡"
        return "confirmed", "三层可见"

    with patch("dimos.agents.skills.site_inspection.classify_object", side_effect=check):
        result = skill.invoke_context_skill(1, "remember_current_observation", [], {})
    assert not skill._navigation_spec.goals
    assert (result["status"] == "completed") == (fault == "ok")
    if fault == "ok":
        assert len(set(stamps)) == 2
        assert skill._task.evidence_flags() == {"saved": True, "observed": True, "arrived": False}
        assert skill._spatial_memory.saved_observations[0].metadata["observation_id"]
    else:
        assert not skill._spatial_memory.saved_observations


def test_stationary_view_then_explicit_save_has_no_planner_arrival() -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    with patch.object(skill._visual_goal, "locate_visual_goal", return_value=_stationary_projection()) as rpc, patch(
        "dimos.agents.skills.site_inspection.classify_object", return_value=("confirmed", "三层及把手")
    ) as verify:
        result = skill.navigate_to_visual_point(task.observation_id, [0.56, 0.45])
        assert rpc.call_args.args[-1] is True
        assert result["status"] == "completed" and "未移动" in result["message"]
        assert task.evidence_flags() == {"arrived": False, "observed": True, "saved": False}
        assert not skill._spatial_memory.saved_observations and not skill._navigation_spec.goals
        assert task.stationary_view and not task.steps and not task.confirmed_arrival()
        assert skill.begin_context_turn("记住这里为「木质抽屉柜观察点」", 2, "a" * 64)["require_observation_save"]
        assert skill.remember_current_observation()["status"] == "completed"
        assert len({c.args[1].ts for c in verify.call_args_list}) == 3
        assert all(c.kwargs.get("view_requirement") for c in verify.call_args_list)
    assert skill._task.evidence_flags() == {"arrived": False, "observed": True, "saved": True}
    assert len(skill._spatial_memory.saved_observations) == 1
    assert not skill._navigation_spec.goals


@pytest.mark.parametrize("fault", ["too_close", "too_far", "blocked", "unknown", "duplicate",
                                   "move", "scene", "uncertain", "partial", "mismatch"])
def test_stationary_view_never_bypasses_geometry_or_fresh_images(fault: str) -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    row = _stationary_projection()
    if fault in ("too_close", "too_far"):
        row["target_odom"][0] = 0.97 if fault == "too_close" else 1.26
    if fault == "blocked":
        row["view_checks"]["start_blocked"] = 1
    if fault == "unknown":
        row["view_checks"]["sight_unknown"] = 1
    if fault == "partial":
        task.steps = 1
    if fault == "mismatch":
        row["frame_id"] = "map"
    if fault == "duplicate":
        skill._wait_for_post_result_image = lambda *_: task.observation
    calls = []

    def verify(*args: Any, **kwargs: Any) -> tuple[str, str]:
        calls.append(args)
        if fault == "move":
            task.moved_during_assessment = True
        elif fault == "scene":
            skill._spatial_memory.scene = "changed"
        elif fault == "uncertain" and len(calls) == 2:
            return "uncertain", "遮挡"
        return "confirmed", "把手"

    skill._visual_goal.locate_visual_goal = lambda *_: row
    with patch("dimos.agents.skills.site_inspection.classify_object", side_effect=verify):
        result = skill.invoke_context_skill(1, "navigate_to_visual_point", [task.observation_id, [0.5, 0.45]], {})
    assert result["status"] == "failed" and not task.active
    assert not skill._rememberable_task and not task.observed_at and not skill._navigation_spec.goals


def test_early_background_rejection_does_not_claim_obstacle_or_move() -> None:
    skill = _drawer_depth_failure()
    skill._visual_goal.locate_visual_goal = lambda *_: {"ok": False, "reason": "visual_range"}
    obs = skill._task.observation_id
    assert "Retry once" in skill.navigate_to_visual_point(obs, [0.8, 0.5])
    assert "visual_range" in skill.navigate_to_visual_point(obs, [0.8, 0.45])
    assert not skill._task.active and not skill._navigation_spec.goals


def test_confirmed_front_arrival_can_be_saved_in_a_separate_turn(monkeypatch: Any) -> None:
    skill = _visual_checkpoint(monkeypatch)
    assert skill._task.evidence_flags() == {"arrived": True, "observed": True, "saved": False}
    assert skill.begin_context_turn("记住这里为「木质抽屉柜观察点」", 2, "a" * 64)["ok"]
    assert skill.remember_current_observation()["status"] == "completed"
    assert skill._task.evidence_flags() == {"arrived": True, "observed": True, "saved": True}
    assert len(skill._spatial_memory.saved_observations) == 1


@pytest.mark.parametrize("fault", ["ok", "no_scan", "sparse", "no_anchor", "residual", "far", "blocked"])
def test_wider_stationary_view_requires_scan_evidence_and_two_images(fault: str) -> None:
    skill = _drawer_depth_failure()
    task = skill._task
    row = _stationary_projection()
    distance = 1.61 if fault == "far" else 1.48
    row["target_odom"][0] = row["target_distance"] = row["standoff"] = distance
    row["view_checks"].update(
        scan_windows=0 if fault == "no_scan" else 2,
        scan_panel_cells=11 if fault == "sparse" else 55,
        scan_anchors=0 if fault == "no_anchor" else 2,
        scan_panel_residual_mm=46 if fault == "residual" else 31,
        sight_occupied=int(fault == "blocked"),
    )
    skill._visual_goal.locate_visual_goal = lambda *_: row
    with patch("dimos.agents.skills.site_inspection.classify_object",
               return_value=("confirmed", "三层及把手")) as verify:
        result = skill.invoke_context_skill(1, "navigate_to_visual_point", [task.observation_id, [0.5, 0.45]], {})
    assert (result["status"] == "completed") == (fault == "ok")
    assert verify.call_count == (2 if fault == "ok" else 0)
    assert not skill._navigation_spec.goals and not skill._spatial_memory.saved_observations
    assert not task.confirmed_arrival()


@pytest.mark.parametrize("fault", [
    "ok", "changed", "wrong_yaw", "stale", "unknown", "missing", "conflict", "cancel", "obstacle", "no_track", "context", "legacy", "mixed",
])
def test_drawer_perimeter_inspection_returns_and_reports(monkeypatch, tmp_path, fault):
    import math
    from dimos.agents.skills import drawer_patrol as dp

    skill = _context_skill() if fault == "context" else _skill()
    skill._expire_task = lambda _: None
    skill._pit_patrol_timeout_sec = 60
    skill._pit_patrol_max_steps = 60
    skill._segment_timeout_sec = 2
    skill._verifier_model = "mock"
    skill._settle_search_pause = lambda *_: True
    path = tmp_path / "survey.json"
    path.write_text(json.dumps({
        "frame_id": "odom", "scene_map": "scene", "target_name": "木质抽屉柜",
        "route_mode": "recorded_stations", "cabinet_radius_m": .55,
        "stations": [[.3, -1.5], [3.3, -1.5], [3.3, 1.5], [.3, 1.5]],
        "clearance_m": 0.25, "robot_radius_m": 0.4,
    }))
    monkeypatch.setenv("DIMOS_NX_PIT_BOUNDARY_FILE", str(path))
    monkeypatch.setenv("DIMOS_NX_SCENE_MAP", "scene")
    monkeypatch.setenv("DIMOS_NX_PIT_PERIMETER", "1")
    if fault in ("legacy", "mixed"):
        data = json.loads(path.read_text())
        data.update(boundary=[[1.5, -.4], [2.1, -.4], [2.1, .4], [1.5, .4]], margin_m=.5)
        if fault == "legacy":
            del data["route_mode"], data["stations"]
        path.write_text(json.dumps(data))
    if fault == "context":
        assert skill.begin_context_turn(dp.COMMAND, 1, "a" * 64)["ok"]
    else:
        skill._last_human_input = dp.COMMAND
    saved = SimpleNamespace(name=dp.SAVED, position=(0, 0, 0), rotation=(0, 0, 0.05),
                            metadata={"coordinate_frame": "odom", "observation_id": "tag"}, location_id="loc")
    skill._spatial_memory.exact_observation = lambda *_: None if fault == "missing" else saved
    nav = skill._navigation_spec
    dispatch = nav.set_goal

    def move(goal, known_free_only, forbidden_boundary, footprint_radius_m, stop_on_blocked):
        assert known_free_only and stop_on_blocked and forbidden_boundary and footprint_radius_m >= .4
        if fault == "obstacle" and nav.goals:
            return False
        if fault != "no_track":
            p = skill._latest_odom.position
            for k in range(1, 11):
                x = p.x + (goal.position.x - p.x) * k / 10
                y = p.y + (goal.position.y - p.y) * k / 10
                skill._on_odom(PoseStamped(frame_id="odom", position=Vector3(x, y, 0),
                                            orientation=goal.orientation, ts=time.time() + k * .001))
        return dispatch(goal, known_free_only)

    nav.set_goal = move
    stamp = time.time()

    def capture(*args):
        skill._latest_image_received_monotonic = time.monotonic()
        return FakeImage(stamp if fault == "stale" else stamp + len(nav.goals) * .0001)

    skill._wait_for_post_result_image = capture
    skill._tf = SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(
        translation=skill._latest_odom.position,
        rotation=Quaternion.from_euler(Vector3(0, 0, 1)) if fault == "wrong_yaw" else skill._latest_odom.orientation,
    ))

    def inspect(model, image):
        index = skill._task.perimeter_index
        if fault == "changed":
            saved.location_id = "replaced"
        if fault == "cancel":
            skill._on_human_input("停止")
        if fault == "unknown" and index == 4:
            raise ValueError("vision unavailable")
        if index in (0, 4):
            middle = "关闭" if fault == "conflict" and index == 0 else "打开"
            return dp.Reading("正面", ("关闭", middle, "关闭"), "抽屉前板")
        return dp.Reading("背面" if index == 2 else "侧面", ("未知", "未知", "未知"), "看不清正面")

    monkeypatch.setattr(dp, "inspect_drawers", inspect)
    result = (skill.invoke_context_skill(1, "start_pit_perimeter", [], {}) if fault == "context"
              else skill.start_pit_perimeter())
    if fault in ("legacy", "mixed"):
        assert "四站位" in result and not nav.goals
        return
    if fault == "missing":
        assert "唯一" in result and not nav.goals
        return
    assert result["__dimos_yield_segment__"]
    assert skill._task.finished.wait(5)
    task = skill._task
    if fault in ("changed", "wrong_yaw", "cancel", "obstacle", "stale"):
        assert task.phase != "completed"
        assert len(nav.goals) == (2 if fault == "stale" else 1)
        return
    assert skill._agent_spec.event.wait(1)
    if fault == "no_track":
        assert task.phase == "failed" and len(nav.goals) == 5
        assert "未能验证完整绕行" in task.last_result["reason"]
        return
    assert len(nav.goals) == 5 and task.perimeter_index == 5
    assert [(g.position.x, g.position.y) for g in nav.goals[:4]] == [
        (.3, -1.5), (3.3, -1.5), (3.3, 1.5), (.3, 1.5),
    ]
    assert set(task.drawer_lap.readings) == {0, 1, 2, 3, 4}
    for goal in nav.goals[:-1]:
        target_yaw = math.atan2(-goal.position.y, 1.8 - goal.position.x)
        assert abs(math.remainder(goal.orientation.to_euler().z - target_yaw, math.tau)) < .001
    assert nav.goals[-1].position.x == nav.goals[-1].position.y == 0
    assert nav.goals[-1].orientation.to_euler().z == pytest.approx(.05)
    assert (task.phase == "completed") == (fault in ("ok", "context"))
    if fault == "context":
        assert task.evidence_flags() == {"arrived": True, "observed": True, "saved": False}
        event = skill._spatial_memory.recent_task_events("a" * 64)[0]
        assert (event["kind"], event["object"], event["location"]) == ("drawer_patrol", "木质抽屉柜", dp.SAVED)
    reason = task.last_result["reason"]
    assert "返回" in reason and "站位 D" in reason
    assert {"ok": "中层打开", "context": "中层打开", "unknown": "状态未知", "conflict": "不一致"}[fault] in reason


@pytest.mark.parametrize("error", [TimeoutError(), ConnectionError(), ValueError("invalid visual classification")])
def test_starting_vision_transient_failure_needs_two_new_confirmations(error):
    skill = _context_skill()
    skill._live_search_enabled = True
    skill.begin_context_turn("请自主寻找木质抽屉柜", 1, "a" * 64)
    with patch("dimos.agents.skills.site_inspection.classify_object",
               side_effect=[error, ("confirmed", "柜体"), ("confirmed", "把手")]) as verify:
        result = skill.invoke_context_skill(1, "start_navigation_task", ["木质抽屉柜"], {})
    assert result["status"] == "completed"
    assert len({c.args[1].ts for c in verify.call_args_list}) == 3
    assert not skill._navigation_spec.goals and not skill._spatial_memory.saved_observations


@pytest.mark.parametrize("error,calls,detail", [
    (TimeoutError("secret"), 2, "请求超时"), (RuntimeError("secret"), 1, "原因未明"),
])
def test_failed_service_never_authorizes_search(error, calls, detail):
    skill = _context_skill()
    skill._live_search_enabled = True
    skill.begin_context_turn("请自主寻找木质抽屉柜", 1, "a" * 64)
    with patch("dimos.agents.skills.site_inspection.classify_object", side_effect=error) as verify:
        result = skill.invoke_context_skill(1, "start_navigation_task", ["木质抽屉柜"], {})
    assert result["status"] == "failed" and detail in result["message"]
    assert verify.call_count == calls and "secret" not in str(result)
    assert not skill._navigation_spec.goals and not any(skill._task.evidence_flags().values())


@pytest.mark.parametrize("request_text", ["请靠近木质抽屉柜", "接近「木质抽屉柜」。"])
def test_short_drawer_approach_uses_two_maps_and_rejects_blocked_start(request_text):
    skill = _context_skill()
    assert skill.begin_context_turn(request_text, 1, "a" * 64)["require_search"]
    skill.start_navigation_task("木质抽屉柜")
    assert skill._task.visual_only() and not skill._task.exploration_allowed

    def project(*args):
        assert args[-2:] == (True, True)
        return {"ok": False, "reason": "observation_pose_unreachable", "view_checks": {
            "start_blocked": 1, "start_guard_cells": 25, "start_cost_cells": 2,
            "start_unknown_cells": 3, "start_outside_cells": 0,
        }}
    skill._visual_goal = SimpleNamespace(locate_visual_goal=project)
    result = skill.invoke_context_skill(1, "navigate_to_visual_point", [skill._task.observation_id, [.5, .5]], {})
    assert result["status"] == "failed" and "未知格 3" in result["message"]
    assert not skill._navigation_spec.goals


def test_reserved_tag_cannot_replace_verified_observation(monkeypatch):
    from dimos.agents.skills import drawer_patrol as dp

    monkeypatch.setenv("DIMOS_NX_PIT_PERIMETER", "1")
    skill = _context_skill(locations=[{"name": dp.SAVED, "observation_verified": False}])
    skill.begin_context_turn(f"标记这里为「{dp.SAVED}」", 1, "a" * 64)
    result = skill.invoke_context_skill(1, "tag_location", [dp.SAVED], {})
    assert result["status"] == "failed" and dp.REVIEW in result["message"]
    assert "普通地点" in skill.list_saved_places()
    skill._spatial_memory.locations[0]["observation_verified"] = True
    assert "有观察验收记录" in skill.list_saved_places()
    assert not skill._spatial_memory.saved_observations


@pytest.mark.parametrize("condition,detail", [
    ("missing", "缺少"), ("plain", "普通地点"), ("duplicate", "不唯一"), ("error", "记忆服务"),
])
def test_lap_rejection_is_terminal_without_tag_or_move(monkeypatch, tmp_path, condition, detail):
    from dimos.agents.skills import drawer_patrol as dp

    rows = [{"name": dp.SAVED, "observation_verified": False}] * {"missing": 0, "duplicate": 2}.get(condition, 1)
    skill = _context_skill(locations=rows)
    path = tmp_path / "survey.json"
    path.write_text(json.dumps({
        "frame_id": "odom", "scene_map": "scene", "target_name": "木质抽屉柜",
        "route_mode": "recorded_stations", "cabinet_radius_m": .35, "stations": [],
        "clearance_m": .15, "robot_radius_m": .4,
    }))
    monkeypatch.setenv("DIMOS_NX_PIT_BOUNDARY_FILE", str(path))
    monkeypatch.setenv("DIMOS_NX_SCENE_MAP", "scene")
    monkeypatch.setenv("DIMOS_NX_PIT_PERIMETER", "1")
    skill.begin_context_turn(dp.COMMAND, 1, "a" * 64)

    def lookup(*args):
        if condition == "error":
            raise RuntimeError("read failed")
        return None

    skill._spatial_memory.exact_observation = lookup
    reply = skill.invoke_context_skill(1, "start_pit_perimeter", [], {})
    assert reply["dimos_terminal"] and reply["status"] == "failed" and detail in reply["message"]
    assert "tag_location" not in reply["message"]
    assert not skill._navigation_spec.goals and not skill._spatial_memory.saved_observations
