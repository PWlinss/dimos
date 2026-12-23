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


import json
import re
import threading
from types import SimpleNamespace

import langchain.chat_models
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from dimos.agents import agent as agent_module
from dimos.agents import nx_trace
from dimos.agents.agent import Agent
from dimos.agents.skills import nx_read_only
from dimos.agents.skills.test_nx_closed_loop import FakeImage, _candidate_id, _context_skill
from dimos.agents.test_agent_context_memory import RecordingModel
from dimos.perception.spatial_perception import SpatialMemory
from dimos.perception.task_events import TASK_EVENT_FILENAME, TaskEventJournal


class BroomModel(RecordingModel):
    """Script tool choices, taking transient IDs from the model's actual tool results."""

    def _generate(self, messages, *args, **kwargs):
        result = super()._generate(messages, *args, **kwargs)
        message = result.generations[0].message
        for call in message.tool_calls:
            if "observation_id" in call["args"]:
                assert isinstance(messages[-1], ToolMessage)
                match = re.search(r"observation_id=([0-9a-f]{32})", messages[-1].content[0]["text"])
                assert match is not None
                call["args"]["observation_id"] = match.group(1)
            if "candidate_id" in call["args"]:
                assert isinstance(messages[-1], ToolMessage)
                call["args"]["candidate_id"] = _candidate_id(messages[-1].content)
        return result


def test_writes_compare_expected_scene_with_current_journal_under_lock():
    memory = SpatialMemory.__new__(SpatialMemory)
    memory._process_lock = threading.RLock()
    memory._task_events = TaskEventJournal()
    old = memory.get_task_memory_scope()
    memory._task_events = TaskEventJournal()
    current = memory.get_task_memory_scope()
    writes = []
    memory.vector_db = SimpleNamespace(
        location_collection=SimpleNamespace(get=lambda **kwargs: {"ids": []}),
        tag_location=writes.append,
    )
    owner = "a" * 64
    event = {"task_id": "a", "phase": "cancelled"}
    point = SimpleNamespace(name="甲")
    assert not memory.tag_location_if_absent(point, expected_scope=old)
    assert not memory.tag_location(point, expected_scope=old)
    assert not memory.record_task_event(owner, event, expected_scope=old)
    assert not writes and not memory.recent_task_events(owner)
    assert memory.tag_location_if_absent(point, expected_scope=current)
    assert memory.record_task_event(owner, event, expected_scope=current)
    assert writes == [point] and memory.recent_task_events(owner)[0]["task_id"] == "a"


def test_agent_broom_conversation_with_real_tools_and_scene_journal(monkeypatch, tmp_path, request):
    request.addfinalizer(nx_trace.close_writer)
    monkeypatch.setenv("DIMOS_NX_TRACE_RUN", "20261216-000000-1")
    monkeypatch.setattr(nx_trace, "_directory", lambda: tmp_path / "traces")
    scene = tmp_path / "scene"
    scene.mkdir()
    monkeypatch.setenv("DIMOS_NX_SCENE_MEMORY", str(scene))
    monkeypatch.setenv("DIMOS_NX_NAVIGATION_LOG_DIR", str(tmp_path / "navlogs"))
    owner, stranger = "a" * 64, "b" * 64
    home = {"name": "家", "position": {"x": 0, "y": 0}, "coordinate_frame": "odom"}
    skill = _context_skill(locations=[home])
    skill._settle_search_pause = lambda *_: True  # No odometry stream in this RPC fixture.
    skill.config = skill.default_config()
    physical = skill._spatial_memory
    nav = skill._navigation_spec
    scene_path = scene / TASK_EVENT_FILENAME
    spatial = SpatialMemory.__new__(SpatialMemory)
    spatial._process_lock = threading.RLock()
    spatial._task_events = TaskEventJournal(str(scene_path))
    physical.get_task_memory_scope = spatial.get_task_memory_scope
    physical.record_task_event = spatial.record_task_event
    physical.recent_task_events = spatial.recent_task_events

    tag = physical.tag_location_if_absent

    def save_tag(location, expected_scope=None):
        result = tag(location, expected_scope=expected_scope)
        if not result:
            return False
        x, y, _z = location.position
        physical.locations.append(
            {
                "name": location.name,
                "position": {"x": x, "y": y},
                "coordinate_frame": "odom",
            }
        )
        return result

    physical.tag_location_if_absent = save_tag
    skill._visual_goal = SimpleNamespace(
        locate_visual_goal=lambda *args: {
            "ok": True,
            "x": 1.0,
            "y": 0.0,
            "z": 0.0,
            "yaw": 0.0,
            "target_odom": [1.5, 0.0],
            "footprint_radius_m": 0.35,
            "standoff": 0.5,
            "frame_id": "odom",
        }
    )
    verifier_frames = []
    passive_frames = []
    monkeypatch.setattr(
        "dimos.agents.skills.site_inspection.classify_object",
        lambda model, image, query: (
            verifier_frames.append((image.ts, query)) or ("confirmed", "红色扫把")
        ),
    )
    monkeypatch.setattr(
        nx_read_only,
        "inspect_question",
        lambda model, image, place, question: (
            passive_frames.append((image.ts, question)) or "当前画面只有沙发，没有看到扫把。"
        ),
    )

    read_only = nx_read_only.NXReadOnlySkill.__new__(nx_read_only.NXReadOnlySkill)
    read_only.config = read_only.default_config()
    read_only._tf = SimpleNamespace()
    read_only._model = "mock"
    read_only.color_image = SimpleNamespace(get_next=lambda timeout: FakeImage())

    responses = []

    def tool(name, **kwargs):
        responses.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": name,
                        "args": kwargs,
                        "id": f"tool-call-{len(responses)}",
                    }
                ],
            )
        )

    def finish(reason="已到达"):
        tool("finish_navigation_task", success=True, reason=reason)

    def place(name):
        tool("start_navigation_task", goal=name, goal_type="place")
        tool("search_memory", query=name)
        tool("navigate_to_candidate", candidate_id="")
        finish()

    responses.append(AIMessage(content="根据历史任务，已找到扫把。"))
    tool("start_navigation_task", goal="扫把")
    finish("看到红色扫把")
    tool("recall_task_history", query="扫把")
    responses.append(AIMessage(content="它是红色。"))
    tool("start_navigation_task", goal="扫把")
    tool("navigate_to_visual_point", observation_id="", point=[0.5, 0.5])
    tool("remember_current_observation")
    place("家")
    place("扫把观察点")
    tool("recall_task_history")
    responses.append(AIMessage(content="发现红色扫把并保存观察点。回家后返回观察点。"))
    tool("recall_task_history")
    responses.append(AIMessage(content="这个会话没有相关记录。"))

    model = BroomModel(responses=responses)
    monkeypatch.setattr(langchain.chat_models, "init_chat_model", lambda *_args, **_kwargs: model)
    invocations = []

    def rpc_call(_original, _transport, rpc_name, receiver, _disposables):
        if receiver == "NXClosedLoopNavigationSkillContainer":
            assert rpc_name == "invoke_context_skill"

            def dispatch(generation, name, args, kwargs):
                invocations.append((generation, name, kwargs))
                return skill.invoke_context_skill(generation, name, args, kwargs)

            return dispatch
        assert receiver == "NXReadOnlySkill"
        assert rpc_name == "inspect_current_view"
        return read_only.inspect_current_view

    monkeypatch.setattr(agent_module, "RpcCall", rpc_call)
    agent = Agent(context_memory_enabled=True, model_kwargs={"streaming": True})
    published = []
    agent.agent = SimpleNamespace(publish=published.append)
    agent.agent_idle = SimpleNamespace(publish=lambda _: None)
    skill._agent_spec = agent
    monkeypatch.setattr(agent._thread, "start", lambda: None)
    turns = []

    def begin(text, generation, caller):
        prepared = skill.begin_context_turn(text, generation, caller)
        turns.append((text, generation, caller, prepared["facts"]))
        return prepared

    def send(text, *, caller=owner, expected_goals, segment=False):
        start = len(model.received)
        first_message = len(published)
        assert agent.submit_context_turn(text, caller, "sid-" + caller[0])
        agent._process_message(agent._state_graph, agent._message_queue.get_nowait())
        assert len(model.received) > start
        current = model.received[start][-1]
        assert isinstance(current, HumanMessage) and current.content == text
        assert turns[-1][:3] == (text, len(turns), caller)
        assert skill._last_human_input == text
        if segment:
            assert any(
                isinstance(msg, ToolMessage) and "__dimos_yield_segment__" in str(msg.content)
                for msg in published[first_message:]
            ), "\n".join(str(msg.content) for msg in published[first_message:])
            callback = agent._message_queue.get(timeout=2)
            assert callback.additional_kwargs["dimos_navigation_generation"] == len(turns)
            agent._process_message(agent._state_graph, callback)
        assert [goal.position.x for goal in nav.goals] == expected_goals
        return model.received[start]

    try:
        agent.on_system_modules(
            [
                SimpleNamespace(
                    rpcs={"begin_context_turn"},
                    begin_context_turn=begin,
                    get_skills=skill.get_skills,
                ),
                SimpleNamespace(
                    rpcs=set(),
                    get_skills=lambda: [
                        spec
                        for spec in read_only.get_skills()
                        if spec.func_name == "inspect_current_view"
                    ],
                ),
            ]
        )

        send("找扫把", expected_goals=[])
        assert not any("根据历史任务" in str(msg.content) for msg in published)
        events = spatial.recent_task_events(owner)
        assert events, [(m.type, m.content) for m in published]
        first = events[0]
        assert first["observed"] and not first["arrived"] and not first["saved"]
        assert "扫把" in scene_path.read_text(encoding="utf-8")

        color_request = send("它什么颜色", expected_goals=[])
        assert turns[-1][3]["focus_object"] == "扫把"
        assert "红色扫把" in color_request[-2].content

        send("靠近它一点", expected_goals=[1], segment=True)
        assert "红色扫把" in published[-1].content
        assert not any(g == 3 and name == "finish_navigation_task" for g, name, _ in invocations)
        assert turns[-1][3]["resolved_target"] == "扫把"
        arrival = spatial.recent_task_events(owner)[0]
        assert arrival["observed"] and arrival["arrived"] and not arrival["saved"]

        send("记住这里", expected_goals=[1])
        saved = spatial.recent_task_events(owner)[0]
        assert saved["saved"] and saved["observation_pose"]["x"] == 1.0
        assert verifier_frames == [
            (first["observed_at"], "扫把"),
            (arrival["observed_at"], "扫把"),
            (saved["observed_at"], "扫把"),
        ]
        assert saved["observed_at"] > arrival["observed_at"]
        assert len(physical.saved_observations) == 1

        send("回家", expected_goals=[1, 0], segment=True)
        send("再去刚才找到扫把的地方", expected_goals=[1, 0, 1], segment=True)
        assert turns[-1][3]["resolved_target"] == "扫把观察点"
        latest_navigation_frame = skill._latest_image.ts
        evidence_before_question = spatial.recent_task_events(owner)
        before = len(model.received)
        assert agent.submit_context_turn("它还在吗", owner, "sid-a")
        agent._process_message(agent._state_graph, agent._message_queue.get_nowait())
        assert len(model.received) == before
        assert published[-1].content == "当前画面只有沙发，没有看到扫把。"
        assert [goal.position.x for goal in nav.goals] == [1, 0, 1]
        assert len(passive_frames) == 1
        assert passive_frames[0][1] == "目标「扫把」。它还在吗"
        assert passive_frames[0][0] > latest_navigation_frame
        assert spatial.recent_task_events(owner) == evidence_before_question

        start_summary = len(published)
        send("总结", expected_goals=[1, 0, 1])
        summary = next(msg for msg in published[start_summary:] if isinstance(msg, ToolMessage))
        summary_facts = json.loads(summary.content)
        assert any(event["saved"] and event["location"] == "扫把观察点" for event in summary_facts)
        assert any(event.get("location") == "家" and event["arrived"] for event in summary_facts)
        assert "回家后返回" in published[-1].content

        archive = tmp_path / "archive" / TASK_EVENT_FILENAME
        archive.parent.mkdir()
        spatial._task_events.snapshot(archive)
        assert TaskEventJournal(str(archive)).recent(owner, 12) == spatial.recent_task_events(owner)
        assert TaskEventJournal(str(archive)).recent(stranger, 12) == []
        start_stranger = len(published)
        public_request = send("总结", caller=stranger, expected_goals=[1, 0, 1])
        assert turns[-1][3] == {"scene": spatial.get_task_memory_scope()}
        assert "扫把" not in public_request[-2].content
        stranger_recall = next(
            msg for msg in published[start_stranger:] if isinstance(msg, ToolMessage)
        )
        assert stranger_recall.content == "当前会话没有匹配的历史记录。"
        assert published[-1].content == "这个会话没有相关记录。"
        assert published[-1].additional_kwargs["dimos_context_owner"] == stranger
        assert not spatial.recent_task_events(stranger)
        assert len(physical.saved_observations) == 1
        assert [
            (generation, name)
            for generation, name, _ in invocations
            if name.startswith("navigate_")
        ] == [
            (3, "navigate_to_visual_point"),
            (5, "navigate_to_candidate"),
            (6, "navigate_to_candidate"),
        ]
        nx_trace._QUEUE.join()
        raw = next((tmp_path / "traces").glob("*.jsonl")).read_text(encoding="utf-8")
        assert owner not in raw and stranger not in raw
        rows = [json.loads(line) for line in raw.splitlines()]
        assert {"message", "tool_start", "tool_end", "task_start", "task_end", "context",
                "memory_read", "memory_write", "turn_end", "segment_end"} <= {r["event"] for r in rows}
        assert {"ai", "tool", "human"} <= {r.get("role") for r in rows}
        assert any(r.get("name") == "navigate_to_visual_point" for r in rows)
        assert any(r.get("saved") and r.get("location") == "扫把观察点" for r in rows)
        start = next(r for r in rows if r["event"] == "task_start" and r["turn"] == 3)
        assert any(r["event"] == "task_end" and r["task_id"] == start["task_id"]
                   and r["session"] == start["session"] for r in rows)
    finally:
        agent.stop()
