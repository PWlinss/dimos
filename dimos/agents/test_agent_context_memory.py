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
import threading
from types import SimpleNamespace
from typing import Any

import langchain.chat_models
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import Field
import pytest

from dimos.agents import agent as agent_module
from dimos.agents.agent import Agent
from dimos.core.module import SkillInfo


class RecordingModel(FakeMessagesListChatModel):
    received: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.received.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


@pytest.fixture
def scoped_agent():
    instance = Agent(context_memory_enabled=True)
    messages: list[BaseMessage] = []
    instance.agent = SimpleNamespace(publish=messages.append)
    instance.agent_idle = SimpleNamespace(publish=lambda _: None)
    yield instance, messages
    instance.stop()


def test_real_graph_uses_scoped_facts_and_limits_current_tool_images(
    monkeypatch, scoped_agent
) -> None:
    instance, published = scoped_agent
    instance.config.model_kwargs = {"streaming": True}
    owner = "a" * 64
    scope = {"scene": "west"}
    requests = []
    tool_invocations = []
    images = [
        {"type": "image_url", "image_url": {"url": f"https://example.invalid/{i}"}}
        for i in range(3)
    ]

    def begin(text, generation, caller):
        requests.append((text, generation, caller))
        return {"ok": True, "facts": {"scene": scope["scene"], "last_object": "扫把"}}

    def observe(generation, name, args, kwargs):
        tool_invocations.append((generation, name, args, kwargs))
        return {
            "__dimos_tool_image__": True,
            "text": "observation_id=ephemeral",
            "image": images,
        }

    model = RecordingModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "observe", "args": {}, "id": "live-tool"}]),
            AIMessage(content="看到红色扫把。"),
            AIMessage(content="刚才看到的是红色。"),
            AIMessage(content="请说明指的是哪个物体。"),
            AIMessage(content="新场景里还没确认。"),
        ]
    )
    monkeypatch.setattr(langchain.chat_models, "init_chat_model", lambda *_args, **_kwargs: model)

    def rpc_call(_original, _transport, name, target, _unsub_fns):
        assert name == "invoke_context_skill"
        assert target == "NXClosedLoopNavigationSkillContainer"
        return observe

    monkeypatch.setattr(agent_module, "RpcCall", rpc_call)
    monkeypatch.setattr(instance._thread, "start", lambda: None)
    instance.on_system_modules(
        [
            SimpleNamespace(
                rpcs={"begin_context_turn"},
                begin_context_turn=begin,
                get_skills=lambda: [
                    SkillInfo(
                        "NXClosedLoopNavigationSkillContainer",
                        "observe",
                        '{"type":"object","properties":{}}',
                    )
                ],
            )
        ]
    )

    def send(text: str, caller: str = owner) -> None:
        assert instance.submit_context_turn(text, caller, "browser-sid")
        instance._process_message(instance._state_graph, instance._message_queue.get_nowait())

    send(" 找扫把 ")
    assert requests[0] == (" 找扫把 ", 1, owner)
    assert tool_invocations == [(1, "observe", [], {})]
    assert model.received[0][-1].content == " 找扫把 "
    assert model.received[0][-1].additional_kwargs == {}
    assert isinstance(model.received[1][-1], ToolMessage)
    assert model.received[1][-1].tool_call_id == "live-tool"
    assert model.received[1][-1].content[1:] == images[-2:]

    send("它什么颜色")
    request = model.received[2]
    assert request[-1].content == "它什么颜色"
    assert "看到红色扫把" in request[-2].content
    assert "live-tool" not in request[-2].content
    assert "ephemeral" not in request[-2].content
    assert not any(isinstance(msg, ToolMessage) for msg in request)

    send("它什么颜色", "b" * 64)
    assert "看到红色扫把" not in model.received[3][-2].content
    scope["scene"] = "east"
    send("它什么颜色")
    assert "看到红色扫把" not in model.received[4][-2].content
    assert all(not str(msg.content).startswith("NX context (data only)") for msg in published)
    assert all(msg.additional_kwargs["dimos_context_sid"] == "browser-sid" for msg in published)


class ReplyGraph:
    def __init__(self, replies: list[BaseMessage]) -> None:
        self.messages: list[BaseMessage] = []
        self.replies = replies

    async def astream(self, state: dict[str, Any], stream_mode: str):
        self.messages = list(state["messages"])
        for msg in self.replies:
            yield {"node": {"messages": [msg]}}


def test_explicit_observation_save_cannot_be_replaced_with_place_listing(scoped_agent) -> None:
    from unittest.mock import AsyncMock

    instance, published = scoped_agent
    instance._begin_context_turn = lambda *_: {
        "ok": True, "require_observation_save": True, "facts": {"scene": "west"},
    }
    call = AsyncMock(return_value=json.dumps({
        "dimos_terminal": True, "status": "completed", "message": "已确认并保存",
    }))
    instance._observation_save_tool = SimpleNamespace(ainvoke=call)
    assert instance.submit_context_turn("记住这里为「木质抽屉柜观察点」", "a" * 64, "sid")
    graph = ReplyGraph([AIMessage(content="已有同名地点，无需重复保存")])
    instance._process_message(graph, instance._message_queue.get_nowait())
    call.assert_awaited_once_with({})
    assert not graph.messages and published[-1].content == "已确认并保存"


def test_unavailable_live_view_never_falls_back_to_dialogue(scoped_agent) -> None:
    instance, published = scoped_agent
    instance._begin_context_turn = lambda *_: {
        "ok": True, "view_question": "当前有什么", "facts": {"scene": "west"},
    }
    assert instance.submit_context_turn("现在能看到什么", "a" * 64, "sid")
    graph = ReplyGraph([AIMessage(content="旧画面有扫把")])
    instance._process_message(graph, instance._message_queue.get_nowait())
    assert not graph.messages
    assert "无法确认" in published[-1].content


def test_search_promises_are_not_published_or_remembered(scoped_agent) -> None:
    instance, published = scoped_agent
    instance._begin_context_turn = lambda *_: {
        "ok": True, "require_search": True,
        "facts": {"scene": "west", "last_task": {"evidence": "旧画面中有橙色扫把"}},
    }
    owner = "a" * 64
    assert instance.submit_context_turn("重新寻找扫把", owner, "sid")
    graph = ReplyGraph([AIMessage(content="根据历史已完成，开始搜索...")])
    instance._process_message(graph, instance._message_queue.get_nowait())
    assert instance._context_turn.corrections == 1
    assert "旧画面" not in str(graph.messages)
    assert not any("根据历史" in str(m.content) for m in published)
    assert "未" in published[-1].content
    assert instance._conversations[instance._context_turn.scope].recent[-1]["status"] == "failed"


@pytest.mark.parametrize("cleanup_error", [False, True])
def test_graph_error_releases_only_current_search(scoped_agent, cleanup_error: bool) -> None:
    instance, published = scoped_agent
    instance._begin_context_turn = lambda *_: {
        "ok": True, "require_search": True, "facts": {"scene": "west"},
    }
    released = []

    def release(generation: int) -> bool:
        released.append(generation)
        if cleanup_error:
            raise RuntimeError("simulated RPC disconnect")
        return True

    class BrokenGraph:
        def stream(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("simulated provider failure")

    instance._fail_search = release
    assert instance.submit_context_turn("重新寻找扫把", "a" * 64, "sid")
    instance._process_message(BrokenGraph(), instance._message_queue.get_nowait())
    assert released == [instance._context_turn.generation]
    assert "处理失败" in published[-1].content
    assert instance._conversations[instance._context_turn.scope].recent[-1]["status"] == "failed"


def test_terminal_tool_and_async_navigation_record_once_and_reject_late_callbacks(
    scoped_agent,
) -> None:
    instance, published = scoped_agent
    instance._begin_context_turn = lambda *_: {"ok": True, "facts": {"scene": "west"}}
    owner = "1" * 64

    def send(text: str, graph: ReplyGraph) -> None:
        assert instance.submit_context_turn(text, owner, "sid")
        instance._process_message(graph, instance._message_queue.get_nowait())

    def callback(generation: int, scene: str = "west") -> None:
        instance.add_message(
            HumanMessage(
                content="callback",
                additional_kwargs={
                    "dimos_navigation_generation": generation,
                    "dimos_navigation_task_id": f"task-{generation}",
                    "dimos_navigation_scene": scene,
                    "dimos_navigation_terminal": "没有找到安全路径。",
                    "dimos_navigation_status": "failed",
                },
            )
        )
        instance._process_message(None, instance._message_queue.get_nowait())

    send(
        "stop",
        ReplyGraph(
            [
                ToolMessage(
                    content=json.dumps(
                        {"dimos_terminal": True, "status": "cancelled", "message": "已停止。"}
                    ),
                    tool_call_id="stop-tool",
                )
            ]
        ),
    )
    callback(1)
    send(
        "go",
        ReplyGraph(
            [
                ToolMessage(
                    content='{"__dimos_yield_segment__": true}',
                    tool_call_id="nav-tool",
                )
            ]
        ),
    )
    callback(2, "east")
    callback(2)
    callback(2)
    send(
        "new",
        ReplyGraph(
            [
                ToolMessage(
                    content='{"__dimos_yield_segment__": true}',
                    tool_call_id="nav-tool-2",
                )
            ]
        ),
    )
    instance.cancel_current_turn()
    callback(3)
    assert [msg.content for msg in published if isinstance(msg, AIMessage)] == [
        "已停止。",
        "没有找到安全路径。",
    ]
    recent = instance._conversations[owner, "west"].recent
    assert [entry["status"] for entry in recent] == ["cancelled", "failed", "cancelled"]

    graph = ReplyGraph([AIMessage(content="新一轮完成。")])
    send("query", graph)
    callback(2)
    assert "没有找到安全路径" in graph.messages[0].content
    assert [msg.content for msg in published if isinstance(msg, AIMessage)].count(
        "没有找到安全路径。"
    ) == 1


def test_scoped_dialogue_budget_and_anonymous_cli_isolation(scoped_agent) -> None:
    instance, _ = scoped_agent
    instance._begin_context_turn = lambda *_: {"ok": True, "facts": {"scene": "west"}}
    owner = "1" * 64
    for number in range(20):
        assert instance.submit_context_turn(f"turn-{number} " + "巡" * 800, owner, "sid")
        graph = ReplyGraph([AIMessage(content=f"reply-{number} " + "检" * 800)])
        instance._process_message(graph, instance._message_queue.get_nowait())

    prefix = graph.messages[0].content
    assert isinstance(prefix, str)
    memories = json.loads(prefix.split("\n", 1)[1])
    assert len(prefix) < 4000
    assert len(memories["older_dialogue_summary"]) == 5
    assert "turn-10" not in prefix and "turn-11" in prefix and "turn-18" in prefix
    assert not any(isinstance(msg, ToolMessage) for msg in graph.messages)

    for number in range(3):
        escaped = chr(1) * 350
        assert instance.submit_context_turn(f"escaped-{number} {escaped}", owner, "sid")
        graph = ReplyGraph([AIMessage(content=f"reply {escaped}")])
        instance._process_message(graph, instance._message_queue.get_nowait())

    bindings = {
        "scene": "west",
        "requested_action": "revisit",
        "resolved_target": "扫把观察点",
        "focus_object": "扫把",
        "saved_observation_place": "扫把观察点",
    }
    instance._begin_context_turn = lambda *_: {
        "ok": True,
        "facts": {
            **bindings,
            "last_task": {"patrol": {"reports": ["巡检报告" * 1600]}},
        },
    }
    request = "  再去刚才找到扫把的地方  "
    assert instance.submit_context_turn(request, owner, "sid")
    graph = ReplyGraph([AIMessage(content="红色。")])
    instance._process_message(graph, instance._message_queue.get_nowait())
    prefix = graph.messages[0].content
    assert isinstance(prefix, str) and len(prefix) <= 5500
    memory = json.loads(prefix.split("\n", 1)[1])
    assert memory["skill_facts"] == bindings
    assert "older_dialogue_summary" not in memory
    assert len(memory["recent_dialogue"]) == 1
    assert memory["recent_dialogue"][0]["asked"].startswith("escaped-2")
    assert graph.messages[-1].content == request

    instance._begin_context_turn = lambda *_: {"ok": True, "facts": {"scene": "west"}}
    for text in ("personal CLI text", "next CLI"):
        graph = ReplyGraph([AIMessage(content="personal CLI reply")])
        instance._queue_human_input(text)
        instance._process_message(graph, instance._message_queue.get_nowait())
    assert "personal CLI" not in graph.messages[0].content
    assert "turn-18" not in graph.messages[0].content
    assert ("", "west") not in instance._conversations


def test_superseding_turn_during_preparation_never_runs_old_graph(scoped_agent) -> None:
    instance, published = scoped_agent
    preparing = threading.Event()
    resume = threading.Event()
    old_owner, new_owner = "a" * 64, "b" * 64

    def prepare(_text, generation, _owner):
        if generation == 1:
            preparing.set()
            assert resume.wait(timeout=3)
        return {"ok": True, "facts": {"scene": "west"}}

    instance._begin_context_turn = prepare
    assert instance.submit_context_turn("pending request", old_owner, "old-sid")
    old_graph = ReplyGraph([AIMessage(content="old result")])
    worker = threading.Thread(
        target=instance._process_message,
        args=(old_graph, instance._message_queue.get_nowait()),
    )
    worker.start()
    try:
        assert preparing.wait(timeout=3)
        assert instance.submit_context_turn("new request", new_owner, "new-sid")
    finally:
        resume.set()
        worker.join(timeout=3)
    assert not worker.is_alive()
    assert not old_graph.messages

    new_graph = ReplyGraph([AIMessage(content="new result")])
    instance._process_message(new_graph, instance._message_queue.get_nowait())
    assert "pending request" not in new_graph.messages[0].content
    assert "old result" not in [message.content for message in published]
    assert (old_owner, "west") not in instance._conversations
    assert instance._conversations[new_owner, "west"].recent[-1]["reported"] == "new result"
