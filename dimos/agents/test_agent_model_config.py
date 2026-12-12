# Copyright 2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

from typing import Any
import sys
from types import ModuleType, SimpleNamespace

import langchain.agents
import langchain.chat_models
from langchain_core.messages import HumanMessage
import pytest

from dimos.agents.agent import Agent


def test_navigation_terminal_callback_publishes_without_running_agent() -> None:
    agent = Agent()
    reports = []
    idle = []
    agent.agent = SimpleNamespace(publish=reports.append)
    agent.agent_idle = SimpleNamespace(publish=idle.append)
    agent._input_generation = 3
    message = HumanMessage(content="unused as an instruction", additional_kwargs={
        "dimos_navigation_task_id": "task",
        "dimos_navigation_generation": 3,
        "dimos_navigation_terminal": "Search stopped because no safe route was available.",
    })
    agent._process_message(None, message)
    assert [report.content for report in reports] == [
        "Search stopped because no safe route was available."
    ]
    assert idle == [True]
    agent._input_generation += 1
    agent._process_message(None, message)
    assert len(reports) == 1
    agent.stop()


def _capture_model(monkeypatch: pytest.MonkeyPatch, agent: Agent) -> list[Any]:
    captured: list[Any] = []
    monkeypatch.setattr(
        langchain.agents,
        "create_agent",
        lambda **kwargs: captured.append(kwargs["model"]) or object(),
    )
    monkeypatch.setattr(agent._thread, "start", lambda: None)
    agent.on_system_modules([])
    return captured


def test_model_kwargs_initialize_chat_model(monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = {"streaming": True, "reasoning_effort": "none", "timeout": 30, "max_retries": 0}
    expected_model = object()
    init_calls: list[tuple[str, dict[str, Any]]] = []

    def init_chat_model(model: str, **model_kwargs: Any) -> object:
        init_calls.append((model, model_kwargs))
        return expected_model

    monkeypatch.setattr(langchain.chat_models, "init_chat_model", init_chat_model)
    agent = Agent(model="openai:qwen-example", model_kwargs=kwargs)

    assert _capture_model(monkeypatch, agent) == [expected_model]
    assert init_calls == [("openai:qwen-example", kwargs)]
    agent.stop()


def test_default_model_string_is_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        langchain.chat_models,
        "init_chat_model",
        lambda *args, **kwargs: pytest.fail("unexpected model initialization"),
    )
    agent = Agent()

    assert _capture_model(monkeypatch, agent) == ["gpt-4o"]
    agent.stop()


def test_ollama_model_is_still_ensured_and_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    ensured: list[str] = []
    ollama_agent = ModuleType("dimos.agents.ollama_agent")
    monkeypatch.setattr(ollama_agent, "ensure_ollama_model", ensured.append, raising=False)
    monkeypatch.setitem(sys.modules, "dimos.agents.ollama_agent", ollama_agent)
    agent = Agent(model="ollama:qwen2.5")

    assert _capture_model(monkeypatch, agent) == ["ollama:qwen2.5"]
    assert ensured == ["qwen2.5"]
    agent.stop()


def test_model_fixture_takes_precedence_over_model_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    import dimos.agents.testing

    fixture_model = object()
    monkeypatch.setattr(dimos.agents.testing, "MockModel", lambda **kwargs: fixture_model)
    monkeypatch.setattr(
        langchain.chat_models,
        "init_chat_model",
        lambda *args, **kwargs: pytest.fail("fixture must take precedence"),
    )
    agent = Agent(
        model="openai:qwen-example",
        model_kwargs={"streaming": True},
        model_fixture="fixture.json",
    )

    assert _capture_model(monkeypatch, agent) == [fixture_model]
    agent.stop()


def test_task_image_is_returned_as_correlated_tool_message(monkeypatch: pytest.MonkeyPatch) -> None:
    from langchain_core.messages import ToolMessage
    from dimos.agents import agent as agent_module
    from dimos.core.module import SkillInfo

    payload = {
        "__dimos_tool_image__": True,
        "text": "task_id=t observation_id=o",
        "image": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ZmFrZQ=="}}],
    }
    monkeypatch.setattr(agent_module, "RpcCall", lambda *args: lambda **kwargs: payload)
    instance = Agent()
    tool = agent_module._skill_to_tool(
        instance, SkillInfo("Fake", "observe", '{"type":"object","properties":{}}'), object()
    )
    result = tool.invoke({"type": "tool_call", "name": "observe", "args": {}, "id": "call-123"})
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call-123"
    assert "observation_id=o" in result.content[0]["text"]
    assert result.content[1]["type"] == "image_url"
    assert instance._message_queue.empty()
    instance.stop()


def test_new_human_resets_context_and_old_task_callback_is_dropped() -> None:
    from langchain_core.messages import HumanMessage
    from types import SimpleNamespace

    agent = Agent(reset_history_on_human_input=True)
    agent.agent_idle = SimpleNamespace(publish=lambda _: None)
    agent.agent = SimpleNamespace(publish=lambda _: None)
    seen: list[list[Any]] = []

    class Graph:
        def stream(self, state: dict[str, Any], stream_mode: str) -> list[Any]:
            seen.append(list(state["messages"]))
            return []

    graph = Graph()
    agent._history = [HumanMessage(content="old context")]
    agent._input_generation = 2
    agent._process_message(
        graph, HumanMessage(content="new goal", additional_kwargs={"dimos_user_input": True})
    )
    assert [message.content for message in seen[0]] == ["new goal"]
    agent._process_message(
        graph,
        HumanMessage(
            content="old result",
            additional_kwargs={
                "dimos_navigation_generation": 1,
                "dimos_navigation_task_id": "old",
                "dimos_navigation_segment_id": "segment",
            },
        ),
    )
    assert len(seen) == 1
    assert all(message.content != "old result" for message in agent._history)
    agent.stop()

def test_terminal_tool_result_stops_stream_but_next_input_works():
    from langchain_core.messages import HumanMessage, ToolMessage
    from types import SimpleNamespace
    agent = Agent(reset_history_on_human_input=True)
    agent.agent_idle = SimpleNamespace(publish=lambda _: None)
    published = []
    agent.agent = SimpleNamespace(publish=published.append)
    seen = []
    class Graph:
        def stream(self, state, stream_mode):
            yield {'tools': {'messages': [ToolMessage(content='{"dimos_terminal": true, "message": "stopped"}', tool_call_id='x')]}}
            seen.append('unexpected next step')
    agent._process_message(Graph(), HumanMessage(content='first', additional_kwargs={'dimos_user_input': True}))
    assert not seen
    assert published[-1].type == 'ai' and published[-1].content == 'stopped'
    class NextGraph:
        def stream(self, state, stream_mode):
            seen.append(state['messages'][-1].content)
            return []
    agent._process_message(NextGraph(), HumanMessage(content='next', additional_kwargs={'dimos_user_input': True}))
    assert seen == ['next']
    agent.stop()

def test_finish_terminal_marker_only_for_finished_or_no_active(monkeypatch):
    from dimos.agents import agent as agent_module
    from dimos.core.module import SkillInfo
    answer = ['Task t completed; verification=agent_confirmed.']
    monkeypatch.setattr(agent_module, 'RpcCall', lambda *args: lambda **kwargs: answer[0])
    agent = Agent()
    tool = agent_module._skill_to_tool(
        agent, SkillInfo('NXClosedLoopNavigationSkillContainer', 'finish_navigation_task',
                         '{"type":"object","properties":{}}'), object()
    )
    def invoke():
        return tool.invoke({'type': 'tool_call', 'name': 'finish_navigation_task', 'args': {}, 'id': 'x'})
    assert agent_module._is_terminal_tool_message(invoke())
    answer[0] = 'Task t finished without confirmation.'
    assert agent_module._is_terminal_tool_message(invoke())
    answer[0] = 'Error: no active navigation task.'
    assert agent_module._is_terminal_tool_message(invoke())
    answer[0] = 'Error: cannot finish while a navigation segment is active.'
    assert not agent_module._is_terminal_tool_message(invoke())
    agent.stop()


def test_map_stale_terminal_reports_readable_failure():
    from langchain_core.messages import HumanMessage, ToolMessage
    from types import SimpleNamespace
    agent = Agent()
    published = []
    agent.agent_idle = SimpleNamespace(publish=lambda _: None)
    agent.agent = SimpleNamespace(publish=published.append)
    class Graph:
        def stream(self, state, stream_mode):
            yield {"tools": {"messages": [ToolMessage(
                content='{"dimos_terminal": true, "message": "Error: map_stale; no motion sent."}',
                tool_call_id="x") ]}}
    agent._process_message(Graph(), HumanMessage(content="go"))
    assert published[-1].type == "ai"
    assert "地图数据过期" in published[-1].content and "未启动" in published[-1].content
    agent.stop()


def test_terminal_reply_follows_all_tool_results():
    from langchain_core.messages import HumanMessage, ToolMessage
    from types import SimpleNamespace
    agent = Agent()
    published = []
    agent.agent_idle = SimpleNamespace(publish=lambda _: None)
    agent.agent = SimpleNamespace(publish=published.append)
    class Graph:
        def stream(self, state, stream_mode):
            yield {"tools": {"messages": [
                ToolMessage(content='{"dimos_terminal": true, "message": "done"}', tool_call_id="a"),
                ToolMessage(content="other result", tool_call_id="b"),
            ]}}
    agent._process_message(Graph(), HumanMessage(content="go"))
    assert [item.type for item in published] == ["human", "tool", "tool", "ai"]
    agent.stop()


def test_segment_yield_preserves_tool_results_and_resumes_callback():
    from langchain_core.messages import HumanMessage, ToolMessage
    from types import SimpleNamespace
    agent = Agent()
    idle, published, seen = [], [], []
    agent.agent_idle = SimpleNamespace(publish=idle.append)
    agent.agent = SimpleNamespace(publish=published.append)
    class Graph:
        def stream(self, state, stream_mode):
            yield {"tools": {"messages": [
                ToolMessage(content='{"__dimos_yield_segment__": true, "task_id": "t", "segment_id": "s"}', tool_call_id="a"),
                ToolMessage(content="other", tool_call_id="b"),
            ]}}
            seen.append("unexpected polling")
    agent._process_message(Graph(), HumanMessage(content="go"))
    assert not seen
    assert [m.type for m in published] == ["human", "tool", "tool"]
    assert idle[-1] is True
    class CallbackGraph:
        def stream(self, state, stream_mode):
            seen.append(state["messages"][-1].content)
            return []
    agent._process_message(CallbackGraph(), HumanMessage(content="segment result", additional_kwargs={"dimos_navigation_generation": 0}))
    assert seen == ["segment result"]
    agent.stop()


def test_cancelled_navigation_callback_is_ignored():
    from langchain_core.messages import HumanMessage
    from types import SimpleNamespace
    agent = Agent()
    seen = []
    agent.agent_idle = SimpleNamespace(publish=lambda _: None)
    agent.agent = SimpleNamespace(publish=lambda _: None)
    agent.invalidate_navigation("cancelled")
    class Graph:
        def stream(self, state, stream_mode):
            seen.append(state)
            return []
    agent._process_message(Graph(), HumanMessage(content="late", additional_kwargs={
        "dimos_navigation_generation": 0, "dimos_navigation_task_id": "cancelled"}))
    assert not seen
    agent.stop()


def test_immediate_queued_callback_resumes_after_yield():
    from langchain_core.messages import HumanMessage, ToolMessage
    from types import SimpleNamespace
    agent = Agent()
    observed = []
    agent.agent_idle = SimpleNamespace(publish=lambda _: None)
    agent.agent = SimpleNamespace(publish=lambda _: None)
    callback = HumanMessage(content="result", additional_kwargs={"dimos_navigation_generation": 0})
    class Graph:
        def stream(self, state, stream_mode):
            agent.add_message(callback)
            yield {"tools": {"messages": [ToolMessage(
                content='{"__dimos_yield_segment__":true,"task_id":"t","segment_id":"s"}', tool_call_id="a")]}}
            raise AssertionError("must yield before next model call")
    agent._process_message(Graph(), HumanMessage(content="go"))
    assert agent._message_queue.qsize() == 1
    class NextGraph:
        def stream(self, state, stream_mode):
            observed.append(state["messages"][-1].content)
            return []
    agent._process_message(NextGraph(), agent._message_queue.get_nowait())
    assert observed == ["result"]
    agent.stop()


def test_frontier_terminal_wrapper_stops_graph_after_all_tool_messages(monkeypatch):
    from types import SimpleNamespace
    from langchain_core.messages import HumanMessage, ToolMessage
    from dimos.agents import agent as agent_module
    from dimos.core.module import SkillInfo
    monkeypatch.setattr(agent_module, "RpcCall", lambda *args: lambda **kwargs: {
        "dimos_terminal": True, "message": "探索已停止：地图不可用或已过期。"})
    agent = Agent()
    published, seen = [], []
    agent.agent_idle = SimpleNamespace(publish=lambda _: None)
    agent.agent = SimpleNamespace(publish=published.append)
    tool = agent_module._skill_to_tool(agent, SkillInfo(
        "NXClosedLoopNavigationSkillContainer", "search_frontiers",
        '{"type":"object","properties":{}}'), object())
    result = tool.invoke({"type": "tool_call", "name": "search_frontiers", "args": {}, "id": "a"})
    class Graph:
        def stream(self, state, stream_mode):
            yield {"tools": {"messages": [result, ToolMessage(content="other", tool_call_id="b")]}}
            seen.append("retried")
    agent._process_message(Graph(), HumanMessage(content="探索"))
    assert not seen
    assert [m.type for m in published] == ["human", "tool", "tool", "ai"]
    assert published[-1].content == "探索已停止：地图不可用或已过期。"
    agent.stop()


def test_cancel_blocked_async_turn_allows_next_turn():
    import asyncio
    import threading
    from types import SimpleNamespace
    from langchain_core.messages import AIMessage, HumanMessage

    agent = Agent(reset_history_on_human_input=True)
    published = []
    agent.agent = SimpleNamespace(publish=published.append)
    agent.agent_idle = SimpleNamespace(publish=lambda _: None)
    entered = threading.Event()
    class Blocked:
        async def astream(self, state, stream_mode):
            entered.set()
            await asyncio.Event().wait()
            yield {"model": {"messages": [AIMessage(content="late")]}}
    runner = asyncio.new_event_loop()
    thread = threading.Thread(target=agent._process_message, args=(Blocked(), HumanMessage(
        content="first", additional_kwargs={"dimos_user_input": True, "dimos_input_generation": 1}), runner))
    try:
        agent._input_generation = 1
        thread.start()
        assert entered.wait(2)
        agent.cancel_current_turn()
        thread.join(2)
        assert not thread.is_alive()
        assert all(message.content != "late" for message in published)
        assert agent._history == []
        class Next:
            async def astream(self, state, stream_mode):
                yield {"model": {"messages": [AIMessage(content="next reply")]}}
        agent._input_generation = 2
        agent._process_message(Next(), HumanMessage(content="next", additional_kwargs={
            "dimos_user_input": True, "dimos_input_generation": 2}), runner)
        assert published[-1].content == "next reply"
    finally:
        agent.cancel_current_turn()
        if thread.ident is not None:
            thread.join(5)
        try:
            runner.close()
        finally:
            agent.stop()



def test_failed_turn_and_cancelled_queued_input_do_not_block_next_turn():
    import asyncio
    from contextlib import closing
    from types import SimpleNamespace
    from langchain_core.messages import AIMessage, HumanMessage

    agent = Agent()
    try:
        published, idle = [], []
        agent.agent = SimpleNamespace(publish=published.append)
        agent.agent_idle = SimpleNamespace(publish=idle.append)
        class Failed:
            async def astream(self, state, stream_mode):
                raise RuntimeError("model error")
                yield
        class Next:
            async def astream(self, state, stream_mode):
                yield {"model": {"messages": [AIMessage(content="recovered")]}}
        with closing(asyncio.new_event_loop()) as runner:
            agent._input_generation = 1
            agent._process_message(Failed(), HumanMessage(content="bad", additional_kwargs={
                "dimos_user_input": True, "dimos_input_generation": 1}), runner)
            assert "model error" in published[-1].content
            assert agent._history == [] and idle[-1] is True
            agent._input_generation = 2
            agent.cancel_current_turn()
            count = len(published)
            agent._process_message(Next(), HumanMessage(content="cancelled", additional_kwargs={
                "dimos_user_input": True, "dimos_input_generation": 2}), runner)
            assert len(published) == count and idle[-1] is True
            agent._input_generation = 3
            agent._process_message(Next(), HumanMessage(content="next", additional_kwargs={
                "dimos_user_input": True, "dimos_input_generation": 3}), runner)
            assert published[-1].content == "recovered"
    finally:
        agent.stop()
