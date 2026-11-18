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

from dataclasses import dataclass, field
import json
from queue import Empty, Queue
from threading import Event, RLock, Thread
from typing import TYPE_CHECKING, Any, Protocol
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.base import BaseMessage
from langchain_core.tools import StructuredTool
from langgraph.graph.state import CompiledStateGraph
from reactivex.disposable import Disposable

from dimos.agents.system_prompt import SYSTEM_PROMPT
from dimos.agents.utils import pretty_print_langchain_message
from dimos.core.core import rpc
from dimos.core.module import Module, ModuleConfig, SkillInfo
from dimos.core.rpc_client import RpcCall, RPCClient
from dimos.core.stream import In, Out
from dimos.protocol.rpc import RPCSpec
from dimos.spec.utils import Spec

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel


@dataclass
class AgentConfig(ModuleConfig):
    system_prompt: str | None = SYSTEM_PROMPT
    model: str = "gpt-4o"
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    model_fixture: str | None = None
    reset_history_on_human_input: bool = False


class Agent(Module[AgentConfig]):
    default_config = AgentConfig
    agent: Out[BaseMessage]
    human_input: In[str]
    agent_idle: Out[bool]

    _lock: RLock
    _state_graph: CompiledStateGraph[Any, Any, Any, Any] | None
    _message_queue: Queue[BaseMessage]
    _history: list[BaseMessage]
    _thread: Thread
    _stop_event: Event

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._lock = RLock()
        self._state_graph = None
        self._message_queue = Queue()
        self._input_generation = 0
        self._cancelled_navigation_task: str | None = None
        self._history = []
        self._thread = Thread(
            target=self._thread_loop,
            name=f"{self.__class__.__name__}-thread",
            daemon=True,
        )
        self._stop_event = Event()

    @rpc
    def start(self) -> None:
        super().start()

        def _on_human_input(string: str) -> None:
            if string.strip():
                self._input_generation += 1
            self._message_queue.put(
                HumanMessage(content=string, additional_kwargs={"dimos_user_input": True})
            )

        self._disposables.add(Disposable(self.human_input.subscribe(_on_human_input)))

    @rpc
    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        super().stop()

    @rpc
    def on_system_modules(self, modules: list[RPCClient]) -> None:
        assert self.rpc is not None

        if self.config.model_fixture is not None:
            from dimos.agents.testing import MockModel

            model: str | BaseChatModel = MockModel(json_path=self.config.model_fixture)
        elif self.config.model.startswith("ollama:"):
            from dimos.agents.ollama_agent import ensure_ollama_model

            ensure_ollama_model(self.config.model.removeprefix("ollama:"))
            model = self.config.model
            if self.config.model_kwargs:
                from langchain.chat_models import init_chat_model

                model = init_chat_model(self.config.model, **self.config.model_kwargs)
        elif self.config.model_kwargs:
            from langchain.chat_models import init_chat_model

            model = init_chat_model(self.config.model, **self.config.model_kwargs)
        else:
            model = self.config.model

        with self._lock:
            # Here to prevent unwanted imports in the file.
            from langchain.agents import create_agent

            self._state_graph = create_agent(
                model=model,
                tools=_get_tools_from_modules(self, modules, self.rpc),
                system_prompt=self.config.system_prompt,
            )
            self._thread.start()
            self.agent_idle.publish(True)

    @rpc
    def add_message(self, message: BaseMessage) -> None:
        self._message_queue.put(message)

    @rpc
    def invalidate_navigation(self, task_id: str) -> None:
        self._cancelled_navigation_task = task_id

    def _thread_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                message = self._message_queue.get(timeout=0.5)
            except Empty:
                continue

            with self._lock:
                if not self._state_graph:
                    raise ValueError("No state graph initialized")
                self._process_message(self._state_graph, message)

    def _process_message(
        self, state_graph: CompiledStateGraph[Any, Any, Any, Any], message: BaseMessage
    ) -> None:
        generation = message.additional_kwargs.get("dimos_navigation_generation")
        task_id = message.additional_kwargs.get("dimos_navigation_task_id")
        if task_id is not None and task_id == self._cancelled_navigation_task:
            if self._message_queue.empty():
                self.agent_idle.publish(True)
            return
        if generation is not None and generation != self._input_generation:
            if self._message_queue.empty():
                self.agent_idle.publish(True)
            return
        self.agent_idle.publish(False)
        if self.config.reset_history_on_human_input and message.additional_kwargs.get(
            "dimos_user_input"
        ):
            self._history.clear()
        self._history.append(message)
        pretty_print_langchain_message(message)
        self.agent.publish(message)

        terminal = False
        yield_segment = False
        for update in state_graph.stream({"messages": self._history}, stream_mode="updates"):
            for node_output in update.values():
                for msg in node_output.get("messages", []):
                    self._history.append(msg)
                    pretty_print_langchain_message(msg)
                    self.agent.publish(msg)
                    if _is_yield_segment_message(msg):
                        yield_segment = True
                    if _is_terminal_tool_message(msg):
                        terminal = True
                        result = json.loads(msg.content)["message"]
                        text = (
                            "地图数据过期，本次导航未启动，请等待地图恢复后重试。"
                            if "map_stale" in result else result
                        )
            if terminal:
                reply = AIMessage(content=text)
                self._history.append(reply)
                pretty_print_langchain_message(reply)
                self.agent.publish(reply)
                break
            if yield_segment:
                break

        if self.config.reset_history_on_human_input:
            # Keep text facts but bound retained image payloads to the two newest.
            images_seen = 0
            for index in range(len(self._history) - 1, -1, -1):
                msg = self._history[index]
                if not isinstance(msg.content, list):
                    continue
                content = []
                for block in reversed(msg.content):
                    is_image = isinstance(block, dict) and block.get("type") in (
                        "image",
                        "image_url",
                    )
                    if is_image:
                        images_seen += 1
                    if not is_image or images_seen <= 2:
                        content.append(block)
                self._history[index] = msg.model_copy(
                    update={"content": list(reversed(content)) or "[image omitted]"}
                )
        if self._message_queue.empty():
            self.agent_idle.publish(True)


class AgentSpec(Spec, Protocol):
    def add_message(self, message: BaseMessage) -> None: ...


def _is_yield_segment_message(message: BaseMessage) -> bool:
    if not isinstance(message, ToolMessage) or not isinstance(message.content, str):
        return False
    try:
        value = json.loads(message.content)
    except (ValueError, TypeError):
        return False
    return isinstance(value, dict) and value.get("__dimos_yield_segment__") is True


def _is_terminal_tool_message(message: BaseMessage) -> bool:
    if not isinstance(message, ToolMessage) or not isinstance(message.content, str):
        return False
    try:
        value = json.loads(message.content)
    except (ValueError, TypeError):
        return False
    return isinstance(value, dict) and value.get("dimos_terminal") is True


def _get_tools_from_modules(
    agent: Agent, modules: list[RPCClient], rpc: RPCSpec
) -> list[StructuredTool]:
    skills = [skill for module in modules for skill in (module.get_skills() or [])]
    return [_skill_to_tool(agent, skill, rpc) for skill in skills]


def _skill_to_tool(agent: Agent, skill: SkillInfo, rpc: RPCSpec) -> StructuredTool:
    rpc_call = RpcCall(None, rpc, skill.func_name, skill.class_name, [])

    def wrapped_func(*args: Any, **kwargs: Any) -> str | list[dict[str, Any]]:
        result = None

        try:
            result = rpc_call(*args, **kwargs)
        except Exception as e:
            return f"Exception: Error: {e}"

        terminal_stop = skill.func_name == "stop_navigation"
        terminal_stale = (
            skill.func_name == "navigate_to_visual_point"
            and isinstance(result, str)
            and "Error: map_stale;" in result
        )
        terminal_finish = (
            skill.func_name == "finish_navigation_task"
            and isinstance(result, str)
            and (not result.startswith("Error:") or result == "Error: no active navigation task.")
        )
        if skill.class_name == "NXClosedLoopNavigationSkillContainer" and (
            terminal_stop or terminal_stale or terminal_finish
        ):
            return json.dumps({"dimos_terminal": True, "message": str(result)})

        if (skill.class_name == "NXClosedLoopNavigationSkillContainer"
                and skill.func_name == "search_frontiers"
                and isinstance(result, dict) and result.get("dimos_terminal") is True):
            return json.dumps(result, ensure_ascii=False)

        if result is None:
            return "It has started. You will be updated later."

        if isinstance(result, dict) and result.get("__dimos_yield_segment__") is True:
            return json.dumps(result)

        if isinstance(result, dict) and result.get("__dimos_tool_image__") is True:
            return [{"type": "text", "text": result["text"]}, *result["image"]]

        if hasattr(result, "agent_encode"):
            uuid_ = str(uuid.uuid4())
            _append_image_to_history(agent, skill, uuid_, result)
            return f"Tool call started with UUID: {uuid_}"

        return str(result)

    return StructuredTool(
        name=skill.func_name,
        func=wrapped_func,
        args_schema=json.loads(skill.args_schema),
    )


def _append_image_to_history(agent: Agent, skill: SkillInfo, uuid_: str, result: Any) -> None:
    agent.add_message(
        HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": f"This is the artefact for the '{skill.func_name}' tool with UUID:={uuid_}.",
                },
                *result.agent_encode(),
            ]
        )
    )


agent = Agent.blueprint

__all__ = ["Agent", "AgentSpec", "agent"]
