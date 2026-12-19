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

"""WebSocket chat and read-only spatial-memory views for the NX panel."""

import asyncio
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import logging
import os
import re
import socket
import time
from typing import Any, Literal, Protocol, TypedDict
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.base import BaseMessage
from reactivex.disposable import Disposable
from typing_extensions import NotRequired

from dimos.agents.nx_trace import trace
from dimos.agents.skills.nx_context_commands import is_progress_query
from dimos.core.core import rpc
from dimos.core.module import ModuleConfig
from dimos.core.stream import In, Out
from dimos.msgs.sensor_msgs import Image
from dimos.spec.utils import Spec
from dimos.web.websocket_vis.nx_motion_gate import NXMotionGate, authorize_gate_token
from dimos.web.websocket_vis.posture_state import read_posture_state
from dimos.web.websocket_vis.websocket_vis_module import WebsocketVisModule

_logger = logging.getLogger(__name__)
_POSTURE_UDP_ADDRESS = ("127.0.0.1", 39101)
_POSTURE_ACTION_INTERVAL_SEC = 2.0


class Position(TypedDict):
    x: float
    y: float
    z: float


class MemoryRecord(TypedDict):
    id: str
    timestamp: float
    coordinate_frame: str
    position: Position
    thumbnail: str | None
    similarity: float | None
    label: str | None


class MemoryLocation(TypedDict):
    id: str
    name: str
    position: Position
    coordinate_frame: str
    timestamp: float


class MemorySnapshot(TypedDict):
    stats: dict[str, int]
    records: list[MemoryRecord]
    locations: list[MemoryLocation]


class SpatialVisualizationSpec(Spec, Protocol):
    def get_visualization_snapshot(self) -> MemorySnapshot: ...

    def search_visualization(self, query: str) -> list[MemoryRecord]: ...


class ContextTurnAgentSpec(Spec, Protocol):
    def submit_context_turn(self, text: str, owner: str, sid: str) -> bool: ...


def _context_enabled(module: Any) -> bool:
    return bool(getattr(getattr(module, "config", None), "context_memory_enabled", False))


def _context_owner(sid: str, auth: Any) -> str:
    token = auth.get("agentContext") if isinstance(auth, dict) else None
    if isinstance(token, str) and re.fullmatch(r"[0-9a-f]{64}", token):
        scope = f"browser:{token}"
    else:
        scope = f"socket:{sid}"
    return hashlib.sha256(scope.encode()).hexdigest()


def _chat_room(owner: str) -> str:
    return f"agent-context:{owner}"


def _progress_text(snapshot: dict[str, Any] | None) -> str:
    if not snapshot or not snapshot.get("phase"):
        return "暂时无法读取导航进度，请查看导航任务面板。"
    phase = snapshot["phase"]
    if phase == "idle":
        return "当前会话没有导航任务。"
    label = {
        "navigating": "导航中", "observing": "观察中", "assessing": "核验中",
        "recovering": "重新规划中", "completed": "已完成", "failed": "失败", "cancelled": "已取消",
    }.get(phase, "状态待确认")
    parts = [f"目标「{snapshot.get('goal') or '未指定'}」，{label}。"]
    total, completed = snapshot.get("patrol_total"), snapshot.get("patrol_completed")
    if type(total) is int and type(completed) is int and total > 0 and 0 <= completed <= total:
        parts.append(f"巡检报告 {completed}/{total} 份。")
        if snapshot.get("patrol_return_home") and completed == total:
            if phase == "completed":
                parts.append("已返程。")
            elif phase in ("failed", "cancelled"):
                parts.append("返程未完成。")
            else:
                parts.append("正在返程。")
    elif places := snapshot.get("patrol_places"):
        completed = len(places) if phase == "completed" else snapshot.get("patrol_index", 0)
        parts.append(f"本轮已完成 {completed}/{len(places)} 个路点。")
    if snapshot.get("max_steps") and "steps" in snapshot:
        parts.append(f"已用导航段数 {snapshot['steps']}/{snapshot['max_steps']}。")
    result = snapshot.get("last_result")
    if isinstance(result, dict) and result.get("stop_confirmed") is False:
        parts.append("导航停止未获确认，请现场接管并检查运动状态。")
    if phase in ("completed", "failed", "cancelled"):
        if snapshot.get("observed"):
            parts.append("已确认目标。")
        if snapshot.get("arrived") and phase != "cancelled":
            parts.append("已确认到达。")
        if snapshot.get("save_requested"):
            parts.append("观察点已保存。" if snapshot.get("saved") else "未确认保存观察点。")
    return "".join(parts)


class ChatMessage(TypedDict):
    id: str
    role: Literal["human", "ai", "tool"]
    content: str
    tool_calls: list[dict[str, Any]]
    ts: float
    tool_call_id: NotRequired[str]
    name: NotRequired[str]


@dataclass
class AgentMemoryWebConfig(ModuleConfig):
    agent_model: str | None = None
    context_memory_enabled: bool = False


class NXAgentMemoryWebModule(WebsocketVisModule):
    """Add agent chat and bounded spatial-memory reads to the existing panel."""

    default_config = AgentMemoryWebConfig

    agent: In[BaseMessage]
    agent_idle: In[bool]
    color_image: In[Image]
    human_input: Out[str]

    _memory: SpatialVisualizationSpec

    def __init__(self, *args: Any, world_frame_id: str = "odom", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.world_frame_id = world_frame_id
        self._chat_messages: list[ChatMessage] = []
        self._chat_by_owner: OrderedDict[str, list[ChatMessage]] = OrderedDict()
        self._socket_owners: dict[str, str] = {}
        self._agent_idle: bool | None = None
        self._last_response_duration_seconds: float | None = None
        self._last_camera_emit = 0.0
        self._motion_gate = NXMotionGate()
        self._gate_lock = asyncio.Lock()
        self._last_posture_command_at = 0.0

    @rpc
    def start(self) -> None:
        super().start()
        self._disposables.add(Disposable(self.agent.subscribe(self._on_agent_message)))
        self._disposables.add(Disposable(self.agent_idle.subscribe(self._on_agent_idle)))
        self.tf.start()
        self._subscribe_camera()

    def _subscribe_camera(self) -> None:
        self._disposables.add(Disposable(self.color_image.subscribe(self._on_color_image)))

    def _on_color_image(self, image: Image) -> None:
        self._emit_camera_frame(
            lambda: image.to_base64(
                quality=70,
                max_width=int(os.environ.get("DIMOS_NX_WEB_CAMERA_WIDTH", "960")),
                max_height=int(os.environ.get("DIMOS_NX_WEB_CAMERA_HEIGHT", "540")),
            ),
            image.ts, image.frame_id, (image.width, image.height),
        )

    def _emit_camera_frame(self, encode: Callable[[], str], ts: float, frame_id: str = "", image_size: tuple[int, int] | None = None) -> None:
        now = time.monotonic()
        with self.state_lock:
            if now - self._last_camera_emit < float(os.environ.get("DIMOS_NX_WEB_CAMERA_INTERVAL", "0.2")):
                return
            self._last_camera_emit = now
        frame = {"src": f"data:image/jpeg;base64,{encode()}", "ts": ts,
                 "navigation_overlay": self._navigation_overlay(ts, frame_id, image_size)}
        with self.state_lock:
            self.vis_state["camera_frame"] = frame
        self._emit("camera_frame", frame)

    def _navigation_overlay(self, ts: float, frame_id: str, image_size: tuple[int, int] | None) -> dict:
        from dimos.web.websocket_vis.navigation_overlay import navigation_overlay

        return navigation_overlay(self.vis_state.get("path"), ts, frame_id, image_size, self.tf, self.world_frame_id)

    def _on_agent_idle(self, idle: bool) -> None:
        with self.state_lock:
            self._agent_idle = bool(idle)
            if idle:
                self._last_response_duration_seconds = recent_response_duration_seconds(
                    self._chat_messages
                )
        self._emit("agent_idle", bool(idle))

    def _on_agent_message(self, message: BaseMessage) -> None:
        if _context_enabled(self):
            owner = message.additional_kwargs.get("dimos_context_owner")
            sid = message.additional_kwargs.get("dimos_context_sid")
            if not isinstance(owner, str) or not re.fullmatch(r"[0-9a-f]{64}", owner) or not sid:
                return
            item = serialize_chat_message(message)
            with self.state_lock:
                messages = self._chat_by_owner.setdefault(owner, [])
                messages.append(item)
                del messages[:-200]
                self._chat_by_owner.move_to_end(owner)
                if len(self._chat_by_owner) > 32:
                    self._chat_by_owner.popitem(last=False)
            self._emit_context_message(owner, item)
        else:
            item = serialize_chat_message(message)
            with self.state_lock:
                self._chat_messages.append(item)
                del self._chat_messages[:-200]
            self._emit("agent_message", item)

    def _emit_context_message(self, owner: str, item: ChatMessage) -> None:
        if self.sio and self._broadcast_loop and not self._broadcast_loop.is_closed():
            asyncio.run_coroutine_threadsafe(
                self.sio.emit("agent_message", item, room=_chat_room(owner)), self._broadcast_loop
            )

    def _owner_for_sid(self, sid: str) -> str | None:
        with self.state_lock:
            return self._socket_owners.get(sid)

    def _create_server(self) -> None:
        super()._create_server()
        assert self.sio is not None
        # The NX chat endpoint is same-origin only; the base visualizer keeps
        # its existing CORS behavior for other blueprints.
        self.sio.eio.cors_allowed_origins = None
        connect_handler = self.sio.handlers["/"]["connect"]

        async def connect(sid: str, environ: dict[str, Any], auth: Any = None) -> Any:
            if _context_enabled(self):
                owner = _context_owner(sid, auth)
                with self.state_lock:
                    self._socket_owners[sid] = owner
                assert self.sio is not None
                await self.sio.enter_room(sid, _chat_room(owner))
                with self.state_lock:
                    details = self._connection_state()
                    messages = list(self._chat_by_owner.get(owner, ()))
                    details["agent_messages"] = messages
                    details["agent_response_duration_seconds"] = recent_response_duration_seconds(messages)
                return await connect_handler(sid, environ, client_state=details)
            with self.state_lock:
                self.vis_state.update(self._connection_state())
            return await connect_handler(sid, environ)

        async def disconnect(sid: str, _reason: Any = None) -> None:
            with self.state_lock:
                self._socket_owners.pop(sid, None)

        self.sio.handlers["/"]["connect"] = connect
        self.sio.on("disconnect", disconnect)
        self.sio.on("agent_send", self._dispatch_agent_send)
        self.sio.on("navigation_snapshot", self._on_navigation_snapshot)
        self.sio.on("memory_snapshot", self._on_memory_snapshot)
        self.sio.on("memory_search", self._on_memory_search)
        self.sio.on("gate_status", self._on_gate_status)
        self.sio.on("gate_set", self._on_gate_set)
        self.sio.on("posture_status", self._on_posture_status)
        self.sio.on("posture_set", self._on_posture_set)

    def _connection_state(self) -> dict[str, Any]:
        return {
            "navigation_task_supported": getattr(type(self), "read_navigation_snapshot", NXAgentMemoryWebModule.read_navigation_snapshot) is not NXAgentMemoryWebModule.read_navigation_snapshot,
            "agent_available": self._agent_available(),
            "agent_idle": self._agent_idle,
            "agent_messages": [] if _context_enabled(self) else list(self._chat_messages),
            "agent_model": getattr(getattr(self, "config", None), "agent_model", None),
            "agent_response_duration_seconds": getattr(
                self, "_last_response_duration_seconds", None
            ),
            "memory_available": getattr(self, "_memory", None) is not None,
        }

    def _agent_available(self) -> bool:
        if _context_enabled(self):
            return self.agent.transport is not None and getattr(self, "_context_agent", None) is not None
        return self.agent.transport is not None and self.human_input.transport is not None

    async def _dispatch_agent_send(self, sid: str, payload: Any) -> dict[str, Any]:
        # Read the same owner-scoped snapshot as the panel, outside the cancellation
        # lock. A progress question must never advance the Agent's input generation.
        text = payload.get("text") if isinstance(payload, dict) else None
        if not (_context_enabled(self) and isinstance(text, str)
                and len(text) <= 4000 and is_progress_query(text)):
            return await self._on_agent_send(sid, payload)
        owner = self._owner_for_sid(sid)
        if not owner:
            return {"ok": False, "error": "agent session is not connected"}
        snapshot = await self._on_navigation_snapshot(sid)
        if self._owner_for_sid(sid) != owner:
            return {"ok": False, "error": "agent session changed"}
        route = {"dimos_context_owner": owner, "dimos_context_sid": sid}
        self._on_agent_message(HumanMessage(content=text, additional_kwargs=route))
        reply = _progress_text(snapshot["data"])
        trace("progress", owner, text=text, reply=reply, task_id=(snapshot["data"] or {}).get("task_id"))
        self._on_agent_message(AIMessage(content=reply, additional_kwargs=route))
        return {"ok": True}

    async def _on_agent_send(self, _sid: str, payload: Any) -> dict[str, Any]:
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str) or not text.strip():
            return {"ok": False, "error": "text must be a non-empty string"}
        if len(text) > 4000:
            return {"ok": False, "error": "text must be at most 4000 characters"}
        private = _context_enabled(self)
        owner = self._owner_for_sid(_sid) if private else None
        if private and owner is None:
            return {"ok": False, "error": "agent session is not connected"}
        with self.state_lock:
            if not self._agent_available():
                trace("web_rejected", owner or "", reason="transport_unbound", text=text)
                return {"ok": False, "error": "agent transport is not bound"}
            if self._agent_idle is not True:
                trace("web_rejected", owner or "", reason="agent_busy", text=text)
                return {"ok": False, "error": "agent is not idle"}
            self._agent_idle = False
        self._emit("agent_idle", False)
        try:
            if owner is not None:
                context_agent: ContextTurnAgentSpec = getattr(self, "_context_agent")
                submitted = await asyncio.to_thread(context_agent.submit_context_turn, text, owner, _sid)
                if not submitted:
                    raise RuntimeError("agent did not accept the turn")
            else:
                self.human_input.publish(text)
        except Exception as exc:
            trace("web_rejected", owner or "", reason=type(exc).__name__, text=text)
            with self.state_lock:
                self._agent_idle = True
            self._emit("agent_idle", True)
            error = "agent could not accept the turn" if owner is not None else f"agent input publish failed: {exc}"
            return {"ok": False, "error": error}
        return {"ok": True}

    def read_navigation_snapshot(self) -> dict[str, Any] | None:
        """Return the navigation task snapshot when a navigator is connected."""
        return None

    def read_private_navigation_snapshot(self, owner: str) -> dict[str, Any] | None:
        return None

    async def _on_navigation_snapshot(self, _sid: str, _payload: Any = None) -> dict[str, Any]:
        try:
            if _context_enabled(self):
                owner = self._owner_for_sid(_sid)
                snapshot = await asyncio.to_thread(self.read_private_navigation_snapshot, owner) if owner else None
            else:
                snapshot = await asyncio.to_thread(self.read_navigation_snapshot)
        except Exception:
            snapshot = None
        return {"ok": True, "data": snapshot}

    async def _on_memory_snapshot(self, _sid: str, _payload: Any = None) -> dict[str, Any]:
        return await self._memory_call(lambda: self._memory.get_visualization_snapshot())

    async def _on_memory_search(self, _sid: str, payload: Any) -> dict[str, Any]:
        query = payload.get("query") if isinstance(payload, dict) else None
        if not isinstance(query, str) or not query.strip():
            return {"ok": False, "error": "query must be a non-empty string"}
        if len(query) > 512:
            return {"ok": False, "error": "query must be at most 512 characters"}
        return await self._memory_call(lambda: self._memory.search_visualization(query.strip()))

    async def _on_gate_status(self, _sid: str, _payload: Any = None) -> dict[str, Any]:
        async with self._gate_lock:
            return await asyncio.to_thread(self._motion_gate.status)

    async def _on_gate_set(self, _sid: str, payload: Any) -> dict[str, Any]:
        enabled = payload.get("enabled") if isinstance(payload, dict) else None
        token = payload.get("token") if isinstance(payload, dict) else None
        if not isinstance(enabled, bool):
            _logger.info(
                "NX motion gate set rejected: sid=%s enabled=invalid "
                "relay=None gateway=None error=%s",
                _sid,
                "enabled must be a boolean",
            )
            return {
                "ok": False,
                "relay": None,
                "gateway": None,
                "error": "enabled must be a boolean",
            }
        if not authorize_gate_token(token):
            _logger.info(
                "NX motion gate set rejected: sid=%s enabled=%s "
                "relay=None gateway=None error=%s",
                _sid,
                enabled,
                "gate authorization failed",
            )
            return {
                "ok": False,
                "relay": None,
                "gateway": None,
                "error": "gate authorization failed",
            }
        async with self._gate_lock:
            return await asyncio.to_thread(self._motion_gate.set, enabled, _sid)

    async def _on_posture_status(
        self, _sid: str, _payload: Any = None
    ) -> dict[str, Any]:
        return await asyncio.to_thread(read_posture_state)

    async def _on_posture_set(self, _sid: str, payload: Any) -> dict[str, Any]:
        action = payload.get("action") if isinstance(payload, dict) else None
        token = payload.get("token") if isinstance(payload, dict) else None
        if action not in ("stand", "sit"):
            return {
                "ok": False,
                "state": "unknown",
                "error": "action must be 'stand' or 'sit'",
            }
        if not authorize_gate_token(token):
            return {"ok": False, "state": "unknown", "error": "gate authorization failed"}

        async with self._gate_lock:
            gates = await asyncio.to_thread(self._motion_gate.status)
            if not gates.get("ok"):
                return {
                    "ok": False,
                    "state": "unknown",
                    "error": gates.get("error") or "motion gate status is unavailable",
                }
            if gates.get("relay") is not True or gates.get("gateway") is not True:
                return {
                    "ok": False,
                    "state": "unknown",
                    "error": "both motion gates must be enabled; action was not submitted",
                }

            now = time.monotonic()
            if now - self._last_posture_command_at < _POSTURE_ACTION_INTERVAL_SEC:
                return {
                    "ok": False,
                    "state": "unknown",
                    "error": "posture command rate limited; action was not submitted",
                }
            try:
                submitted = await asyncio.to_thread(_send_posture_request, action)
            except OSError as exc:
                return {
                    "ok": False,
                    "state": "unknown",
                    "error": f"local gateway submission failed: {type(exc).__name__}",
                }
            if not submitted:
                return {
                    "ok": False,
                    "state": "unknown",
                    "error": "local gateway submission failed; action was not confirmed",
                }
            self._last_posture_command_at = now
            return {
                "ok": True,
                "state": "unknown",
                "error": "submitted to the local gateway; execution and actual posture are unconfirmed",
            }

    async def _memory_call(self, call: Callable[[], Any]) -> dict[str, Any]:
        memory = getattr(self, "_memory", None)
        if memory is None:
            return {"ok": False, "error": "spatial memory is not bound"}
        try:
            return {"ok": True, "data": await asyncio.to_thread(call)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def _send_posture_request(action: str) -> bool:
    payload = json.dumps({"action": action}, separators=(",", ":")).encode()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
        return client.sendto(payload, _POSTURE_UDP_ADDRESS) == len(payload)


def _text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts = [
        str(part["text"])
        for part in content
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ]
    return "\n".join(parts)


def serialize_chat_message(message: BaseMessage) -> ChatMessage:
    role = {"human": "human", "ai": "ai", "tool": "tool"}.get(message.type, "tool")
    item: ChatMessage = {
        "id": str(message.id or uuid.uuid4()),
        "role": role,
        "content": _text_content(message.content),
        "tool_calls": [
            {
                "id": str(call.get("id") or ""),
                "name": str(call.get("name") or ""),
                "args": call.get("args", {}),
            }
            for call in getattr(message, "tool_calls", [])
        ],
        "ts": time.time(),
    }
    tool_call_id = getattr(message, "tool_call_id", None)
    name = getattr(message, "name", None)
    if tool_call_id:
        item["tool_call_id"] = str(tool_call_id)
    if name:
        item["name"] = str(name)
    return item


def recent_response_duration_seconds(messages: list[ChatMessage]) -> float | None:
    """Return the latest completed human-to-text-AI round duration, if present."""
    final_ai_indices = [
        index
        for index, message in enumerate(messages)
        if message["role"] == "ai"
        and not message["tool_calls"]
        and message["content"].strip()
    ]
    if not final_ai_indices:
        return None

    final_index = final_ai_indices[-1]
    final = messages[final_index]
    previous_final_index = final_ai_indices[-2] if len(final_ai_indices) > 1 else -1
    human_messages = [
        message
        for message in messages[previous_final_index + 1 : final_index]
        if message["role"] == "human"
        and not message["content"].startswith("This is the artefact for the '")
    ]
    if not human_messages:
        return None

    last_human = human_messages[-1]
    return max(0.0, final["ts"] - last_human["ts"])


__all__ = [
    "AgentMemoryWebConfig",
    "ChatMessage",
    "ContextTurnAgentSpec",
    "MemoryRecord",
    "MemorySnapshot",
    "NXAgentMemoryWebModule",
    "SpatialVisualizationSpec",
    "recent_response_duration_seconds",
    "serialize_chat_message",
]
