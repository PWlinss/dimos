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

"""Bounded task facts coordinated by SpatialMemory's existing lock."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
import uuid

TASK_EVENT_FILENAME = "task_events.json"
_OWNER = re.compile(r"[0-9a-f]{64}")
_MAX_EVENTS = 128
_MAX_OWNER_EVENTS = 32
_MAX_EVENT_BYTES = 16_384
_MAX_RECORD_BYTES = _MAX_EVENTS * (_MAX_EVENT_BYTES + 128)
_TEXT_FIELDS = {"kind": 64, "object": 256, "location": 256, "runtime_id": 128}


def valid_owner(owner: Any) -> bool:
    return isinstance(owner, str) and _OWNER.fullmatch(owner) is not None


def _text(value: Any, limit: int, *, shorten: bool = False) -> str:
    if not isinstance(value, str) or (len(value) > limit and not shorten):
        raise ValueError("invalid event text")
    return value[:limit]


def _number(value: Any, *, minimum: float = -1e12) -> float:
    if type(value) not in (float, int) or not minimum <= value <= 1e12:
        raise ValueError("invalid event number")
    return float(value)


def _observation_pose(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("invalid observation pose")
    pose = {key: _number(value.get(key)) for key in ("x", "y", "z", "yaw")}
    return {
        **pose,
        "frame_id": _text(value.get("frame_id"), 64),
        "ts": _number(value.get("ts"), minimum=0),
    }


def _patrol(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("invalid patrol")
    patrol: dict[str, Any] = {}
    for key in ("places", "questions", "reports"):
        entries = value.get(key)
        if not isinstance(entries, list) or len(entries) > 16:
            raise ValueError("invalid patrol entries")
        patrol[key] = [_text(entry, 256 if key == "places" else 1200) for entry in entries]
    count = len(patrol["places"])
    index = value.get("index")
    if (
        not count
        or any(not place.strip() for place in patrol["places"])
        or len(patrol["questions"]) != count
        or type(index) is not int
        or not 0 <= index <= count
    ):
        raise ValueError("invalid patrol route or index")
    patrol.update(index=index, return_home=_text(value.get("return_home", ""), 256))
    return patrol


def _event(value: Any, recorded_at: float) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("invalid event")
    task_id = _text(value.get("task_id"), 128)
    phase = value.get("phase")
    if not task_id.strip() or phase not in ("completed", "failed", "cancelled"):
        raise ValueError("invalid task identifier or terminal phase")
    event = {"task_id": task_id, "phase": phase, "recorded_at": recorded_at}
    for key, limit in _TEXT_FIELDS.items():
        if value.get(key) is not None:
            event[key] = _text(value[key], limit)
    for key in ("evidence", "result"):
        if value.get(key) is not None:
            event[key] = _text(value[key], 1200, shorten=True)
    for key in ("observed", "arrived", "saved", "stationary_view"):
        if key in value:
            if type(value[key]) is not bool:
                raise ValueError("invalid task outcome")
            event[key] = value[key]
    if event.get("saved") and phase != "completed":
        raise ValueError("saving must be confirmed")
    if value.get("observed_at") is not None:
        event["observed_at"] = _number(value["observed_at"], minimum=0)
    if value.get("observation_pose") is not None:
        event["observation_pose"] = _observation_pose(value["observation_pose"])
    if value.get("patrol") is not None:
        event["patrol"] = _patrol(value["patrol"])
    if len(_encode(event)) > _MAX_EVENT_BYTES:
        raise ValueError("task event exceeds journal budget")
    return event


def _encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class TaskEventJournal:
    def __init__(self, filename: str = "") -> None:
        self.path = Path(filename).resolve() if filename else None
        scope = os.path.normcase(str(self.path)) if self.path else uuid.uuid4().hex
        self.scope = hashlib.sha256(scope.encode("utf-8")).hexdigest()
        self._entries: list[dict[str, Any]] = []

    def _read(self) -> list[dict[str, Any]]:
        if self.path is None:
            return self._entries
        try:
            with self.path.open("rb") as stream:
                raw = stream.read(_MAX_RECORD_BYTES + 1)
        except FileNotFoundError:
            return []
        if len(raw) > _MAX_RECORD_BYTES:
            raise ValueError("task event journal exceeds its budget")
        entries = json.loads(raw)
        if not isinstance(entries, list) or len(entries) > _MAX_EVENTS:
            raise ValueError("invalid task event journal")
        checked = []
        for entry in entries:
            if not isinstance(entry, dict) or not valid_owner(entry.get("owner")):
                raise ValueError("invalid task event owner")
            value = entry.get("event")
            if not isinstance(value, dict):
                raise TypeError("invalid stored event")
            date = _number(value.get("recorded_at"), minimum=0)
            checked.append({"owner": entry["owner"], "event": _event(value, date)})
        return checked

    @staticmethod
    def _write(path: Path, entries: list[dict[str, Any]]) -> None:
        fd, temporary = tempfile.mkstemp(prefix=".task-events-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(_encode(entries))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def record(self, owner: str, value: dict[str, Any]) -> bool:
        if not valid_owner(owner):
            return False
        event = _event(value, time.time())
        entries = self._read()
        owned = [entry for entry in entries if entry["owner"] == owner]
        if any(entry["event"]["task_id"] == event["task_id"] for entry in owned):
            return True
        if len(owned) >= _MAX_OWNER_EVENTS:
            entries.remove(owned[0])
        entries = [*entries, {"owner": owner, "event": event}][-_MAX_EVENTS:]
        if self.path is None:
            self._entries = entries
        else:
            self._write(self.path, entries)
        return True

    def recent(self, owner: str, limit: int) -> list[dict[str, Any]]:
        if not valid_owner(owner) or type(limit) is not int or limit < 1:
            return []
        records = [entry["event"] for entry in reversed(self._read()) if entry["owner"] == owner]
        # RPC callers cannot mutate the in-process journal, including in a local blueprint.
        return json.loads(_encode(records[: min(limit, _MAX_OWNER_EVENTS)]))

    def snapshot(self, path: Path) -> None:
        entries = self._read()
        if entries:
            self._write(path, entries)
