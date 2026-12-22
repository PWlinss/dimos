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

"""Private, bounded NX diagnostic log. Never put camera blocks or session tokens here."""

import hashlib
import json
import logging
import os
from pathlib import Path
from queue import Full, Queue
import re
from threading import Lock, Thread
import time
from typing import Any

_SECRET = re.compile(
    r"(?i)password|passwd|密码|口令|密钥|令牌|验证码|secret|token|authorization|cookie|api[_ -]?key"
    r"|agentcontext|bearer\s|data:image|base64|private.key|sk-[a-z0-9_-]{10,}"
)
_QUEUE: Queue[tuple[str, dict[str, Any]] | None] = Queue(maxsize=256)
_LOCK = Lock()
_writer: Thread | None = None
_warned = False


def _clean(value: Any, depth: int = 0) -> Any:
    if depth > 5:
        return "[omitted]"
    if isinstance(value, str):
        if _SECRET.search(value) or re.search(r"[a-zA-Z0-9+/=_-]{64,}", value):
            return "[redacted]"
        return value if len(value) <= 4096 else value[:4096] + "[truncated]"
    if isinstance(value, dict):
        return {
            key: "[redacted]" if _SECRET.search(key) else _clean(item, depth + 1)
            for key, item in list(value.items())[:32]
            if isinstance(key, str)
            and re.fullmatch(r"[\w.-]{1,63}", key)
            and key
            not in (
                "image",
                "image_url",
                "sid",
                "owner",
                "dimos_context_sid",
                "dimos_context_owner",
            )
        }
    if isinstance(value, (list, tuple)):
        return [_clean(item, depth + 1) for item in value[:16]]
    return value if isinstance(value, (float, int, bool, type(None))) else "[omitted]"


def _warn() -> None:
    global _warned
    if not _warned:
        _warned = True
        logging.getLogger(__name__).warning(
            "NX diagnostic events dropped; check trace space and permissions"
        )


def _directory() -> Path:
    return Path.home() / ".local/state/dimos/agent-traces"


def _write(run: str, data: dict[str, Any]) -> None:
    directory = _directory()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"{run}.jsonl"
    raw = (json.dumps(_clean(data), ensure_ascii=False, allow_nan=False) + "\n").encode()
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        if os.fstat(fd).st_size + len(raw) > 16 * 1024 * 1024 or len(raw) > 65536:
            _warn()
        elif os.write(fd, raw) != len(raw):
            _warn()
    finally:
        os.close(fd)


def _consume() -> None:
    while True:
        item = _QUEUE.get()
        try:
            if item is None:
                return
            _write(*item)
        except Exception:
            _warn()
        finally:
            _QUEUE.task_done()


def close_writer() -> None:
    """Drain the private run log at teardown. The next run can start a new writer."""
    global _writer
    with _LOCK:
        if _writer is not None and _writer.is_alive():
            _QUEUE.put(None, timeout=2)
            _writer.join(timeout=5)
            if _writer.is_alive():
                raise TimeoutError("NX trace writer did not drain")
        _writer = None


def trace(event: str, owner: str = "", generation: int | None = None, **fields: Any) -> None:
    """Correlate workers by run, pseudonymous session and input generation."""
    global _writer
    run = os.getenv("DIMOS_NX_TRACE_RUN", "")
    if not re.fullmatch(r"[0-9-]{1,48}", run):
        return
    try:
        session = hashlib.sha256(owner.encode()).hexdigest()[:16] if owner else None
        data = dict(ts=time.time(), event=event, session=session, turn=generation, **fields)
        with _LOCK:
            if _writer is None or not _writer.is_alive():
                _writer = Thread(target=_consume, daemon=True, name="nx-trace")
                _writer.start()
            _QUEUE.put_nowait((run, data))
    except (Full, RuntimeError, TypeError, ValueError, AttributeError):
        _warn()
