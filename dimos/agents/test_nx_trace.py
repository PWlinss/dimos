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
from pathlib import Path

import pytest

from dimos.agents import nx_trace


def test_private_trace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(nx_trace, "_directory", lambda: tmp_path)
    for run in ("", "../bad"):
        monkeypatch.setenv("DIMOS_NX_TRACE_RUN", run)
        nx_trace.trace("ignored")
    nx_trace._QUEUE.join()
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("DIMOS_NX_TRACE_RUN", "20261216-123456-111")
    owner = "a" * 64
    nx_trace.trace(
        "tool",
        owner,
        4,
        args={"password": "dontlog", "image": "dontlog"},
        text="Authorization: Bearer dontlog",
        result="找扫把",
        sid="dontlog",
    )
    nx_trace.trace("reply", owner, 4, text="图" * 5000)
    nx_trace._QUEUE.join()
    raw = next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8")
    assert "dontlog" not in raw and owner not in raw and "找扫把" in raw
    first, second = map(json.loads, raw.splitlines())
    assert first["session"] == second["session"] and first["turn"] == 4
    assert second["text"].endswith("[truncated]")


def test_trace_recovers_after_write_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DIMOS_NX_TRACE_RUN", "123")
    monkeypatch.setattr(nx_trace, "_warned", False)
    blocked = tmp_path / "blocked"
    blocked.touch()
    monkeypatch.setattr(nx_trace, "_directory", lambda: blocked)
    nx_trace.trace("failed_write")
    nx_trace._QUEUE.join()
    assert nx_trace._warned
    monkeypatch.setattr(nx_trace, "_directory", lambda: tmp_path)
    nx_trace.trace("recovered")
    nx_trace._QUEUE.join()
    assert "recovered" in (tmp_path / "123.jsonl").read_text(encoding="utf-8")
