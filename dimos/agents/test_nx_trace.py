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
from dimos.agents.nx_trace_report import report


@pytest.fixture(autouse=True)
def _close_trace(request: pytest.FixtureRequest) -> None:
    request.addfinalizer(nx_trace.close_writer)


def test_writer_drains_and_restarts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(nx_trace, "_directory", lambda: tmp_path)
    monkeypatch.setenv("DIMOS_NX_TRACE_RUN", "123")
    for event in ("visual_rejected", "visual_depth_refresh"):
        nx_trace.trace(event)
        nx_trace.close_writer()
        assert nx_trace._writer is None
    lines = (tmp_path / "123.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["event"] for line in lines] == ["visual_rejected", "visual_depth_refresh"]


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


def test_report_separates_dialogue_and_task_evidence() -> None:
    rows = [
        {"ts": 8, "event": "turn_end", "status": "answered"},
        {"ts": 1, "event": "queued", "text": "PRIVATE REQUEST"},
        {"ts": 3, "event": "tool_start", "name": "finish_navigation_task"},
        {"ts": 2, "event": "tool_start", "name": "start_navigation_task"},
        {"ts": 4, "event": "segment_end", "task_id": "t", "result": {"status": "partial"}},
        {
            "ts": 5,
            "event": "visual_rejected",
            "task_id": "t",
            "attempt": {"reason": "no_target_surface"},
        },
        {"ts": 5.5, "event": "visual_depth_refresh", "task_id": "t"},
        {"ts": 6, "event": "memory_write", "task_id": "t", "confirmed": True},
        {
            "ts": 7,
            "event": "task_end",
            "task_id": "t",
            "goal": "扫把",
            "phase": "failed",
            "arrived": True,
            "observed": True,
            "save_requested": True,
            "saved": False,
            "result": {"terminal_reason": "同名地点"},
        },
    ]
    summary = report([json.dumps(dict(row, session="ab", turn=9)).encode() for row in rows])
    assert "PRIVATE REQUEST" not in summary
    assert "start_navigation_task → finish_navigation_task" in summary
    assert "对话 answered" in summary and "目标 扫把  failed" in summary
    assert "到达 是" in summary and "观察点保存 否" in summary and "同名地点" in summary
    assert "partial 1" in summary and "no_target_surface \u00d7 1" in summary
    assert "visual_depth_refresh × 1" in summary


def test_report_separates_previews_from_verified_arrivals() -> None:
    events = [
        {"event": "search_view_check", "status": "not_visible"},
        {"event": "search_scan", "status": "confirmed", "valid": False},
        {"event": "search_scan", "status": "unavailable", "valid": True},
        {"event": "search_scan", "status": "confirmed", "valid": True},
        {"event": "search_pause"},
    ]
    summary = report([json.dumps(dict(row, ts=i+1, session="ab", turn=4, task_id="t")).encode()
                      for i, row in enumerate(events)])
    assert "出发前复核 1  途中抽帧 3  有效命中 1" in summary
    assert "已丢弃 1  服务不可用 1  请求停看获回执 1" in summary
    assert "目标确认 未知  到达 未知" in summary


def test_report_shows_final_patrol_target_without_claiming_return() -> None:
    rows = [
        {"ts": 1, "event": "task_start", "goal": "甲"},
        {"ts": 2, "event": "task_end", "goal": "家", "phase": "cancelled",
         "patrol_total": 2, "patrol_completed": 2, "patrol_return_home": True},
    ]
    summary = report([json.dumps(dict(row, session="ab", turn=4, task_id="t")).encode() for row in rows])
    assert "目标 甲 → 结束时目标 家" in summary and "巡检报告 2/2" in summary
    assert "返程未确认" in summary and "已返程" not in summary


def test_report_handles_legacy_missing_and_interleaved_evidence() -> None:
    lines = [
        b'{"ts":1,"session":"a","turn":2,"task_id":"old","event":"task_end","phase":"completed"}',
        b'{"ts":3,"session":"b","turn":2,"task_id":"new","event":"task_start"}',
        b'{"ts":2,"session":"a","turn":1,"event":"search_correction"}',
        b'{"ts":4,"session":"b","event":"web_rejected","reason":"agent_busy"}',
        b'{"ts":',
    ]
    summary = report(lines, session="a", turn=2)
    assert "任务 old" in summary and "观察点保存 未知" in summary
    assert "new" not in summary and "search_correction" not in summary
    assert "跳过 1 行" in summary
    latest = report(lines, last=1)
    assert "未见结束记录" in latest and "agent_busy" in latest and "old" not in latest
    assert "未找到匹配" in report(lines, session="unknown")


def test_report_identifies_drawer_failures_without_counting_them_as_completion():
    rows = [
        dict(event="visual_rejected", attempt=dict(reason="no_target_surface", retry_hint=[.5, .4],
             depth_support=dict(scan_nonplanar=1, scan_panel_residual_mm=63))),
        dict(event="visual_rejected", attempt=dict(reason="observation_pose_not_free",
             view_checks=dict(sight_near_target=10, sight_last_distance_mm=200))),
        dict(event="progress_timeout", stalled=True),
        dict(event="search_stopped_view", status="unavailable", error_kind="timeout"),
        dict(event="drawer_inspection", station="D", view="侧面"),
    ]
    summary = report([json.dumps(dict(row, ts=i+1, session="ab", turn=8, task_id="t")).encode()
                      for i, row in enumerate(rows)])
    for detail in ("63 mm", "200 mm", "建议重新选点", "机身无明显响应", "timeout", "柜体站位 D·侧面"):
        assert detail in summary
    assert "已返回" not in summary
