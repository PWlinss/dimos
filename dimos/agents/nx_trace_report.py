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

"""Read a single NX Agent JSONL run without starting DimOS or contacting the robot."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

# ruff: noqa: RUF001

Row = dict[str, Any]


def _label(value: Any) -> str:
    if not isinstance(value, str):
        return "-"
    return "".join(char for char in value[:160] if char.isprintable()).strip() or "-"


def _flag(value: Any) -> str:
    return "是" if value is True else "否" if value is False else "未知"


def _describe(rows: list[Row]) -> list[str]:
    rows.sort(key=lambda row: row["ts"])
    info = rows[0]
    tools = [_label(row.get("name")) for row in rows if row["event"] == "tool_start"]
    end = next((row for row in reversed(rows) if row["event"] == "turn_end"), {})
    lines = [
        f"会话 {info['session']}  轮次 {info['turn']}  对话 {_label(end.get('status'))}",
        "  工具 " + (" → ".join(tools) or "无调用记录"),
    ]
    hints: Counter[str] = Counter()
    tasks: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        event = row["event"]
        if event == "visual_rejected" and isinstance(row.get("attempt"), dict):
            attempt = row["attempt"]
            hints[_label(attempt.get("reason"))] += 1
            depth, checks = attempt.get("depth_support"), attempt.get("view_checks")
            if isinstance(depth, dict):
                for key in ("scan_nonplanar", "scan_map_disagreement", "scan_foreground",
                            "scan_floor_click", "map_floor_click", "nearer_points"):
                    if depth.get(key):
                        hints[key] += 1
                if type(depth.get("scan_panel_residual_mm")) is int:
                    hints[f"拟合残差 {depth['scan_panel_residual_mm']} mm"] += 1
            if isinstance(checks, dict):
                if checks.get("start_blocked"):
                    hints["起点净空不足"] += 1
                if checks.get("sight_near_target") and type(checks.get("sight_last_distance_mm")) is int:
                    hints[f"末条阻塞距目标 {checks['sight_last_distance_mm']} mm"] += 1
            if isinstance(attempt.get("retry_hint"), list):
                hints["建议重新选点"] += 1
        if event == "progress_timeout":
            hints["无进展（机身无明显响应）" if row.get("stalled") else "无进展"] += 1
        if event == "search_stopped_view" and row.get("status") == "unavailable":
            hints[f"静止视觉不可用({_label(row.get('error_kind'))})"] += 1
        if event == "drawer_inspection":
            hints[f"柜体站位 {_label(row.get('station'))}·{_label(row.get('view'))}"] += 1
        if event in {"tool_error", "feedback_error", "agent_error", "search_cleanup_error"}:
            hints[f"{event}({_label(row.get('error_type'))})"] += 1
        if event in {"search_correction", "stop_request", "visual_depth_refresh", "visual_viewpoint"}:
            hints[event] += 1
        if isinstance(row.get("task_id"), str):
            tasks[row["task_id"]].append(row)
    if not tasks:
        lines.append("  无导航任务记录")
    for task_id, records in tasks.items():
        last = next((r for r in reversed(records) if r["event"] == "task_end"), {})
        result = last.get("result") if isinstance(last.get("result"), dict) else {}
        goal = next((_label(r["goal"]) for r in records if r.get("goal")), "-")
        final_goal = _label(last.get("goal"))
        if final_goal not in ("-", goal):
            goal = f"{goal} → 结束时目标 {final_goal}"
        segments = [r for r in records if r["event"] == "segment_end"]
        partials = sum(
            isinstance(r.get("result"), dict) and r["result"].get("status") == "partial"
            for r in segments
        )
        phase = _label(last.get("phase")) if last else "未见结束记录"
        lines.append(f"  任务 {_label(task_id)}  目标 {goal}  {phase}")
        total, completed = last.get("patrol_total"), last.get("patrol_completed")
        if type(total) is int and type(completed) is int and total > 0 and 0 <= completed <= total:
            progress = f"  巡检报告 {completed}/{total} 份"
            if last.get("patrol_return_home") is True and completed == total:
                progress += "  已返程" if phase == "completed" else "  返程未确认"
            lines.append(progress)
        lines.append(f"  分段回执 {len(segments)}  其中 partial {partials}")
        checks = [r for r in records if r["event"] == "search_view_check"]
        scans = [r for r in records if r["event"] == "search_scan"]
        pauses = sum(r["event"] == "search_pause" for r in records)
        if checks or scans or pauses:
            hits = sum(r.get("valid") is True and r.get("status") == "confirmed" for r in scans)
            discarded = sum(r.get("valid") is not True for r in scans)
            errors = sum(r.get("status") == "unavailable" for r in scans)
            lines.append(
                f"  出发前复核 {len(checks)}  途中抽帧 {len(scans)}  有效命中 {hits}"
                f"  已丢弃 {discarded}  服务不可用 {errors}  请求停看获回执 {pauses}"
            )
        lines.append(
            f"  目标确认 {_flag(last.get('observed'))}  到达 {_flag(last.get('arrived'))}"
            f"  观察点保存 {_flag(last.get('saved', result.get('saved')))}"
        )
        if last.get("save_requested") and last.get("saved") is not True:
            lines.append("  已请求保存，未获成功回执")
        if result.get("stop_confirmed") is False:
            lines.append("  未获停止确认，请现场核对")
        if last.get("phase") in ("failed", "cancelled"):
            lines.append(
                "  结束原因 " + _label(result.get("terminal_reason") or result.get("reason"))
            )
        if any(r["event"] == "memory_write" and r.get("confirmed") is False for r in records):
            lines.append("  场景任务记录未确认写入")
    if hints:
        lines.append("  诊断 " + "，".join(f"{key} × {count}" for key, count in hints.items()))
    return lines


def report(
    source: Iterable[bytes], *, last: int = 10, session: str | None = None, turn: int | None = None
) -> str:
    """Separate task evidence from conversation completion, even on legacy or partial logs."""
    groups: dict[tuple[str, int], list[Row]] = defaultdict(list)
    rejected: Counter[str] = Counter()
    invalid = 0
    for line in source:
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            invalid += 1
            continue
        if not isinstance(row, dict) or not isinstance(row.get("event"), str):
            invalid += 1
            continue
        owner = _label(row.get("session"))
        if session is not None and owner != session:
            continue
        number = row.get("turn")
        if row["event"] == "web_rejected" and turn is None:
            rejected[_label(row.get("reason"))] += 1
        if type(number) is not int or (turn is not None and number != turn):
            continue
        ts = row.get("ts")
        if type(ts) not in (float, int) or not 0 <= ts < 1e12 or not math.isfinite(ts):
            invalid += 1
            continue
        row["session"] = owner
        groups[owner, number].append(row)
    ordered = sorted(groups.values(), key=lambda group: max(row["ts"] for row in group))
    lines = [line for group in ordered[-last:] for line in _describe(group)]
    if not lines:
        lines.append("未找到匹配的对话轮次")
    if rejected:
        lines.append(
            "该文件网页拒绝记录合计 " + "，".join(f"{k} × {v}" for k, v in rejected.items())
        )
    if invalid:
        lines.append(f"跳过 {invalid} 行不完整或无效记录")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Path printed by the NX launcher")
    parser.add_argument("--last", type=int, default=10)
    parser.add_argument("--session", help="Exact session hash from the trace")
    parser.add_argument("--turn", type=int)
    args = parser.parse_args()
    if args.last < 1:
        parser.error("--last must be positive")
    try:
        with args.log.open("rb") as stream:
            print(report(stream, last=args.last, session=args.session, turn=args.turn))
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
