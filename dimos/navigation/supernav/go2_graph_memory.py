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

"""SuperNav 1.5 e44992ce Go2 node schema. NX extraction 2026-12-29.
Retains validation only. Single-camera persistence lives in nx_semantic_memory.
See NOTICE, PRL and LICENSE in this directory.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def _validated_node(value: Any, *, require_complete: bool) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("node must be an object")
    node = deepcopy(value)
    node_id = _require_id(node.get("id"), "node.id")
    kind = str(node.get("kind") or "")
    if kind not in {"area", "door"}:
        raise ValueError(f"node {node_id} has invalid kind: {kind!r}")
    if require_complete:
        _require_text(node.get("name"), "node.name")
        _require_text(node.get("description"), "node.description")
    node["id"] = node_id
    node["kind"] = kind
    node["name"] = _require_text(node.get("name"), "node.name")
    node["description"] = _require_text(node.get("description"), "node.description")
    if "adjacents" in node or "paths" in node:
        raise ValueError("node-only graph memory does not accept adjacency or path fields")
    node["records"] = _string_list(node.get("records", []), "records")
    node["pano_images"] = _string_mapping(node.get("pano_images", {}), "pano_images")
    node["slam_pose"] = _validated_slam_pose(node.get("slam_pose"))
    node["navigation_goal"] = _validated_navigation_goal(node.get("navigation_goal"))
    if kind == "area":
        node["waypoints"] = _string_mapping(node.get("waypoints", {}), "waypoints")
    elif "waypoints" in node:
        raise ValueError("door nodes must not have waypoints")
    return node


def _validated_slam_pose(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("slam_pose must be an object or null")
    expected = {"sequence", "x", "y", "yaw_rad"}
    if not expected <= set(value) or set(value) - expected - {"frame_id"}:
        raise ValueError("slam_pose must contain sequence, x, y, yaw_rad, and optional frame_id")
    sequence = value["sequence"]
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 0:
        raise ValueError("slam_pose.sequence must be a non-negative integer")
    result: dict[str, Any] = {"sequence": sequence}
    for field in ("x", "y", "yaw_rad"):
        raw = value[field]
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            raise ValueError(f"slam_pose.{field} must be numeric")
        result[field] = float(raw)
    if "frame_id" in value:
        if not isinstance(value["frame_id"], str) or not value["frame_id"].strip():
            raise ValueError("slam_pose.frame_id must be a nonempty string")
        result["frame_id"] = value["frame_id"]
    return result


def _validated_navigation_goal(value: Any) -> list[float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("navigation_goal must be an array of three numbers or null")
    result: list[float] = []
    for index, raw in enumerate(value):
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            raise ValueError(f"navigation_goal[{index}] must be numeric")
        result.append(float(raw))
    return result


def _require_id(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} must be a non-empty string")
    return text


def _require_text(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} must be a non-empty string")
    return text


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return [str(item) for item in value]


def _string_mapping(value: Any, label: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return {str(key): str(item) for key, item in value.items()}
