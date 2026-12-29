"""Scene-local, bounded SuperNav observation nodes for NX exploration."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any

from dimos.navigation.supernav.go2_graph_memory import _validated_node

FILENAME = "nx_area_views.json"
SECTORS = ("left", "center", "right")
MAX_VIEWS = 128


def parse_view(content: str) -> dict[str, list[str]]:
    """Keep short visual labels only, never free-form model responses or commands."""
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError("expected a view object")
    result = {}
    for side in SECTORS:
        words = value.get(side)
        if not isinstance(words, list):
            raise ValueError("missing sector")
        result[side] = list(dict.fromkeys(
            word.strip() for word in words if isinstance(word, str)
            and re.fullmatch(r"[\w -]{1,20}", word.strip()) and word.strip()
        ))[:5]
    return result


def _near(node: dict, pose: dict) -> bool:
    anchor = node["slam_pose"]
    return (anchor["frame_id"] == pose["frame_id"]
            and math.hypot(anchor["x"] - pose["x"], anchor["y"] - pose["y"]) < 0.6
            and math.cos(anchor["yaw_rad"] - pose["yaw"]) > math.cos(math.radians(18)))


class AreaMemory:
    """Single writer under the NX task lock. IDs denote views, never motion targets."""

    def __init__(self, directory: str | None = None):
        self.path = Path(directory) / FILENAME if directory else None
        self.nodes: list[dict[str, Any]] = []
        if self.path and self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for raw in data["nodes"][-MAX_VIEWS:]:
                node = _validated_node(raw, require_complete=True)
                pose = node["slam_pose"]
                if (not pose or not pose.get("frame_id")
                        or not all(math.isfinite(pose[k]) for k in ("x", "y", "yaw_rad"))
                        or not math.isfinite(node["time"])):
                    raise ValueError("invalid area anchor")
                node["sectors"] = parse_view(json.dumps(node["sectors"]))
                self.nodes.append(node)

    def recent(self, pose: dict) -> bool:
        return any(any(node["sectors"].values()) and 0 <= pose["ts"] - node["time"] < 45 and _near(node, pose)
                   for node in self.nodes)

    def record(self, pose: dict, sectors: dict[str, list[str]], *, verified: str = "") -> None:
        if not verified and not any(sectors.values()):
            return
        seq = self.nodes[-1]["slam_pose"]["sequence"] + 1 if self.nodes else 1
        labels = list(dict.fromkeys(word for side in SECTORS for word in sectors[side]))
        if verified:
            labels.append(verified)
        view = _validated_node({
            "id": f"view-{seq}", "kind": "area", "name": labels[0],
            "description": "、".join(labels), "records": labels, "sectors": sectors,
            "time": pose["ts"], "verified": verified,
            "slam_pose": {"sequence": seq, "x": pose["x"], "y": pose["y"],
                          "yaw_rad": pose["yaw"], "frame_id": pose["frame_id"]},
        }, require_complete=True)
        # A verified object can be anywhere in the frame. Preserve directional captions separately.
        retained = [n for n in self.nodes if n.get("verified", "") != verified or not _near(n, pose)]
        self.nodes = retained[-(MAX_VIEWS - 1):] + [view]
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(json.dumps({"nodes": self.nodes}, ensure_ascii=False, allow_nan=False),
                            encoding="utf-8")
            os.replace(temp, self.path)

    def lookup(self, term: str) -> list[dict]:
        return [
            {"id": n["id"], "time": n["time"], "observer": n["slam_pose"],
             "visible": n["sectors"], "verified": n.get("verified", "")} for n in reversed(self.nodes)
            if term.strip().casefold() in n["description"].casefold()
        ][:8]
