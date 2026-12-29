"""Rank existing NX frontiers using the SuperNav area kernel and directional evidence.

Ray selection adapted 2026-12-29 from SuperNav-1.5 e44992ce Go2
area_captioning.py (see supernav/NOTICE, LICENSE and PRL). We test the ray
to each actual frontier viewpoint, not all four GoPro panoramas.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from dimos.navigation.supernav.habitat_area_segmentation import (
    FREE, OCCUPIED, UNKNOWN, _class_code, _segment_free_areas,
)

# Fallback associations for the automatic pit mission without a reasoning turn.
_PIT_HINTS = ("围挡", "护栏", "土方", "挖掘机", "开挖", "施工", "边坡", "土堆", "excavator", "fence")


def _partition(grid: np.ndarray, resolution: float) -> tuple[np.ndarray, int, list[dict]]:
    # Bound the Python watershed cost independently of the planner grid size.
    stride = max(1, round(0.15 / resolution), math.ceil(math.sqrt(grid.size / 65536)))
    h, w = grid.shape
    blocks = np.pad(grid, ((0, -h % stride), (0, -w % stride)), constant_values=-1)
    blocks = blocks.reshape(blocks.shape[0] // stride, stride, blocks.shape[1] // stride, stride)
    classes = np.full(blocks.shape[::2], _class_code(UNKNOWN), dtype=np.uint8)
    classes[(blocks == 0).all(axis=(1, 3))] = _class_code(FREE)
    classes[(blocks >= 100).any(axis=(1, 3))] = _class_code(OCCUPIED)
    labels, geometry = _segment_free_areas(
        classes, max(6, round(0.6 / (resolution * stride)**2)), split_connected_free_space=True
    )
    return labels, stride, geometry


def _visible_sector(grid: np.ndarray, start: tuple[int, int], end: tuple[int, int],
                    bearing: float) -> str | None:
    if abs(bearing) > math.pi / 4:
        return None
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    # World Y grows with row index. Stop at unknown cells as well as walls.
    steps = max(abs(dx), abs(dy))
    if not steps:
        return None
    t = np.linspace(0, 1, steps * 2 + 1)
    if np.any(grid[np.rint(y + t * dy).astype(int), np.rint(x + t * dx).astype(int)] != 0):
        return None
    return "center" if abs(bearing) < math.radians(15) else ("left" if bearing > 0 else "right")


def rank_frontiers(costmap: Any, points: list[dict], context: dict) -> dict:
    grid, res = costmap.grid, costmap.resolution
    origin = costmap.origin.position
    labels, stride, geometry = _partition(grid, res)

    def cell(x: float, y: float) -> tuple[int, int]:
        return round((x - origin.x) / res), round((y - origin.y) / res)

    def area(c: tuple[int, int]) -> int:
        x, y = c
        if 0 <= y < grid.shape[0] and 0 <= x < grid.shape[1]:
            return int(labels[y // stride, x // stride])
        return 0

    query = context["query"].strip().casefold()
    hints = set(context.get("hints", []))
    if "基坑" in query or "foundation pit" in query:
        hints.update(_PIT_HINTS)
    views = []
    regions: dict[int, dict] = {}
    for node in reversed(context["views"]):
        pose = node["slam_pose"]
        if pose["frame_id"] != costmap.frame_id:
            continue
        anchor = cell(pose["x"], pose["y"])
        region = area(anchor)
        if not region:
            continue
        summary = regions.setdefault(region, {"views": 0, "labels": []})
        summary["views"] += 1
        words = node["records"]
        if not points and query:
            words = [w for w in words if query in w.casefold()]
        summary["labels"] = list(dict.fromkeys(summary["labels"] + words))[:8]
        views.append((anchor, pose, node["sectors"]))

    if not points:
        areas = []
        for item in geometry:
            region = item["id"]
            summary = regions.get(region, {"views": 0, "labels": []})
            if query and not any(query in word.casefold() for word in summary["labels"]):
                continue
            row, col = item["centroid"]
            scale = res * stride
            areas.append({"area": region, **summary,
                          "center_xy": [round(origin.x + (col + 0.5) * scale - res / 2, 2),
                                        round(origin.y + (row + 0.5) * scale - res / 2, 2)],
                          "free_m2": round(item["pixel_count"] * scale**2, 1),
                          "borders_unknown": bool(item["frontier_pixel_count"])})
        return {"area_count": len(geometry), "areas": areas[:16]}

    ranked = []
    for point in points:
        end = cell(point["x"], point["y"])
        region = area(end)
        evidence = []
        for anchor, pose, sectors in views:
            dx, dy = point["x"] - pose["x"], point["y"] - pose["y"]
            if math.hypot(dx, dy) > 6:
                continue
            angle = math.remainder(math.atan2(dy, dx) - pose["yaw_rad"], math.tau)
            side = _visible_sector(grid, anchor, end, angle)
            if side:
                evidence.extend(sectors[side])
        words = list(dict.fromkeys(evidence))
        direct = [w for w in words if query and query in w.casefold()]
        related = [w for w in words if any(h and h in w.casefold() for h in hints)]
        summary = regions.get(region, {})
        # Never propagate a directional hint to every exit in a large room.
        score = 2 if direct else 1 if related else 0
        info = {"area": region or None, "views": summary.get("views", 0),
                "labels": summary.get("labels", []), "towards": words[:8],
                "matches": (direct or related)[:4]}
        ranked.append((score, {**point, "semantic": info}))
    ranked.sort(key=lambda pair: -pair[0])  # stable on ties and when evidence is absent
    return {"candidates": [row for _, row in ranked], "area_count": int(labels.max())}
