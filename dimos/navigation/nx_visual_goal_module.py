# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Runtime bridge for calibrated visual geometry; never issues motion commands."""
from __future__ import annotations

from collections import deque
import heapq
import math
import os
import time
from typing import Any

import cv2
import numpy as np
from reactivex.disposable import Disposable

from dimos.core.core import rpc
from dimos.core.global_config import GlobalConfig, global_config
from dimos.core.module import Module
from dimos.core.stream import In
from dimos.msgs.nav_msgs import OccupancyGrid
from dimos.msgs.sensor_msgs.PointCloud2 import PointCloud2
from dimos.msgs.geometry_msgs import Vector3
from dimos.navigation.nx_visual_goal import (
    MAX_PROJECTION_AGE_S,
    CameraCalibration,
    VisualGoalError,
    local_floor_z,
    resolve_visual_goal,
)
from dimos.navigation.replanning_a_star.min_cost_astar import min_cost_astar
from dimos.navigation.replanning_a_star.path_clearance import known_free_blocked
from dimos.utils.logging_config import setup_logger

logger = setup_logger()


def _floor_only_at_ray(
    x: float, y: float, floor: float, samples: tuple[np.ndarray, ...],
) -> bool:
    """Require measured floor in both maps and veto elevated returns in all four inputs."""
    if len(samples) != 4 or not math.isfinite(floor):
        return False
    # Same 10 cm voxel band as local_floor_z. Both recent lidar windows
    # must also positively observe this low patch, not just lack obstacles.
    for points in samples:
        near = (points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2 <= 0.071**2
        heights = points[near, 2] - floor
        if not len(heights) or not np.all(np.abs(heights) <= 0.105):
            return False
    return True


class NxVisualGoalModule(Module):
    lidar: In[PointCloud2]
    global_map: In[PointCloud2]
    global_costmap: In[OccupancyGrid]

    def __init__(self, world_frame_id: str = "odom", cfg: GlobalConfig = global_config) -> None:
        super().__init__()
        self.world_frame_id = world_frame_id
        self._global_config = cfg
        self._map: PointCloud2 | None = None
        self._previous_map: PointCloud2 | None = None
        self._costmap: OccupancyGrid | None = None
        self._scans: deque[PointCloud2] = deque(maxlen=24)
        self._map_updates = 0
        self._costmap_updates = 0

    @rpc
    def start(self) -> None:
        super().start()
        self.tf.start()
        self._disposables.add(Disposable(self.lidar.subscribe(self._on_scan)))
        self._disposables.add(Disposable(self.global_map.subscribe(self._on_map)))
        self._disposables.add(Disposable(self.global_costmap.subscribe(self._on_costmap)))

    def _on_scan(self, value: PointCloud2) -> None:
        if value.frame_id == self.world_frame_id and math.isfinite(value.ts):
            self._scans.append(value)

    def _scan_windows(self, now: float, image_ts: float) -> tuple[np.ndarray, np.ndarray] | None:
        # The stream is already registered in the map frame. Keep callback work
        # constant and convert only on an explicit, stationary front-view request.
        samples = {s.ts: s for s in self._scans.copy()
                   if max(image_ts - 1.0, now - 1.2) <= s.ts <= now}
        times = sorted(samples)
        if len(times) < 6 or now - times[-1] > 0.35 or times[-1] - times[0] < 0.28:
            return None
        half = len(times) // 2

        def window(stamps: list[float]) -> np.ndarray:
            arrays = []
            for stamp in stamps:
                points, _ = samples[stamp].as_numpy()
                if points is not None and len(points):
                    arrays.append(points[np.any(points != 0, axis=1)])
            return np.vstack(arrays) if arrays else np.empty((0, 3))

        return window(times[:half]), window(times[half:])

    def _on_map(self, value: PointCloud2) -> None:
        self._previous_map, self._map = self._map, value
        self._map_updates += 1

    def _on_costmap(self, value: OccupancyGrid) -> None:
        self._costmap = value
        self._costmap_updates += 1

    @rpc
    def get_geometry_status(self) -> dict[str, Any]:
        cloud, costmap = self._map, self._costmap
        now = time.time()
        def info(value, count):
            if value is None:
                return {"ts": None, "age": None, "frame": None, "updates": count}
            return {"ts": value.ts, "age": now - value.ts, "frame": value.frame_id, "updates": count}
        return {
            "now": now,
            "cloud": info(cloud, self._map_updates),
            "costmap": info(costmap, self._costmap_updates),
        }

    @rpc
    def semantic_areas(self, context: dict[str, Any]) -> dict[str, Any]:
        """Read-only grouping of observer nodes in the latest map, without creating goals."""
        from dimos.navigation.nx_semantic_exploration import rank_frontiers

        grid = self._costmap
        if (grid is None or grid.frame_id != self.world_frame_id or not 0 <= time.time() - grid.ts <= 3
                or grid.resolution <= 0 or not 0 < grid.grid.size <= 4_000_000):
            return {"areas": [], "reason": "map unavailable"}
        q = grid.origin.orientation
        if not np.allclose([q.x, q.y, q.z, abs(q.w)], [0, 0, 0, 1], atol=1e-4):
            return {"areas": [], "reason": "rotated map"}
        return rank_frontiers(grid, [], context)

    @rpc
    def frontier_candidates(self, x: float, y: float, pit_patrol: bool = False,
                            excluded: list[list[float]] | None = None,
                            semantic: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return reachable observed viewpoints near frontier centroids; never publish goals."""
        costmap = self._costmap
        if costmap is None or costmap.frame_id != self.world_frame_id or not 0 <= time.time() - costmap.ts <= 3:
            return {"ok": False, "reason": "map_stale_or_unavailable"}
        if costmap.resolution <= 0 or costmap.grid.ndim != 2 or not costmap.grid.size:
            return {"ok": False, "reason": "invalid_costmap"}
        q = costmap.origin.orientation
        if not np.allclose([q.x, q.y, q.z, abs(q.w)], [0, 0, 0, 1], atol=1e-4):
            return {"ok": False, "reason": "rotated_costmap_unsupported"}
        start_cell = costmap.world_to_grid(Vector3(x, y, 0))
        if not (0 <= start_cell.x < costmap.width and 0 <= start_cell.y < costmap.height):
            return {"ok": False, "reason": "pose_outside_costmap"}
        radius = (self._global_config.robot_rotation_diameter / 2 if pit_patrol else
                  float(os.environ.get("DIMOS_NX_VISUAL_FOOTPRINT_RADIUS_M", "0.35")))
        if not math.isfinite(radius) or radius <= 0:
            return {"ok": False, "reason": "invalid_footprint_radius"}
        cells = math.ceil(radius / costmap.resolution)
        if costmap.grid.size > 4_000_000 or cells > 100:
            return {"ok": False, "reason": "costmap_too_large"}
        if pit_patrol:
            blocked = known_free_blocked(costmap, radius)
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*cells+1, 2*cells+1))
            blocked = cv2.dilate((costmap.grid != 0).astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1)
        if blocked[int(start_cell.y), int(start_cell.x)]:
            return {"ok": False, "reason": "pose_not_safe"}
        # Four-connected free cells are a conservative subset of planner reachability.
        reachable = (blocked == 0).astype(np.uint8)
        cv2.floodFill(reachable, None, (int(start_cell.x), int(start_cell.y)), 2, flags=4)
        free_y, free_x = np.where(reachable == 2)
        margin = None
        if not pit_patrol:
            clearance = cv2.distanceTransform((blocked == 0).astype(np.uint8), cv2.DIST_L2, 5)
            margin = np.minimum(clearance[free_y, free_x] * costmap.resolution, 0.40)
        # Frontier cells are unknown cells bordering free space and no occupied cell.
        # Native connected components avoid the Python per-cell wavefront traversal.
        grid = costmap.grid
        neighborhood = np.ones((3, 3), dtype=np.uint8)
        adjacent_free = cv2.dilate((grid == 0).astype(np.uint8), neighborhood)
        adjacent_obstacle = cv2.dilate((grid > 99).astype(np.uint8), neighborhood)
        mask = ((grid == -1) & (adjacent_free != 0) & (adjacent_obstacle == 0)).astype(np.uint8)
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        labels = heapq.nlargest(32 if pit_patrol else 10, range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA])
        excluded = excluded or []
        def usable(px: float, py: float) -> bool:
            return math.hypot(px-x, py-y) >= 0.5 and not any(
                math.hypot(px-p[0], py-p[1]) < 0.5 for p in excluded)

        points = []
        for label in labels:
            if stats[label, cv2.CC_STAT_AREA] < max(1, int(0.5 / costmap.resolution)):
                continue
            gx, gy = centers[label]
            distances = (free_x-gx)**2 + (free_y-gy)**2
            if not distances.size:
                break
            if margin is None:
                index = int(np.argmin(distances))
            else:
                metres = np.sqrt(distances) * costmap.resolution
                ranks = np.where(metres <= max(1.5, radius * 3), metres - 1.4 * margin, np.inf)
                index = int(np.argmin(ranks))
            if math.sqrt(float(distances[index])) * costmap.resolution > max(1.5, radius*3):
                continue
            point = costmap.grid_to_world(Vector3(float(free_x[index]), float(free_y[index]), 0))
            frontier = costmap.grid_to_world(Vector3(float(gx), float(gy), 0))
            if not pit_patrol or usable(point.x, point.y):
                points.append({"x": point.x, "y": point.y,
                               "yaw": math.atan2(frontier.y-point.y, frontier.x-point.x)})
            if pit_patrol and len(points) >= 10:
                break
        if pit_patrol and not points:
            # A fixed grid makes exclusions stable between calls and bounds output.
            stride = max(1, round(2.0 / costmap.resolution))
            for gy in range(0, costmap.height, stride):
                for gx in range(0, costmap.width, stride):
                    if reachable[gy, gx] != 2:
                        continue
                    point = costmap.grid_to_world(Vector3(float(gx), float(gy), 0))
                    if usable(point.x, point.y):
                        points.append({"x": point.x, "y": point.y,
                                       "yaw": math.atan2(point.y-y, point.x-x)})
            points.sort(key=lambda p: (math.hypot(p["x"]-x, p["y"]-y), p["x"], p["y"]))
            points = points[:10]
        if semantic and points:
            try:
                from dimos.navigation.nx_semantic_exploration import rank_frontiers

                ranked = rank_frontiers(costmap, points, semantic)
                if time.time() - costmap.ts > 3:
                    return {"ok": False, "reason": "map_stale_or_unavailable"}
                return {"ok": True, **ranked}
            except Exception:
                logger.warning("Area analysis unavailable, retaining geometric order")
        return {"ok": True, "candidates": points}

    @rpc
    def locate_visual_goal(
        self,
        observation_id: str,
        u: float,
        v: float,
        image_ts: float,
        image_width: int,
        image_height: int,
        capture_pose: dict[str, Any],
        search_views: bool = False,
        front_view: bool = False,
    ) -> dict[str, Any]:
        def fail(reason: str) -> dict[str, Any]:
            return {"ok": False, "reason": reason}

        path = os.environ.get("DIMOS_NX_VISUAL_CALIBRATION", "")
        if not path:
            return fail("calibration_missing")
        try:
            calibration = CameraCalibration.load(path)
            calibration.validate((image_width, image_height))
        except (ValueError, TypeError, OSError, KeyError) as exc:
            return fail(str(exc) if isinstance(exc, VisualGoalError) else "calibration_invalid")
        now = time.time()
        if (
            not observation_id
            or not math.isfinite(image_ts)
            or image_ts <= 0
            or image_ts > now
        ):
            return fail("observation_stale")
        if now - image_ts >= MAX_PROJECTION_AGE_S:
            return {**fail("projection_frame_expired"),
                    "timing": {"image_age_s": round(now - image_ts, 3)}}
        cloud, costmap, previous = self._map, self._costmap, self._previous_map
        if cloud is None or costmap is None:
            return fail("map_unavailable")
        if cloud.frame_id != self.world_frame_id or costmap.frame_id != self.world_frame_id:
            return fail("map_frame_mismatch")
        now = time.time()
        if not 0 <= now - cloud.ts <= 3.0 or not 0 <= now - costmap.ts <= 3.0:
            logger.warning(
                "visual map stale", now=now, cloud_ts=cloud.ts, costmap_ts=costmap.ts,
                cloud_age=now - cloud.ts, costmap_age=now - costmap.ts,
            )
            return {
                "ok": False, "reason": "map_stale", "now": now,
                "cloud_ts": cloud.ts, "cloud_age": now - cloud.ts,
                "costmap_ts": costmap.ts, "costmap_age": now - costmap.ts,
            }
        if front_view and (
            not search_views or previous is None or previous.frame_id != self.world_frame_id
            or not 0 <= now - previous.ts <= 3.0 or not previous.ts < cloud.ts
        ):
            return fail("surface_history_unavailable")
        tf = self.tf.get(self.world_frame_id, "base_link", image_ts, 0.1)
        current = self.tf.get(self.world_frame_id, "base_link")
        timing = {
            "image_age_s": round(now - image_ts, 3),
            "map_age_s": round(now - cloud.ts, 3),
            "map_minus_image_s": round(cloud.ts - image_ts, 3),
        }
        if current is None or not 0 <= now - current.ts <= 0.5:
            return {**fail("current_tf_unavailable"), "timing": timing}
        if tf is None or not abs(tf.ts - image_ts) <= 0.1:
            return {**fail("image_time_tf_unavailable"), "timing": timing}
        try:
            mat = tf.to_matrix()
            yaw = tf.rotation.to_euler().z
            if (
                capture_pose.get("frame_id") != self.world_frame_id
                or abs(float(capture_pose["ts"]) - image_ts) > 0.1
                or np.linalg.norm(
                    mat[:3, 3]
                    - np.array(
                        [capture_pose["x"], capture_pose["y"], capture_pose["z"]], dtype=float
                    )
                )
                > 0.05
                or abs(
                    math.atan2(
                        math.sin(yaw - float(capture_pose["yaw"])),
                        math.cos(yaw - float(capture_pose["yaw"])),
                    )
                )
                > 0.1
            ):
                return fail("capture_pose_mismatch")
            current_mat = current.to_matrix()
            dyaw = current.rotation.to_euler().z - yaw
            if (
                np.linalg.norm(current_mat[:3, 3] - mat[:3, 3]) > 0.1
                or abs(math.atan2(math.sin(dyaw), math.cos(dyaw))) > 0.15
            ):
                return fail("observation_pose_changed")
            if costmap.resolution <= 0 or costmap.grid.ndim != 2 or not costmap.grid.size:
                return fail("invalid_costmap")
            orientation = costmap.origin.orientation
            if not np.allclose(
                [orientation.x, orientation.y, orientation.z, abs(orientation.w)],
                [0, 0, 0, 1],
                atol=1e-4,
            ):
                return fail("rotated_costmap_unsupported")
            radius = float(os.environ.get("DIMOS_NX_VISUAL_FOOTPRINT_RADIUS_M", "0.35"))
            standoff = float(os.environ.get("DIMOS_NX_VISUAL_STANDOFF_M", "1.0"))
            if not math.isfinite(radius) or radius <= 0:
                return fail("invalid_footprint_radius")
            # Conservative free-space policy: nonzero costs and unknown are blocked.
            # This threshold may be tuned only after validating the deployed costmap semantics;
            # unknown must remain blocked. Footprint and standoff are independently configurable.
            if search_views:
                # Check the same footprint and unknown-space margin used at dispatch.
                radius = max(radius, self._global_config.robot_rotation_diameter / 2)
                inflated = known_free_blocked(costmap, radius)
            else:
                cells = math.ceil(radius / costmap.resolution)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cells + 1, 2 * cells + 1))
                blocked = (costmap.grid != 0).astype(np.uint8)
                inflated = cv2.dilate(blocked, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1)
            safe = OccupancyGrid(
                grid=np.where(inflated, 100, 0).astype(np.int8),
                resolution=costmap.resolution,
                origin=costmap.origin,
                frame_id=self.world_frame_id,
                ts=costmap.ts,
            )

            def grid_cell(x: float, y: float) -> tuple[int, int]:
                gx = math.floor((x - safe.origin.position.x) / safe.resolution)
                gy = math.floor((y - safe.origin.position.y) / safe.resolution)
                return gy, gx

            def is_free(x: float, y: float) -> bool:
                gy, gx = grid_cell(x, y)
                return 0 <= gx < safe.width and 0 <= gy < safe.height and safe.grid[gy, gx] == 0

            start = (float(mat[0, 3]), float(mat[1, 3]))

            diagnostics = {
                "start_blocked": int(not is_free(*start)), "astar_calls": 0,
                "sight_unknown": 0, "sight_occupied": 0, "sight_outside": 0,
                "disconnected": 0, "astar_skipped": 0, "sight_near_target": 0,
                "map_samples": 2 if front_view else 1,
            }
            if search_views and diagnostics["start_blocked"]:
                # Mirror known_free_blocked's square dilation including the outside border.
                pad = math.ceil(radius / safe.resolution) + 2
                row, col = grid_cell(*start)
                patch = costmap.grid[max(0, row-pad):max(0, row+pad+1),
                                     max(0, col-pad):max(0, col+pad+1)]
                cells = (2 * pad + 1) ** 2
                diagnostics.update(
                    start_guard_cells=cells, start_guard_radius_mm=round(pad * safe.resolution * 1000),
                    start_cost_cells=int(np.count_nonzero(patch > 0)),
                    start_unknown_cells=int(np.count_nonzero(patch < 0)),
                    start_outside_cells=cells - patch.size,
                )
            components = None

            def reachable(x: float, y: float) -> bool:
                nonlocal components
                if diagnostics["start_blocked"]:
                    return False
                if search_views:
                    # Screen disconnected views before spending the A* budget.
                    if components is None:
                        _, components = cv2.connectedComponents((safe.grid == 0).astype(np.uint8), connectivity=8)
                    # Both cells already passed is_free using these exact indices.
                    if components[grid_cell(*start)] != components[grid_cell(x, y)]:
                        diagnostics["disconnected"] += 1
                        return False
                if diagnostics["astar_calls"] >= 3:
                    diagnostics["astar_skipped"] += 1
                    return False
                diagnostics["astar_calls"] += 1
                return bool(min_cost_astar(safe, (x, y), start, use_cpp=False))

            # Height cost is a Sobel gradient, not the height of an occluder.
            # This check is optical only. Never change costmap, safe or A*.
            local_samples: tuple[np.ndarray, ...] = ()
            floor: float | None = None
            support_center: tuple[float, float] | None = None

            def floor_gradient(x: float, y: float, tx: float, ty: float) -> bool:
                nonlocal local_samples, floor, support_center
                if (not diagnostics.get("scan_panel_cells") or prior is None or scans is None
                        or os.getenv("DIMOS_NX_COSTMAP_ALGO") != "height_cost"
                        or abs(cloud.ts - costmap.ts) > 0.001 or safe.resolution > 0.051):
                    return False
                if support_center is None:
                    support_center = (tx, ty)
                    current_floor = local_floor_z(points, mat, calibration)
                    prior_floor = local_floor_z(prior, mat, calibration)
                    if (current_floor is None or prior_floor is None
                            or abs(current_floor - prior_floor) > 0.055):
                        return False
                    floor = min(current_floor, prior_floor)
                    # The face anchors span <= 15 cm from the first. Cache a
                    # surrounding patch instead of scanning whole maps per ray.
                    local_samples = tuple(
                        p[(np.abs(p[:, 0] - tx) <= 0.70) & (np.abs(p[:, 1] - ty) <= 0.70)]
                        for p in (points, prior, *scans)
                    )
                return floor is not None and _floor_only_at_ray(x, y, floor, local_samples)

            def view_clearance(x: float, y: float, tx: float, ty: float) -> float | None:
                # Check sight against the raw map, not the inflated footprint.
                length = math.hypot(tx - x, ty - y)
                n = math.ceil(length / (0.5 * safe.resolution))
                if not 0 < n <= 2048:
                    return None
                # Check the last sliver before the target exclusion as well.
                # A half-cell stride can otherwise skip a thin barrier there.
                limit = max(0.15, 1.5 * safe.resolution)
                end = max(0.0, 1.0 - (limit + 1e-7) / length)
                for i in range(math.ceil(n * end) + 1):
                    t = min(i / n, end)
                    gx = math.floor((x + t * (tx - x) - safe.origin.position.x) / safe.resolution)
                    gy = math.floor((y + t * (ty - y) - safe.origin.position.y) / safe.resolution)
                    if not (0 <= gx < safe.width and 0 <= gy < safe.height):
                        diagnostics["sight_outside"] += 1
                        return None
                    cost = int(costmap.grid[gy, gx])
                    if cost != 0:
                        if (0 < cost < 100 and length * (1 - t) <= 0.25
                                and floor_gradient(x + t * (tx - x), y + t * (ty - y), tx, ty)):
                            diagnostics["floor_gradient_samples"] = diagnostics.get("floor_gradient_samples", 0) + 1
                            continue
                        diagnostics["sight_last_gx"] = gx
                        diagnostics["sight_last_gy"] = gy
                        diagnostics["sight_hits_total"] = diagnostics.get("sight_hits_total", 0) + 1
                        diagnostics["sight_last_cost"] = cost
                        diagnostics["sight_last_distance_mm"] = round(length * (1 - t) * 1000)
                        key = "sight_unknown" if cost < 0 else "sight_occupied"
                        diagnostics[key] += 1
                        # An occupied cell close to the target might be its face.
                        # Keep rejecting it: the occupancy grid has no object labels.
                        if key == "sight_occupied" and length * (1 - t) <= 0.35:
                            diagnostics["sight_near_target"] += 1
                        return None
                gx = math.floor((x - safe.origin.position.x) / safe.resolution)
                gy = math.floor((y - safe.origin.position.y) / safe.resolution)
                return float(margins[gy, gx] * safe.resolution)

            if search_views:
                margins = cv2.distanceTransform((inflated == 0).astype(np.uint8), cv2.DIST_L2, 5)
            points, _ = cloud.as_numpy()
            prior = previous.as_numpy()[0] if front_view and previous is not None else None
            if front_view and prior is None:
                return fail("surface_history_unavailable")
            scans = self._scan_windows(now, image_ts) if front_view else None
            if front_view:
                diagnostics["scan_windows"] = 2 if scans is not None else 0
                timing["scan_windows"] = diagnostics["scan_windows"]
            goal = resolve_visual_goal(
                (u, v),
                (image_width, image_height),
                calibration,
                mat,
                points,
                is_free,
                reachable,
                standoff=standoff,
                view_clearance=view_clearance if search_views else None,
                previous_cloud=prior,
                check_stationary=front_view,
                scans=scans,
                diagnostics=diagnostics,
            )
        except VisualGoalError as exc:
            failure = fail(exc.reason)
            failure["timing"] = timing
            if exc.reason in ("observation_pose_not_free", "observation_pose_unreachable"):
                failure["view_checks"] = {**exc.diagnostics, **diagnostics}
            elif exc.diagnostics:
                failure["depth_support"] = exc.diagnostics
            if exc.retry_hint is not None:
                failure["retry_hint"] = list(exc.retry_hint)
            return failure
        except (ValueError, TypeError, KeyError):
            return fail("geometry_input_invalid")
        finished = time.time()
        if diagnostics.get("scan_panel_cells") and not 0 <= finished - current.ts <= 0.5:
            return fail("current_tf_unavailable")
        if not 0 <= finished - image_ts < MAX_PROJECTION_AGE_S:
            return {**fail("projection_frame_expired"),
                    "timing": {"image_age_s": round(finished - image_ts, 3)}}
        if not 0 <= finished - cloud.ts <= 3.0 or not 0 <= finished - costmap.ts <= 3.0:
            return fail("map_stale")
        if front_view and (previous is None or not 0 <= finished - previous.ts <= 3.0):
            return fail("surface_history_unavailable")
        x, y, goal_yaw = goal.observation_pose
        if front_view:
            bearing = math.atan2(goal.target_odom[1] - start[1], goal.target_odom[0] - start[0])
            diagnostics["view_offset_deg"] = round(math.degrees(math.remainder(goal_yaw - bearing, math.tau)))
        return {
            "ok": True,
            "reason": "",
            "x": x,
            "y": y,
            "z": float(mat[2, 3]),
            "yaw": goal_yaw,
            "frame_id": self.world_frame_id,
            "view_checks": diagnostics,
            "stationary": goal.stationary,
            "min_standoff": standoff,
            "target_distance": goal.target_distance,
            "target_odom": goal.target_odom,
            "footprint_radius_m": radius,
            "standoff": math.hypot(goal.target_odom[0] - x, goal.target_odom[1] - y),
        }


nx_visual_goal = NxVisualGoalModule.blueprint
