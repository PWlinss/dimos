# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Runtime bridge for calibrated visual geometry; never issues motion commands."""
from __future__ import annotations

import math
import heapq
import os
import time

import cv2
import numpy as np
from reactivex.disposable import Disposable

from dimos.core.core import rpc
from dimos.core.module import Module
from dimos.core.stream import In
from dimos.msgs.nav_msgs import OccupancyGrid
from dimos.msgs.sensor_msgs.PointCloud2 import PointCloud2
from dimos.msgs.geometry_msgs import Vector3
from dimos.navigation.nx_visual_goal import CameraCalibration, VisualGoalError, resolve_visual_goal
from dimos.navigation.replanning_a_star.min_cost_astar import min_cost_astar
from dimos.utils.logging_config import setup_logger

logger = setup_logger()


class NxVisualGoalModule(Module):
    global_map: In[PointCloud2]
    global_costmap: In[OccupancyGrid]

    def __init__(self, world_frame_id: str = "odom") -> None:
        super().__init__()
        self.world_frame_id = world_frame_id
        self._map: PointCloud2 | None = None
        self._costmap: OccupancyGrid | None = None
        self._map_updates = 0
        self._costmap_updates = 0

    @rpc
    def start(self) -> None:
        super().start()
        self.tf.start()
        self._disposables.add(Disposable(self.global_map.subscribe(self._on_map)))
        self._disposables.add(Disposable(self.global_costmap.subscribe(self._on_costmap)))

    def _on_map(self, value: PointCloud2) -> None:
        self._map = value
        self._map_updates += 1

    def _on_costmap(self, value: OccupancyGrid) -> None:
        self._costmap = value
        self._costmap_updates += 1

    @rpc
    def get_geometry_status(self) -> dict:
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
    def frontier_candidates(self, x: float, y: float) -> dict:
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
        radius = float(os.environ.get("DIMOS_NX_VISUAL_FOOTPRINT_RADIUS_M", "0.35"))
        if not math.isfinite(radius) or radius <= 0:
            return {"ok": False, "reason": "invalid_footprint_radius"}
        cells = math.ceil(radius / costmap.resolution)
        if costmap.grid.size > 4_000_000 or cells > 100:
            return {"ok": False, "reason": "costmap_too_large"}
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*cells+1, 2*cells+1))
        blocked = cv2.dilate((costmap.grid != 0).astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1)
        if blocked[int(start_cell.y), int(start_cell.x)]:
            return {"ok": False, "reason": "pose_not_safe"}
        # Four-connected free cells are a conservative subset of planner reachability.
        reachable = (blocked == 0).astype(np.uint8)
        cv2.floodFill(reachable, None, (int(start_cell.x), int(start_cell.y)), 2, flags=4)
        free_y, free_x = np.where(reachable == 2)
        # Frontier cells are unknown cells bordering free space and no occupied cell.
        # Native connected components avoid the Python per-cell wavefront traversal.
        grid = costmap.grid
        neighborhood = np.ones((3, 3), dtype=np.uint8)
        adjacent_free = cv2.dilate((grid == 0).astype(np.uint8), neighborhood)
        adjacent_obstacle = cv2.dilate((grid > 99).astype(np.uint8), neighborhood)
        mask = ((grid == -1) & (adjacent_free != 0) & (adjacent_obstacle == 0)).astype(np.uint8)
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        labels = heapq.nlargest(10, range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA])
        points = []
        for label in labels:
            if stats[label, cv2.CC_STAT_AREA] < max(1, int(0.5 / costmap.resolution)):
                continue
            gx, gy = centers[label]
            distances = (free_x-gx)**2 + (free_y-gy)**2
            if not distances.size:
                break
            index = int(np.argmin(distances))
            if math.sqrt(float(distances[index])) * costmap.resolution > max(1.5, radius*3):
                continue
            point = costmap.grid_to_world(Vector3(float(free_x[index]), float(free_y[index]), 0))
            frontier = costmap.grid_to_world(Vector3(float(gx), float(gy), 0))
            points.append({"x": point.x, "y": point.y,
                           "yaw": math.atan2(frontier.y-point.y, frontier.x-point.x)})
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
        capture_pose: dict,
    ) -> dict:
        def fail(reason: str) -> dict:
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
            or not 0 <= now - image_ts <= 15.0
        ):
            return fail("observation_stale")
        cloud, costmap = self._map, self._costmap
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
        tf = self.tf.get(self.world_frame_id, "base_link", image_ts, 0.1)
        current = self.tf.get(self.world_frame_id, "base_link")
        if (
            tf is None
            or abs(tf.ts - image_ts) > 0.1
            or current is None
            or not 0 <= now - current.ts <= 0.5
        ):
            return fail("image_time_tf_unavailable")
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
            cells = math.ceil(radius / costmap.resolution)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cells + 1, 2 * cells + 1))
            # Conservative free-space policy: nonzero costs and unknown are blocked.
            # This threshold may be tuned only after validating the deployed costmap semantics;
            # unknown must remain blocked. Footprint and standoff are independently configurable.
            blocked = (costmap.grid != 0).astype(np.uint8)
            # Outside the map is unknown, including near the boundary.
            inflated = cv2.dilate(blocked, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1)
            safe = OccupancyGrid(
                grid=np.where(inflated, 100, 0).astype(np.int8),
                resolution=costmap.resolution,
                origin=costmap.origin,
                frame_id=self.world_frame_id,
                ts=costmap.ts,
            )

            def is_free(x: float, y: float) -> bool:
                gx = math.floor((x - safe.origin.position.x) / safe.resolution)
                gy = math.floor((y - safe.origin.position.y) / safe.resolution)
                return 0 <= gx < safe.width and 0 <= gy < safe.height and safe.grid[gy, gx] == 0

            start = (float(mat[0, 3]), float(mat[1, 3]))

            def reachable(x: float, y: float) -> bool:
                return bool(is_free(*start) and min_cost_astar(safe, (x, y), start, use_cpp=False))

            points, _ = cloud.as_numpy()
            goal = resolve_visual_goal(
                (u, v),
                (image_width, image_height),
                calibration,
                mat,
                points,
                is_free,
                reachable,
                standoff=standoff,
            )
        except (VisualGoalError, ValueError, TypeError, KeyError) as exc:
            return fail(str(exc) if isinstance(exc, VisualGoalError) else "geometry_input_invalid")
        x, y, goal_yaw = goal.observation_pose
        return {
            "ok": True,
            "reason": "",
            "x": x,
            "y": y,
            "z": float(mat[2, 3]),
            "yaw": goal_yaw,
            "frame_id": self.world_frame_id,
            "target_distance": goal.target_distance,
            "target_odom": goal.target_odom,
            "standoff": standoff,
        }


nx_visual_goal = NxVisualGoalModule.blueprint
