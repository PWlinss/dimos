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

from itertools import pairwise
import math
from threading import RLock

import cv2
import numpy as np
from numpy.typing import NDArray
from shapely.geometry import Polygon

from dimos.core.global_config import GlobalConfig
from dimos.mapping.occupancy.path_mask import make_path_mask
from dimos.msgs.geometry_msgs import PoseStamped
from dimos.msgs.nav_msgs import Path
from dimos.msgs.nav_msgs.OccupancyGrid import CostValues, OccupancyGrid
from dimos.navigation.pit_perimeter import safe_path
from dimos.utils.logging_config import setup_logger

logger = setup_logger()


def effective_footprint_radius(config: GlobalConfig, measured: float | None) -> float:
    minimum = config.robot_rotation_diameter / 2
    if measured is None:
        return minimum
    if type(measured) not in (int, float) or not math.isfinite(measured) or measured <= 0:
        raise ValueError("invalid surveyed footprint radius")
    return max(minimum, measured)


def known_free_blocked(costmap: OccupancyGrid, radius: float) -> NDArray[np.uint8]:
    """Inflate all non-free cells and the unknown space outside the map."""
    if (not math.isfinite(costmap.resolution) or costmap.resolution <= 0
            or not math.isfinite(radius) or radius < 0
            or radius / costmap.resolution >= min(costmap.width, costmap.height) / 2):
        return np.ones(costmap.grid.shape, dtype=np.uint8)
    cells = math.ceil(radius / costmap.resolution) + 2
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * cells + 1, 2 * cells + 1))
    return cv2.dilate(
        (costmap.grid != CostValues.FREE).astype(np.uint8), kernel,
        borderType=cv2.BORDER_CONSTANT, borderValue=1,
    )


def known_free_path(costmap: OccupancyGrid, path: Path, radius: float) -> bool:
    """Check the complete swept circular footprint against known free cells."""
    if (not path.poses or not path.frame_id or path.frame_id != costmap.frame_id
            or not math.isfinite(radius) or radius < 0
            or not math.isfinite(costmap.resolution) or costmap.resolution <= 0):
        return False
    if radius / costmap.resolution >= min(costmap.width, costmap.height) / 2:
        return False
    r = math.ceil(radius / costmap.resolution) + 1
    points = []
    for pose in path.poses:
        if not math.isfinite(pose.position.x) or not math.isfinite(pose.position.y):
            return False
        point = costmap.world_to_grid(pose.position)
        if not math.isfinite(point.x) or not math.isfinite(point.y):
            return False
        x, y = round(point.x), round(point.y)
        if x - r < 0 or y - r < 0 or x + r >= costmap.width or y + r >= costmap.height:
            return False
        points.append((x, y))
    x0 = max(0, min(x for x, _ in points) - r - 1)
    y0 = max(0, min(y for _, y in points) - r - 1)
    x1 = min(costmap.width, max(x for x, _ in points) + r + 2)
    y1 = min(costmap.height, max(y for _, y in points) + r + 2)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    local = [(x - x0, y - y0) for x, y in points]
    for point in local:
        cv2.circle(mask, point, r, 1, -1)
    for a, b in pairwise(local):
        cv2.line(mask, a, b, 1, 2 * r + 1)
    return bool(np.all(costmap.grid[y0:y1, x0:x1][mask != 0] == CostValues.FREE))


class PathClearance:
    _costmap: OccupancyGrid | None = None
    _last_costmap: OccupancyGrid | None = None
    _path_lookup_distance: float = 3.0
    _max_distance_cache: float = 1.0
    _last_used_shape: tuple[int, ...] | None = None
    _last_mask: NDArray[np.bool_] | None = None
    _last_used_pose: int | None = None
    _global_config: GlobalConfig
    _lock: RLock
    _path: Path
    _pose_index: int

    def __init__(
        self, global_config: GlobalConfig, path: Path, known_free_only: bool = False,
        forbidden: Polygon | None = None, *, footprint_radius_m: float | None = None,
    ) -> None:
        self._global_config = global_config
        self._known_free_only = known_free_only
        self._forbidden = forbidden
        self._footprint_radius_m = effective_footprint_radius(global_config, footprint_radius_m)
        self._path = path
        self._pose_index = 0
        self._lock = RLock()

    def update_costmap(self, costmap: OccupancyGrid) -> None:
        with self._lock:
            self._costmap = costmap

    def tracking_clear(
        self, odom: PoseStamped | None, target: tuple[float, float] | None = None,
    ) -> bool:
        """Validate the controller's actual straight lookahead, including the current footprint."""
        if not self._known_free_only and self._forbidden is None:
            return True
        with self._lock:
            costmap = self._costmap
        if costmap is None or odom is None or odom.frame_id != self._path.frame_id:
            return False
        start = (odom.position.x, odom.position.y)
        end = target if target is not None else start
        if not all(math.isfinite(v) for v in (*start, *end)):
            return False
        if self._forbidden is not None and not safe_path(self._forbidden, [start, end]):
            return False
        poses = [odom]
        if end != start:
            poses.append(PoseStamped(position=(*end, odom.position.z), frame_id=odom.frame_id))
        return known_free_path(
            costmap, Path(frame_id=odom.frame_id, poses=poses),
            self._footprint_radius_m,
        )

    def final_rotation_blockage(self, odom: PoseStamped | None, tolerance: float) -> str | None:
        """Check the current rotation footprint and the full residual segment to the goal."""
        if not self._known_free_only:
            return "remaining_path" if self.is_obstacle_ahead() else None
        if not self._path.poses or odom is None or odom.frame_id != self._path.frame_id:
            return "rotation_pose_unavailable"
        goal = self._path.poses[-1].position
        distance = math.hypot(goal.x - odom.position.x, goal.y - odom.position.y)
        if not distance <= min(tolerance, 0.20):
            return "outside_rotation_tolerance"
        if not self.tracking_clear(odom):
            return "rotation_footprint"
        if not self.tracking_clear(odom, (goal.x, goal.y)):
            return "rotation_goal_segment"
        return None

    def update_pose_index(self, index: int) -> None:
        with self._lock:
            self._pose_index = index

    @property
    def mask(self) -> NDArray[np.bool_]:
        with self._lock:
            costmap = self._costmap
            pose_index = self._pose_index

        assert costmap is not None

        if (
            self._last_mask is not None
            and self._last_used_pose is not None
            and costmap.grid.shape == self._last_used_shape
            and self._pose_distance(self._last_used_pose, pose_index) < self._max_distance_cache
        ):
            return self._last_mask

        self._last_mask = make_path_mask(
            occupancy_grid=costmap,
            path=self._path,
            robot_width=self._global_config.robot_width,
            pose_index=pose_index,
            max_length=self._path_lookup_distance,
        )

        self._last_used_shape = costmap.grid.shape
        self._last_used_pose = pose_index

        return self._last_mask

    def is_obstacle_ahead(self) -> bool:
        with self._lock:
            costmap = self._costmap

        if costmap is None:
            return True

        if self._known_free_only:
            remaining = Path(frame_id=self._path.frame_id, poses=self._path.poses[self._pose_index:])
            return not known_free_path(costmap, remaining, self._footprint_radius_m)

        try:
            mask = self.mask
        except ValueError as exc:
            logger.info(
                "Path clearance mask intersects occupied cells. Treating as obstacle ahead.",
                error=str(exc),
            )
            return True

        return bool(np.any(costmap.grid[mask] == CostValues.OCCUPIED))

    def _pose_distance(self, index1: int, index2: int) -> float:
        p1 = self._path.poses[index1].position
        p2 = self._path.poses[index2].position
        return p1.distance(p2)
