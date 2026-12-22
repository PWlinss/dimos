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
# Adapted from SuperNav pixel_goal_map.py, commit c73678b4e9d974888ecde0df109c743f781f45f9:
# https://github.com/zju3dv/SuperNav/blob/c73678b4e9d974888ecde0df109c743f781f45f9/robots/go2/supernav/overlay/dimos/robot/unitree/pixelgoal/pixel_goal_map.py
"""Calibrated image-to-map projection and conservative observation goals.

Matrices follow p_parent = parent_from_child @ p_child. No sensor defaults are assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


class VisualGoalError(ValueError):
    def __init__(self, reason: str, **diagnostics: int) -> None:
        super().__init__(reason)
        self.diagnostics = diagnostics

    @property
    def reason(self) -> str:
        return str(self)


def _rigid(value: object) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-4)
        or not np.isclose(np.linalg.det(a[:3, :3]), 1.0, atol=1e-4)
    ):
        raise VisualGoalError("invalid_transform")
    return a


@dataclass(frozen=True)
class CameraCalibration:
    verified: bool
    model: str
    width: int
    height: int
    K: object
    D: object
    base_from_optical: object
    ground_z_base: float

    @classmethod
    def load(cls, path: str | Path) -> CameraCalibration:
        with open(path, encoding="utf-8-sig") as stream:
            return cls(**json.load(stream))

    def validate(self, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.verified is not True:
            raise VisualGoalError("calibration_unverified")
        if self.width <= 1 or self.height <= 1 or image_size != (self.width, self.height):
            raise VisualGoalError("image_size_mismatch")
        k = np.asarray(self.K, dtype=float)
        d = np.asarray(self.D, dtype=float)
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or k[0, 0] <= 0
            or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])
        ):
            raise VisualGoalError("invalid_intrinsics")
        sizes = {"pinhole": (0,), "plumb_bob": (5,), "fisheye": (4,), "equidistant": (4,)}
        if self.model not in sizes:
            raise VisualGoalError("unsupported_camera_model")
        if d.ndim != 1 or d.size not in sizes[self.model] or not np.isfinite(d).all():
            raise VisualGoalError("invalid_distortion")
        if not math.isfinite(self.ground_z_base):
            raise VisualGoalError("invalid_ground_height")
        return k, d, _rigid(self.base_from_optical)


@dataclass(frozen=True)
class VisualGoal:
    target_odom: tuple[float, float, float]
    observation_pose: tuple[float, float, float]
    target_distance: float


def project_points(
    points_odom: np.ndarray,
    image_size: tuple[int, int],
    calibration: CameraCalibration,
    odom_from_base: np.ndarray,
    *,
    include_ground: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k, d, base_from_optical = calibration.validate(image_size)
    odom_from_base = _rigid(odom_from_base)
    points = np.asarray(points_odom, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise VisualGoalError("no_point_cloud")
    base_from_odom = np.linalg.inv(odom_from_base)
    base = points @ base_from_odom[:3, :3].T + base_from_odom[:3, 3]
    optical_from_base = np.linalg.inv(base_from_optical)
    optical = base @ optical_from_base[:3, :3].T + optical_from_base[:3, 3]
    mask = np.isfinite(optical).all(axis=1) & (optical[:, 2] > 0.05)
    if not include_ground:
        mask &= base[:, 2] > calibration.ground_z_base + 0.12
    points, optical = points[mask], optical[mask]
    if not len(points):
        raise VisualGoalError("no_projectable_points")
    if calibration.model in ("fisheye", "equidistant"):
        pixels, _ = cv2.fisheye.projectPoints(
            optical.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, d
        )
    else:
        pixels, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), k, d if d.size else None)
    return points, optical[:, 2], pixels.reshape(-1, 2)


def resolve_visual_goal(
    point: tuple[float, float],
    image_size: tuple[int, int],
    calibration: CameraCalibration,
    odom_from_base: np.ndarray,
    points_odom: np.ndarray,
    costmap_is_free: Callable[[float, float], bool],
    path_is_reachable: Callable[[float, float], bool],
    *,
    standoff: float = 1.0,
) -> VisualGoal:
    uv = np.asarray(point, dtype=float)
    if uv.shape != (2,) or not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv > 1):
        raise VisualGoalError("invalid_normalized_point")
    if not math.isfinite(standoff) or standoff <= 0:
        raise VisualGoalError("invalid_standoff")
    points, depth, pixels = project_points(
        points_odom, image_size, calibration, odom_from_base, include_ground=True
    )
    click = uv * (np.asarray(image_size) - 1)
    distance = np.linalg.norm(pixels - click, axis=1)
    # Escalating ROI and nearest-quartile front surface are adapted from SuperNav.
    base_from_odom = np.linalg.inv(_rigid(odom_from_base))
    anchor = None
    for radius in (4, 8, 12, 16):
        indices = np.flatnonzero(distance <= radius)
        support = 0
        if not len(indices):
            continue
        cutoff = np.quantile(depth[indices], 0.25) + 0.15
        selected = indices[depth[indices] <= cutoff]
        in_base = points[selected] @ base_from_odom[:3, :3].T + base_from_odom[:3, 3]
        selected = selected[in_base[:, 2] > calibration.ground_z_base + 0.12]
        if anchor is not None:
            selected = selected[np.abs(depth[selected] - anchor) <= 0.15]
        support = len(selected)
        if support >= 3:
            break
        if anchor is None:
            # Widen only around an existing foreground return, never onto a distant wall.
            if not len(selected):
                raise VisualGoalError(
                    "no_target_surface", radius_px=radius, projected=len(indices), supported=0
                )
            anchor = float(np.min(depth[selected]))
    else:
        raise VisualGoalError(
            "no_target_surface", radius_px=radius, projected=len(indices), supported=support
        )
    target = np.median(points[selected], axis=0)
    base = _rigid(odom_from_base)[:3, 3]
    delta = target[:2] - base[:2]
    distance_to_target = float(np.linalg.norm(delta))
    if distance_to_target <= standoff:
        raise VisualGoalError("target_within_standoff")
    xy = target[:2] - delta / distance_to_target * standoff
    x, y = float(xy[0]), float(xy[1])
    if not costmap_is_free(x, y):
        raise VisualGoalError("observation_pose_not_free")
    if not path_is_reachable(x, y):
        raise VisualGoalError("observation_pose_unreachable")
    yaw = math.atan2(target[1] - y, target[0] - x)
    return VisualGoal(tuple(float(v) for v in target), (x, y, yaw), distance_to_target)
