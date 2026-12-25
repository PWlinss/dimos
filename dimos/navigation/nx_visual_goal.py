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

MAX_PROJECTION_AGE_S = 8.0
_DEPTH_TOLERANCE_M = 0.15
_PANEL_CORE_MM = 45
_PANEL_MAX_MM = 55
_PANEL_MAX_ANCHORS = 8


class VisualGoalError(ValueError):
    def __init__(self, reason: str, **diagnostics: int | float) -> None:
        super().__init__(reason)
        self.diagnostics = diagnostics
        self.retry_hint: tuple[float, float] | None = None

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
    stationary: bool = False


def local_floor_z(
    cloud: np.ndarray, odom_from_base: np.ndarray, calibration: CameraCalibration
) -> float | None:
    """Resolve a zero Go2 ground default only on a well-supported, flat odom floor.

    A measured nonzero base-frame calibration takes precedence. Do not extrapolate
    a single patch under the camera or assume that odom's origin is on the floor.
    """
    if calibration.ground_z_base != 0 or odom_from_base[2, 2] < 0.98:
        return None
    delta = cloud[:, :3] - odom_from_base[:3, 3]
    r2 = np.sum(delta[:, :2] ** 2, axis=1)
    local = delta[(r2 >= 0.4**2) & (r2 <= 1.5**2) & np.isfinite(delta[:, 2])]
    levels = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        sector = local[(local[:, 0] * sx > 0) & (local[:, 1] * sy > 0)]
        if len(sector) < 24:
            return None
        level = float(np.median(sector[:, 2]))
        if not -0.48 <= level <= -0.18:
            return None
        band = sector[np.abs(sector[:, 2] - level) <= 0.105]
        # Reject isolated obstacles, repeated returns and narrow strips.
        cells = np.unique(np.floor(band[:, :2] / 0.2), axis=0)
        if len(band) < 0.6 * len(sector) or len(cells) < 12:
            return None
        levels.append(level)
    if max(levels) - min(levels) > 0.11:
        return None
    # Use the upper of the local medians for quantized maps. Odom z is
    # gravity-aligned; base z alone varies with range when the body pitches.
    return float(odom_from_base[2, 3] + max(levels))


def above_floor_mask(
    points: np.ndarray, pose: np.ndarray, calibration: CameraCalibration, floor_z: float | None
) -> np.ndarray:
    if floor_z is not None:
        return points[:, 2] > floor_z + 0.12
    return (points - pose[:3, 3]) @ pose[:3, 2] > calibration.ground_z_base + 0.12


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
        mask &= above_floor_mask(
            points, odom_from_base, calibration, local_floor_z(points, odom_from_base, calibration)
        )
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


def _surface_indices(
    distance: np.ndarray, depth: np.ndarray, above: np.ndarray, *, guard_px: float = 16,
) -> np.ndarray:
    """Expand a sparse foreground return only within its original depth layer."""
    anchor = None
    nearer_count = 0
    for radius in (4, 8, 12, 16):
        indices = np.flatnonzero(distance <= radius)
        support = 0
        if not len(indices):
            continue
        # A dense wall behind one foreground point must never dominate a quantile.
        if anchor is None:
            anchor = float(depth[indices].min())
        selected = indices[above[indices] & (np.abs(depth[indices] - anchor) <= _DEPTH_TOLERANCE_M)]
        support = len(selected)
        if support >= 3:
            # A gap in a sparse panel can expose a dense wall at the click.
            # Treat a closer surface in the surrounding window as ambiguous.
            nearer = (distance <= guard_px) & above & (depth < anchor - 0.30)
            count = int(np.count_nonzero(nearer))
            if count >= 3:
                nearer_count = count
                break
            return selected
        if not support:
            break
    # These counts partition the final sampling disk. The foreground veto
    # uses its own guard radius and must not be added to the disk total.
    above_count = int(np.count_nonzero(above[indices]))
    details = {
        "radius_px": radius, "projected": len(indices), "supported": support,
        "height_rejected": len(indices) - above_count, "depth_rejected": above_count - support,
        "depth_tolerance_m": _DEPTH_TOLERANCE_M,
    }
    if anchor is not None:
        details["reference_depth_m"] = round(anchor, 3)
    if nearer_count:
        details["nearer_points"] = nearer_count
    raise VisualGoalError("no_target_surface", **details)


def _regional_support(
    click: np.ndarray, pixels: np.ndarray, depth: np.ndarray, above: np.ndarray,
    distance: np.ndarray, size: tuple[int, int],
) -> np.ndarray | None:
    """Fill sparse sampling gaps only around a measured, above-floor foreground seed."""
    radius = min(26.0, min(size) * 0.075)
    core = np.flatnonzero(distance <= 8)
    if radius <= 16 or not len(core):
        return None
    # Never replace a central foreground hit with a better sampled layer.
    inner = core[distance[core] <= 4]
    seed_ring = inner if len(inner) else core
    seed = seed_ring[np.argmin(depth[seed_ring])]
    anchor = depth[seed]
    if not above[seed] or np.any(
        (distance <= max(radius, _foreground_guard(size))) & (depth < anchor - 0.15)
    ):
        return None
    indices = np.flatnonzero((distance <= radius) & above & (np.abs(depth - anchor) <= _DEPTH_TOLERANCE_M))
    if len(indices) < 5 or np.ptp(depth[indices]) > 0.20:
        return None
    # Repeated returns, a line, a side edge and a patch entirely above/below
    # the click cannot establish four independent surrounding regions.
    offsets = pixels[indices] - click
    if not all(np.any((sx * offsets[:, 0] >= 2) & (sy * offsets[:, 1] >= 2))
               for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))):
        return None
    return indices


def _retry_hint(
    click: np.ndarray, points: np.ndarray, pixels: np.ndarray, depth: np.ndarray, above: np.ndarray,
    distance: np.ndarray, size: tuple[int, int], *, panel: bool = False,
) -> tuple[float, float] | None:
    """Suggest a nearby pixel for visual review only. Never substitute a motion target."""
    radius = min(44.0, size[1] * 0.125)
    # Bound all trial projections to one local window including the veto halo.
    local = distance <= radius + _foreground_guard(size) + 1
    points = points[local]
    pixels, depth, above, distance = pixels[local], depth[local], above[local], distance[local]
    core = distance <= 4
    nearby = above & (distance <= radius)
    if core.any() and not above[core].any():
        nearby &= (pixels[:, 1] < click[1]) & (depth < depth[core].min() - 0.15)
    if not nearby.any():
        return None
    # A sparse seed or a background veto can also benefit from a re-click.
    # Never skip a nearer return to propose a denser layer behind it.
    front = float(depth[nearby].min())
    if core.any() and front > depth[core].min() + 0.15:
        return None
    cluster = np.flatnonzero(nearby & (depth <= front + 0.15))
    patch = pixels[cluster]
    if (len(cluster) < 4 or not patch[:, 0].min() < click[0] < patch[:, 0].max()
            or np.ptp(patch[:, 1]) < 4 or len(np.unique(np.floor(patch / 3), axis=0)) < 4):
        return None
    # Sample distinct image cells, so repeated returns at a seam do not
    # exhaust the trial budget. Score compact 3-D neighborhoods, never a
    # denser surface behind the foreground. The output is only a re-click hint.
    ordered = cluster[np.argsort(distance[cluster], kind="stable")]
    _, first = np.unique(np.floor(pixels[ordered] / 3), axis=0, return_index=True)
    best: tuple[float, float] | None = None
    best_score = -math.inf
    scale = np.asarray(size) - 1
    center_x = float(np.median(patch[:, 0]))
    for idx in ordered[np.sort(first)[:24]]:
        if distance[idx] > min(36, size[1] * 0.1):
            break
        uv = np.round(pixels[idx] / scale, 4)
        if not np.all((uv > 0) & (uv < 1)):
            continue
        radial = np.linalg.norm(pixels - uv * scale, axis=1)
        try:
            selected = _surface_indices(radial, depth, above, guard_px=_foreground_guard(size))
        except VisualGoalError:
            continue
        if idx not in selected:
            continue
        if panel and not _compact_patch(points, depth, radial, above, selected, size):
            continue
        support = np.intersect1d(selected, cluster)
        nearby_3d = support[np.linalg.norm(points[support] - points[idx], axis=1) <= 0.15]
        coverage = len(np.unique(np.floor(pixels[nearby_3d] / 3), axis=0))
        if coverage < 3:
            continue
        # Prefer close, well-supported returns away from lateral edges.
        score = min(coverage, 6) - distance[idx] / 5 - abs(pixels[idx, 0] - center_x) / 6
        if score > best_score:
            best_score = score
            best = float(uv[0]), float(uv[1])
    return best


def _foreground_guard(size: tuple[int, int]) -> float:
    # Scale only the veto window. Never borrow supports from a distant pixel.
    return min(48.0, max(16.0, 0.05 * min(size)))


def _compact_patch(
    points: np.ndarray, depth: np.ndarray, distance: np.ndarray, above: np.ndarray,
    indices: np.ndarray, size: tuple[int, int],
) -> bool:
    patch = points[indices]
    center = np.median(patch, axis=0)
    return bool(
        len(np.unique(patch, axis=0)) >= 3
        and np.all(np.linalg.norm(patch - center, axis=1) <= 0.15)
        and not np.any(above & (distance <= _foreground_guard(size)) & (depth < depth[indices].min() - 0.30))
    )


def _panel_cluster(
    click: np.ndarray, points: np.ndarray, pixels: np.ndarray, depth: np.ndarray,
    above: np.ndarray, distance: np.ndarray, size: tuple[int, int],
) -> np.ndarray | None:
    """Require a compact, measured foreground patch surrounding a panel click."""
    radius = min(34.0, min(size) * 0.09)
    local = np.flatnonzero(distance <= radius)
    if len(local) < 6:
        return None
    # Do not jump past a single foreground return or use a floor click.
    core = local[distance[local] <= 4]
    if len(core) and not above[core[np.argmin(depth[core])]]:
        return None
    front = local[above[local]]
    if len(front) < 6:
        return None
    near = float(depth[front].min())
    layer = front[depth[front] <= near + _DEPTH_TOLERANCE_M]
    if len(core) and abs(depth[core].min() - near) > _DEPTH_TOLERANCE_M:
        return None
    if len(layer) < 6 or np.min(distance[layer]) > 16:
        return None
    # Limit graph work on dense maps. One representative per 3 cm voxel.
    ordered = layer[np.argsort(depth[layer], kind="stable")]
    _, first = np.unique(np.floor(points[ordered] / 0.03), axis=0, return_index=True)
    indices = ordered[np.sort(first)[:128]]
    if len(indices) < 6:
        return None
    xyz = points[indices]
    adjacency = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2) <= 0.15
    connected = adjacency[0].copy()
    while True:
        expanded = adjacency[connected].any(axis=0)
        if np.array_equal(expanded, connected):
            break
        connected = expanded
    # A gap between separate objects must not become a fabricated surface.
    if not connected.all():
        if (connected.sum() < 6 or np.count_nonzero(~connected) >= 3
                or np.any(distance[indices[~connected]] <= 8)):
            return None
        indices = indices[connected]
    offsets = pixels[indices] - click
    if not all(np.any((sx * offsets[:, 0] >= 2) & (sy * offsets[:, 1] >= 2))
               for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))):
        return None
    if not np.any(distance[indices] <= 16):
        return None
    return indices


def _front_surface(surface: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Prefer a supported near face over deeper returns inside the same panel."""
    ranges = np.linalg.norm(surface[:, :2] - base[:2], axis=1)
    front = surface[ranges <= ranges.min() + 0.075]
    if len(np.unique(np.floor(front / 0.03), axis=0)) >= 3:
        return front
    return surface


def select_visual_surface(
    point: tuple[float, float],
    image_size: tuple[int, int],
    calibration: CameraCalibration,
    odom_from_base: np.ndarray,
    points_odom: np.ndarray,
    *,
    panel: bool = False,
) -> np.ndarray:
    """Return the supported odom points only. This does not check reachability."""
    uv = np.asarray(point, dtype=float)
    if uv.shape != (2,) or not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv > 1):
        raise VisualGoalError("invalid_normalized_point")
    points, depth, pixels = project_points(
        points_odom, image_size, calibration, odom_from_base, include_ground=True
    )
    click = uv * (np.asarray(image_size) - 1)
    distance = np.linalg.norm(pixels - click, axis=1)
    pose = _rigid(odom_from_base)
    floor_z = local_floor_z(np.asarray(points_odom), pose, calibration)
    above = above_floor_mask(points, pose, calibration, floor_z)
    if panel and (floor_z is not None or calibration.ground_z_base != 0):
        region = _panel_cluster(click, points, pixels, depth, above, distance, image_size)
        if region is not None:
            return _front_surface(points[region], pose[:3, 3])
    try:
        indices = _surface_indices(distance, depth, above, guard_px=_foreground_guard(image_size))
        if panel:
            patch = points[indices]
            if not _compact_patch(points, depth, distance, above, indices, image_size):
                raise VisualGoalError("no_target_surface", supported=len(indices), ambiguous_patch=1)
            return _front_surface(patch, pose[:3, 3])
        return points[indices]
    except VisualGoalError as exc:
        if ((floor_z is not None or calibration.ground_z_base != 0)
                and 0 < exc.diagnostics["supported"] < 3):
            region = _regional_support(click, pixels, depth, above, distance, image_size)
            if region is not None and (not panel or len(np.unique(points[region], axis=0)) >= 5):
                return points[region]
        if floor_z is not None:
            exc.diagnostics["floor_odom_m"] = round(floor_z, 3)
        if floor_z is not None or calibration.ground_z_base != 0:
            exc.retry_hint = _retry_hint(click, points, pixels, depth, above, distance, image_size, panel=panel)
        raise


def _panel_fit_supported(cells: int, residual_mm: float, outside_core: int) -> bool:
    """Allow a small depth tail only on a well-supported plane."""
    return (
        cells >= 12
        and 0 <= residual_mm <= _PANEL_MAX_MM
        and 0 <= outside_core <= cells // 10
        and (residual_mm > _PANEL_CORE_MM) == (outside_core > 0)
    )


class _PanelProjection:
    """Cache calibrated returns for one click and its bounded re-click proposals only."""

    def __init__(
        self, point: tuple[float, float], size: tuple[int, int], calibration: CameraCalibration,
        pose: np.ndarray, maps: tuple[np.ndarray, np.ndarray],
    ) -> None:
        self.size, self.calibration, self.pose = size, calibration, pose
        uv = np.asarray(point, dtype=float)
        if uv.shape != (2,) or not np.all((uv >= 0) & (uv <= 1)):
            raise VisualGoalError("invalid_normalized_point")
        self.click = uv * (np.asarray(size) - 1)
        floors = [local_floor_z(cloud, pose, calibration) for cloud in maps]
        self.valid_floor = calibration.ground_z_base != 0 or all(f is not None for f in floors)
        self.floor = max((f for f in floors if f is not None), default=None)
        self.cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def get(self, cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if id(cloud) not in self.cache:
            xyz, depth, px = project_points(
                cloud, self.size, self.calibration, self.pose, include_ground=True
            )
            # 32 px maximum re-click + 48 px foreground veto + rounding.
            local = np.linalg.norm(px - self.click, axis=1) <= 81
            above = above_floor_mask(xyz[local], self.pose, self.calibration, self.floor)
            self.cache[id(cloud)] = xyz[local], depth[local], px[local], above
        return self.cache[id(cloud)]


def _scan_panel(
    point: tuple[float, float],
    projection: _PanelProjection,
    scans: tuple[np.ndarray, np.ndarray],
    maps: tuple[np.ndarray, np.ndarray],
    checks: dict[str, int],
) -> np.ndarray | None:
    """Estimate a vertical face from two disjoint windows of registered returns.

    Keep the click as the semantic anchor. Require support in both time windows
    and in both voxel maps. A nearer return always vetoes a deeper proposal.
    """
    uv = np.asarray(point, dtype=float)
    if uv.shape != (2,) or not np.all((uv >= 0) & (uv <= 1)):
        raise VisualGoalError("invalid_normalized_point")
    image_size, pose = projection.size, projection.pose
    click = uv * (np.asarray(image_size) - 1)
    if not projection.valid_floor:
        return None
    radius = min(36.0, min(image_size) * 0.10)
    patches = []
    depths = []
    for scan in scans:
        try:
            xyz, z, pixels, above = projection.get(scan)
        except VisualGoalError as exc:
            if exc.reason in ("no_point_cloud", "no_projectable_points"):
                return None
            raise
        dist = np.linalg.norm(pixels - click, axis=1)
        central = np.flatnonzero(dist <= 4)
        if len(central) and not above[central[np.argmin(z[central])]]:
            raise VisualGoalError("no_target_surface", scan_floor_click=1)
        local = above & (dist <= radius)
        core = local & (dist <= min(10, radius / 2))
        if not np.any(core):
            return None
        depth = float(z[core].min())
        if np.any(local & (z < depth - _DEPTH_TOLERANCE_M)):
            raise VisualGoalError("no_target_surface", scan_foreground=1)
        layer = local & (np.abs(z - depth) <= _DEPTH_TOLERANCE_M)
        patch = xyz[layer]
        if len(patch) < 6:
            if np.any(local & (z > depth + _DEPTH_TOLERANCE_M)):
                raise VisualGoalError("no_target_surface", scan_mixed_depth=1)
            return None
        depths.append(float(np.median(z[layer])))
        patches.append(patch)
    if abs(depths[0] - depths[1]) > 0.06:
        raise VisualGoalError("no_target_surface", scan_shift_m=abs(depths[0] - depths[1]))

    measured = np.vstack(patches)
    xyz = measured
    # A single laser line, many duplicate returns, or two disconnected edges
    # cannot establish a face. Weight spatial cells equally.
    _, first = np.unique(np.floor(xyz / 0.025), axis=0, return_index=True)
    xyz = xyz[first]
    if len(xyz) < 12 or np.ptp(xyz[:, 2]) < 0.12:
        return None
    # Refit once without a small tail *behind* the observed face (e.g. a
    # side panel at an edge). Never trim a closer obstruction to fit a wall.
    for iteration in range(2):
        center = xyz.mean(axis=0)
        xy = xyz[:, :2] - center[:2]
        _, axes = np.linalg.eigh(xy.T @ xy)
        normal, tangent = axes.T
        direction = center[:2] - pose[:2, 3]
        if normal @ direction < 0:
            normal = -normal
        offset = xy @ normal
        behind = offset > 0.04
        if iteration or not behind.any() or behind.mean() > 0.15:
            break
        xyz = xyz[~behind]
    if len(xyz) < 12 or np.ptp(xyz[:, 2]) < 0.12:
        return None
    across = np.sort(xy @ tangent)
    if np.ptp(across) < 0.10 or np.diff(across).max() > _DEPTH_TOLERANCE_M:
        return None
    deviations_mm = np.abs(xy @ normal) * 1000
    outside_core = int(np.count_nonzero(deviations_mm > _PANEL_CORE_MM))
    residual_mm = float(deviations_mm.max())
    if (abs(normal @ direction) < 0.70 * np.linalg.norm(direction)
            or not _panel_fit_supported(len(xyz), residual_mm, outside_core)):
        raise VisualGoalError("no_target_surface", scan_nonplanar=1,
                              scan_panel_residual_mm=math.ceil(residual_mm),
                              scan_panel_outliers=outside_core)
    # Only measured anchors on the central patch; no extrapolation to free space.
    # Tolerate minor relief in the fit, but never aim at the relief itself.
    central = (np.linalg.norm(xyz - center, axis=1) <= 0.13) & (deviations_mm <= _PANEL_CORE_MM)
    if central.sum() < 4:
        return None
    candidates = xyz[central]
    near = np.quantile(offset[central], 0.15)
    residual = np.abs(offset[central] - near)
    order = np.argsort(residual + 0.12 * np.linalg.norm(candidates - center, axis=1))
    regions = []
    for cloud in maps:
        pts, z, pixels, above = projection.get(cloud)
        dist = np.linalg.norm(pixels - click, axis=1)
        core_indices = np.flatnonzero(dist <= 4)
        if len(core_indices):
            closest = core_indices[np.argmin(z[core_indices])]
            if not above[closest] and z[closest] < min(depths) + _DEPTH_TOLERANCE_M:
                raise VisualGoalError("no_target_surface", map_floor_click=1)
        if np.any(above & (dist <= _foreground_guard(image_size))
                  & (z < min(depths) - _DEPTH_TOLERANCE_M)):
            raise VisualGoalError("no_target_surface", map_foreground=1)
        regions.append(pts[above & (dist <= radius)])
    anchors: list[np.ndarray] = []
    # Preserve the original four spread-out choices. Then fill gaps with
    # measured points on the same patch. Never shift a ray into empty space.
    # Voxel deduplication is for plane fitting. The first return in a voxel
    # need not be the best measured ray. Fill unused slots from both windows
    # without counting repeated returns as additional fit or map evidence.
    on_face = measured[(np.linalg.norm(measured - center, axis=1) <= 0.13)
                       & (np.abs((measured[:, :2] - center[:2]) @ normal) <= _PANEL_CORE_MM / 1000)]
    extra = on_face[np.argsort((on_face[:, :2] - center[:2]) @ normal, kind="stable")]
    for pool, spacing, cap in ((candidates[order], 0.030, 4), (candidates[order], 0.015, _PANEL_MAX_ANCHORS),
                               (extra, 0.010, _PANEL_MAX_ANCHORS)):
        if len(anchors) >= cap:
            continue
        for target in pool:
            if anchors and np.linalg.norm(target - anchors[0]) > _DEPTH_TOLERANCE_M:
                continue
            if any(np.linalg.norm(target[:2] - a[:2]) < spacing for a in anchors):
                continue
            if any(np.min(np.linalg.norm(patch - target, axis=1)) > 0.085 for patch in patches):
                continue
            votes = []
            for region in regions:
                support = region[np.linalg.norm(region - target, axis=1) <= _DEPTH_TOLERANCE_M]
                if len(np.unique(support, axis=0)) >= 3:
                    votes.append(np.median(support, axis=0))
            if len(votes) == 2 and np.linalg.norm(votes[0] - votes[1]) <= _DEPTH_TOLERANCE_M:
                anchors.append(target)
                if len(anchors) == cap:
                    break
    if not anchors:
        raise VisualGoalError("no_target_surface", scan_map_disagreement=1)
    checks["scan_anchors"] = len(anchors)
    checks["scan_panel_cells"] = len(xyz)
    checks["scan_panel_residual_mm"] = math.ceil(residual_mm)
    checks["scan_panel_outliers"] = outside_core
    return np.asarray(anchors)


def _panel_retry_hint(
    projection: _PanelProjection, scans: tuple[np.ndarray, np.ndarray], maps: tuple[np.ndarray, np.ndarray],
) -> tuple[float, float] | None:
    """Bounded search for a nearby measured pixel with independent scan and map support."""
    scale = np.asarray(projection.size) - 1
    radius = min(32.0, min(projection.size) * 0.09)
    xyz, z, pixels, above = projection.get(scans[-1])
    offsets = pixels - projection.click
    distance = np.linalg.norm(offsets, axis=1)
    core = np.flatnonzero(distance <= min(10, radius / 2))
    if not len(core):
        return None
    seed = xyz[core[np.argmin(z[core])]]
    eligible = (above & (distance >= 6) & (distance <= radius)
                & (np.linalg.norm(xyz - seed, axis=1) <= _DEPTH_TOLERANCE_M))
    # Probe at most one measured pixel in each direction. No inferred depth,
    # background substitution, weakening of the original fit, or A* calls.
    for direction in ((0, -1), (-1, 0), (1, 0), (0, 1)):
        candidates = np.flatnonzero(eligible & (offsets @ direction > 0.7 * distance))
        if not len(candidates):
            continue
        idx = candidates[np.argmin(np.linalg.norm(
            offsets[candidates] - np.asarray(direction) * radius * 0.75, axis=1
        ))]
        uv = tuple(float(v) for v in np.round(pixels[idx] / scale, 4))
        if not all(0 < v < 1 for v in uv):
            continue
        proposal = (uv[0], uv[1])
        try:
            face = _scan_panel(proposal, projection, scans, maps, {})
        except VisualGoalError:
            continue
        if face is not None and np.linalg.norm(face[0] - seed) <= _DEPTH_TOLERANCE_M:
            return proposal
    return None


def stationary_view_limit(minimum: float, checks: dict[str, int]) -> float:
    """Wider framing is only eligible with independent scan and map support."""
    limit = min(4.0, minimum + 0.25)
    if (checks.get("map_samples") == 2 and checks.get("scan_windows") == 2
            and _panel_fit_supported(
                checks.get("scan_panel_cells", 0),
                checks.get("scan_panel_residual_mm", -1),
                checks.get("scan_panel_outliers", 0),
            )
            and checks.get("scan_anchors", 0) >= 1):
        limit = max(limit, min(1.60, minimum + 0.60))
    return limit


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
    view_clearance: Callable[[float, float, float, float], float | None] | None = None,
    previous_cloud: np.ndarray | None = None,
    check_stationary: bool = False,
    scans: tuple[np.ndarray, np.ndarray] | None = None,
    diagnostics: dict[str, int] | None = None,
) -> VisualGoal:
    if not math.isfinite(standoff) or standoff <= 0:
        raise VisualGoalError("invalid_standoff")
    args = (point, image_size, calibration, odom_from_base)
    checks = diagnostics if diagnostics is not None else {}
    face = None
    if scans is not None and previous_cloud is not None:
        maps = (points_odom, previous_cloud)
        projection = _PanelProjection(*args, maps)
        try:
            face = _scan_panel(point, projection, scans, maps, checks)
        except VisualGoalError as exc:
            if exc.diagnostics.get("scan_nonplanar") or exc.diagnostics.get("scan_map_disagreement"):
                # Only suggest a re-click. The rejected projection never becomes a goal.
                # The caller must verify the new pixel visually and resubmit it.
                exc.retry_hint = _panel_retry_hint(projection, scans, maps)
            raise
    if face is None:
        surface = select_visual_surface(*args, points_odom, panel=previous_cloud is not None)
        target = np.median(surface, axis=0)
        surface_count = len(surface)
    else:
        target = face[0]
        surface_count = checks["scan_panel_cells"]
    base = np.asarray(odom_from_base)[:3, 3]
    delta = target[:2] - base[:2]
    distance_to_target = float(np.linalg.norm(delta))
    if previous_cloud is not None:
        if distance_to_target > 4.0:
            raise VisualGoalError("visual_range", target_distance_m=round(distance_to_target, 3))
        if face is None:
            try:
                previous = select_visual_surface(*args, previous_cloud, panel=True)
            except VisualGoalError as exc:
                raise VisualGoalError("no_target_surface", previous_unconfirmed=1) from exc
            shift = float(np.linalg.norm(target - np.median(previous, axis=0)))
            if not shift <= 0.15:
                raise VisualGoalError("no_target_surface", surface_shift_m=round(shift, 3))
    front = check_stationary and previous_cloud is not None
    anchors = face if face is not None else (target,)
    # Prefer the existing camera position over every moving candidate. A
    # blocked close-up is not permission to drive closer or sidestep.
    if front and view_clearance and costmap_is_free(float(base[0]), float(base[1])):
        yaw_now = math.atan2(odom_from_base[1, 0], odom_from_base[0, 0])
        limit = stationary_view_limit(standoff, checks)
        tested = 0
        for index, anchor in enumerate(anchors):
            dx, dy = anchor[:2] - base[:2]
            distance = math.hypot(dx, dy)
            if not standoff <= distance <= limit:
                continue
            if abs(math.remainder(math.atan2(dy, dx) - yaw_now, math.tau)) > math.radians(15):
                continue
            tested += 1
            checks["stationary_checks"] = tested
            margin = view_clearance(float(base[0]), float(base[1]), float(anchor[0]), float(anchor[1]))
            if margin is not None and math.isfinite(margin):
                if face is not None:
                    checks["scan_anchor_checks"] = index + 1
                # Keep rejected ray counts separate from the chosen ray.
                for key in ("sight_occupied", "sight_unknown", "sight_outside", "sight_near_target"):
                    checks["prior_" + key] = checks.get(key, 0)
                    checks[key] = 0
                return VisualGoal(tuple(float(v) for v in anchor),
                                  (float(base[0]), float(base[1]), yaw_now), distance, True)
            if checks.get("sight_near_target") != tested:
                break
        if tested:
            raise VisualGoalError("observation_pose_not_free", sight_blocked=tested,
                                  footprint_blocked=0, path_checks=0,
                                  target_distance_m=round(distance_to_target, 3))
    # Check multiple rays only on the same verified face, before issuing a
    # single plan. A blocked path never triggers a retry around an obstacle.
    for index, anchor in enumerate(anchors):
        if face is not None:
            if index:
                for key in ("sight_occupied", "sight_unknown", "sight_outside", "sight_near_target"):
                    checks[key] = 0
            checks["scan_anchor_checks"] = index + 1
        try:
            return _view_from_surface(
                anchor, surface_count, odom_from_base, standoff, costmap_is_free,
                path_is_reachable, view_clearance, front, front and face is not None,
            )
        except VisualGoalError as exc:
            if (face is None or index + 1 == len(face) or exc.reason != "observation_pose_not_free"
                    or not exc.diagnostics.get("sight_blocked")
                    or checks.get("sight_near_target") != exc.diagnostics["sight_blocked"]
                    or checks.get("sight_unknown") or checks.get("sight_outside")):
                raise
    raise VisualGoalError("no_target_surface")


def _view_from_surface(
    target: np.ndarray,
    surface_count: int,
    odom_from_base: np.ndarray,
    standoff: float,
    costmap_is_free: Callable[[float, float], bool],
    path_is_reachable: Callable[[float, float], bool],
    view_clearance: Callable[[float, float, float, float], float | None] | None,
    front: bool,
    verified_panel: bool,
) -> VisualGoal:
    base = np.asarray(odom_from_base)[:3, 3]
    delta = target[:2] - base[:2]
    distance_to_target = float(np.linalg.norm(delta))
    if front and distance_to_target > 4.0:
        raise VisualGoalError("visual_range", target_distance_m=round(distance_to_target, 3))
    if distance_to_target <= standoff:
        raise VisualGoalError("target_within_standoff")
    # Stay on the camera side, never closer than the requested separation.
    bearing = math.atan2(delta[1], delta[0])
    candidates: list[tuple[float, float, float]] = []
    footprint_blocked = sight_blocked = turn_blocked = 0
    # Keep the original sightline for front inspection. On a verified plane
    # leave room in the camera frame for the complete object and its handles.
    wide = verified_panel and standoff <= 1.10 and distance_to_target > standoff + 0.50
    offsets = (0.50, 0.25) if wide else (0.0, 0.25)
    angles = (0, -7.5, 7.5, -15, 15) if front else (0, -15, 15, -30, 30)
    for extra in (offsets if view_clearance else (0.0,)):
        radius = standoff + extra
        if radius >= distance_to_target:
            continue
        for angle in (angles if view_clearance else (0,)):
            yaw = bearing + math.radians(angle)
            x = float(target[0] - radius * math.cos(yaw))
            y = float(target[1] - radius * math.sin(yaw))
            if not costmap_is_free(x, y):
                footprint_blocked += 1
                continue
            margin = view_clearance(x, y, float(target[0]), float(target[1])) if view_clearance else 0.0
            if margin is None or not math.isfinite(margin):
                sight_blocked += 1
                continue
            # Lateral viewpoints can require a sharp turn away from the target
            # during approach even though the final yaw faces it.
            approach = math.atan2(y - base[1], x - base[0])
            turn = abs(math.remainder(yaw - approach, math.tau))
            if front and turn > math.radians(45):
                turn_blocked += 1
                continue
            penalty = (0.50 - extra) if wide else extra
            score = min(margin, 0.40) - abs(angle) * 0.008 - penalty * 0.6 - turn * 0.25
            candidates.append((score, x, y))
    summary = {"footprint_blocked": footprint_blocked, "sight_blocked": sight_blocked,
               "turn_blocked": turn_blocked, "path_checks": len(candidates),
               "target_distance_m": round(distance_to_target, 3),
               "target_x": round(float(target[0]), 3), "target_y": round(float(target[1]), 3),
               "surface_points": surface_count}
    if not candidates:
        raise VisualGoalError("observation_pose_not_free", **summary)
    for _, x, y in sorted(candidates, key=lambda row: -row[0]):
        if path_is_reachable(x, y):
            yaw = math.atan2(target[1] - y, target[0] - x)
            return VisualGoal(tuple(float(v) for v in target), (x, y, yaw), distance_to_target)
    raise VisualGoalError("observation_pose_unreachable", **summary)
