# Copyright 2025 Dimensional Inc.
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

"""Opt-in, isolated CPU shadow replay of odom-registered NX scans."""

from dataclasses import dataclass
import math
import threading

import numpy as np
from scipy.spatial import cKDTree
from reactivex.disposable import Disposable

from dimos.core.core import rpc
from dimos.core.module import Module, ModuleConfig
from dimos.core.stream import In, Out
from dimos.mapping.nx_loop_backend import (
    Alignment,
    align_cloud,
    compose,
    load_reference,
    save_reference,
    transform,
)
from dimos.mapping.nx_loop_replay import replay
from dimos.msgs.geometry_msgs import PoseStamped
from dimos.msgs.sensor_msgs import PointCloud2
from dimos.utils.logging_config import setup_logger

logger = setup_logger()
MAX_REFERENCE_POINTS = 20000


def _align_local(source, target, initial, cap_deg, max_distance=0.5, iterations=20):
    if cap_deg is None:
        return align_cloud(source, target, initial, max_distance=max_distance, iterations=iterations)
    candidate = align_cloud(
        source, target, initial, max_distance=max_distance, iterations=iterations
    )
    pose = np.asarray(initial, dtype=float).copy()
    yaw = candidate.map_from_odom[2]
    cap = np.deg2rad(cap_deg)
    pose[2] = np.clip(np.arctan2(np.sin(yaw), np.cos(yaw)), -cap, cap)
    source, target = np.asarray(source)[:, :2], np.asarray(target)[:, :2]
    tree = cKDTree(target)
    for _ in range(iterations):
        moved = transform(source, pose)
        distances, indices = tree.query(moved)
        mask = distances < max_distance
        if mask.sum() < 3:
            break
        delta = (target[indices[mask]] - moved[mask]).mean(axis=0)
        pose[:2] += delta
        if np.linalg.norm(delta) < 1e-6:
            break
    distances, _ = tree.query(transform(source, pose))
    mask = distances < max_distance
    count = int(mask.sum())
    return Alignment(
        pose, count / len(source),
        float(np.sqrt(np.mean(distances[mask] ** 2))) if count else float("inf"),
        count,
    )


def _bounded(points, limit):
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit, dtype=int)]


@dataclass
class Config(ModuleConfig):
    publish_navigation: bool = False
    reference_path: str = ""
    interval: float = 2.0
    max_keyframes: int = 40
    max_points: int = 500
    max_pose_age: float = 0.25
    tracking_interval: float = 0.25
    stationary_translation: float = 0.01
    stationary_yaw: float = 0.02
    local_yaw_cap_deg: float | None = None


class NXLoopShadowMapper(Module):
    default_config = Config
    config: Config
    lidar: In[PointCloud2]
    odom: In[PoseStamped]
    shadow_global_map: Out[PointCloud2]
    shadow_map_odom: Out[PoseStamped]
    navigation_odom: Out[PoseStamped]
    navigation_lidar: Out[PointCloud2]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lock = threading.Lock()
        self._latest_pose = None
        self._navigation_correction = None
        self._poses = []
        self._scans = []
        self._result = None
        self._last_time = 0.0
        self._busy = False
        self._reference = None
        self._session_alignment = None
        self._map_points = None
        self._worker = None
        self._stopping = False
        self._recent = []
        self._local = np.zeros(3)
        self._global = np.zeros(3)
        self._last_tracking = 0.0
        self._last_map_time = 0.0
        self._mismatch_since = None
        self._candidate = None
        self._tracked_pose = None
        self._last_diagnostic = 0.0
        self._last_graph_rejection = 0.0

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_lock", None)
        state.pop("_worker", None)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._lock = threading.Lock()
        self._worker = None

    @rpc
    def start(self):
        cap = self.config.local_yaw_cap_deg
        if cap is not None:
            if not np.isfinite(cap) or not 0 < cap <= 180:
                raise ValueError("local_yaw_cap_deg must be finite and in (0, 180]")
            logger.info("NX shadow local yaw cap: %s degrees", cap)
        reference = (
            _bounded(load_reference(self.config.reference_path), MAX_REFERENCE_POINTS)
            if self.config.reference_path
            else None
        )
        with self._lock:
            self._latest_pose = None
            self._navigation_correction = None
            self._poses, self._scans = [], []
            self._result = self._map_points = self._session_alignment = None
            self._last_time = self._last_tracking = 0.0
            self._recent = []
            self._last_map_time = 0.0
            self._mismatch_since = self._candidate = None
            self._tracked_pose = None
            self._last_diagnostic = 0.0
            self._last_graph_rejection = 0.0
            self._local = np.zeros(3)
            self._global = np.zeros(3)
            self._busy = self._stopping = False
            self._reference = reference
        if self._reference is not None:
            logger.info("NX shadow relocalization assumes initial map-from-odom pose [0, 0, 0]")
        super().start()
        self._disposables.add(Disposable(self.odom.subscribe(self._on_odom)))
        self._disposables.add(Disposable(self.lidar.subscribe(self._on_lidar)))

    @rpc
    def stop(self):
        with self._lock:
            self._stopping = True
            worker = self._worker
        if worker is not None:
            worker.join()
        super().stop()

    def _on_odom(self, pose):
        with self._lock:
            self._latest_pose = pose
            correction = self._navigation_correction
            if not (self.config.publish_navigation and correction is not None and not self._stopping):
                return
            q = pose.orientation
            if pose.frame_id != "odom" or pose.ts is None or not np.isfinite(
                [pose.ts, pose.x, pose.y, pose.z, q.x, q.y, q.z, q.w]
            ).all():
                return
            xy = transform(np.array([[pose.x, pose.y]]), correction)[0]
            c, s = math.cos(correction[2] / 2), math.sin(correction[2] / 2)
            self.navigation_odom.publish(PoseStamped(
                ts=pose.ts, frame_id="map", position=[xy[0], xy[1], pose.z],
                orientation=[c*q.x-s*q.y, s*q.x+c*q.y, c*q.z+s*q.w, c*q.w-s*q.z],
            ))

    def _on_lidar(self, scan):
        if scan.frame_id != "odom" or scan.ts is None:
            return
        with self._lock:
            pose = self._latest_pose
            if (
                self._stopping
                or self._busy
                or pose is None
                or abs(scan.ts - pose.ts) > self.config.max_pose_age
                or scan.ts <= self._last_tracking
                or scan.ts - self._last_tracking < self.config.tracking_interval
            ):
                return
            p = np.array([pose.x, pose.y, pose.yaw])
            self._last_tracking = scan.ts
            self._busy = True
            self._worker = threading.Thread(
                target=self._process, args=(p, scan, scan.ts, pose.z), daemon=True
            )
            self._worker.start()

    def _process(self, pose, scan, ts, z):
        try:
            held = False
            if self._tracked_pose is not None and self._result is not None:
                delta = pose - self._tracked_pose
                held = (
                    np.linalg.norm(delta[:2]) < self.config.stationary_translation
                    and abs(math.atan2(math.sin(delta[2]), math.cos(delta[2])))
                    < self.config.stationary_yaw
                )
            if held:
                self._mismatch_since = self._candidate = None
                self._diagnostic(ts, pose, "held", None, self._session_alignment)
                self._publish_pose(pose, ts, z, self._session_alignment)
                self._refresh_navigation_map(scan)
                self._publish_navigation_scan(scan)
                return
            points = scan.pointcloud_tensor.point["positions"].cpu().numpy()
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) < 30:
                return
            points = _bounded(points, self.config.max_points).copy()
            alignment = self._session_alignment
            reference_match = None
            if self._reference is not None and alignment is None:
                match = align_cloud(
                    points,
                    _bounded(self._reference, self.config.max_points),
                    np.zeros(3),
                    max_distance=0.8,
                    iterations=30,
                )
                reference_match = match
                if match.inliers < 30 or match.inlier_ratio < 0.55 or match.rmse > 0.15:
                    self._diagnostic(ts, pose, "relocalization_rejected", match, None)
                    return
                alignment = match.map_from_odom
            if alignment is None:
                alignment = np.zeros(3)

            local = self._local
            accepted = True
            match = None
            reseeded = False
            if self._recent:
                match = _align_local(
                    points, np.concatenate(self._recent), local, self.config.local_yaw_cap_deg,
                    max_distance=0.5, iterations=20
                )
                accepted = self._acceptable(match, local, pose)
                if not accepted:
                    if self._mismatch_since is None:
                        self._mismatch_since = ts
                    if ts - self._mismatch_since >= 2.0:
                        candidate = self._candidate
                        if (
                            candidate is not None
                            and ts - candidate[0] <= 1.0
                            and np.linalg.norm(pose[:2] - candidate[1][:2]) <= 1.0
                        ):
                            match = _align_local(
                                points, candidate[2], local, self.config.local_yaw_cap_deg,
                                max_distance=0.5, iterations=20
                            )
                            accepted = self._acceptable(match, local, pose)
                            reseeded = accepted
                        if not accepted:
                            predicted = np.column_stack((transform(points, local), points[:, 2]))
                            self._candidate = (ts, pose.copy(), predicted)
                if accepted:
                    local = match.map_from_odom
            local_points = np.column_stack((transform(points, local), points[:, 2]))
            local_pose = compose(local, pose)
            if accepted:
                if reseeded:
                    self._recent = [self._candidate[2], local_points]
                else:
                    self._recent = [*self._recent[-4:], local_points]
                self._local = local
                self._tracked_pose = pose.copy()
                self._mismatch_since = self._candidate = None
            graph_due = ts - self._last_time >= self.config.interval
            if self._poses:
                d = local_pose - self._poses[-1]
                graph_due &= (
                    np.linalg.norm(d[:2]) >= 0.4
                    or abs(math.atan2(math.sin(d[2]), math.cos(d[2]))) >= 0.25
                )
            graph_updated = accepted and graph_due and len(self._poses) < self.config.max_keyframes
            if graph_updated:
                poses, scans = [*self._poses, local_pose], [*self._scans, local_points]
                self._last_time = ts
                try:
                    result = replay(poses, scans, max_points=self.config.max_points)
                except RuntimeError:
                    logger.exception("NX shadow graph optimization failed; retaining last graph")
                    graph_updated = False
                else:
                    self._poses, self._scans = poses, scans
                    before = compose(self._global, local_pose)
                    proposed = compose(result.map_from_odom, local_pose)
                    shift = np.linalg.norm(proposed[:2] - before[:2])
                    yaw = proposed[2] - before[2]
                    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
                    if shift > 0.8 or abs(yaw) > math.radians(10):
                        graph_updated = False
                        if ts - self._last_graph_rejection >= 5.0:
                            logger.info(
                                "NX shadow graph rejected shift_m=%.3f yaw_deg=%.3f loops=%s",
                                shift,
                                math.degrees(yaw),
                                [(i, j) for i, j, _, _ in result.loops],
                            )
                            self._last_graph_rejection = ts
                    else:
                        self._result = result
                        self._global = result.map_from_odom
                    if len(poses) == self.config.max_keyframes:
                        logger.info(
                            "NX shadow graph keyframe limit reached; local tracking continues"
                        )
            status = "initialized" if reference_match is not None else (
                "accepted" if accepted else "rejected"
            )
            self._diagnostic(ts, pose, status, reference_match or match, alignment,
                             force=reference_match is not None)
            if self._result is None:
                return
            with self._lock:
                if self._stopping:
                    return
                self._session_alignment = alignment
            if accepted and (graph_updated or ts - self._last_map_time >= 1.0):
                mapped = np.column_stack(
                    (transform(self._result.points, alignment), self._result.points[:, 2])
                )
                recent = np.concatenate(self._recent)
                recent = np.column_stack(
                    (transform(recent, compose(alignment, self._global)), recent[:, 2])
                )
                output = np.concatenate((mapped, recent))
                if self._reference is not None:
                    output = np.concatenate((self._reference, output))
                output = _bounded(output, MAX_REFERENCE_POINTS)
                correction = compose(alignment, compose(self._global, self._local)).copy()
                map_output = self._navigation_map_overlay(output, scan, correction) if (
                    self.config.publish_navigation
                ) else output
                with self._lock:
                    if self._stopping:
                        return
                    self._map_points = output
                    self._last_map_time = ts
                    self.shadow_global_map.publish(
                        PointCloud2.from_numpy(map_output, frame_id="map", timestamp=ts)
                    )
                    if self.config.publish_navigation:
                        self._navigation_correction = correction
            self._refresh_navigation_map(scan)
            self._publish_pose(pose, ts, z, alignment)
            self._publish_navigation_scan(scan)
        except Exception:
            logger.exception("NX shadow replay failed; no corrected output published")
        finally:
            with self._lock:
                self._busy = False

    @staticmethod
    def _navigation_map_overlay(base, scan, correction):
        points = scan.pointcloud_tensor.point["positions"].cpu().numpy()
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) < 30:
            return base
        points = _bounded(points, 3000)
        current = np.column_stack((transform(points, correction), points[:, 2]))
        return np.concatenate((base, current))

    def _refresh_navigation_map(self, scan):
        if not self.config.publish_navigation:
            return
        with self._lock:
            if (self._stopping or self._navigation_correction is None or self._map_points is None
                    or scan.ts - self._last_map_time < 1.0):
                return
            correction = self._navigation_correction
            base = self._map_points
        points = scan.pointcloud_tensor.point["positions"].cpu().numpy()
        if np.isfinite(points).all(axis=1).sum() < 30:
            return
        output = self._navigation_map_overlay(base, scan, correction)
        with self._lock:
            if self._stopping:
                return
            self.shadow_global_map.publish(
                PointCloud2.from_numpy(output, frame_id="map", timestamp=scan.ts)
            )
            self._last_map_time = scan.ts

    def _publish_navigation_scan(self, scan):
        if not self.config.publish_navigation:
            return
        with self._lock:
            correction = self._navigation_correction
            if correction is None or self._stopping:
                return
        points = scan.pointcloud_tensor.point["positions"].cpu().numpy()
        points = points[np.isfinite(points).all(axis=1)]
        mapped = np.column_stack((transform(points, correction), points[:, 2]))
        self.navigation_lidar.publish(
            PointCloud2.from_numpy(mapped, frame_id="map", timestamp=scan.ts)
        )

    def _publish_pose(self, pose, ts, z, alignment):
        corrected = compose(alignment, compose(self._global, compose(self._local, pose)))
        with self._lock:
            if self._stopping:
                return
        self.shadow_map_odom.publish(
            PoseStamped(
                ts=ts,
                frame_id="map",
                position=[corrected[0], corrected[1], z],
                orientation=[0.0, 0.0, math.sin(corrected[2] / 2), math.cos(corrected[2] / 2)],
            )
        )

    def _diagnostic(self, ts, pose, status, match, alignment, force=False):
        if not force and ts - self._last_diagnostic < 5.0:
            return
        self._last_diagnostic = ts
        logger.info(
            "NX shadow tracking status=%s ts=%.3f raw=%s local=%s graph=%s "
            "alignment=%s inliers=%s ratio=%s rmse=%s",
            status,
            ts,
            pose.tolist(),
            self._local.tolist(),
            self._global.tolist(),
            None if alignment is None else alignment.tolist(),
            None if match is None else match.inliers,
            None if match is None else match.inlier_ratio,
            None if match is None else match.rmse,
        )

    @staticmethod
    def _acceptable(match, initial, pose):
        predicted = compose(initial, pose)
        corrected = compose(match.map_from_odom, pose)
        angle = corrected[2] - predicted[2]
        return (
            match.inliers >= 30
            and match.inlier_ratio >= 0.55
            and match.rmse <= 0.15
            and np.linalg.norm(corrected[:2] - predicted[:2]) <= 0.3
            and abs(math.atan2(math.sin(angle), math.cos(angle))) <= 0.2
        )

    @rpc
    def save_shadow_reference(self, path: str) -> str:
        with self._lock:
            if self._map_points is None:
                raise RuntimeError("No aligned shadow map is available")
            points = self._map_points
        save_reference(path, points)
        return path
