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

"""Offline planar point-cloud alignment and pose-graph correction.

The ICP and between-factor approach follows DimOS upstream loop_closure/pgo.py
and relocalization/lidar/relocalize.py (Apache-2.0, Dimensional Inc., 2026).
Poses are [x, y, yaw]; transforms map coordinates from right to left.
Alignment requires an approximate initial map-from-odom pose.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree


def compose(a, b):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array(
        [
            a[0] + c * b[0] - s * b[1],
            a[1] + s * b[0] + c * b[1],
            np.arctan2(np.sin(a[2] + b[2]), np.cos(a[2] + b[2])),
        ]
    )


def inverse(p):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([-c * p[0] - s * p[1], s * p[0] - c * p[1], -p[2]])


def transform(points, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.asarray(points)[:, :2] @ np.array([[c, s], [-s, c]]) + pose[:2]


@dataclass(frozen=True)
class Alignment:
    map_from_odom: np.ndarray
    inlier_ratio: float
    rmse: float
    inliers: int


def align_cloud(source_odom, target_map, initial_map_from_odom, max_distance=0.5, iterations=40):
    """Point-to-point ICP. Quality describes final nearest-neighbor correspondences.

    Repetitive geometry can yield a high score at the wrong location; caller must
    gate acceptance and provide an independently reasonable initial pose.
    """
    source = np.asarray(source_odom, dtype=float)
    target = np.asarray(target_map, dtype=float)
    pose = np.asarray(initial_map_from_odom, dtype=float).copy()
    if (
        source.ndim != 2
        or target.ndim != 2
        or source.shape[1] < 2
        or target.shape[1] < 2
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
        or pose.shape != (3,)
        or not np.isfinite(pose).all()
        or not np.isfinite(max_distance)
        or iterations < 1
    ):
        raise ValueError("invalid alignment input")
    source, target = source[:, :2], target[:, :2]
    if len(source) < 3 or len(target) < 3 or max_distance <= 0:
        raise ValueError(
            "alignment requires at least three points per cloud and positive max_distance"
        )
    tree = cKDTree(target)
    for _ in range(iterations):
        moved = transform(source, pose)
        distances, indices = tree.query(moved)
        mask = distances < max_distance
        if mask.sum() < 3:
            break
        a, b = moved[mask], target[indices[mask]]
        am, bm = a.mean(axis=0), b.mean(axis=0)
        u, _, vt = np.linalg.svd((a - am).T @ (b - bm))
        rot = vt.T @ u.T
        if np.linalg.det(rot) < 0:
            vt[-1] *= -1
            rot = vt.T @ u.T
        delta = np.array([*(bm - rot @ am), np.arctan2(rot[1, 0], rot[0, 0])])
        pose = compose(delta, pose)
        if np.linalg.norm(delta) < 1e-6:
            break
    distances, _ = tree.query(transform(source, pose))
    mask = distances < max_distance
    count = int(mask.sum())
    return Alignment(
        pose,
        count / len(source),
        float(np.sqrt(np.mean(distances[mask] ** 2))) if count else float("inf"),
        count,
    )


def optimize_anchors(odom_poses, loop_edges):
    """Optimize SE(2) anchors, fixing the first pose.

    loop_edges: iterable of (i, j, i_from_j, weight). i_from_j is the pose
    of anchor j in anchor i's frame; weight is a positive residual multiplier.
    Returns (corrected poses, latest map-from-odom).
    """
    poses = np.asarray(odom_poses, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("odom_poses must have shape (N, 3), N > 0")
    loop_edges = list(loop_edges)
    if not loop_edges:
        return poses.copy(), np.zeros(3)
    edges = [
        (i, i + 1, compose(inverse(poses[i]), poses[i + 1]), 1.0) for i in range(len(poses) - 1)
    ]
    for i, j, relative, weight in loop_edges:
        if not (
            0 <= i < len(poses)
            and 0 <= j < len(poses)
            and i != j
            and np.isfinite(weight)
            and weight > 0
            and np.asarray(relative).shape == (3,)
            and np.isfinite(relative).all()
        ):
            raise ValueError("invalid loop edge")
        edges.append((i, j, np.asarray(relative, dtype=float), weight))

    def residual(x):
        current = np.vstack((poses[0], x.reshape(-1, 3)))
        out = []
        for i, j, measurement, weight in edges:
            err = compose(inverse(measurement), compose(inverse(current[i]), current[j]))
            out.extend(weight * err)
        return out

    corrected = poses.copy()
    if len(poses) > 1 and edges:
        sparsity = lil_matrix((3 * len(edges), 3 * (len(poses) - 1)), dtype=int)
        for k, (i, j, _, _) in enumerate(edges):
            for node in (i, j):
                if node > 0:
                    sparsity[3 * k : 3 * k + 3, 3 * (node - 1) : 3 * node] = 1
        solution = least_squares(
            residual, poses[1:].ravel(), jac_sparsity=sparsity.tocsr(), max_nfev=80
        )
        if not solution.success:
            raise RuntimeError("pose graph optimization did not converge")
        corrected[1:] = solution.x.reshape(-1, 3)
    return corrected, compose(corrected[-1], inverse(poses[-1]))


def save_reference(path, map_points):
    """Save a separate numerical reference cloud; does not modify scene files."""
    np.savez_compressed(Path(path), points=np.asarray(map_points, dtype=float))


def load_reference(path):
    with np.load(Path(path), allow_pickle=False) as data:
        return data["points"]
