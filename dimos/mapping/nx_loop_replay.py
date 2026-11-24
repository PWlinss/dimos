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

"""Offline replay for odom-registered XYZ scans; never controls a robot."""

import argparse
from dataclasses import dataclass
from uuid import uuid4

import numpy as np

from dimos.mapping.nx_loop_backend import align_cloud, compose, inverse, optimize_anchors, transform
from dimos.mapping.nx_loop_landmarks import landmark_bundle, resolve_bundle


@dataclass
class ReplayResult:
    poses: np.ndarray
    points: np.ndarray
    loops: list
    map_from_odom: np.ndarray
    corrections: np.ndarray

    def project(self, odom_pose, anchor):
        """Project an odom-frame patrol pose using its associated anchor index."""
        if not 0 <= anchor < len(self.corrections):
            raise IndexError("invalid anchor")
        return compose(self.corrections[anchor], odom_pose)


def _sample(points, limit):
    return points[np.linspace(0, len(points) - 1, min(len(points), limit), dtype=int)]


def replay(
    poses,
    scans,
    *,
    min_separation=5,
    search_radius=3.0,
    max_candidates=3,
    max_points=1000,
    min_inliers=30,
    min_ratio=0.55,
    max_rmse=0.15,
    max_distance=0.8,
    iterations=30,
    reference=None,
    initial=None,
):
    """Detect bounded revisit candidates and correct scans independently.

    scans are already expressed in odom; all timestamps must be paired by the
    caller. ICP is local; quality thresholds require calibration on real data.
    """
    poses = np.asarray(poses, dtype=float)
    if (
        poses.ndim != 2
        or poses.shape[1] != 3
        or len(poses) != len(scans)
        or len(poses) == 0
        or not np.isfinite(poses).all()
    ):
        raise ValueError("expected one [x,y,yaw] pose per scan")
    scans = [np.asarray(s, dtype=float) for s in scans]
    if any(s.ndim != 2 or s.shape[1] != 3 or len(s) < 3 or not np.isfinite(s).all() for s in scans):
        raise ValueError("each scan must contain at least three XYZ points")
    loops = []
    for j in range(min_separation, len(poses)):
        distances = np.linalg.norm(poses[: j - min_separation + 1, :2] - poses[j, :2], axis=1)
        candidates = np.flatnonzero(distances <= search_radius)
        candidates = candidates[np.argsort(distances[candidates])[:max_candidates]]
        for i in candidates:
            a, b = _sample(scans[j], max_points), _sample(scans[i], max_points)
            # Initial correction translates the revisit to the candidate anchor.
            guess = np.array([*(poses[i, :2] - poses[j, :2]), 0.0])
            match = align_cloud(a, b, guess, max_distance, iterations)
            if (
                match.inliers < min_inliers
                or match.inlier_ratio < min_ratio
                or match.rmse > max_rmse
            ):
                continue
            # Evaluate shifts at the robot, not the arbitrary odom origin.
            moved = compose(match.map_from_odom, poses[j])
            yaw = moved[2] - poses[j, 2]
            yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
            if (
                np.linalg.norm(moved[:2] - poses[j, :2]) > max_distance
                or abs(yaw) > np.deg2rad(10)
            ):
                continue
            reverse = align_cloud(b, a, inverse(guess), max_distance, iterations)
            cycle = compose(reverse.map_from_odom, match.map_from_odom)
            cycled = compose(cycle, poses[j])
            yaw_error = cycled[2] - poses[j, 2]
            yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
            if (
                reverse.inliers < min_inliers
                or reverse.inlier_ratio < min_ratio
                or reverse.rmse > max_rmse
                or np.linalg.norm(cycled[:2] - poses[j, :2]) > 0.2
                or abs(yaw_error) > np.deg2rad(5)
            ):
                continue
            relative = compose(inverse(poses[i]), moved)
            loops.append((int(i), j, relative, 3.0))
            break
    corrected, _ = optimize_anchors(poses, loops)
    corrections = np.array([compose(c, inverse(o)) for c, o in zip(corrected, poses, strict=True)])
    clouds = []
    for scan, correction in zip(scans, corrections, strict=True):
        clouds.append(np.column_stack((transform(scan, correction), scan[:, 2])))
    points = np.concatenate(clouds)
    if reference is not None:
        match = align_cloud(
            _sample(scans[0], max_points),
            _sample(np.asarray(reference), max_points),
            np.zeros(3) if initial is None else initial,
            max_distance,
            iterations,
        )
        if match.inliers < min_inliers or match.inlier_ratio < min_ratio or match.rmse > max_rmse:
            raise ValueError("saved-scene alignment failed quality gates")
        points[:, :2] = transform(points, match.map_from_odom)
        corrected = np.array([compose(match.map_from_odom, p) for p in corrected])
        corrections = np.array([compose(match.map_from_odom, p) for p in corrections])
    return ReplayResult(corrected, points, loops, corrections[-1], corrections)


def main():
    parser = argparse.ArgumentParser(
        description="Offline planar loop closure and scene replay.",
        epilog=(
            "Input NPZ: timestamps (N,), poses (N,3) x/y/yaw, odom XYZ points (M,3), "
            "integer scan offsets (N+1,); optional tags (K,3), integer tag_anchors (K,), "
            "and tag_names (K,). Output NPZ contains corrected points, poses, corrections, "
            "loops and projected tags. Named tags also persist landmark_bundle, graph_id "
            "and graph_revision with the ordered graph poses. A previous output NPZ can "
            "be reused as --reference."
        ),
    )
    parser.add_argument("input", help="input scan NPZ")
    parser.add_argument("output", help="output graph and map NPZ")
    parser.add_argument("--reference", help="reference NPZ containing map-frame points")
    parser.add_argument(
        "--initial",
        type=float,
        nargs=3,
        default=[0, 0, 0],
        metavar=("X", "Y", "YAW"),
        help="approximate initial map-from-odom pose for reference alignment (default: 0 0 0)",
    )
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        timestamps, poses, points, offsets = (
            data[k] for k in ("timestamps", "poses", "points", "offsets")
        )
        if (
            len(timestamps) != len(poses)
            or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)
        ):
            raise ValueError("timestamps must be strictly increasing and paired with poses")
        if (
            offsets.ndim != 1
            or not np.issubdtype(offsets.dtype, np.integer)
            or len(offsets) != len(poses) + 1
            or offsets[0] != 0
            or offsets[-1] != len(points)
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError("invalid scan offsets")
        if "tags" in data or "tag_anchors" in data or "tag_names" in data:
            if "tags" not in data or "tag_anchors" not in data:
                raise ValueError("tags and tag_anchors must both be present")
            tags, anchors = data["tags"], data["tag_anchors"]
            if (
                tags.ndim != 2
                or tags.shape[1] != 3
                or not np.isfinite(tags).all()
                or anchors.ndim != 1
                or not np.issubdtype(anchors.dtype, np.integer)
                or len(tags) != len(anchors)
                or np.any(anchors < 0)
                or np.any(anchors >= len(poses))
            ):
                raise ValueError("invalid tag positions or anchor indices")
        scans = [points[offsets[i] : offsets[i + 1]] for i in range(len(poses))]
        reference = None
        if args.reference:
            with np.load(args.reference, allow_pickle=False) as saved:
                reference = saved["points"]
        result = replay(poses, scans, reference=reference, initial=args.initial)
        output = dict(
            points=result.points,
            poses=result.poses,
            corrections=result.corrections,
            map_from_odom=result.map_from_odom,
            loops=np.array([[i, j] for i, j, _, _ in result.loops], dtype=int).reshape(-1, 2),
        )
        if "tags" in data or "tag_anchors" in data or "tag_names" in data:
            output["projected_tags"] = np.array(
                [result.project(p, int(i)) for p, i in zip(tags, anchors, strict=True)]
            ).reshape(-1, 3)
            if "tag_names" in data:
                graph_id, revision = str(uuid4()), 0
                bundle = landmark_bundle(
                    data["tag_names"], tags, anchors, poses, graph_id, revision
                )
                output["graph_id"] = np.asarray(graph_id)
                output["graph_revision"] = np.asarray(revision)
                output["landmark_bundle"] = np.asarray(bundle)
                output["projected_tags"] = np.asarray(
                    resolve_bundle(bundle, result.poses, graph_id, revision)
                ).reshape(-1, 3)
        np.savez_compressed(args.output, **output)


if __name__ == "__main__":
    main()
