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

"""Offline keyframe-relative landmarks for a persisted planar pose graph.

Keyframe indices are meaningful only within the same saved graph. Callers must
persist the graph, its ID, ordered nodes and revision along with these records.
"""

import json

from dimos.mapping.nx_loop_backend import compose, inverse


def make_landmark(name, pose_map, keyframe_index, keyframe_pose_map, graph_id, revision):
    """Anchor an SE(2) map pose to a keyframe from the same graph revision."""
    if not name or not graph_id or keyframe_index < 0 or revision < 0:
        raise ValueError("name, graph ID, nonnegative keyframe index and revision required")
    return {
        "name": name,
        "graph_id": graph_id,
        "keyframe_index": keyframe_index,
        "anchor_revision": revision,
        "relative_pose": compose(inverse(keyframe_pose_map), pose_map).tolist(),
    }


def resolve_landmark(landmark, corrected_poses, graph_id, revision):
    """Resolve against ordered keyframes from the same graph at this revision."""
    if landmark["graph_id"] != graph_id or revision < landmark["anchor_revision"]:
        raise ValueError("landmark belongs to a different graph or a newer revision")
    index = landmark["keyframe_index"]
    if index < 0 or index >= len(corrected_poses):
        raise ValueError("landmark keyframe is unavailable")
    return compose(corrected_poses[index], landmark["relative_pose"])


def landmark_bundle(names, tags, anchors, odom_poses, graph_id, revision):
    """Encode odom tags relative to ordered odom keyframes for an NPZ asset."""
    if not graph_id or revision < 0:
        raise ValueError("graph ID and nonnegative revision required")
    if len(names) != len(tags) or len(tags) != len(anchors):
        raise ValueError("tag names, poses and anchors must have matching lengths")
    names = [str(name) for name in names]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("tag names must be nonempty and unique")
    records = []
    for name, pose, anchor in zip(names, tags, anchors, strict=True):
        index = int(anchor)
        if index != anchor or not 0 <= index < len(odom_poses):
            raise ValueError("invalid landmark keyframe index")
        records.append(make_landmark(name, pose, index, odom_poses[index], graph_id, revision))
    return json.dumps(
        {
            "version": 1,
            "graph_id": graph_id,
            "revision": revision,
            "keyframe_count": len(odom_poses),
            "landmarks": records,
        }
    )


def resolve_bundle(bundle_json, corrected_poses, graph_id, revision):
    """Resolve an NPZ landmark bundle against the matching ordered graph."""
    bundle = json.loads(str(bundle_json))
    if (
        bundle.get("version") != 1
        or bundle.get("graph_id") != graph_id
        or revision < bundle.get("revision", -1)
        or bundle.get("keyframe_count") != len(corrected_poses)
    ):
        raise ValueError("landmark bundle and graph do not match")
    return [
        resolve_landmark(record, corrected_poses, graph_id, revision)
        for record in bundle["landmarks"]
    ]
