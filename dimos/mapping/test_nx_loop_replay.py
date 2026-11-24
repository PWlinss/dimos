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

import subprocess
import sys

import numpy as np

from dimos.mapping.nx_loop_backend import transform
from dimos.mapping.nx_loop_landmarks import resolve_bundle
from dimos.mapping.nx_loop_replay import replay


def test_replay_and_cli(tmp_path):
    rng = np.random.default_rng(10)
    base = np.column_stack((rng.uniform(-2, 2, (200, 2)), rng.uniform(0, 2, 200)))
    poses = np.array([[0.0, 0, 0], [3, 0, 0], [5, 0, 0], [5, 3, 0], [3, 3, 0], [0.7, 0, np.pi / 2]])
    scans = [base.copy()]
    for i in range(1, 5):
        scans.append(base + np.array([20 * i, 20 * i, 0]))
    scans.append(base + np.array([0.7, 0, 0]))
    result = replay(poses, scans)
    assert len(result.loops) == 1
    assert abs(result.poses[-1, 0]) < 0.05
    assert abs(result.poses[-1, 2] - np.pi / 2) < 0.05
    assert abs(result.project(poses[-1], 5)[0]) < 0.05
    np.testing.assert_allclose(result.points[-200:, :2], base[:, :2], atol=0.05)
    ref = base.copy()
    ref[:, :2] = transform(ref, [1, 2, 0])
    restored = replay(poses, scans, reference=ref, initial=[1, 2, 0])
    assert np.linalg.norm(restored.project(poses[-1], 5)[:2] - [1, 2]) < 0.08
    source, output = tmp_path / "in.npz", tmp_path / "out.npz"
    np.savez(
        source,
        timestamps=np.arange(6),
        poses=poses,
        points=np.concatenate(scans),
        offsets=np.arange(7) * 200,
        tags=poses[-1:],
        tag_anchors=[5],
        tag_names=["desk"],
    )
    subprocess.run(
        [sys.executable, "-m", "dimos.mapping.nx_loop_replay", str(source), str(output)], check=True
    )
    with np.load(output, allow_pickle=False) as data:
        assert len(data["loops"]) == 1
        assert abs(data["projected_tags"][0, 0]) < 0.05
        resolved = resolve_bundle(
            data["landmark_bundle"],
            data["poses"],
            str(data["graph_id"]),
            int(data["graph_revision"]),
        )
        np.testing.assert_allclose(resolved, data["projected_tags"])


def test_loop_rejects_wrong_yaw_and_inconsistent_reverse(monkeypatch):
    import types
    import dimos.mapping.nx_loop_replay as module

    poses = np.zeros((6, 3))
    scans = [np.zeros((40, 3)) for _ in poses]
    def match(pose):
        return types.SimpleNamespace(inliers=40, inlier_ratio=1.0, rmse=0.01,
                                     map_from_odom=np.array(pose))
    calls = []
    def align(*args):
        calls.append(1)
        return match([0, 0, 0.25])
    monkeypatch.setattr(module, "align_cloud", align)
    assert not replay(poses, scans).loops
    assert len(calls) == 1
    calls.clear()
    def inconsistent(*args):
        calls.append(1)
        return match([0, 0, 0.08] if len(calls) == 1 else [0, 0, 0.03])
    monkeypatch.setattr(module, "align_cloud", inconsistent)
    assert not replay(poses, scans).loops
    assert len(calls) == 2
