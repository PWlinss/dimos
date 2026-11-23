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

import numpy as np
import pytest

import dimos.mapping.nx_loop_backend as backend
from dimos.mapping.nx_loop_backend import (
    align_cloud,
    compose,
    inverse,
    load_reference,
    optimize_anchors,
    save_reference,
    transform,
)


def test_alignment_graph_and_persistence(tmp_path):
    rng = np.random.default_rng(43)
    source = rng.uniform(-2, 2, (300, 2))
    truth = np.array([0.2, -0.1, 0.08])
    target = transform(source, truth)
    path = tmp_path / "map.npz"
    save_reference(path, target)
    result = align_cloud(source, load_reference(path), [0, 0, 0])
    assert result.inlier_ratio > 0.99
    assert result.rmse < 1e-5
    np.testing.assert_allclose(result.map_from_odom, truth, atol=1e-5)
    no_match = align_cloud(source, target + 50, [0, 0, 0])
    assert no_match.inliers == 0 and np.isinf(no_match.rmse)
    poses = np.array([[0.0, 0, 0], [1, 0, 0], [2.2, 0, 0]])
    corrected, map_from_odom = optimize_anchors(poses, [(0, 2, [2.0, 0, 0], 10.0)])
    assert abs(corrected[-1, 0] - 2) < 0.01
    np.testing.assert_allclose(compose(map_from_odom, poses[-1]), corrected[-1])
    np.testing.assert_allclose(compose(inverse(truth), truth), [0, 0, 0], atol=1e-12)


def test_graph_nonconvergence_fails_closed(monkeypatch):
    def no_convergence(*args, **kwargs):
        assert kwargs["max_nfev"] == 80
        return type("Result", (), {"success": False})()

    monkeypatch.setattr(backend, "least_squares", no_convergence)
    with pytest.raises(RuntimeError, match="did not converge"):
        optimize_anchors([[0, 0, 0], [1, 0, 0]], [(0, 1, [1, 0, 0], 1)])
