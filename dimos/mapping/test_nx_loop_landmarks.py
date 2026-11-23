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

from pathlib import Path
import tempfile

import numpy as np


def test_npz_bundle():
    from dimos.mapping.nx_loop_landmarks import landmark_bundle, resolve_bundle

    poses = np.array([[1.0, 0.0, 0.0], [4.0, 1.0, 0.0]])
    bundle = landmark_bundle(["A", "B"], [[2.0, 0.0, 0.0], [5.0, 1.0, 0.0]], [0, 1], poses, "g", 0)
    corrected = np.array([[1.0, 1.0, np.pi / 2], [6.0, 1.0, 0.0]])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "scene.npz"
        np.savez_compressed(path, poses=corrected, landmark_bundle=bundle)
        with np.load(path, allow_pickle=False) as saved:
            result = resolve_bundle(saved["landmark_bundle"], saved["poses"], "g", 0)
    np.testing.assert_allclose(result, [[1.0, 2.0, np.pi / 2], [7.0, 1.0, 0.0]])
    try:
        resolve_bundle(bundle, corrected, "another-graph", 0)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong graph accepted")
