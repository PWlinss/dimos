#!/usr/bin/env python3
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


import cv2
import numpy as np
import pytest
from scipy import ndimage

from dimos.mapping.occupancy.inflation import simple_inflate
from dimos.mapping.occupancy.visualizations import visualize_occupancy_grid
from dimos.msgs.nav_msgs.OccupancyGrid import OccupancyGrid
from dimos.utils.data import get_data


def test_inflation(occupancy) -> None:
    expected = cv2.imread(get_data("inflation_simple.png"), cv2.IMREAD_COLOR)

    og = simple_inflate(occupancy, 0.2)

    result = visualize_occupancy_grid(og, "rainbow")
    np.testing.assert_array_equal(result.data, expected)


def test_inflation_matches_scipy_at_edges_and_unknown_cells() -> None:
    rng = np.random.default_rng(3)
    for shape in ((0, 0), (0, 3), (3, 0), (1, 1), (1, 9), (9, 1), (2, 3), (33, 47)):
        for radius in (-0.01, 0.0, 0.01, 0.1, 0.11, 0.35):
            data = rng.choice([-1, 0, 49, 99, 100, 127], size=shape).astype(np.int8)
            grid = OccupancyGrid(data, resolution=0.05, frame_id="odom", ts=123.0)
            cells = int(np.ceil(radius / grid.resolution))
            y, x = np.ogrid[-cells : cells + 1, -cells : cells + 1]
            kernel = (x**2 + y**2 <= cells**2).astype(np.uint8)
            expected = data.copy()
            expected[ndimage.binary_dilation(data >= 100, structure=kernel)] = 100

            actual = simple_inflate(grid, radius)
            np.testing.assert_array_equal(actual.grid, expected)
            assert actual.resolution == grid.resolution
            assert actual.origin == grid.origin
            assert actual.frame_id == grid.frame_id
            assert actual.ts == grid.ts

    with pytest.raises(RuntimeError, match="structure must not be empty"):
        simple_inflate(OccupancyGrid(np.zeros((2, 2), dtype=np.int8), resolution=0.05), -0.1)
