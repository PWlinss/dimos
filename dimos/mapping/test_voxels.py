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

from collections.abc import Callable, Generator
import threading
import time

import numpy as np
import open3d as o3d  # type: ignore[import-untyped]
import open3d.core as o3c  # type: ignore[import-untyped]
import pytest

from dimos.core.transport import LCMTransport
from dimos.mapping.voxels import VoxelGridMapper
from dimos.msgs.geometry_msgs import PoseStamped
from dimos.msgs.sensor_msgs import PointCloud2
from dimos.utils.data import get_data
from dimos.utils.testing.moment import OutputMoment
from dimos.utils.testing.replay import TimedSensorReplay
from dimos.utils.testing.test_moment import Go2Moment


def test_near_field_updates_preserve_far_columns() -> None:
    mapper = VoxelGridMapper(device="CPU:0", frame_id="odom", voxel_size=1.0,
                             block_count=1000, update_radius_m=5.0)

    def scan(x: float, z: float, ts: float, frame: str = "odom") -> PointCloud2:
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(np.array([[x, 0.0, z]]))
        return PointCloud2(pc, frame_id=frame, ts=ts)

    def pose(x: float, ts: float, frame: str = "odom") -> PoseStamped:
        return PoseStamped(position=[x, 0.0, 0.0], frame_id=frame, ts=ts)

    try:
        assert not mapper._integrate_frame(scan(6.0, 1.0, 10.0))
        assert mapper.size() == 0
        mapper._on_odom(pose(6.0, 10.0))
        assert mapper._integrate_frame(scan(6.0, 1.0, 10.0))
        old = {tuple(row) for row in mapper._active_keys()}
        mapper._on_odom(pose(0.0, 11.0))
        mixed = o3d.geometry.PointCloud()
        mixed.points = o3d.utility.Vector3dVector(np.array([[1.0, 0.0, 3.0], [6.0, 0.0, 2.0]]))
        assert mapper._integrate_frame(PointCloud2(mixed, frame_id="odom", ts=11.0))
        old.add((1, 0, 3))
        assert {tuple(row) for row in mapper._active_keys()} == old
        assert not mapper._integrate_frame(scan(6.0, 2.0, 11.0))
        assert not mapper._integrate_frame(scan(6.0, 2.0, 12.0))
        assert not mapper._integrate_frame(scan(6.0, 2.0, 11.0, "map"))
        assert {tuple(row) for row in mapper._active_keys()} == old
        assert mapper._latest_frame_ts == 11.0
        mapper._on_odom(pose(6.0, 13.0, "map"))
        assert not mapper._integrate_frame(scan(6.0, 2.0, 13.0))
        mapper._on_odom(pose(6.0, 14.0))
        assert mapper._integrate_frame(scan(6.0, 2.0, 14.0))
        assert {tuple(row) for row in mapper._active_keys()} == {(6, 0, 2), (1, 0, 3)}
    finally:
        mapper.stop()


@pytest.fixture
def mapper() -> Generator[VoxelGridMapper, None, None]:
    mapper = VoxelGridMapper()
    yield mapper
    mapper.stop()


def test_voxel_map_save_load_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    source = VoxelGridMapper(device="CPU:0")
    target = VoxelGridMapper(device="CPU:0")
    keys = np.array([[-4, 2, 7], [0, 1, 2], [8, -3, 5]], dtype=np.int32)
    source._voxel_hashmap.activate(o3c.Tensor(keys, o3c.int32, source._dev))
    path = tmp_path / "map.npz"
    try:
        source.save_map(str(path))
        target.load_map(str(path))
        assert {tuple(row) for row in source._active_keys()} == {
            tuple(row) for row in target._active_keys()
        }
        assert target.size() == len(keys)
    finally:
        source.stop()
        target.stop()


def test_voxel_map_rejects_empty_snapshot(tmp_path) -> None:  # type: ignore[no-untyped-def]
    mapper = VoxelGridMapper(device="CPU:0")
    try:
        with pytest.raises(ValueError, match="empty"):
            mapper.save_map(str(tmp_path / "empty.npz"))
    finally:
        mapper.stop()


def test_cached_getter_takes_map_lock_before_cache_lock(mapper: VoxelGridMapper) -> None:
    underlying_lock = threading.RLock()
    map_lock_attempted = threading.Event()

    class LockProbe:
        def __enter__(self):  # type: ignore[no-untyped-def]
            map_lock_attempted.set()
            underlying_lock.acquire()
            return self

        def __exit__(self, *_args: object) -> None:
            underlying_lock.release()

    cache_lock = threading.Lock()
    mapper._map_lock = LockProbe()  # type: ignore[assignment]
    mapper._lock__get_global_pointcloud2_cached = cache_lock

    underlying_lock.acquire()
    getter = threading.Thread(target=mapper.get_global_pointcloud2)
    getter.start()
    cache_was_unlocked = False
    try:
        assert map_lock_attempted.wait(timeout=1)
        cache_was_unlocked = cache_lock.acquire(blocking=False)
        if cache_was_unlocked:
            cache_lock.release()
    finally:
        underlying_lock.release()
    getter.join(timeout=2)
    assert not getter.is_alive(), "cached getter did not finish after map lock release"
    assert cache_was_unlocked, "getter held a cache lock while waiting for the map lock"


@pytest.mark.parametrize("field,value", [("frame_id", "map"), ("voxel_size", 0.1)])
def test_voxel_map_rejects_metadata_mismatch(tmp_path, field: str, value: object) -> None:
    source = VoxelGridMapper(device="CPU:0")
    target = VoxelGridMapper(device="CPU:0")
    keys = np.array([[1, 2, 3]], dtype=np.int32)
    source._voxel_hashmap.activate(o3c.Tensor(keys, o3c.int32, source._dev))
    path = tmp_path / "map.npz"
    try:
        source.save_map(str(path))
        setattr(target.config, field, value)
        with pytest.raises(ValueError, match="mismatch"):
            target.load_map(str(path))
    finally:
        source.stop()
        target.stop()


class Go2MapperMoment(Go2Moment):
    global_map: OutputMoment[PointCloud2] = OutputMoment(LCMTransport("/global_map", PointCloud2))


MomentFactory = Callable[[float, bool], Go2MapperMoment]


@pytest.fixture
def moment() -> Generator[MomentFactory, None, None]:
    instances: list[Go2MapperMoment] = []

    def get_moment(ts: float, publish: bool = True) -> Go2MapperMoment:
        m = Go2MapperMoment()
        m.seek(ts)
        if publish:
            m.publish()
        instances.append(m)
        return m

    yield get_moment
    for m in instances:
        m.stop()


@pytest.fixture
def moment1(moment: MomentFactory) -> Go2MapperMoment:
    return moment(10, False)


@pytest.fixture
def moment2(moment: MomentFactory) -> Go2MapperMoment:
    return moment(85, False)


@pytest.mark.tool
def two_perspectives_loop(moment: MomentFactory) -> None:
    while True:
        moment(10, True)
        time.sleep(1)
        moment(85, True)
        time.sleep(1)


@pytest.mark.tool
def test_carving(
    mapper: VoxelGridMapper, moment1: Go2MapperMoment, moment2: Go2MapperMoment
) -> None:
    lidar_frame1 = moment1.lidar.value
    assert lidar_frame1 is not None

    lidar_frame2 = moment2.lidar.value
    assert lidar_frame2 is not None

    # Carving mapper (default, carve_columns=True)
    mapper.add_frame(lidar_frame1)
    mapper.add_frame(lidar_frame2)
    count_carving = mapper.size()

    voxel_size = mapper.config.voxel_size
    pts1 = np.asarray(lidar_frame1.pointcloud.points)
    pts2 = np.asarray(lidar_frame2.pointcloud.points)
    combined_vox = np.floor(np.vstack([pts1, pts2]) / voxel_size).astype(np.int64)
    count_additive = np.unique(combined_vox, axis=0).shape[0]

    print("\n=== Carving comparison ===")
    print(f"Additive (no carving): {count_additive}")
    print(f"With carving: {count_carving}")
    print(f"Voxels carved: {count_additive - count_carving}")

    # Carving should result in fewer voxels
    assert count_carving < count_additive, (
        f"Carving should remove some voxels. Additive: {count_additive}, Carving: {count_carving}"
    )


def test_injest_a_few(mapper: VoxelGridMapper) -> None:
    data_dir = get_data("unitree_go2_office_walk2")
    lidar_store = TimedSensorReplay(f"{data_dir}/lidar")

    for i in [1, 4, 8]:
        frame = lidar_store.find_closest_seek(i)
        assert frame is not None
        print("add", frame)
        mapper.add_frame(frame)

    assert len(mapper.get_global_pointcloud2()) == 30136


@pytest.mark.parametrize(
    "voxel_size, expected_points",
    [
        (0.5, 277),
        (0.1, 7290),
        (0.05, 28199),
    ],
)
def test_roundtrip(moment1: Go2MapperMoment, voxel_size: float, expected_points: int) -> None:
    lidar_frame = moment1.lidar.value
    assert lidar_frame is not None

    mapper = VoxelGridMapper(voxel_size=voxel_size)
    mapper.add_frame(lidar_frame)

    global1 = mapper.get_global_pointcloud2()
    assert len(global1) == expected_points

    # loseless roundtrip
    if voxel_size == 0.05:
        assert len(global1) == len(lidar_frame)
        # TODO: we want __eq__ on PointCloud2 - should actually compare
        # all points in both frames

    mapper.add_frame(global1)
    # no new information, no global map change
    assert len(mapper.get_global_pointcloud2()) == len(global1)

    moment1.publish()
    mapper.stop()


def test_roundtrip_range_preserved(mapper: VoxelGridMapper) -> None:
    """Test that input coordinate ranges are preserved in output."""
    data_dir = get_data("unitree_go2_office_walk2")
    lidar_store = TimedSensorReplay(f"{data_dir}/lidar")

    frame = lidar_store.find_closest_seek(1.0)
    assert frame is not None
    input_pts = np.asarray(frame.pointcloud.points)

    mapper.add_frame(frame)

    out_pcd = mapper.get_global_pointcloud().to_legacy()
    out_pts = np.asarray(out_pcd.points)

    voxel_size = mapper.config.voxel_size
    tolerance = voxel_size  # Allow one voxel of difference at boundaries

    # TODO: we want __eq__ on PointCloud2 - should actually compare
    # all points in both frames

    for axis, name in enumerate(["X", "Y", "Z"]):
        in_min, in_max = input_pts[:, axis].min(), input_pts[:, axis].max()
        out_min, out_max = out_pts[:, axis].min(), out_pts[:, axis].max()

        assert abs(in_min - out_min) < tolerance, f"{name} min mismatch: in={in_min}, out={out_min}"
        assert abs(in_max - out_max) < tolerance, f"{name} max mismatch: in={in_max}, out={out_max}"
