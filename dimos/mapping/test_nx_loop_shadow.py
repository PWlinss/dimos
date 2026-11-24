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

"""Focused shadow replay state test without robot transports."""

import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest


def test_relocalization_retries_and_is_fixed(monkeypatch):
    class Generic:
        def __class_getitem__(cls, item):
            return cls

    class Module:
        def __init__(self, **kwargs):
            self.config = types.SimpleNamespace(
                interval=2.0,
                max_keyframes=40,
                max_points=500,
                max_pose_age=0.25,
                reference_path="",
                tracking_interval=0.25,
                stationary_translation=0.01,
                stationary_yaw=0.02,
            )
            self._disposables = types.SimpleNamespace(add=lambda value: None)

        def start(self):
            pass

        def stop(self):
            pass

    class Cloud:
        @classmethod
        def from_numpy(cls, points, frame_id, timestamp):
            return types.SimpleNamespace(points=points, frame_id=frame_id, ts=timestamp)

    class Pose:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Output:
        def __init__(self):
            self.items = []

        def publish(self, item):
            self.items.append(item)

    def stub(name, **kwargs):
        module = types.ModuleType(name)
        module.__dict__.update(kwargs)
        monkeypatch.setitem(sys.modules, name, module)

    stub("reactivex.disposable", Disposable=lambda fn: fn)
    stub("dimos.core.core", rpc=lambda fn: fn)
    stub("dimos.core.module", Module=Module, ModuleConfig=object)
    stub("dimos.core.stream", In=Generic, Out=Generic)
    stub("dimos.msgs.geometry_msgs", PoseStamped=Pose)
    stub("dimos.msgs.sensor_msgs", PointCloud2=Cloud)
    stub(
        "dimos.utils.logging_config",
        setup_logger=lambda: types.SimpleNamespace(
            exception=lambda *args: None, info=lambda *args: None
        ),
    )
    spec = importlib.util.spec_from_file_location(
        "nx_shadow_test_module", Path(__file__).with_name("nx_loop_shadow.py")
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    mapper = module.NXLoopShadowMapper()
    mapper.shadow_global_map, mapper.shadow_map_odom = Output(), Output()
    points = np.random.default_rng(3).random((100, 3))
    mapper._reference = points.copy()
    calls = []

    original_align = module.align_cloud

    def align(*args, **kwargs):
        if kwargs.get("max_distance") != 0.8:
            return original_align(*args, **kwargs)
        calls.append(1)
        return types.SimpleNamespace(
            inliers=0 if len(calls) == 1 else 100,
            inlier_ratio=0 if len(calls) == 1 else 1.0,
            rmse=0.0,
            map_from_odom=np.array([1.0, 0.0, 0.0]),
        )

    monkeypatch.setattr(module, "align_cloud", align)

    def frame(ts, x, yaw=0.0):
        mapper._on_odom(types.SimpleNamespace(x=x, y=0.0, z=0.0, yaw=yaw, ts=ts))
        tensor = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: points))
        mapper._on_lidar(
            types.SimpleNamespace(
                frame_id="odom",
                ts=ts,
                pointcloud_tensor=types.SimpleNamespace(point={"positions": tensor}),
            )
        )
        mapper._worker.join(timeout=10)
        assert not mapper._worker.is_alive()

    logs = []
    monkeypatch.setattr(module.logger, "info", lambda *args: logs.append(args))
    frame(10.0, 0.0)
    assert not mapper._poses and not mapper.shadow_global_map.items
    frame(12.0, 0.0)
    assert len(mapper._poses) == 1 and len(mapper.shadow_global_map.items) == 1
    assert any(row[1] == "initialized" and row[6] == [1.0, 0.0, 0.0]
               and row[7] == 100 for row in logs)
    frame(14.0, 1.0)
    assert len(calls) == 2 and len(mapper._poses) == 2
    assert np.allclose(mapper.shadow_map_odom.items[-1].position, [2.0, 0.0, 0.0])
    mapper.stop()
    mapper.odom = mapper.lidar = types.SimpleNamespace(subscribe=lambda callback: lambda: None)
    mapper.start()
    assert not mapper._poses and mapper._result is None and mapper._session_alignment is None
    assert mapper._tracked_pose is None

    monkeypatch.setattr(module, "align_cloud", original_align)

    # A translating odometry bias is corrected before any revisit, even after
    # the graph has reached its configured cap.
    mapper.config.max_keyframes = 2
    world = np.random.default_rng(27).uniform(-3, 3, (300, 3))
    world[:, 2] = 0
    for i in range(12):
        points = world + [0.02 * i, 0, 0]
        frame(20.0 + 2 * i, i * 0.5 + i * 0.02)
    assert len(mapper._poses) == 2
    measured = mapper.shadow_map_odom.items[-1].position[0]
    assert abs(measured - 5.5) < 0.04
    previous = mapper._local.copy()
    recent = [p.copy() for p in mapper._recent]
    points = world + [20, 0, 0]
    frame(44.0, 6.24)
    assert np.allclose(mapper._local, previous)
    assert all(np.array_equal(a, b) for a, b in zip(recent, mapper._recent, strict=True))
    points = world + [0.26, 0, 0]
    frame(46.0, 6.76)
    assert abs(mapper.shadow_map_odom.items[-1].position[0] - 6.5) < 0.04

    # Loss of overlap uses odometry prediction until two nearby new scans agree.
    new_world = world + [20, 0, 0]
    points = new_world + [0.28, 0, 0]
    frame(48.0, 7.28)
    frame(50.0, 7.4)
    assert mapper._candidate is not None
    points = new_world + [0.30, 0, 0]
    frame(50.5, 7.5)
    assert mapper._candidate is None and len(mapper._recent) == 2
    assert abs(mapper._local[0] + 0.28) < 0.04
    frame(50.75, 7.6)
    assert mapper.shadow_global_map.items[-1].ts == 50.5
    assert mapper.shadow_map_odom.items[-1].ts == 50.75

    # Reference, graph and local corrections are composed once each.
    mapper._session_alignment = np.array([1.0, -0.3, 0.2])
    mapper._global = np.array([-0.2, 0.4, -0.1])
    frame(51.0, 7.7)
    expected = module.compose(
        mapper._session_alignment,
        module.compose(mapper._global, module.compose(mapper._local, [7.7, 0, 0])),
    )
    assert np.allclose(mapper.shadow_map_odom.items[-1].position[:2], expected[:2])

    # A rotation around a distant robot has a large origin translation but
    # small local innovation; a large robot displacement must still fail.
    pose = np.array([100.0, 0.0, 0.0])
    correction = np.array([100.0 - 100.0 * np.cos(0.1), -100.0 * np.sin(0.1), 0.1])
    good = types.SimpleNamespace(inliers=100, inlier_ratio=1.0, rmse=0.01, map_from_odom=correction)
    assert mapper._acceptable(good, np.zeros(3), pose)
    good.map_from_odom = correction + [0.5, 0, 0]
    assert not mapper._acceptable(good, np.zeros(3), pose)

    saved = mapper._map_points
    mapper._map_points = None
    with pytest.raises(RuntimeError, match="No aligned shadow map"):
        mapper.save_shadow_reference("unused.npz")
    mapper._map_points = saved

    mapper.config.max_keyframes = 40
    old_result = mapper._result
    old_pose_count = len(mapper.shadow_map_odom.items)
    attempts = []

    def failed_replay(*args, **kwargs):
        attempts.append(1)
        raise RuntimeError("optimizer failed")

    monkeypatch.setattr(module, "replay", failed_replay)
    frame(54.0, 8.0)
    assert mapper._result is old_result and len(attempts) == 1
    assert len(mapper.shadow_map_odom.items) == old_pose_count + 1
    frame(54.5, 8.1)
    assert len(attempts) == 1 and len(mapper.shadow_map_odom.items) == old_pose_count + 2
    frame(56.0, 8.2)
    assert len(attempts) == 2

    # An aggregate graph jump is rejected while keyframes continue to collect.
    old_global = mapper._global.copy()
    count = len(mapper._poses)
    proposed = types.SimpleNamespace(map_from_odom=old_global + [0, 0, 0.3],
                                     loops=[(0, count, np.zeros(3), 3.0)])
    monkeypatch.setattr(module, "replay", lambda *args, **kwargs: proposed)
    frame(58.0, 8.8)
    assert len(mapper._poses) == count + 1
    assert mapper._result is old_result and np.array_equal(mapper._global, old_global)

    # Sub-threshold jitter must not run ICP or mutate the map; displacement
    # accumulates against the last accepted pose and eventually resumes tracking.
    monkeypatch.setattr(module, "replay", lambda *args, **kwargs: old_result)
    calls = []
    def drifting_match(*args, **kwargs):
        calls.append(1)
        return types.SimpleNamespace(inliers=100, inlier_ratio=1.0, rmse=0.01,
                                     map_from_odom=mapper._local + [0.005, 0, 0.01])
    monkeypatch.setattr(module, "align_cloud", drifting_match)
    anchor = mapper._tracked_pose.copy()
    local = mapper._local.copy()
    recent = [p.copy() for p in mapper._recent]
    map_count = len(mapper.shadow_global_map.items)
    for i in range(1, 17):
        frame(58.0 + i * 0.25, anchor[0] + 0.0001 * (i % 2))
    assert not calls and np.array_equal(mapper._local, local)
    assert all(np.array_equal(a, b) for a, b in zip(recent, mapper._recent, strict=True))
    assert len(mapper.shadow_global_map.items) == map_count
    frame(62.25, anchor[0] + 0.006)
    assert not calls
    frame(62.5, anchor[0] + 0.012)
    assert len(calls) == 1
    frame(62.75, anchor[0] + 0.0121)
    assert len(calls) == 1

    mapper._mismatch_since = 60.7
    mapper._candidate = (60.7, anchor, points)
    frame(66.0, anchor[0] + 0.0121)
    assert mapper._mismatch_since is None and mapper._candidate is None
    held_log = logs[-1]
    assert held_log[1] == "held" and held_log[7:] == (None, None, None)
    frame(66.25, anchor[0] + 0.0121, 0.03)
    assert len(calls) == 2
    mapper._tracked_pose[2] = np.pi - 0.005
    frame(66.5, anchor[0] + 0.0121, -np.pi + 0.005)
    assert len(calls) == 2
