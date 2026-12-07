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

from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
import threading
import time

import numpy as np
import open3d as o3d  # type: ignore[import-untyped]
import open3d.core as o3c  # type: ignore[import-untyped]
from reactivex import interval, operators as ops
from reactivex.disposable import Disposable
from reactivex.subject import Subject

from dimos.core.core import rpc
from dimos.core.global_config import GlobalConfig, global_config
from dimos.core.module import Module, ModuleConfig
from dimos.core.stream import In, Out
from dimos.msgs.geometry_msgs import PoseStamped
from dimos.msgs.sensor_msgs import PointCloud2
from dimos.utils.decorators import simple_mcache
from dimos.utils.logging_config import setup_logger
from dimos.utils.reactive import backpressure

logger = setup_logger()


@dataclass
class Config(ModuleConfig):
    frame_id: str = "world"
    # -1 never publishes, 0 publishes on every frame, >0 publishes at interval in seconds
    publish_interval: float = 0
    voxel_size: float = 0.05
    block_count: int = 2_000_000
    device: str = "CUDA:0"
    carve_columns: bool = True
    load_path: str = ""
    latest_only: bool = False
    update_radius_m: float = 0.0
    update_pose_tolerance_sec: float = 0.2


class VoxelGridMapper(Module):
    default_config = Config
    config: Config

    lidar: In[PointCloud2]
    odom: In[PoseStamped]
    global_map: Out[PointCloud2]

    def __init__(self, cfg: GlobalConfig = global_config, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._global_config = cfg
        if not math.isfinite(self.config.update_radius_m) or self.config.update_radius_m < 0:
            raise ValueError("update_radius_m must be finite and non-negative")
        if not math.isfinite(self.config.update_pose_tolerance_sec) or self.config.update_pose_tolerance_sec < 0:
            raise ValueError("update_pose_tolerance_sec must be finite and non-negative")

        dev = (
            o3c.Device(self.config.device)
            if (self.config.device.startswith("CUDA") and o3c.cuda.is_available())
            else o3c.Device("CPU:0")
        )

        logger.info(f"VoxelGridMapper using device: {dev}")

        self.vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("dummy",),
            attr_dtypes=(o3c.uint8,),
            attr_channels=(o3c.SizeVector([1]),),
            voxel_size=self.config.voxel_size,
            block_resolution=1,
            block_count=self.config.block_count,
            device=dev,
        )

        self._dev = dev
        self._voxel_hashmap = self.vbg.hashmap()
        self._key_dtype = self._voxel_hashmap.key_tensor().dtype
        self._latest_frame_ts: float = 0.0
        self._map_lock = threading.RLock()
        self._has_received_frame = False
        self._recent_odom: deque[PoseStamped] = deque(maxlen=100)

    def __getstate__(self):  # type: ignore[no-untyped-def]
        state = super().__getstate__()
        state.pop("_map_lock", None)
        return state

    def __setstate__(self, state) -> None:  # type: ignore[no-untyped-def]
        super().__setstate__(state)
        self._map_lock = threading.RLock()

    @rpc
    def start(self) -> None:
        super().start()

        if self.config.update_radius_m > 0:
            self._disposables.add(Disposable(self.odom.subscribe(self._on_odom)))

        if self.config.load_path:
            self.load_map(self.config.load_path)

        # Subject to trigger publishing, with backpressure to drop if busy
        self._publish_trigger: Subject[None] = Subject()
        self._disposables.add(
            backpressure(self._publish_trigger)
            .pipe(ops.map(lambda _: self.publish_global_map()))
            .subscribe()
        )

        if self.config.latest_only:
            self._frame_condition = threading.Condition()
            self._pending_frame = None
            self._frame_stopping = False
            self._frame_thread = threading.Thread(target=self._frame_loop, daemon=True)
            self._frame_thread.start()
            lidar_unsub = self.lidar.subscribe(self._queue_frame)
        else:
            lidar_unsub = self.lidar.subscribe(self._on_frame)
        self._disposables.add(Disposable(lidar_unsub))

        # If publish_interval > 0, publish on timer; otherwise publish on each frame
        if self.config.publish_interval > 0:
            self._disposables.add(
                interval(self.config.publish_interval).subscribe(
                    lambda _: self._publish_trigger.on_next(None)
                )
            )

    @rpc
    def stop(self) -> None:
        super().stop()
        if self.config.latest_only:
            with self._frame_condition:
                self._frame_stopping = True
                self._pending_frame = None
                self._frame_condition.notify()
            self._frame_thread.join()
        with self._map_lock:
            self._invalidate_map_cache()
            self.vbg = None
            self._voxel_hashmap = None

    def _queue_frame(self, frame: PointCloud2) -> None:
        with self._frame_condition:
            if self._frame_stopping:
                return
            self._pending_frame = frame
            self._frame_condition.notify()

    def _frame_loop(self) -> None:
        while True:
            with self._frame_condition:
                self._frame_condition.wait_for(
                    lambda: self._frame_stopping or self._pending_frame is not None
                )
                if self._frame_stopping:
                    return
                frame, self._pending_frame = self._pending_frame, None
            try:
                self._on_frame(frame)
            except Exception:
                logger.exception("Failed to process lidar frame")

    def _on_frame(self, frame: PointCloud2) -> None:
        accepted = self._integrate_frame(frame)
        if accepted and self.config.publish_interval == 0:
            self._publish_trigger.on_next(None)

    def _on_odom(self, odom: PoseStamped) -> None:
        with self._map_lock:
            self._recent_odom.append(odom)

    def publish_global_map(self) -> None:
        pc = self.get_global_pointcloud2()
        self.global_map.publish(pc)

    def size(self) -> int:
        with self._map_lock:
            return self._voxel_hashmap.size()  # type: ignore[no-any-return]

    def __len__(self) -> int:
        return self.size()

    # @timed()  # TODO: fix thread leak in timed decorator
    def add_frame(self, frame: PointCloud2) -> None:
        self._integrate_frame(frame)

    def _integrate_frame(self, frame: PointCloud2) -> bool:
        with self._map_lock:
            pose = None
            if self.config.update_radius_m > 0:
                if frame.frame_id != self.config.frame_id or not frame.ts or not math.isfinite(frame.ts):
                    return False
                candidates = [p for p in self._recent_odom if p.frame_id == frame.frame_id
                              and math.isfinite(p.ts) and math.isfinite(p.x) and math.isfinite(p.y)]
                if not candidates:
                    return False
                pose = min(candidates, key=lambda p: abs(p.ts - frame.ts))
                if abs(pose.ts - frame.ts) > self.config.update_pose_tolerance_sec:
                    return False

            pcd = ensure_tensor_pcd(frame.pointcloud, self._dev)
            if pose is not None and pcd.is_empty():
                return False
            if pose is not None:
                positions = pcd.point["positions"].to(self._dev, o3c.float32)
                points = positions.cpu().numpy()
                mask = (points[:, 0] - pose.x) ** 2 + (points[:, 1] - pose.y) ** 2 <= self.config.update_radius_m ** 2
                if not mask.any():
                    return False
                pts = positions[o3c.Tensor(mask, o3c.bool, self._dev)]
            elif not pcd.is_empty():
                pts = pcd.point["positions"].to(self._dev, o3c.float32)
            self._has_received_frame = True
            if hasattr(frame, "ts") and frame.ts:
                self._latest_frame_ts = frame.ts

            if pcd.is_empty():
                return True

            vox = (pts / self.config.voxel_size).floor().to(self._key_dtype)
            keys_Nx3 = vox.contiguous()

            if self.config.carve_columns:
                self._carve_and_insert(keys_Nx3)
            else:
                self._voxel_hashmap.activate(keys_Nx3)

            self._invalidate_map_cache()
            return True

    def _invalidate_map_cache(self) -> None:
        self._get_global_pointcloud_cached.invalidate_cache(self)  # type: ignore[attr-defined]
        self._get_global_pointcloud2_cached.invalidate_cache(self)  # type: ignore[attr-defined]

    def _active_keys(self) -> np.ndarray:
        indices = self._voxel_hashmap.active_buf_indices()
        return self._voxel_hashmap.key_tensor()[indices].cpu().numpy().copy()

    @rpc
    def save_map(self, path: str) -> str:
        """Atomically save voxel keys and map frame metadata to a compressed NPZ file."""
        with self._map_lock:
            keys = self._active_keys()
            if keys.shape[0] == 0:
                raise ValueError("Cannot save an empty voxel map")
            target = Path(path)
            temp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=target.parent or Path("."),
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as temp_file:
                    temp_path = temp_file.name
                    np.savez_compressed(
                        temp_file,
                        keys=keys,
                        frame_id=np.asarray(self.config.frame_id),
                        voxel_size=np.asarray(self.config.voxel_size, dtype=np.float64),
                    )
                os.replace(temp_path, target)
            except Exception:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)
                raise
        return f"Saved {len(keys)} voxels to {target}"

    @rpc
    def load_map(self, path: str) -> str:
        """Load a voxel map before any point-cloud frame has been received."""
        with self._map_lock:
            if self._has_received_frame or self.size() != 0:
                raise RuntimeError("A voxel map can only be loaded into an empty mapper")
            with np.load(path, allow_pickle=False) as data:
                if set(data.files) != {"keys", "frame_id", "voxel_size"}:
                    raise ValueError("Invalid voxel map archive")
                keys = data["keys"]
                frame_id = str(data["frame_id"].item())
                voxel_size = float(data["voxel_size"].item())

            if frame_id != self.config.frame_id:
                raise ValueError(
                    f"Map frame mismatch: file={frame_id!r}, mapper={self.config.frame_id!r}"
                )
            if not np.isclose(voxel_size, self.config.voxel_size, rtol=0, atol=1e-12):
                raise ValueError(
                    f"Map voxel_size mismatch: file={voxel_size}, mapper={self.config.voxel_size}"
                )
            dtype = np.dtype(np.int32 if "Int32" in str(self._key_dtype) else np.int64)
            if (
                keys.ndim != 2
                or keys.shape[1] != 3
                or keys.shape[0] == 0
                or keys.shape[0] > self.config.block_count
                or not np.issubdtype(keys.dtype, np.integer)
                or np.any(keys < np.iinfo(dtype).min)
                or np.any(keys > np.iinfo(dtype).max)
            ):
                raise ValueError("Invalid voxel key array")

            tensor_keys = o3c.Tensor(keys.astype(dtype, copy=False), self._key_dtype, self._dev)
            self._voxel_hashmap.activate(tensor_keys)
            self._latest_frame_ts = 0.0
            self._invalidate_map_cache()
            return f"Loaded {keys.shape[0]} voxels from {path}"

    def _carve_and_insert(self, new_keys: o3c.Tensor) -> None:
        """Column carving: remove all existing voxels sharing (X,Y) with new_keys, then insert."""
        if new_keys.shape[0] == 0:
            self._voxel_hashmap.activate(new_keys)
            return

        # Extract (X, Y) from incoming keys
        xy_keys = new_keys[:, :2].contiguous()

        # Build temp hashmap for O(1) (X,Y) membership lookup
        xy_hashmap = o3c.HashMap(
            init_capacity=xy_keys.shape[0],
            key_dtype=self._key_dtype,
            key_element_shape=o3c.SizeVector([2]),
            value_dtypes=[o3c.uint8],
            value_element_shapes=[o3c.SizeVector([1])],
            device=self._dev,
        )
        dummy_vals = o3c.Tensor.zeros((xy_keys.shape[0], 1), o3c.uint8, self._dev)
        xy_hashmap.insert(xy_keys, dummy_vals)

        # Get existing keys from main hashmap
        active_indices = self._voxel_hashmap.active_buf_indices()
        if active_indices.shape[0] == 0:
            self._voxel_hashmap.activate(new_keys)
            return

        existing_keys = self._voxel_hashmap.key_tensor()[active_indices]
        existing_xy = existing_keys[:, :2].contiguous()

        # Find which existing keys have (X,Y) in the incoming set
        _, found_mask = xy_hashmap.find(existing_xy)

        # Erase those columns
        to_erase = existing_keys[found_mask]
        if to_erase.shape[0] > 0:
            self._voxel_hashmap.erase(to_erase)

        # Insert new keys
        self._voxel_hashmap.activate(new_keys)

    # returns PointCloud2 message (ready to send off down the pipeline)
    def get_global_pointcloud2(self) -> PointCloud2:
        with self._map_lock:
            return self._get_global_pointcloud2_cached()

    @simple_mcache
    def _get_global_pointcloud2_cached(self) -> PointCloud2:
        return PointCloud2(
            ensure_legacy_pcd(self.get_global_pointcloud()),
            frame_id=self.frame_id,
            ts=self._latest_frame_ts if self._latest_frame_ts else time.time(),
        )

    def get_global_pointcloud(self) -> o3d.t.geometry.PointCloud:
        with self._map_lock:
            return self._get_global_pointcloud_cached()

    @simple_mcache
    # @timed()
    def _get_global_pointcloud_cached(self) -> o3d.t.geometry.PointCloud:
        voxel_coords, _ = self.vbg.voxel_coordinates_and_flattened_indices()
        pts = voxel_coords + (self.config.voxel_size * 0.5)
        out = o3d.t.geometry.PointCloud(device=self._dev)
        out.point["positions"] = pts
        return out


def ensure_tensor_pcd(
    pcd_any: o3d.t.geometry.PointCloud | o3d.geometry.PointCloud,
    device: o3c.Device,
) -> o3d.t.geometry.PointCloud:
    """Convert legacy / cuda.pybind point clouds into o3d.t.geometry.PointCloud on `device`."""

    if isinstance(pcd_any, o3d.t.geometry.PointCloud):
        return pcd_any.to(device)

    assert isinstance(pcd_any, o3d.geometry.PointCloud), (
        "Input must be a legacy PointCloud or a tensor PointCloud"
    )

    # Legacy CPU point cloud -> tensor
    if isinstance(pcd_any, o3d.geometry.PointCloud):
        return o3d.t.geometry.PointCloud.from_legacy(pcd_any, o3c.float32, device)

    pts = np.asarray(pcd_any.points, dtype=np.float32)
    pcd_t = o3d.t.geometry.PointCloud(device=device)
    pcd_t.point["positions"] = o3c.Tensor(pts, o3c.float32, device)
    return pcd_t


def ensure_legacy_pcd(
    pcd_any: o3d.t.geometry.PointCloud | o3d.geometry.PointCloud,
) -> o3d.geometry.PointCloud:
    if isinstance(pcd_any, o3d.geometry.PointCloud):
        return pcd_any

    assert isinstance(pcd_any, o3d.t.geometry.PointCloud), (
        "Input must be a legacy PointCloud or a tensor PointCloud"
    )

    return pcd_any.to_legacy()


voxel_mapper = VoxelGridMapper.blueprint
