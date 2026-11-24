#!/usr/bin/env python3
"""Map native Go2 sensor timestamps to NX wall time for local DimOS consumers."""

import copy
import os
import time

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from unitree_go.msg import SportModeState

try:
    from unitree_go.msg import LowState
except ImportError:
    LowState = None

from robot_clock_sync import (
    ClockCalibrator,
    SourceStampGuard,
    _read_boot_id,
    atomic_write_snapshot,
    map_stamp,
    read_snapshot,
    validate_positive_finite,
)


_DEFAULT_SNAPSHOT = "/tmp/dimos_nx_local_adapter_clock.json"
_DEFAULT_SPORT_MODE_FILE = "/tmp/dimos_nx_sport_mode.json"
_SPORT_MODE_WRITE_INTERVAL_SEC = 0.2
_DEFAULT_BATTERY_FILE = "/tmp/dimos_nx_battery_state.json"
_BATTERY_WRITE_INTERVAL_SEC = 2.0


class NxLocalSensorAdapter(Node):
    """Read native sensor topics and publish timestamp-corrected copies only."""

    def __init__(self) -> None:
        super().__init__("nx_local_sensor_adapter")
        self.declare_parameter("sport_state_topic", "/sportmodestate")
        self.declare_parameter("low_state_topic", "/lf/lowstate")
        self.declare_parameter("cloud_topic", "/utlidar/cloud_deskewed")
        self.declare_parameter("pose_topic", "/utlidar/robot_pose")
        self.declare_parameter("output_cloud_topic", "/dimos/registered_scan")
        self.declare_parameter("output_pose_topic", "/dimos/odom")
        self.declare_parameter("clock_snapshot_path", _DEFAULT_SNAPSHOT)
        self.declare_parameter("max_source_age_sec", 0.5)

        self._snapshot_path = str(self.get_parameter("clock_snapshot_path").value)
        if not self._snapshot_path:
            raise ValueError("clock_snapshot_path must not be empty")
        self._max_source_age_sec = validate_positive_finite(
            self.get_parameter("max_source_age_sec").value, "max_source_age_sec"
        )
        self._sport_mode_path = os.environ.get(
            "DIMOS_NX_SPORT_MODE_FILE", _DEFAULT_SPORT_MODE_FILE
        )
        if not self._sport_mode_path:
            raise ValueError("DIMOS_NX_SPORT_MODE_FILE must not be empty")

        # This private snapshot belongs only to this local adapter process.
        self._calibrator = ClockCalibrator(self._snapshot_path)
        self._cloud_guard = SourceStampGuard()
        self._pose_guard = SourceStampGuard()
        self._last_drop_log = 0.0
        self._last_sport_mode_write = 0.0
        self._last_battery_write = 0.0
        self._battery_path = os.environ.get("DIMOS_NX_BATTERY_STATE_FILE") or _DEFAULT_BATTERY_FILE

        cloud_input_qos = QoSProfile(depth=5)
        cloud_input_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        cloud_input_qos.durability = DurabilityPolicy.VOLATILE
        cloud_output_qos = QoSProfile(depth=5)
        cloud_output_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        cloud_output_qos.durability = DurabilityPolicy.VOLATILE
        pose_qos = QoSProfile(depth=10)
        pose_qos.reliability = ReliabilityPolicy.RELIABLE
        pose_qos.durability = DurabilityPolicy.VOLATILE

        self.create_subscription(
            SportModeState,
            str(self.get_parameter("sport_state_topic").value),
            self._on_sport_state,
            10,
        )
        if LowState is not None:
            self.create_subscription(
                LowState, str(self.get_parameter("low_state_topic").value),
                self._on_low_state, cloud_input_qos,
            )
        self.create_subscription(
            PointCloud2,
            str(self.get_parameter("cloud_topic").value),
            self._on_cloud,
            cloud_input_qos,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("pose_topic").value),
            self._on_pose,
            pose_qos,
        )
        self._cloud_publisher = self.create_publisher(
            PointCloud2,
            str(self.get_parameter("output_cloud_topic").value),
            cloud_output_qos,
        )
        self._pose_publisher = self.create_publisher(
            PoseStamped,
            str(self.get_parameter("output_pose_topic").value),
            pose_qos,
        )

    def _on_sport_state(self, message: SportModeState) -> None:
        try:
            sec = int(message.stamp.sec)
            nanosec = int(message.stamp.nanosec)
            mode = int(message.mode)
            if mode < 0:
                raise ValueError("negative SportModeState mode")
            self._calibrator.observe(sec, nanosec)
        except (AttributeError, TypeError, ValueError) as error:
            self._warn_drop(f"ignored invalid SportModeState clock sample: {error}")
            return

        now = time.monotonic()
        if (
            self._last_sport_mode_write
            and now - self._last_sport_mode_write < _SPORT_MODE_WRITE_INTERVAL_SEC
        ):
            return
        boot_id = _read_boot_id()
        if not boot_id:
            self._warn_drop("ignored SportModeState mode without a readable host boot ID")
            return
        try:
            atomic_write_snapshot(
                self._sport_mode_path,
                {
                    "mode": mode,
                    "body_height": float(message.body_height),
                    "boot_id": boot_id,
                    "source_stamp": {"sec": sec, "nanosec": nanosec},
                    "received_monotonic": now,
                },
            )
        except OSError as error:
            self._warn_drop(f"failed to write SportModeState mode snapshot: {error}")
            return
        self._last_sport_mode_write = now

    def _on_low_state(self, message) -> None:
        now = time.monotonic()
        if self._last_battery_write and now - self._last_battery_write < _BATTERY_WRITE_INTERVAL_SEC:
            return
        try:
            soc = message.bms_state.soc
            boot_id = _read_boot_id()
            if isinstance(soc, bool) or not isinstance(soc, int) or not 0 <= soc <= 100 or not boot_id:
                return
            atomic_write_snapshot(self._battery_path, {
                "soc_percent": soc, "boot_id": boot_id, "received_monotonic": now,
            })
        except (AttributeError, TypeError, ValueError, OSError) as error:
            self._warn_drop(f"failed to capture LowState battery snapshot: {error}")
            return
        self._last_battery_write = now

    def _mapped_stamp(self, message, guard: SourceStampGuard) -> Time:
        sec = int(message.header.stamp.sec)
        nanosec = int(message.header.stamp.nanosec)
        snapshot = read_snapshot(self._snapshot_path)
        mapped_sec, mapped_nanosec = map_stamp(
            sec,
            nanosec,
            snapshot,
            max_age_sec=self._max_source_age_sec,
        )
        guard.accept(
            sec,
            nanosec,
            snapshot["session"],
            mapped_sec,
            mapped_nanosec,
        )
        return Time(sec=mapped_sec, nanosec=mapped_nanosec)

    def _on_cloud(self, message: PointCloud2) -> None:
        try:
            stamp = self._mapped_stamp(message, self._cloud_guard)
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
            self._warn_drop(f"dropped cloud with unmappable/reordered stamp: {error}")
            return
        output = copy.deepcopy(message)
        output.header.stamp = stamp
        self._cloud_publisher.publish(output)

    def _on_pose(self, message: PoseStamped) -> None:
        try:
            stamp = self._mapped_stamp(message, self._pose_guard)
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
            self._warn_drop(f"dropped pose with unmappable/reordered stamp: {error}")
            return
        output = copy.deepcopy(message)
        output.header.stamp = stamp
        self._pose_publisher.publish(output)

    def _warn_drop(self, message: str) -> None:
        now = time.monotonic()
        if now - self._last_drop_log >= 1.0:
            self._last_drop_log = now
            self.get_logger().warning(message)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NxLocalSensorAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
