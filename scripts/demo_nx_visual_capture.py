# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Capture one passive image, odom-frame global map, and image-time TF for offline preview.

Run on the NX while the existing DimOS stack is running. This only subscribes to
its internal /color_image, /global_map, and /tf LCM streams; it sends no commands.
The map is accumulated, not an image-synchronized single scan. See metadata.json.
"""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from dimos.core.transport import LCMTransport
from dimos.msgs.sensor_msgs import Image, PointCloud2
from dimos.protocol.tf import LCMTF


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New directory for capture files")
    parser.add_argument("--capture-seconds", type=float, default=10.0)
    args = parser.parse_args()
    if not math.isfinite(args.capture_seconds) or args.capture_seconds <= 0:
        parser.error("--capture-seconds must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    latest = {}
    image_transport = LCMTransport("/color_image", Image)
    cloud_transport = LCMTransport("/global_map", PointCloud2)
    tf = LCMTF()
    image_transport.subscribe(lambda msg: latest.update(image=msg))
    cloud_transport.subscribe(lambda msg: latest.update(cloud=msg))
    deadline = time.monotonic() + args.capture_seconds
    try:
        while time.monotonic() < deadline:
            image, cloud = latest.get("image"), latest.get("cloud")
            if (image is not None and cloud is not None and cloud.frame_id == "odom"
                and 0 <= time.time() - image.ts <= 3.0
                and 0 <= time.time() - cloud.ts <= 3.0):
                pose = tf.get("odom", "base_link", image.ts, 0.1)
                if pose is not None and abs(pose.ts - image.ts) <= 0.1:
                    points, _ = cloud.as_numpy()
                    if len(points):
                        if not cv2.imwrite(str(args.output_dir / "image.png"), image.to_bgr().data):
                            raise RuntimeError("Could not write image")
                        np.save(args.output_dir / "cloud.npy", points)
                        np.save(args.output_dir / "odom_from_base.npy", pose.to_matrix())
                        metadata = {"image_ts": image.ts, "cloud_ts": cloud.ts, "tf_ts": pose.ts,
                                    "cloud_frame": cloud.frame_id, "image_frame": image.frame_id,
                                    "cloud_kind": "accumulated global map; not a synchronized scan"}
                        (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                        print(json.dumps(metadata))
                        return
            time.sleep(0.05)
        raise TimeoutError("No image, odom-frame cloud and image-time TF within capture window")
    finally:
        image_transport.stop()
        cloud_transport.stop()
        tf.stop()


if __name__ == "__main__":
    main()
