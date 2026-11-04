# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Offline overlay: existing image, odom Nx3 .npy cloud and 4x4 image-time pose.

Example: python scripts/demo_nx_visual_projection.py CALIB.json IMAGE.jpg CLOUD.npy ODOM_FROM_BASE.npy OUTPUT.png
No robot connections or movement commands. Verified measured calibration is required.
"""
import argparse

import cv2
import numpy as np

from dimos.navigation.nx_visual_goal import CameraCalibration, project_points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calibration", "image", "cloud", "odom_from_base", "output"):
        parser.add_argument(name)
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise ValueError("Cannot open image")
    height, width = image.shape[:2]
    _, _, pixels = project_points(
        np.load(args.cloud),
        (width, height),
        CameraCalibration.load(args.calibration),
        np.load(args.odom_from_base),
    )
    for x, y in np.rint(pixels).astype(int):
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(image, (x, y), 2, (0, 0, 255), -1)
    if not cv2.imwrite(args.output, image):
        raise ValueError("Cannot write output")


if __name__ == "__main__":
    main()
