# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Offline overlay: existing image, odom Nx3 .npy cloud and 4x4 image-time pose.

Example: python scripts/demo_nx_visual_projection.py CALIB.json IMAGE.jpg CLOUD.npy ODOM_FROM_BASE.npy OUTPUT.png
No robot connections or movement commands. Candidate calibration is preview-only.
"""
import argparse
from dataclasses import replace

import cv2
import numpy as np

from dimos.navigation.nx_visual_goal import CameraCalibration, project_points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calibration", "image", "cloud", "odom_from_base", "output"):
        parser.add_argument(name)
    parser.add_argument("--candidate-preview", action="store_true", help="Allow unverified calibration for offline visualization only")
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise ValueError("Cannot open image")
    height, width = image.shape[:2]
    calibration = CameraCalibration.load(args.calibration)
    if args.candidate_preview:
        calibration = replace(calibration, verified=True)
        cv2.putText(image, "UNVERIFIED CANDIDATE", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    _, _, pixels = project_points(
        np.load(args.cloud),
        (width, height),
        calibration,
        np.load(args.odom_from_base),
        include_ground=True,
    )
    for x, y in np.rint(pixels).astype(int):
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(image, (x, y), 2, (0, 0, 255), -1)
    if not cv2.imwrite(args.output, image):
        raise ValueError("Cannot write output")


if __name__ == "__main__":
    main()
