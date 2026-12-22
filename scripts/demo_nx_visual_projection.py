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

from dimos.navigation.nx_visual_goal import (
    CameraCalibration,
    VisualGoalError,
    above_floor_mask,
    local_floor_z,
    project_points,
    select_visual_surface,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calibration", "image", "cloud", "odom_from_base", "output"):
        parser.add_argument(name)
    parser.add_argument("--point", type=float, nargs=2, action="append", default=[], metavar=("U", "V"),
                        help="Normalized click to review. Repeat for multiple points.")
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
    cloud = np.load(args.cloud)
    pose = np.load(args.odom_from_base)
    size = (width, height)
    points, _, pixels = project_points(cloud, size, calibration, pose, include_ground=True)
    floor = local_floor_z(cloud, pose, calibration)
    above = above_floor_mask(points, pose, calibration, floor)
    print("Local floor z (odom):", floor, " | No costmap or path checks")
    overlay = image.copy()
    for (x, y), high in zip(np.rint(pixels).astype(int), above, strict=True):
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(overlay, (x, y), 1, (255, 220, 0) if high else (0, 130, 255), -1)
    cv2.addWeighted(overlay, 0.65, image, 0.35, 0, image)
    scale = np.asarray(size) - 1
    for u, v in args.point:
        try:
            surface = select_visual_surface((u, v), size, calibration, pose, cloud)
            print((u, v), "surface points:", len(surface), "median odom:", np.median(surface, axis=0))
        except VisualGoalError as exc:
            if exc.reason != "no_target_surface":
                raise
            print((u, v), exc.reason, exc.diagnostics, "review only:", exc.retry_hint)
            if exc.retry_hint:
                hint = tuple(np.rint(exc.retry_hint * scale).astype(int))
                cv2.drawMarker(image, hint, (255, 0, 255), cv2.MARKER_CROSS, 11, 2)
        cv2.circle(image, tuple(np.rint((u, v) * scale).astype(int)), 4, (0, 0, 255), 2)
    cv2.putText(image, "Orange: low | Cyan: above | Red: click | Magenta: review only",
                (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    if not cv2.imwrite(args.output, image):
        raise ValueError("Cannot write output")


if __name__ == "__main__":
    main()
