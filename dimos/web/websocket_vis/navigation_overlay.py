"""Project an active planner path onto the matching, calibrated camera frame."""
from functools import lru_cache
import math
import os
import time

import numpy as np

from dimos.navigation.nx_visual_goal import CameraCalibration, VisualGoalError, project_points


@lru_cache(maxsize=1)
def _load_calibration(path, mtime_ns, size):
    return CameraCalibration.load(path)


def navigation_overlay(path, ts, frame_id, image_size, tf, world_frame="odom"):
    def suppressed(reason):
        return {"status": reason, "lines": [], "points": []}

    calibration_path = os.environ.get("DIMOS_NX_VISUAL_CALIBRATION", "")
    camera_frame = os.environ.get("DIMOS_NX_WEB_CAMERA_FRAME", "")
    if not calibration_path:
        return suppressed("calibration_missing")
    if not camera_frame or frame_id != camera_frame:
        return suppressed("camera_frame_unverified")
    if not path or path.get("frame_id") != world_frame:
        return suppressed("path_frame_unavailable")
    if not path.get("points3d"):
        return suppressed("no_active_path")
    if not math.isfinite(ts) or not 0 <= time.time() - ts <= 3 or path.get("ts", 0) > ts + 0.1:
        return suppressed("path_or_image_stale")
    if image_size is None:
        return suppressed("image_size_unavailable")
    try:
        stat = os.stat(calibration_path)
        calibration = _load_calibration(calibration_path, stat.st_mtime_ns, stat.st_size)
        calibration.validate(image_size)
        try:
            transform = tf.get(world_frame, "base_link", ts, 0.1)
        except Exception:
            return suppressed("image_time_tf_unavailable")
        if transform is None or abs(transform.ts - ts) > 0.1:
            return suppressed("image_time_tf_unavailable")
        source = np.asarray(path["points3d"], dtype=float)
        try:
            projected_source, _, pixels = project_points(source, image_size, calibration, transform.to_matrix(), include_ground=True)
        except VisualGoalError as exc:
            if exc.reason == "no_projectable_points":
                return {"status": "verified", "lines": [], "points": []}
            raise
        pixels = pixels / (np.asarray(image_size) - 1)
        lines, points, line = [], [], []
        projected_index = 0
        for index, point in enumerate(source):
            visible = projected_index < len(projected_source) and np.array_equal(point, projected_source[projected_index])
            if visible:
                u, v = pixels[projected_index]
                projected_index += 1
                visible = np.isfinite([u, v]).all() and 0 <= u <= 1 and 0 <= v <= 1
            if visible:
                line.append([float(u), float(v)])
                points.append({"u": float(u), "v": float(v), "index": index})
            else:
                if len(line) > 1:
                    lines.append(line)
                line = []
        if len(line) > 1:
            lines.append(line)
        return {"status": "verified", "lines": lines, "points": points}
    except (ValueError, TypeError, OSError, KeyError, AttributeError):
        return suppressed("calibration_or_transform_invalid")
