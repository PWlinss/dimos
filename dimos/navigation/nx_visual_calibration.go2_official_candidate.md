# Go2 official camera candidate (unverified)

`nx_visual_calibration.go2_official_candidate.json` is for offline visualization only.
The equidistant K and D come from https://raw.githubusercontent.com/dimensionalOS/dimos/main/dimos/robot/unitree/go2/front_camera_720.yaml (1280x720); K's first two rows are scaled by 0.5 for a 640x360 image, assuming full-frame resizing without crop or rectification. D is unchanged.
The base-to-camera translation (0.3, 0, 0) and camera-to-optical quaternion (-0.5, 0.5, -0.5, 0.5) follow the upstream Go2 connection.py reference, not a measurement of this robot. `ground_z_base=0` is a placeholder. The candidate is not verified for navigation.

Capture once with `python scripts/demo_nx_visual_capture.py OUTPUT_DIR --capture-seconds 10` and render with `python scripts/demo_nx_visual_projection.py dimos/navigation/nx_visual_calibration.go2_official_candidate.json OUTPUT_DIR/image.png OUTPUT_DIR/cloud.npy OUTPUT_DIR/odom_from_base.npy OUTPUT_DIR/overlay.png --candidate-preview`. The image-time TF and accumulated odom-frame map have separate timestamps recorded in metadata.json; this is a stationary visual diagnostic, not proof of synchronized moving geometry or measured calibration.

On 2026-11-05, a read-only NX multicast GStreamer probe reported upstream H.264 caps 1280x720 at 30 fps. The deployed bridge scales to 640x360 and limits output to 5 fps; it timestamps JPEG publication rather than exposure.

The 1280x720 candidate `nx_visual_calibration.go2_official_720p_candidate.json` uses the original K without scaling; the 640x360 candidate remains available for the prior stream. Both remain unverified.
