# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
"""Short read-only LCM and web camera throughput benchmark on the NX."""
import argparse
import base64
import json
import statistics
import time

import cv2
import numpy as np
import psutil
import socketio

from dimos.core.transport import LCMTransport
from dimos.msgs.sensor_msgs import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=8)
    args = parser.parse_args()
    if not 0 < args.seconds <= 60:
        parser.error("seconds must be within (0, 60]")
    records = {"lcm": [], "web": []}
    web_size = []

    def on_image(image: Image) -> None:
        records["lcm"].append((time.time(), image.ts, image.width, image.height))

    def on_frame(frame: dict) -> None:
        if not web_size:
            data = base64.b64decode(frame["src"].split(",", 1)[1])
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            web_size.extend((image.shape[1], image.shape[0]))
        records["web"].append((time.time(), frame["ts"], *web_size))

    transport = LCMTransport("/color_image", Image)
    transport.subscribe(on_image)
    client = socketio.Client()
    client.on("camera_frame", on_frame)
    try:
        client.connect("http://127.0.0.1:7779", transports=["websocket"], wait_timeout=10)
        psutil.cpu_percent(percpu=True)
        time.sleep(args.seconds)
        cpu = psutil.cpu_percent(percpu=True)
    finally:
        if client.connected:
            client.disconnect()
        transport.stop()
    for name, samples in records.items():
        gaps = np.diff([row[0] for row in samples])
        ages = [row[0] - row[1] for row in samples]
        print(json.dumps({
            "stream": name, "frames": len(samples),
            "fps": (len(samples) - 1) / (samples[-1][0] - samples[0][0]) if len(samples) > 1 else None,
            "size": samples[-1][2:] if samples else None,
            "age_median_s": statistics.median(ages) if ages else None,
            "gap_p95_s": float(np.percentile(gaps, 95)) if len(gaps) else None,
            "cpu_percent_per_core": cpu, "memory_available_bytes": psutil.virtual_memory().available,
        }))


if __name__ == "__main__":
    main()
