#!/usr/bin/env python3
"""Bounded installed-launch verification in a caller-selected, unused ROS domain."""
import argparse
from array import array
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import numpy as np
from PIL import Image as PILImage
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String, Header
from autohar_segformer.node import image_message


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if not os.environ.get("ROS_DOMAIN_ID") or os.environ["ROS_DOMAIN_ID"] == "0":
        parser.error("set an isolated ROS_DOMAIN_ID explicitly")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    rgb = np.asarray(PILImage.open(args.input).convert("RGB"))
    rclpy.init()
    probe = rclpy.create_node("segformer_package_probe")
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        rclpy.spin_once(probe, timeout_sec=.1)
    others = [n for n in probe.get_node_names() if n != probe.get_name()]
    if others:
        raise RuntimeError("validation domain is occupied: " + repr(others))
    images, statuses, infos = {}, [], []
    sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
    for suffix in ("labels", "confidence", "overlay"):
        probe.create_subscription(
            Image, "/segformer/" + suffix,
            lambda msg, key=suffix: images.__setitem__((key, msg.header.stamp.sec), msg),
            sensor_qos)
    probe.create_subscription(String, "/segformer/status",
                              lambda m: statuses.append(json.loads(m.data)), 10)
    probe.create_subscription(
        String, "/segformer/model_info", lambda m: infos.append(json.loads(m.data)),
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                   reliability=ReliabilityPolicy.RELIABLE))
    publisher = probe.create_publisher(Image, "/segformer_test/color", sensor_qos)
    log = (output / "launch.log").open("w")
    child = subprocess.Popen([
        "ros2", "launch", "autohar_segformer", "segformer.launch.py",
        "image_topic:=/segformer_test/color", "max_rate_hz:=1.0",
    ], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    def wait_for(predicate, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise RuntimeError("launch exited: " + str(child.returncode))
            rclpy.spin_once(probe, timeout_sec=.05)
            if predicate():
                return
        raise TimeoutError("ROS assertion timeout; see launch.log")

    def publish(stamp):
        header = Header()
        header.stamp.sec, header.stamp.nanosec = stamp, 123456789
        header.frame_id = "camera_optical_link"
        publisher.publish(image_message(rgb, "rgb8", header))

    try:
        wait_for(lambda: bool(infos) and publisher.get_subscription_count() > 0, 45)
        # Unsupported monochrome input must not produce a semantic result.
        bad = Image()
        bad.header.stamp.sec = 99
        bad.height, bad.width, bad.step = 2, 2, 2
        bad.encoding, bad.data = "mono8", array("B", [0, 0, 0, 0])
        publisher.publish(bad)
        deadline = time.monotonic() + 1.1
        while time.monotonic() < deadline:
            rclpy.spin_once(probe, timeout_sec=.05)
        publish(101)
        wait_for(lambda: all((k, 101) in images for k in ("labels", "confidence", "overlay"))
                 and bool(statuses), 20)
        h, w = rgb.shape[:2]
        for kind, encoding, step in (("labels", "16UC1", w * 2),
                                     ("confidence", "32FC1", w * 4),
                                     ("overlay", "rgb8", w * 3)):
            message = images[kind, 101]
            assert (message.height, message.width, message.encoding, message.step) == (h, w, encoding, step)
            assert message.header.stamp.nanosec == 123456789
            assert message.header.frame_id == "camera_optical_link"
        labels = np.frombuffer(images["labels", 101].data, dtype="<u2").reshape(h, w)
        confidence = np.frombuffer(images["confidence", 101].data, dtype="<f4").reshape(h, w)
        assert labels.max() < len(infos[0]["class_names"])
        assert np.isfinite(confidence).all() and confidence.min() >= 0 and confidence.max() <= 1
        assert not any(stamp == 99 for _, stamp in images)
        for stamp in range(200, 220):
            publish(stamp)
            rclpy.spin_once(probe, timeout_sec=.01)
        wait_for(lambda: ("labels", 219) in images and statuses[-1]["source_stamp_ns"] // 1000000000 == 219, 15)
        burst_outputs = [key for key in images if key[0] == "labels" and 200 <= key[1] < 220]
        assert len(burst_outputs) < 20
        assert statuses[-1]["replaced_pending"] > 0
        # Direct CT020 Bayer branch: no intermediate color transport.
        raw = Image()
        raw.header.stamp.sec, raw.header.stamp.nanosec = 301, 987654321
        raw.header.frame_id = "camera_optical_link"
        raw.height, raw.width, raw.step = 64, 96, 96
        raw.encoding = "bayer_gbrg8"
        raw.data = array("B", np.full((64, 96), 120, dtype=np.uint8).tobytes())
        publisher.publish(raw)
        wait_for(lambda: all((k, 301) in images for k in ("labels", "confidence", "overlay")), 15)
        assert images["labels", 301].header.stamp.nanosec == 987654321
        assert (images["labels", 301].height, images["labels", 301].width) == (64, 96)
        assert infos[0]["unknown_id"] == 65535
        report = {
            "passed": True, "model_info": infos[0],
            "checks": ["source_size_and_header", "uint16_labels", "float32_confidence",
                       "rgb_overlay", "reject_unsupported_mono", "bounded_latest_image_queue",
                       "direct_bayer"],
            "burst_inputs": 20, "burst_outputs": len(burst_outputs),
            "statuses": statuses, "source": str(Path(args.input).resolve()),
            "scope": "actual checkpoint; diagnostic RGB from recorded video; synthetic headers and Bayer fixture",
        }
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"passed": True, "burst_outputs": len(burst_outputs),
                          "processed": statuses[-1]["processed"]}), flush=True)
    finally:
        (output / "observations.json").write_text(json.dumps({"image_keys": list(images), "statuses": statuses, "model_info_count": len(infos)}, indent=2) + "\n")
        if child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=5)
        log.close()
        probe.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
