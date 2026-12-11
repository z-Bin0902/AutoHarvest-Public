"""A bounded, latest-image ROS 2 worker; no sensors or recorder are started."""
from array import array
from copy import deepcopy
import json
import threading
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from .engine import SegformerPredictor
from .images import decode_rgb, render


def image_message(values, encoding, header):
    if encoding == "16UC1":
        values = np.asarray(values, dtype="<u2")
    elif encoding == "32FC1":
        values = np.asarray(values, dtype="<f4")
    elif encoding == "rgb8":
        values = np.asarray(values, dtype=np.uint8)
    else:
        raise ValueError("unsupported output encoding")
    values = np.ascontiguousarray(values)
    result = Image()
    result.header = deepcopy(header)
    result.height, result.width = values.shape[:2]
    result.encoding = encoding
    result.is_bigendian = 0
    result.step = values.strides[0]
    result.data = array("B", values.tobytes())
    return result


class SegformerNode(Node):
    def __init__(self):
        super().__init__("segformer")
        defaults = {
            "model_path": "", "device": "cuda", "precision": "float32",
            "image_topic": "/camera/image_color", "image_reliability": "reliable",
            "input_height": 512, "input_width": 512,
            "confidence_threshold": 0.0, "max_rate_hz": 1.0,
            "publish_overlay": True, "overlay_alpha": 0.5,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        params = {key: self.get_parameter(key).value for key in defaults}
        rate, alpha = float(params["max_rate_hz"]), float(params["overlay_alpha"])
        if not np.isfinite(rate) or not 0 < rate <= 30:
            raise ValueError("max_rate_hz must be finite and in (0, 30]")
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("overlay_alpha must be in [0, 1]")
        if not params["image_topic"]:
            raise ValueError("image_topic must be nonempty")
        if params["image_reliability"] not in ("reliable", "best_effort"):
            raise ValueError("image_reliability must be reliable or best_effort")
        self.period, self.alpha = 1.0 / rate, alpha
        self.publish_overlay = bool(params["publish_overlay"])
        self.predictor = SegformerPredictor(
            params["model_path"], params["device"],
            int(params["input_height"]), int(params["input_width"]),
            float(params["confidence_threshold"]), params["precision"])
        self._condition = threading.Condition()
        self._pending = None
        self._stop = False
        self.failure = None
        self._received = self._replaced = self._processed = self._rejected = 0
        self._last_warning = 0.0
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        self.labels_pub = self.create_publisher(Image, "~/labels", qos)
        self.confidence_pub = self.create_publisher(Image, "~/confidence", qos)
        self.overlay_pub = self.create_publisher(Image, "~/overlay", qos)
        self.status_pub = self.create_publisher(String, "~/status", 1)
        info_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.info_pub = self.create_publisher(String, "~/model_info", info_qos)
        info = dict(self.predictor.info)
        info.update({"input_topic": params["image_topic"],
                     "output_size": "same as source image",
                     "header": "original source stamp and frame_id",
                     "scheduling": "latest image only, wall-clock rate limit",
                     "max_rate_hz": rate, "image_reliability": params["image_reliability"],
                     "output_reliability": "reliable"})
        self.info_pub.publish(String(data=json.dumps(info, ensure_ascii=False)))
        input_qos = QoSProfile(depth=1, reliability=(
            ReliabilityPolicy.RELIABLE if params["image_reliability"] == "reliable"
            else ReliabilityPolicy.BEST_EFFORT))
        self.subscription = self.create_subscription(
            Image, params["image_topic"], self._receive, input_qos)
        self.worker = threading.Thread(target=self._work, name="segformer-inference", daemon=True)
        self.worker.start()
        self._input_topic = params["image_topic"]
        self._last_received = 0
        self._progress_timer = self.create_timer(
            5.0, self._report_progress, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(
            "SegFormer-B0 ready: %s; %d classes; source=%s; %.2f Hz maximum"
            % (params["device"], len(self.predictor.labels), params["image_topic"], rate))

    def _report_progress(self):
        with self._condition:
            received, replaced = self._received, self._replaced
        if received == self._last_received:
            publishers = self.count_publishers(self._input_topic)
            self.get_logger().warning(
                "Waiting for new images on %s (publishers=%d, received=%d). "
                "Start camera/rosbag playback in the same ROS domain and check input QoS."
                % (self._input_topic, publishers, received))
        else:
            self.get_logger().info(
                "Segmentation: received=%d, processed=%d, replaced=%d, rejected=%d; "
                "view /segformer/overlay"
                % (received, self._processed, replaced, self._rejected))
        self._last_received = received

    def _receive(self, message):
        with self._condition:
            self._received += 1
            if self._pending is not None:
                self._replaced += 1
            self._pending = (message, time.monotonic(), self._received)
            self._condition.notify()

    def _work(self):
        next_due = 0.0
        while True:
            with self._condition:
                while not self._stop:
                    delay = next_due - time.monotonic()
                    if self._pending is not None and delay <= 0:
                        message, received_at, sequence = self._pending
                        self._pending = None
                        break
                    self._condition.wait(
                        timeout=max(delay, 0.001) if self._pending is not None else None)
                if self._stop:
                    return
            started = time.monotonic()
            next_due = started + self.period
            try:
                rgb = decode_rgb(message)
            except ValueError as exc:
                self._rejected += 1
                if started - self._last_warning > 5:
                    self.get_logger().warning(str(exc))
                    self._last_warning = started
                continue
            try:
                labels, confidence, inference_ms = self.predictor.predict(rgb)
                overlay = None
                if self.publish_overlay:
                    _, overlay = render(rgb, labels, self.predictor.colors, self.alpha)
                if self._stop or not rclpy.ok():
                    return
                self.labels_pub.publish(image_message(labels, "16UC1", message.header))
                self.confidence_pub.publish(image_message(confidence, "32FC1", message.header))
                if overlay is not None:
                    self.overlay_pub.publish(image_message(overlay, "rgb8", message.header))
                self._processed += 1
                with self._condition:
                    received, replaced = self._received, self._replaced
                status = {
                    "sequence": sequence,
                    "source_stamp_ns": message.header.stamp.sec * 1000000000
                                       + message.header.stamp.nanosec,
                    "frame_id": message.header.frame_id,
                    "width": message.width, "height": message.height,
                    "inference_ms": inference_ms,
                    "receive_to_publish_ms": (time.monotonic() - received_at) * 1000,
                    "processed": self._processed, "received": received,
                    "replaced_pending": replaced, "rejected_encoding_or_layout": self._rejected,
                }
                self.status_pub.publish(String(data=json.dumps(status)))
            except Exception as exc:
                if not self._stop and rclpy.ok():
                    self.failure = str(exc)
                    self.get_logger().fatal("inference stopped: %s" % exc)
                    rclpy.try_shutdown()
                return

    def close(self):
        with self._condition:
            self._stop = True
            self._pending = None
            self._condition.notify_all()
        self.worker.join(timeout=10.0)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SegformerNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
    if node is not None and node.failure is not None:
        raise RuntimeError(node.failure)

