"""Latest-scan semantic inference with source-aligned output and progress."""
import json
from pathlib import Path
import threading
import time
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from .engine import Predictor
from .points import decode, append_semantics, STATUS_NAMES


class RandLANode(Node):
    def __init__(self):
        super().__init__("randla")
        defaults=dict(model_path="", geometry_config="", point_topic="/iv_points",
                      input_reliability="reliable", device="cuda", max_rate_hz=1.0,
                      max_patches=4, confidence_threshold=0.0, seed=0)
        for k,v in defaults.items(): self.declare_parameter(k,v)
        p={k:self.get_parameter(k).value for k in defaults}
        if not np.isfinite(p["max_rate_hz"]) or not 0 < p["max_rate_hz"] <= 20:
            raise ValueError("max_rate_hz must be in (0,20]")
        if p["input_reliability"] not in ("reliable","best_effort"):
            raise ValueError("input_reliability must be reliable or best_effort")
        geometry=yaml.safe_load(Path(p["geometry_config"]).read_text())
        geometry={k:geometry[k] for k in ["input_lidar_frame","range_m","mount_pitch_deg","self_filter"]}
        self.predictor=Predictor(p["model_path"],geometry,p["device"],int(p["max_patches"]),
                                 float(p["confidence_threshold"]),int(p["seed"]))
        self.expected_frame=geometry["input_lidar_frame"]
        self.topic=p["point_topic"];self.period=1./p["max_rate_hz"]
        self.condition=threading.Condition();self.pending=None;self.stopping=False;self.failure=None
        self.received=self.replaced=self.processed=self.rejected=self.last_received=0
        reliable=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE)
        self.publisher=self.create_publisher(PointCloud2,"~/points",reliable)
        self.status_pub=self.create_publisher(String,"~/status",1)
        self.info_pub=self.create_publisher(String,"~/model_info",QoSProfile(
            depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        info=dict(self.predictor.info,status_codes=STATUS_NAMES,input_topic=self.topic,
                  input_reliability=p["input_reliability"],input_qos_depth=32,max_rate_hz=p["max_rate_hz"],
                  scheduling="latest pending scan only; wall-clock limit")
        self.info_pub.publish(String(data=json.dumps(info)))
        # Match the existing raw-cloud replay history; the application still keeps one pending scan.
        self.subscription=self.create_subscription(PointCloud2,self.topic,self.receive,QoSProfile(
            depth=32,reliability=ReliabilityPolicy.RELIABLE if p["input_reliability"]=="reliable"
            else ReliabilityPolicy.BEST_EFFORT))
        self.worker=threading.Thread(target=self.work,name="randla-inference",daemon=True);self.worker.start()
        self.timer=self.create_timer(5.,self.progress,clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info("RandLA-Net ready: %s; %d classes; source=%s; max %.2f Hz" %
            (p["device"],len(self.predictor.config["class_names"]),self.topic,p["max_rate_hz"]))

    def receive(self,message):
        with self.condition:
            self.received+=1
            if self.pending is not None:self.replaced+=1
            self.pending=(message,time.monotonic(),self.received);self.condition.notify()

    def progress(self):
        if self.received==self.last_received:
            self.get_logger().warning("Waiting for new clouds on %s (publishers=%d, received=%d); start source/replay in the same ROS domain." %
                (self.topic,self.count_publishers(self.topic),self.received))
        else:
            self.get_logger().info("LiDAR segmentation: received=%d, processed=%d, replaced=%d, rejected=%d; view /randla/points" %
                (self.received,self.processed,self.replaced,self.rejected))
        self.last_received=self.received

    def work(self):
        next_due=0.
        while True:
            with self.condition:
                while not self.stopping:
                    delay=next_due-time.monotonic()
                    if self.pending is not None and delay<=0:
                        message,received_at,sequence=self.pending;self.pending=None;break
                    self.condition.wait(timeout=max(delay,.001) if self.pending is not None else None)
                if self.stopping:return
            next_due=time.monotonic()+self.period
            try:
                if message.header.frame_id!=self.expected_frame:
                    raise ValueError("unexpected cloud frame: "+message.header.frame_id)
                if message.width*message.height>250000:
                    raise ValueError("cloud exceeds 250000-point safety bound")
                points=decode(message)
            except ValueError as exc:
                self.rejected+=1;self.get_logger().warning(str(exc));continue
            try:
                labels,scores,status,report=self.predictor.predict(points)
                enriched=append_semantics(message,labels,scores,status,self.predictor.palette)
                if self.stopping or not rclpy.ok():return
                self.publisher.publish(enriched);self.processed+=1
                report.update(sequence=sequence,source_stamp_ns=message.header.stamp.sec*10**9+message.header.stamp.nanosec,
                    frame_id=message.header.frame_id,received=self.received,processed=self.processed,
                    replaced_pending=self.replaced,rejected=self.rejected,
                    receive_to_publish_ms=(time.monotonic()-received_at)*1000)
                self.status_pub.publish(String(data=json.dumps(report)))
            except Exception as exc:
                if not self.stopping and rclpy.ok():
                    self.failure=str(exc);self.get_logger().fatal("inference stopped: "+str(exc));rclpy.try_shutdown()
                return

    def close(self):
        with self.condition:
            self.stopping=True;self.pending=None;self.condition.notify_all()
        self.worker.join(timeout=15.)


def main(args=None):
    rclpy.init(args=args);node=None
    try:
        node=RandLANode();rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        if node is not None:node.close();node.destroy_node()
        rclpy.try_shutdown()
    if node is not None and node.failure is not None:raise RuntimeError(node.failure)
