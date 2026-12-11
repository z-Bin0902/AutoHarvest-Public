#!/usr/bin/env python3
"""Coverage mission executor (Stage 6): Omega coverage with active obstacle
avoidance via Nav2 NavigateThroughPoses.

For each segment (swath / Omega turn) it sets the header, then sends the
segment's (downsampled) poses to NavigateThroughPoses. The custom through-poses
BT (navigate_through_poses_slow_replan.xml) replans through them at 1 Hz
(routing around obstacles), windows the path with TruncatePathLocal, and the RPP
controller tracks the local window:

  * swath segment -> LOWER header (harvest), drive the pass (avoids obstacles).
  * turn  segment -> RAISE header (transit), drive the Omega loop.

Runs once on start (after startup_delay). Ctrl-C to stop.
"""

import math
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import MarkerArray

from nav2_msgs.action import NavigateThroughPoses

from pkg_harvester_autonomy.coverage_planner import (
    CoverageSpec,
    FieldSpec,
    generate_coverage_path,
    generate_segments,
)
from pkg_harvester_autonomy.viz import coverage_markers


def _yaw_to_quat(yaw):
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def _downsample(poses, min_spacing):
    """Keep poses at least min_spacing apart (always keep first + last) so Smac
    ComputePathThroughPoses stays cheap."""
    if len(poses) <= 2:
        return list(poses)
    out = [poses[0]]
    for p in poses[1:-1]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= min_spacing:
            out.append(p)
    out.append(poses[-1])
    return out


class CoverageMission(Node):
    def __init__(self):
        super().__init__("coverage_mission")
        p = self.declare_parameter
        p("frame_id", "map")
        p("action_name", "navigate_through_poses")
        p("startup_delay", 5.0)
        p("goal_spacing", 2.5)        # downsample segment poses to this spacing (m)
        p("header_topic", "/header_lift_position_controller/commands")
        p("header_down", 0.0)
        p("header_up", 0.524)
        p("header_settle", 2.0)
        p("field.origin_x", -18.0)
        p("field.origin_y", -1.425)
        p("field.length", 76.0)
        p("field.width", 23.5)
        p("field.angle", 0.0)
        p("coverage.swath_width", 2.85)
        p("coverage.overlap", 0.10)
        p("coverage.headland", 18.0)
        p("coverage.turning_radius", 5.5)
        p("coverage.start_left", True)
        p("coverage.point_spacing", 2.0)
        p("coverage.turn_spacing", 1.0)
        p("coverage.turn_style", "omega")

        self.frame_id = self.get_parameter("frame_id").value
        self.goal_spacing = float(self.get_parameter("goal_spacing").value)
        self.field, self.cov = self._specs()
        self.segments = generate_segments(self.field, self.cov)
        n_sw = sum(1 for s in self.segments if s["kind"] == "swath")
        n_tn = sum(1 for s in self.segments if s["kind"] == "turn")
        self.get_logger().info(
            "mission: %d segments (%d swaths, %d %s turns)"
            % (len(self.segments), n_sw, n_tn, self.cov.turn_style))

        latched = QoSProfile(depth=1,
                             reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pub = self.create_publisher(Path, "/coverage/path", latched)
        self.marker_pub = self.create_publisher(MarkerArray, "/coverage/markers", latched)
        self._path_msg = self._to_path_msg(generate_coverage_path(self.field, self.cov))
        self._marker_msg = coverage_markers(
            self.field, self.cov, self.frame_id, self.get_clock().now().to_msg())
        self._republish()
        self.create_timer(2.0, self._republish)

        self.header_pub = self.create_publisher(
            Float64MultiArray, self.get_parameter("header_topic").value, 10)
        self.ac = ActionClient(
            self, NavigateThroughPoses, self.get_parameter("action_name").value)

    def _specs(self):
        g = lambda k: self.get_parameter(k).value
        field = FieldSpec(origin=(g("field.origin_x"), g("field.origin_y")),
                          length=g("field.length"), width=g("field.width"),
                          angle=g("field.angle"))
        cov = CoverageSpec(swath_width=g("coverage.swath_width"),
                           overlap=g("coverage.overlap"),
                           headland=g("coverage.headland"),
                           turning_radius=g("coverage.turning_radius"),
                           start_left=g("coverage.start_left"),
                           point_spacing=g("coverage.point_spacing"),
                           turn_spacing=g("coverage.turn_spacing"),
                           turn_style=g("coverage.turn_style"))
        return field, cov

    def _pose_stamped(self, x, y, yaw):
        ps = PoseStamped()
        ps.header.frame_id = self.frame_id
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(x)
        ps.pose.position.y = float(y)
        _, _, qz, qw = _yaw_to_quat(yaw)
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        return ps

    def _to_path_msg(self, poses):
        msg = Path()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.poses = [self._pose_stamped(*p) for p in poses]
        return msg

    def _republish(self):
        self.path_pub.publish(self._path_msg)
        self.marker_pub.publish(self._marker_msg)

    def _set_header(self, angle):
        msg = Float64MultiArray()
        msg.data = [float(angle)]
        for _ in range(3):
            self.header_pub.publish(msg)
            time.sleep(0.1)

    def _drive(self, poses):
        if not self.ac.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("NavigateThroughPoses server unavailable (nav2 up?)")
            return False
        goal = NavigateThroughPoses.Goal()
        goal.poses = [self._pose_stamped(*p) for p in _downsample(poses, self.goal_spacing)]
        send = self.ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send)
        gh = send.result()
        if gh is None or not gh.accepted:
            self.get_logger().error("goal rejected")
            return False
        res = gh.get_result_async()
        rclpy.spin_until_future_complete(self, res)
        return True

    def run(self):
        delay = float(self.get_parameter("startup_delay").value)
        self.get_logger().info("waiting %.1fs for Nav2 ..." % delay)
        time.sleep(delay)
        settle = float(self.get_parameter("header_settle").value)
        down = float(self.get_parameter("header_down").value)
        up = float(self.get_parameter("header_up").value)
        for i, seg in enumerate(self.segments):
            if seg["kind"] == "swath":
                self.get_logger().info("[%d/%d] SWATH: header down, harvest"
                                       % (i + 1, len(self.segments)))
                self._set_header(down)
            else:
                self.get_logger().info("[%d/%d] TURN: header up, Omega"
                                       % (i + 1, len(self.segments)))
                self._set_header(up)
            time.sleep(settle)
            if not self._drive(seg["poses"]):
                self.get_logger().error("segment %d failed, aborting" % (i + 1))
                return
        self.get_logger().info("coverage mission complete; raising header")
        self._set_header(up)


def main(args=None):
    rclpy.init(args=args)
    node = CoverageMission()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()