#!/usr/bin/env python3
"""Component A: progress-indexed local planner for coverage (Stage 6).

Owns the full Omega coverage reference path and a MONOTONIC progress index s.
Each control cycle it:
  1. projects the robot onto the path FORWARD of s (never jumps back / onto a
     fold-back branch) -> updates s. Deterministic alternative to the
     closest-point/carrot heuristics (RPP / TruncatePathLocal) that get confused
     on the self-folding Omega.
  2. extracts a forward window path[s : s + window_length] (no fold inside a
     short forward window) and (re)sends it to MPPI via the FollowPath action,
     refreshed every ~refresh_distance m so MPPI always has path ahead (also
     fixes the end-of-segment veer).
  3. sets the header (down on swath, up on turn) when s crosses a segment edge.
  4. holds + cancels the drive while /mission/estop or /mission/pause is True.

Component B (controller / reactive trajectory + avoidance) is MPPI, unchanged.
Run: gz_sim + slam + nav2, then this node (no BT for now).
"""

import math

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

import tf2_ros
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import Bool, Float64MultiArray
from visualization_msgs.msg import MarkerArray

from nav2_msgs.action import FollowPath

from pkg_harvester_autonomy.coverage_planner import (
    CoverageSpec, FieldSpec, generate_segments,
)
from pkg_harvester_autonomy.viz import coverage_markers


def _quat(yaw):
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


class LocalPlanner(Node):
    def __init__(self):
        super().__init__("local_planner")
        p = self.declare_parameter
        p("frame_id", "map")
        p("robot_frame", "base_footprint")
        p("action_name", "follow_path")
        p("controller_id", "FollowPath")
        p("goal_checker_id", "goal_checker")
        p("window_length", 12.0)
        p("refresh_distance", 6.0)
        p("search_ahead", 5.0)
        p("control_rate", 5.0)
        p("startup_delay", 5.0)
        p("header_topic", "/header_lift_position_controller/commands")
        p("header_up", 0.524)
        p("header_down", 0.0)
        p("estop_topic", "/mission/estop")
        p("pause_topic", "/mission/pause")
        p("field.origin_x", -20.0)
        p("field.origin_y", -1.425)
        p("field.length", 80.0)
        p("field.width", 23.5)
        p("field.angle", 0.0)
        p("coverage.swath_width", 2.85)
        p("coverage.overlap", 0.10)
        p("coverage.headland", 20.0)
        p("coverage.turning_radius", 6.5)
        p("coverage.start_left", True)
        p("coverage.point_spacing", 1.0)
        p("coverage.turn_spacing", 0.5)
        p("coverage.turn_style", "omega")

        g = lambda k: self.get_parameter(k).value
        self.frame = g("frame_id")
        self.robot_frame = g("robot_frame")
        self.win_L = float(g("window_length"))
        self.refresh = float(g("refresh_distance"))
        self.search_ahead = float(g("search_ahead"))
        self.startup_delay = float(g("startup_delay"))
        self.h_up, self.h_down = float(g("header_up")), float(g("header_down"))
        self.controller_id = g("controller_id")
        self.goal_checker_id = g("goal_checker_id")

        field = FieldSpec(origin=(g("field.origin_x"), g("field.origin_y")),
                          length=g("field.length"), width=g("field.width"),
                          angle=g("field.angle"))
        cov = CoverageSpec(swath_width=g("coverage.swath_width"), overlap=g("coverage.overlap"),
                           headland=g("coverage.headland"), turning_radius=g("coverage.turning_radius"),
                           start_left=g("coverage.start_left"), point_spacing=g("coverage.point_spacing"),
                           turn_spacing=g("coverage.turn_spacing"), turn_style=g("coverage.turn_style"))
        segs = generate_segments(field, cov)
        self.pts, self.kind = [], []
        for sg in segs:
            for q in sg["poses"]:
                self.pts.append((float(q[0]), float(q[1]), float(q[2])))
                self.kind.append(sg["kind"])
        self.seglen = [0.0] * len(self.pts)
        for i in range(len(self.pts) - 1):
            self.seglen[i] = math.hypot(self.pts[i + 1][0] - self.pts[i][0],
                                        self.pts[i + 1][1] - self.pts[i][1])
        self.get_logger().info("reference: %d pts, %.1f m, %d segments"
                               % (len(self.pts), sum(self.seglen), len(segs)))

        self.s = 0
        self.last_sent_s = -1
        self.header_target = self.h_up
        self.goal_handle = None
        self.started = False
        self.done = False
        self.estop = False
        self.pause = False
        self._t0 = self.get_clock().now()

        latched = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pub = self.create_publisher(Path, "/coverage/path", latched)
        self.marker_pub = self.create_publisher(MarkerArray, "/coverage/markers", latched)
        self._path_msg = self._to_path_msg(self.pts)
        self._marker_msg = coverage_markers(field, cov, self.frame, self.get_clock().now().to_msg())
        self._republish()
        self.create_timer(2.0, self._republish)

        self.header_pub = self.create_publisher(Float64MultiArray, g("header_topic"), 10)
        self.ac = ActionClient(self, FollowPath, g("action_name"))
        self.tf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tf, self)
        self.create_subscription(Bool, g("estop_topic"),
                                 lambda m: setattr(self, "estop", bool(m.data)), 10)
        self.create_subscription(Bool, g("pause_topic"),
                                 lambda m: setattr(self, "pause", bool(m.data)), 10)
        self.create_timer(1.0 / float(g("control_rate")), self._tick)

    def _to_path_msg(self, pts):
        msg = Path()
        msg.header.frame_id = self.frame
        msg.header.stamp = rclpy.time.Time().to_msg()   # 0 = use latest TF (no future-stamp)
        for (x, y, yaw) in pts:
            ps = PoseStamped()
            ps.header.frame_id = self.frame
            ps.pose.position.x = x
            ps.pose.position.y = y
            _, _, qz, qw = _quat(yaw)
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw
            msg.poses.append(ps)
        return msg

    def _republish(self):
        self._path_msg.header.stamp = self.get_clock().now().to_msg()
        self.path_pub.publish(self._path_msg)
        self.marker_pub.publish(self._marker_msg)

    def _robot_xy(self):
        try:
            t = self.tf.lookup_transform(self.frame, self.robot_frame, rclpy.time.Time())
            return t.transform.translation.x, t.transform.translation.y
        except Exception:
            return None

    def _project(self, rx, ry):
        best, bd = self.s, math.hypot(self.pts[self.s][0] - rx, self.pts[self.s][1] - ry)
        i, acc = self.s, 0.0
        while i < len(self.pts) - 1 and acc < self.search_ahead:
            d = math.hypot(self.pts[i][0] - rx, self.pts[i][1] - ry)
            if d < bd:
                bd, best = d, i
            acc += self.seglen[i]
            i += 1
        return max(best, self.s)

    def _arclen(self, a, b):
        return sum(self.seglen[a:b]) if b > a else 0.0

    def _window(self, s):
        out = [self.pts[s]]
        acc, i = 0.0, s
        while i < len(self.pts) - 1 and acc < self.win_L:
            acc += self.seglen[i]
            i += 1
            out.append(self.pts[i])
        return out

    def _set_header(self, angle):
        m = Float64MultiArray()
        m.data = [float(angle)]
        self.header_pub.publish(m)

    def _send_window(self):
        if not self.ac.server_is_ready():
            return False
        goal = FollowPath.Goal()
        goal.path = self._to_path_msg(self._window(self.s))
        goal.controller_id = self.controller_id
        goal.goal_checker_id = self.goal_checker_id
        self.ac.send_goal_async(goal).add_done_callback(self._on_goal)
        return True

    def _on_goal(self, fut):
        gh = fut.result()
        if gh is not None and gh.accepted:
            self.goal_handle = gh
            gh.get_result_async().add_done_callback(self._on_result)
        else:
            self.goal_handle = None

    def _on_result(self, fut):
        # FollowPath finished (succeeded / aborted on a TF hiccup / canceled):
        # clear the handle so the next _tick re-sends the current forward window
        # instead of stalling until 6 m of progress a stopped robot never makes.
        self.goal_handle = None

    def _cancel(self):
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None

    def _tick(self):
        if self.done:
            return
        if not self.started:
            if (self.get_clock().now() - self._t0).nanoseconds * 1e-9 < self.startup_delay:
                return
            if not self.ac.server_is_ready():
                self.get_logger().info("waiting for FollowPath (MPPI) server ...",
                                       throttle_duration_sec=3.0)
                return
            self.started = True
            self.get_logger().info("local_planner started")

        self._set_header(self.header_target)

        if self.estop or self.pause:
            self._cancel()
            self.last_sent_s = -1
            self.get_logger().info("HOLD (estop/pause)", throttle_duration_sec=3.0)
            return

        rxy = self._robot_xy()
        if rxy is None:
            self.get_logger().info("no TF %s->%s yet" % (self.frame, self.robot_frame),
                                   throttle_duration_sec=3.0)
            return

        self.s = self._project(*rxy)

        kind = self.kind[self.s]
        target = self.h_down if kind == "swath" else self.h_up
        if target != self.header_target:
            self.header_target = target
            self.get_logger().info("segment -> %s : header %.3f" % (kind, target))

        if self.s >= len(self.pts) - 2:
            self.get_logger().info("coverage complete; raising header")
            self.header_target = self.h_up
            self._set_header(self.h_up)
            self._cancel()
            self.done = True
            return

        if self.last_sent_s < 0 or self.goal_handle is None \
                or self._arclen(self.last_sent_s, self.s) >= self.refresh:
            if self._send_window():
                self.last_sent_s = self.s


def main(args=None):
    rclpy.init(args=args)
    node = LocalPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()