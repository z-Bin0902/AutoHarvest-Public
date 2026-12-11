#!/usr/bin/env python3
"""ROS 2 node: generate a boustrophedon coverage path and drive it through Nav2.

Reads the field + coverage parameters, builds the path with
`coverage_planner.generate_coverage_path`, publishes it as a nav_msgs/Path
(transient_local, so RViz late-joiners see it), and on request sends every pose
to the Nav2 `NavigateThroughPoses` action.

Kick it off with the param `auto_start:=true`, or call the service:
    ros2 service call /coverage_navigator/start std_srvs/srv/Trigger {}
"""

import math

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_srvs.srv import Trigger
from visualization_msgs.msg import MarkerArray

from nav2_msgs.action import NavigateThroughPoses

from pkg_harvester_autonomy.coverage_planner import (
    CoverageSpec,
    FieldSpec,
    generate_coverage_path,
    summarize,
)
from pkg_harvester_autonomy.viz import coverage_markers


def _yaw_to_quat(yaw):
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


class CoverageNavigator(Node):
    def __init__(self):
        super().__init__("coverage_navigator")

        # ---- parameters (overridable via config/coverage.yaml or CLI) ----
        p = self.declare_parameter
        p("frame_id", "map")
        p("action_name", "navigate_through_poses")
        p("auto_start", False)
        p("auto_start_delay", 3.0)         # s, let Nav2 come up first
        # field
        p("field.origin_x", -18.0)
        p("field.origin_y", -1.425)
        p("field.length", 76.0)
        p("field.width", 23.5)
        p("field.angle", 0.0)
        # coverage
        p("coverage.swath_width", 2.85)
        p("coverage.overlap", 0.10)
        p("coverage.headland", 18.0)
        p("coverage.turning_radius", 5.5)
        p("coverage.start_left", True)
        p("coverage.point_spacing", 1.0)
        p("coverage.turn_spacing", 0.5)
        p("coverage.turn_style", "omega")

        self.frame_id = self.get_parameter("frame_id").value
        self.field, self.cov = self._specs_from_params()
        self.poses = generate_coverage_path(self.field, self.cov)
        self.get_logger().info(
            "coverage path: %s" % summarize(self.field, self.cov, self.poses))

        # ---- path publisher (latched for RViz) ----
        latched = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.path_pub = self.create_publisher(Path, "/coverage/path", latched)
        self.marker_pub = self.create_publisher(MarkerArray, "/coverage/markers", latched)
        self._path_msg = self._to_path_msg()
        self._marker_msg = coverage_markers(
            self.field, self.cov, self.frame_id, self.get_clock().now().to_msg())
        self._republish()
        self.create_timer(2.0, self._republish)

        # ---- action client + start trigger ----
        self.ac = ActionClient(
            self, NavigateThroughPoses, self.get_parameter("action_name").value)
        self.srv = self.create_service(Trigger, "~/start", self._on_start)
        self._goal_handle = None

        if self.get_parameter("auto_start").value:
            delay = float(self.get_parameter("auto_start_delay").value)
            self._auto_timer = self.create_timer(delay, self._auto_fire)

    # ----------------------------------------------------------------- specs
    def _republish(self):
        self.path_pub.publish(self._path_msg)
        self.marker_pub.publish(self._marker_msg)

    def _specs_from_params(self):
        g = lambda k: self.get_parameter(k).value
        field = FieldSpec(
            origin=(g("field.origin_x"), g("field.origin_y")),
            length=g("field.length"),
            width=g("field.width"),
            angle=g("field.angle"),
        )
        cov = CoverageSpec(
            swath_width=g("coverage.swath_width"),
            overlap=g("coverage.overlap"),
            headland=g("coverage.headland"),
            turning_radius=g("coverage.turning_radius"),
            start_left=g("coverage.start_left"),
            point_spacing=g("coverage.point_spacing"),
            turn_spacing=g("coverage.turn_spacing"),
            turn_style=g("coverage.turn_style"),
        )
        return field, cov

    # ----------------------------------------------------------------- msgs
    def _pose_stamped(self, x, y, yaw):
        ps = PoseStamped()
        ps.header.frame_id = self.frame_id
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(x)
        ps.pose.position.y = float(y)
        qx, qy, qz, qw = _yaw_to_quat(yaw)
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        return ps

    def _to_path_msg(self):
        msg = Path()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.poses = [self._pose_stamped(*p) for p in self.poses]
        return msg

    # ----------------------------------------------------------------- start
    def _auto_fire(self):
        self._auto_timer.cancel()
        self._send_goal()

    def _on_start(self, request, response):
        ok = self._send_goal()
        response.success = ok
        response.message = ("sent %d poses" % len(self.poses)) if ok \
            else "action server unavailable"
        return response

    def _send_goal(self):
        if not self.ac.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("NavigateThroughPoses server not available")
            return False
        goal = NavigateThroughPoses.Goal()
        goal.poses = [self._pose_stamped(*p) for p in self.poses]
        self.get_logger().info("sending %d coverage poses to Nav2" % len(goal.poses))
        fut = self.ac.send_goal_async(goal, feedback_callback=self._on_feedback)
        fut.add_done_callback(self._on_goal_response)
        return True

    def _on_goal_response(self, future):
        gh = future.result()
        if not gh.accepted:
            self.get_logger().error("coverage goal REJECTED by Nav2")
            return
        self._goal_handle = gh
        self.get_logger().info("coverage goal accepted")
        gh.get_result_async().add_done_callback(self._on_result)

    def _on_feedback(self, fb):
        remaining = fb.feedback.number_of_poses_remaining
        self.get_logger().info("poses remaining: %d" % remaining, throttle_duration_sec=5.0)

    def _on_result(self, future):
        self.get_logger().info("coverage run finished")


def main(args=None):
    rclpy.init(args=args)
    node = CoverageNavigator()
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