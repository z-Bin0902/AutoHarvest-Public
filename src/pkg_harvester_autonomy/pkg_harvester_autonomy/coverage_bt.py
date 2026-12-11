#!/usr/bin/env python3
"""Mission-layer BEHAVIOR TREE for coverage harvest (Stage 6, py_trees).

Two layers:
  * navigation layer = Nav2 (NavigateThroughPoses -> Smac replan + TruncatePathLocal
    + MPPI), invoked per segment by the DriveSegment action-client leaves below.
  * mission layer (this tree), ticked at 5 Hz:

      Sequence(memory=False)  "Mission"            <- guards re-checked EVERY tick
        |- FlagGuard  EStop    (/mission/estop)    <- True => hold + cancel current drive
        |- FlagGuard  Pause    (/mission/pause)    <- True => hold
        `- Sequence(memory=True) "Work"
             |- SetHeader UP            (startup / transit)
             |- [ SetHeader DOWN -> DriveSegment ]   for each swath
             |- [ SetHeader UP   -> DriveSegment ]   for each Omega turn
             `- SetHeader UP            (finish)

Leaf behaviours: SetHeader (publishes header cmd), FlagGuard (estop/pause),
DriveSegment (py_trees_ros action client -> NavigateThroughPoses).

Test the guards live:  ros2 topic pub /mission/estop std_msgs/msg/Bool "{data: true}"
"""

import math

import py_trees
import py_trees_ros
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import Bool, Float64MultiArray
from visualization_msgs.msg import MarkerArray
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from nav2_msgs.action import FollowPath

from pkg_harvester_autonomy.coverage_planner import (
    CoverageSpec, FieldSpec, generate_coverage_path, generate_segments,
)
from pkg_harvester_autonomy.viz import coverage_markers


def _quat(yaw):
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def _downsample(poses, spacing):
    if len(poses) <= 2:
        return list(poses)
    out = [poses[0]]
    for p in poses[1:-1]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= spacing:
            out.append(p)
    out.append(poses[-1])
    return out


# --------------------------------------------------------------------------- #
# leaf behaviours
# --------------------------------------------------------------------------- #
class SetHeader(py_trees.behaviour.Behaviour):
    """Publish a header-lift position command, hold RUNNING for `settle` s."""

    def __init__(self, name, topic, angle, settle):
        super().__init__(name)
        self.topic, self.angle, self.settle = topic, float(angle), float(settle)

    def setup(self, **kwargs):
        self.node = kwargs["node"]
        self.pub = self.node.create_publisher(Float64MultiArray, self.topic, 10)

    def initialise(self):
        self._t0 = self.node.get_clock().now()
        self._publish()

    def _publish(self):
        m = Float64MultiArray()
        m.data = [self.angle]
        self.pub.publish(m)

    def update(self):
        self._publish()
        dt = (self.node.get_clock().now() - self._t0).nanoseconds * 1e-9
        return py_trees.common.Status.SUCCESS if dt >= self.settle \
            else py_trees.common.Status.RUNNING


class FlagGuard(py_trees.behaviour.Behaviour):
    """SUCCESS while the Bool flag is False; RUNNING (hold) while True."""

    def __init__(self, name, topic):
        super().__init__(name)
        self.topic = topic
        self._flag = False

    def setup(self, **kwargs):
        self.node = kwargs["node"]
        self.node.create_subscription(Bool, self.topic, self._cb, 10)

    def _cb(self, msg):
        self._flag = bool(msg.data)

    def update(self):
        if self._flag:
            self.feedback_message = "ACTIVE -> hold"
            return py_trees.common.Status.RUNNING
        return py_trees.common.Status.SUCCESS


# --------------------------------------------------------------------------- #
# tree assembly
# --------------------------------------------------------------------------- #
def _pose_stamped(frame, x, y, yaw):
    ps = PoseStamped()
    ps.header.frame_id = frame
    _, _, qz, qw = _quat(yaw)
    ps.pose.position.x = float(x)
    ps.pose.position.y = float(y)
    ps.pose.orientation.z = qz
    ps.pose.orientation.w = qw
    return ps


def _drive_segment(name, poses_xyyaw, frame):
    path = Path()
    path.header.frame_id = frame
    path.poses = [_pose_stamped(frame, *p) for p in poses_xyyaw]
    goal = FollowPath.Goal()
    goal.path = path
    goal.controller_id = "FollowPath"
    goal.goal_checker_id = "goal_checker"
    return py_trees_ros.action_clients.FromConstant(
        name=name,
        action_type=FollowPath,
        action_name="follow_path",
        action_goal=goal,
        generate_feedback_message=lambda msg: "dist_to_goal %.1f"
        % msg.feedback.distance_to_goal,
    )


def create_tree(node):
    g = lambda k: node.get_parameter(k).value
    frame = g("frame_id")
    htopic = g("header_topic")
    up, down, settle = float(g("header_up")), float(g("header_down")), float(g("header_settle"))
    spacing = float(g("goal_spacing"))

    field = FieldSpec(origin=(g("field.origin_x"), g("field.origin_y")),
                      length=g("field.length"), width=g("field.width"), angle=g("field.angle"))
    cov = CoverageSpec(swath_width=g("coverage.swath_width"), overlap=g("coverage.overlap"),
                       headland=g("coverage.headland"), turning_radius=g("coverage.turning_radius"),
                       start_left=g("coverage.start_left"), point_spacing=g("coverage.point_spacing"),
                       turn_spacing=g("coverage.turn_spacing"), turn_style=g("coverage.turn_style"))
    segments = generate_segments(field, cov)
    node.get_logger().info("BT mission: %d segments" % len(segments))

    work = py_trees.composites.Sequence(name="Work", memory=True)
    work.add_child(SetHeader("Startup-RaiseHeader", htopic, up, settle))
    for i, seg in enumerate(segments):
        angle = down if seg["kind"] == "swath" else up
        label = "%02d-%s" % (i + 1, seg["kind"])
        leg = py_trees.composites.Sequence(name=label, memory=True)
        leg.add_child(SetHeader("Header-" + label, htopic, angle, settle))
        drive = _drive_segment("Drive-" + label, seg["poses"], frame)
        leg.add_child(py_trees.decorators.Retry(
            name="Retry-" + label, child=drive, num_failures=3))
        work.add_child(leg)
    work.add_child(SetHeader("Finish-RaiseHeader", htopic, up, settle))

    root = py_trees.composites.Sequence(name="Mission", memory=False)
    root.add_child(FlagGuard("EStopClear", "/mission/estop"))
    root.add_child(FlagGuard("NotPaused", "/mission/pause"))
    root.add_child(work)

    # ---- RViz: publish coverage path + field markers (latched + 2 Hz republish) ----
    latched = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                         durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
    ppub = node.create_publisher(Path, "/coverage/path", latched)
    mpub = node.create_publisher(MarkerArray, "/coverage/markers", latched)
    path_msg = Path()
    path_msg.header.frame_id = frame
    path_msg.poses = [_pose_stamped(frame, *p) for p in generate_coverage_path(field, cov)]
    marker_msg = coverage_markers(field, cov, frame, node.get_clock().now().to_msg())

    def _republish():
        path_msg.header.stamp = node.get_clock().now().to_msg()
        ppub.publish(path_msg)
        mpub.publish(marker_msg)

    _republish()
    node.create_timer(2.0, _republish)
    return root


def _declare(node):
    p = node.declare_parameter
    p("frame_id", "map")
    p("header_topic", "/header_lift_position_controller/commands")
    p("header_up", 0.524)
    p("header_down", 0.0)
    p("header_settle", 2.0)
    p("goal_spacing", 2.5)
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


def main(args=None):
    rclpy.init(args=args)
    node = Node("coverage_bt")
    _declare(node)
    root = create_tree(node)
    tree = py_trees_ros.trees.BehaviourTree(root, unicode_tree_debug=True)
    try:
        tree.setup(node=node, timeout=20.0)
    except py_trees_ros.exceptions.TimedOutError:
        node.get_logger().error("BT setup timed out (is Nav2 / the action server up?)")
        rclpy.try_shutdown()
        return
    tree.tick_tock(period_ms=200)   # 5 Hz mission tick
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        tree.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()