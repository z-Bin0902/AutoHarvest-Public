#!/usr/bin/env python3
"""Plot recorded AutoHar GnssNav samples as a bounded local-ENU path."""

import math
from collections import deque

import rclpy
from autohar_data_capture_interfaces.msg import GnssNav
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from visualization_msgs.msg import Marker

from .core import (
    geodetic_to_local_enu,
    heading_to_ros_yaw,
    nav_sample_is_valid,
)


def _stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _sample_values(message):
    return {
        'source_time_valid': message.source_time_valid,
        'stamp_ns': _stamp_ns(message.header.stamp),
        'position_type': message.position_type,
        'satellites_used': message.satellites_used,
        'position_frequency_hz': message.position_frequency_hz,
        'antenna_setup': message.antenna_setup,
        'longitude_deg': message.longitude_deg,
        'latitude_deg': message.latitude_deg,
        'ellipsoid_height_m': message.ellipsoid_height_m,
        'velocity_east_mps': message.velocity_east_mps,
        'velocity_north_mps': message.velocity_north_mps,
        'velocity_up_mps': message.velocity_up_mps,
        'pdop': message.pdop,
        'hdop': message.hdop,
        'ground_speed_mps': message.ground_speed_mps,
        'heading_deg': message.heading_deg,
    }


class GnssNavVisualizer(Node):
    """Convert valid GnssNav messages into a rolling RViz Path and marker."""

    def __init__(self):
        super().__init__('gnss_nav_visualizer')
        self.declare_parameter('input_topic', '/gnss/nav')
        self.declare_parameter('path_topic', '/gnss/path')
        self.declare_parameter('marker_topic', '/gnss/current_point')
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('max_path_points', 5000)
        self.declare_parameter('marker_scale_m', 0.8)

        def get(name):
            return self.get_parameter(name).value

        self.frame_id = str(get('frame_id')).strip()
        self.max_path_points = int(get('max_path_points'))
        self.marker_scale_m = float(get('marker_scale_m'))
        if not self.frame_id:
            raise ValueError('frame_id must not be empty')
        if not 2 <= self.max_path_points <= 100000:
            raise ValueError('max_path_points must be in [2, 100000]')
        if (not math.isfinite(self.marker_scale_m) or
                self.marker_scale_m <= 0.0):
            raise ValueError('marker_scale_m must be positive and finite')

        self.origin = None
        self.last_stamp_ns = None
        self.poses = deque(maxlen=self.max_path_points)
        self.accepted = 0
        self.rejected = 0
        self.path_publisher = self.create_publisher(
            Path, str(get('path_topic')), 1)
        self.marker_publisher = self.create_publisher(
            Marker, str(get('marker_topic')), 1)
        self.create_subscription(
            GnssNav, str(get('input_topic')), self._on_nav,
            qos_profile_sensor_data)
        self.get_logger().info(
            'GNSS NAV replay view: %s -> %s, max_path_points=%d' % (
                str(get('input_topic')), str(get('path_topic')),
                self.max_path_points))

    def _on_nav(self, message):
        values = _sample_values(message)
        stamp_ns = int(values['stamp_ns'])
        if (not nav_sample_is_valid(values) or
                (self.last_stamp_ns is not None and
                 stamp_ns <= self.last_stamp_ns)):
            self.rejected += 1
            return

        latitude = float(values['latitude_deg'])
        longitude = float(values['longitude_deg'])
        height = float(values['ellipsoid_height_m'])
        if self.origin is None:
            self.origin = (latitude, longitude, height)
            self.get_logger().info(
                'GNSS local ENU origin: lat=%.9f lon=%.9f h=%.3f' %
                self.origin)
        east, north, up = geodetic_to_local_enu(
            latitude, longitude, height, self.origin)

        pose = PoseStamped()
        pose.header.stamp = message.header.stamp
        pose.header.frame_id = self.frame_id
        pose.pose.position.x = east
        pose.pose.position.y = north
        pose.pose.position.z = up
        yaw = heading_to_ros_yaw(values['heading_deg'])
        pose.pose.orientation.z = math.sin(0.5 * yaw)
        pose.pose.orientation.w = math.cos(0.5 * yaw)
        self.poses.append(pose)
        self.last_stamp_ns = stamp_ns
        self.accepted += 1

        path = Path()
        path.header = pose.header
        path.poses = list(self.poses)
        self.path_publisher.publish(path)

        marker = Marker()
        marker.header = pose.header
        marker.ns = 'gnss_nav_replay'
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose = pose.pose
        marker.scale.x = self.marker_scale_m
        marker.scale.y = self.marker_scale_m
        marker.scale.z = self.marker_scale_m
        marker.color.r = 1.0
        marker.color.g = 0.25
        marker.color.b = 0.05
        marker.color.a = 1.0
        self.marker_publisher.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = GnssNavVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
