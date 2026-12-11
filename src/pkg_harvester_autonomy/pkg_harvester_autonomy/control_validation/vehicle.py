"""Rear-steer geometry. Reference F is the FRONT, non-steering axle centre.

These constants describe the checked simulation model, not measured hardware.
Positive joint angles rotate about URDF -Z; physical wheel yaw is negative.
The cutting line is an explicit assumption, distinct from the feeder bbox.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Vehicle:
    wheelbase: float = 2.9365
    front_x: float = 1.43324116138999  # F relative to base_footprint B
    drive_track: float = 2.020
    kingpin_track: float = 1.3765
    drive_radius: float = 0.547
    joint_limit: float = 0.60         # actual wheels.xacro, NOT stale YAML
    header_up: float = 0.524
    header_down: float = 0.0
    cutting_x: float = 4.00191       # assumed front of dimension-table bbox
    cutting_y: float = 0.0           # ASSUMED cutter centre; needs CAD/measurement
    cutting_width: float = 2.85

    @property
    def min_radius(self):
        return self.wheelbase / math.tan(self.joint_limit) + self.kingpin_track / 2

    def joint_angles(self, curvature, track=None):
        """Right, left URDF joint coordinates, rad; signed curvature 1/m."""
        t = self.kingpin_track if track is None else track
        return (math.atan2(self.wheelbase * curvature, 1 + t * curvature / 2),
                math.atan2(self.wheelbase * curvature, 1 - t * curvature / 2))

    def drive_rates(self, speed, curvature):
        return (speed * (1 + self.drive_track * curvature / 2) / self.drive_radius,
                speed * (1 - self.drive_track * curvature / 2) / self.drive_radius)

    def base_pose(self, front_pose):
        x, y, yaw = front_pose
        return x - self.front_x * math.cos(yaw), y - self.front_x * math.sin(yaw), yaw

    def front_pose(self, base_pose):
        x, y, yaw = base_pose
        return x + self.front_x * math.cos(yaw), y + self.front_x * math.sin(yaw), yaw

    def base_twist(self, speed, yaw_rate):
        return speed, -self.front_x * yaw_rate, yaw_rate

    def body_rectangle(self):
        # Union AABB of chassis/cabin/tank collisions and wheels at checked limits.
        return (-2.4306, 2.4614, -1.3629, 1.5581)

    def mesh_body_rectangle(self):
        """Measured visual union for this model, separate from collision bounds."""
        return (-2.430542, 2.461350, -1.362959, 1.558079)

    def header_rectangle(self, angle):
        if not 0 <= angle <= self.header_up:
            raise ValueError("HEADER_LIMIT: expected 0..0.524 rad")
        # Feeder dimension-table box projected through the actual -Y lift joint.
        xs = [0.94676 + x * math.cos(angle) - z * math.sin(angle)
              for x in (1.1326 - 3.8451 / 2, 1.1326 + 3.8451 / 2)
              for z in (-0.4061 - 1.8424 / 2, -0.4061 + 1.8424 / 2)]
        return min(xs), max(xs), -1.26225, 1.72705


def transform_rectangle(pose, box):
    x, y, a = pose
    c, s = math.cos(a), math.sin(a)
    x0, x1, y0, y1 = box
    return [(x + u*c - v*s, y + u*s + v*c)
            for u, v in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]


def integrate(front_pose, signed_distance, curvature):
    """Exact constant-curvature F motion; yaw remains body heading in reverse."""
    x, y, a = front_pose
    b = a + signed_distance * curvature
    if abs(curvature) < 1e-12:
        return x + signed_distance*math.cos(a), y + signed_distance*math.sin(a), b
    return x + (math.sin(b)-math.sin(a))/curvature, y-(math.cos(b)-math.cos(a))/curvature, b
