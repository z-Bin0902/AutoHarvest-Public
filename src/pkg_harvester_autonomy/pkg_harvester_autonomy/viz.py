"""Build RViz markers for the coverage field and swaths (Stage 6)."""

from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from pkg_harvester_autonomy.coverage_planner import _swath_centers, _to_map


def _pt(xy, z=0.05):
    return Point(x=float(xy[0]), y=float(xy[1]), z=float(z))


def coverage_markers(field, cov, frame_id, stamp):
    """MarkerArray: field boundary (blue line strip) + swath centerlines (yellow)."""
    arr = MarkerArray()

    boundary = Marker()
    boundary.header.frame_id = frame_id
    boundary.header.stamp = stamp
    boundary.ns = "coverage_field"
    boundary.id = 0
    boundary.type = Marker.LINE_STRIP
    boundary.action = Marker.ADD
    boundary.scale.x = 0.3
    boundary.color = ColorRGBA(r=0.1, g=0.4, b=1.0, a=1.0)
    boundary.pose.orientation.w = 1.0
    corners = [(0.0, 0.0), (field.length, 0.0), (field.length, field.width),
               (0.0, field.width), (0.0, 0.0)]
    boundary.points = [_pt(_to_map(field, u, v)) for (u, v) in corners]
    arr.markers.append(boundary)

    swaths = Marker()
    swaths.header.frame_id = frame_id
    swaths.header.stamp = stamp
    swaths.ns = "coverage_swaths"
    swaths.id = 1
    swaths.type = Marker.LINE_LIST
    swaths.action = Marker.ADD
    swaths.scale.x = 0.12
    swaths.color = ColorRGBA(r=0.95, g=0.8, b=0.1, a=0.8)
    swaths.pose.orientation.w = 1.0
    for vc in _swath_centers(field, cov):
        swaths.points.append(_pt(_to_map(field, cov.headland, vc)))
        swaths.points.append(_pt(_to_map(field, field.length - cov.headland, vc)))
    arr.markers.append(swaths)

    return arr