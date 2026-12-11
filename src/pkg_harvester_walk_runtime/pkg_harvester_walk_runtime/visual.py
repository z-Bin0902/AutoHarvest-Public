"""Live RViz monitor of the walking runtime: vehicle pose and measured outline, the current plan, outer corners,
deferred targets, the driven trail and a status text (gate, phase, reason, harvest progress).

Display only: built from what walk_runtime already holds (latest fused pose, latest plan, mission report) and
never fed back into planning or control. Everything is drawn in the frame of the semantic map deltas; /tf also
carries walk_map -> <that frame> (identity) and <that frame> -> walk_vehicle (point C), so one RViz config
(rviz/walk_monitor.rviz, fixed frame walk_map) fits every run whatever its map frame is called.
RViz's default font has no CJK glyphs, so texts keep only their ASCII part.
"""
import math
import time
import numpy as np

MAP_ALIAS, VEHICLE_FRAME = 'walk_map', 'walk_vehicle'
OUTLINES = (('body', (.8, .8, .8)), ('left_track', (.45, .45, .45)), ('right_track', (.45, .45, .45)),
            ('header', (1., .8, .1)))
PLAN_COLOURS = {'cut': (.1, .85, .2), 'drive': (.2, .55, 1.), 'reverse': (1., .5, 0.)}
TOPICS = ('/walk/viz/markers', '/walk/viz/pose', '/walk/viz/trail', '/tf')


def to_world(points, pose):
    """C-frame (front/left) points -> map frame for pose (x, y, yaw) of C."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.atleast_2d(np.asarray(points, float))[:, :2]
    return np.column_stack([x+c*p[:, 0]-s*p[:, 1], y+s*p[:, 0]+c*p[:, 1]])


def outlines(vehicle, pose):
    """[(name, rgb, closed xy)] of the measured body, tracks and header, then the cutting line (open)."""
    polygons = vehicle['polygons_C_m']
    result = []
    for name, colour in OUTLINES:
        if name in polygons:
            xy = to_world(polygons[name], pose)
            result.append((name, colour, np.vstack([xy, xy[:1]])))
    if 'cutting_line' in polygons:
        result.append(('cutting_line', (1., .15, .15), to_world(polygons['cutting_line'], pose)))
    return result


def thin(xy, spacing):
    """Keep the ends and points at least `spacing` apart (RViz load, not geometry)."""
    keep = [0]
    for i in range(1, len(xy)-1):
        if math.hypot(*(xy[i]-xy[keep[-1]])) >= spacing:
            keep.append(i)
    keep.append(len(xy)-1)
    return xy[keep]


def plan_pieces(plan, spacing=.25):
    """[(kind, done, xy)] per plan segment: kind 'cut' (forward, cutting), 'drive' (forward, not cutting) or
    'reverse'; done = before the segment the controller is on (maneuver 'seg')."""
    plan = plan or {}
    current = int((plan.get('maneuver') or {}).get('seg', 0) or 0)
    pieces = []
    for i, segment in enumerate(plan.get('path') or []):
        xy = np.asarray(segment['xy'], float).reshape(-1, 2)
        if len(xy) < 2:
            continue
        kind = 'reverse' if int(segment.get('gear', 1)) < 0 else 'cut' if segment.get('cut') else 'drive'
        pieces.append((kind, i < current, thin(xy, spacing)))
    return pieces


def ascii_only(value):
    """A reason as RViz can draw it: codes are ASCII; Chinese (local planner) reasons are left out, since their
    remaining numbers alone would mislead."""
    text = ' '.join(str(value or '').split())
    return text if text.isascii() else ''


def status_text(gate, gate_reason, phase, reason, report, navigation=None):
    lines = [('%s  %s' % (ascii_only(gate), ascii_only(gate_reason))).strip()]
    line = 'phase ' + (ascii_only(phase) or '?')
    if ascii_only(reason):
        line += ': ' + ascii_only(reason)
    lines.append(line)
    if navigation and (navigation.get('mode') or navigation.get('reason')):
        # e.g. 'nav gnss_only ready_gnss_only' while the IMU is missing
        mode = navigation.get('mode') if navigation.get('valid', True) else 'unavailable'
        lines.append(('nav %s %s' % (ascii_only(mode), ascii_only(navigation.get('reason')))).strip())
    if report and 'crop_area_m2' in report:
        crop, done = float(report['crop_area_m2']), float(report.get('harvested_crop_m2', 0.))
        lines.append('harvested %.0f / %.0f m2 (%.0f%%)  left %.0f m2' % (
            done, crop, 100.*done/crop if crop > 0 else 0., float(report.get('remaining_m2', 0.))))
        lines.append('tasks pending %d  deferred %d  done %d' % (
            int(report.get('pending_tasks', 0)), int(report.get('deferred_tasks', 0)),
            int(report.get('completed_tasks', 0))))
    elif report and report.get('reason'):
        lines.append('mission ' + ascii_only(report['reason']))
    return '\n'.join(lines)


def corner_label(index, corner):
    cuts = int(corner.get('completed_cuts', 0) or 0)
    label = '%d: %d/3 %s' % (index+1, cuts, ascii_only(corner.get('stage', '')))
    if corner.get('released'):
        label += ' released'
    return label.strip()


def corner_colour(corner):
    if corner.get('released'):
        return (.6, .6, .6)
    return (.1, .85, .2) if int(corner.get('completed_cuts', 0) or 0) >= 3 else (1., .9, .1)


class Monitor:
    """Publishers and driven trail; publish() runs in the executor thread at 2 Hz and stays light."""

    def __init__(self, node, vehicle, trail_spacing=.5, trail_points=4000, trail_period=2.):
        from geometry_msgs.msg import Point, PoseStamped, TransformStamped
        from tf2_msgs.msg import TFMessage
        from visualization_msgs.msg import Marker, MarkerArray
        self.node, self.vehicle = node, vehicle
        self.Marker, self.MarkerArray, self.PoseStamped, self.TFMessage = Marker, MarkerArray, PoseStamped, TFMessage
        self.Point, self.TransformStamped = Point, TransformStamped
        self.publishers = dict(markers=node.create_publisher(MarkerArray, '/walk/viz/markers', 1),
                               pose=node.create_publisher(PoseStamped, '/walk/viz/pose', 1),
                               trail=node.create_publisher(Marker, '/walk/viz/trail', 1),
                               tf=node.create_publisher(TFMessage, '/tf', 10))
        self.trail, self.trail_frame = [], None
        self.trail_spacing, self.trail_points, self.trail_period = trail_spacing, trail_points, trail_period
        self.last_trail = 0.

    def watched(self):
        return any(self.node.count_subscribers(topic) for topic in TOPICS)

    def remember(self, frame, xy):
        if frame != self.trail_frame:
            self.trail, self.trail_frame = [], frame
        if not self.trail or math.hypot(xy[0]-self.trail[-1][0], xy[1]-self.trail[-1][1]) >= self.trail_spacing:
            self.trail.append((float(xy[0]), float(xy[1])))
            del self.trail[:-self.trail_points]

    def publish(self, stamp, frame, pose, plan, status, report):
        """pose: walk_runtime's navigation pose dict (pose=(x, y, yaw) of C, z ground) or None."""
        if not frame:
            return
        live_pose = pose and status.get('navigation', pose).get('valid')
        if live_pose:
            self.remember(frame, pose['pose'])
        if not self.watched():
            return
        z = float(pose['z']) if pose else 0.
        transforms = [self.transform(stamp, MAP_ALIAS, frame, (0., 0., 0.), 0.)]
        markers = [self.marker(stamp, frame, '', 0, self.Marker.DELETEALL)]
        if live_pose:
            x, y, yaw = pose['pose']
            pose_stamp = stamp
            if 'stamp' in pose:
                sec, nanosec = divmod(pose['stamp'], 10**9)
                pose_stamp = type(stamp)(sec=sec, nanosec=nanosec)
            transforms.append(self.transform(pose_stamp, frame, VEHICLE_FRAME, (x, y, z), yaw))
            message = self.PoseStamped()
            message.header.stamp, message.header.frame_id = pose_stamp, frame
            message.pose.position.x, message.pose.position.y, message.pose.position.z = float(x), float(y), z
            message.pose.orientation.z, message.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
            self.publishers['pose'].publish(message)
            for i, (name, colour, xy) in enumerate(outlines(self.vehicle, pose['pose'])):
                markers.append(self.line(stamp, frame, 'vehicle', i, xy, z+.15, colour, .08))
        for i, (kind, done, xy) in enumerate(plan_pieces(plan)):
            width = .12 if done else .3
            markers.append(self.line(stamp, frame, 'plan', i, xy, z+.1, PLAN_COLOURS[kind], width, .35 if done else 1.))
        for i, corner in enumerate((report or {}).get('outer_corners') or []):
            vertex = corner.get('vertex')
            if not vertex:
                continue
            sphere = self.marker(stamp, frame, 'corners', 2*i, self.Marker.SPHERE, corner_colour(corner))
            sphere.pose.position.x, sphere.pose.position.y, sphere.pose.position.z = float(vertex[0]), float(vertex[1]), z+.3
            sphere.scale.x = sphere.scale.y = sphere.scale.z = .8
            markers.append(sphere)
            markers.append(self.text(stamp, frame, 'corners', 2*i+1, corner_label(i, corner),
                                     (vertex[0], vertex[1]+1.2, z+.5), .7, corner_colour(corner)))
        targets = (report or {}).get('deferred_targets') or []
        if targets:
            points = self.marker(stamp, frame, 'deferred', 0, self.Marker.POINTS, (.8, .3, 1.))
            points.scale.x = points.scale.y = .6
            points.points = [self.point(t[0], t[1], z+.2) for t in targets]
            markers.append(points)
        anchor = (pose['pose'][0], pose['pose'][1]+7., z+1.) if pose else (0., 0., 1.)
        markers.append(self.text(stamp, frame, 'status', 0, status_text(**status, report=report), anchor, .9,
                                 (1., 1., 1.)))
        message = self.MarkerArray()
        message.markers = markers
        self.publishers['markers'].publish(message)
        self.publishers['tf'].publish(self.TFMessage(transforms=transforms))
        now = time.monotonic()
        if len(self.trail) >= 2 and now-self.last_trail >= self.trail_period:
            self.last_trail = now
            self.publishers['trail'].publish(self.line(stamp, frame, 'trail', 0, np.asarray(self.trail), z+.05,
                                                       (.55, .55, .55), .1, .8))

    def transform(self, stamp, parent, child, xyz, yaw):
        t = self.TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw/2), math.cos(yaw/2)
        return t

    def point(self, x, y, z):
        return self.Point(x=float(x), y=float(y), z=float(z))

    def marker(self, stamp, frame, ns, identifier, kind, colour=(1., 1., 1.), alpha=1.):
        m = self.Marker()
        m.header.stamp, m.header.frame_id = stamp, frame
        m.ns, m.id = ns, identifier
        if kind == self.Marker.DELETEALL:
            m.action = kind
            return m
        m.type, m.action = kind, self.Marker.ADD
        m.pose.orientation.w = 1.
        m.color.r, m.color.g, m.color.b, m.color.a = map(float, (*colour, alpha))
        return m

    def line(self, stamp, frame, ns, identifier, xy, z, colour, width, alpha=1.):
        m = self.marker(stamp, frame, ns, identifier, self.Marker.LINE_STRIP, colour, alpha)
        m.scale.x = float(width)
        m.points = [self.point(x, y, z) for x, y in xy]
        return m

    def text(self, stamp, frame, ns, identifier, text, xyz, height, colour):
        m = self.marker(stamp, frame, ns, identifier, self.Marker.TEXT_VIEW_FACING, colour)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, xyz)
        m.scale.z = float(height)
        m.text = text
        return m
