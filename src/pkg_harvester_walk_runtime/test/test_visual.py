import json
import math
from pathlib import Path
import numpy as np
import pytest
from pkg_harvester_walk_runtime.visual import (MAP_ALIAS, VEHICLE_FRAME, Monitor, ascii_only, outlines, plan_pieces,
                                               status_text)

ROOT = Path(__file__).resolve().parents[2]
VEHICLE = json.loads((ROOT/'pkg_harvester_description/config/tracked_measured.json').read_text())


def segment(xy, gear, cut):
    xy = np.asarray(xy, float)
    return dict(xy=xy, yaw=np.zeros(len(xy)), gear=gear, cut=cut)


PLAN = dict(path=[segment([[0, 0], [.1, 0], [.3, 0], [5, 0]], 1, True), segment([[5, 0], [2, 0]], -1, False),
                  segment([[2, 0], [2, 4]], 1, False)], maneuver=dict(seg=1), stop=False)
REPORT = dict(crop_area_m2=400., harvested_crop_m2=100., remaining_m2=300., pending_tasks=3, deferred_tasks=1,
              completed_tasks=7, outer_corners=[dict(vertex=[30., 0.], completed_cuts=3, stage='done', released=None),
                                                dict(vertex=[30., 20.], completed_cuts=0, stage='', released='x')],
              deferred_targets=[[5., 5.], [6., 6.]])
STATUS = dict(gate='RUNNING', gate_reason='walking', phase='COVERAGE', reason='lane_3_of_9')


def test_outlines_follow_the_measured_polygons_in_the_map_frame():
    parts = dict((name, xy) for name, _, xy in outlines(VEHICLE, (10., 5., math.pi/2)))
    assert set(parts) == {'body', 'left_track', 'right_track', 'header', 'cutting_line'}
    body = VEHICLE['polygons_C_m']['body']
    # front/left of C: rotated by +90 deg, then shifted to C
    assert parts['body'][0].tolist() == pytest.approx([10.-body[0][1], 5.+body[0][0]])
    assert parts['body'][-1].tolist() == pytest.approx(parts['body'][0].tolist())      # closed outline
    assert len(parts['cutting_line']) == 2


def test_plan_pieces_kind_progress_and_thinning():
    pieces = plan_pieces(PLAN)
    assert [p[0] for p in pieces] == ['cut', 'reverse', 'drive']
    assert [p[1] for p in pieces] == [True, False, False]          # controller is on segment 1
    assert pieces[0][2].tolist() == [[0., 0.], [.3, 0.], [5., 0.]]  # 0.1 m sample dropped, ends kept
    assert plan_pieces(dict(path=None, maneuver=None, stop=True)) == []
    assert plan_pieces(None) == []


def test_status_text_keeps_codes_and_progress_but_not_chinese_reasons():
    text = status_text(**STATUS, report=REPORT)
    assert 'RUNNING  walking' in text and 'phase COVERAGE: lane_3_of_9' in text
    assert 'harvested 100 / 400 m2 (25%)  left 300 m2' in text
    assert 'tasks pending 3  deferred 1  done 7' in text
    assert ascii_only('水稻在左侧 · 割台重叠 0.20 m') == ''
    local = status_text('ACK', 'waiting_for_c8_automatic', 'EDGE_HARVEST', '水稻在左侧', {})
    assert local == 'ACK  waiting_for_c8_automatic\nphase EDGE_HARVEST'


class FakeNode:
    def __init__(self, subscribers):
        self.sent, self.subscribers = {}, subscribers

    def create_publisher(self, kind, topic, qos):
        node = self

        class Publisher:
            def publish(self, message):
                node.sent.setdefault(topic, []).append(message)
        return Publisher()

    def count_subscribers(self, topic):
        return self.subscribers


def test_monitor_does_not_broadcast_an_old_pose_with_a_new_stamp():
    from builtin_interfaces.msg import Time
    node = FakeNode(1)
    monitor = Monitor(node, VEHICLE)
    pose = dict(pose=(1., 2., 0.), z=.5, valid=True, stamp=10_123_456_789)
    monitor.publish(Time(sec=10, nanosec=200_000_000), 'map', pose, None,
                    dict(STATUS, navigation={'valid': True, 'mode': 'fused', 'reason': 'ready'}), {})
    original = Time(sec=10, nanosec=123_456_789)
    assert node.sent['/walk/viz/pose'][-1].header.stamp == original
    assert node.sent['/tf'][-1].transforms[-1].header.stamp == original
    monitor.publish(Time(sec=81), 'map', pose, None,
                    dict(STATUS, navigation={'valid': False, 'mode': 'fused', 'reason': 'pose_stale'}), {})
    assert len(node.sent['/walk/viz/pose']) == 1
    assert VEHICLE_FRAME not in [t.child_frame_id for t in node.sent['/tf'][-1].transforms]
    markers = node.sent['/walk/viz/markers'][-1].markers
    assert not any(m.ns == 'vehicle' for m in markers)
    assert 'nav unavailable pose_stale' in next(m.text for m in markers if m.ns == 'status')


def test_monitor_messages_and_quiet_without_subscribers():
    pytest.importorskip('visualization_msgs')
    from builtin_interfaces.msg import Time
    from visualization_msgs.msg import Marker
    pose = dict(pose=(1., 2., 0.), z=.5, valid=True)
    quiet = FakeNode(0)
    monitor = Monitor(quiet, VEHICLE)
    monitor.publish(Time(), 'field_enu', pose, PLAN, STATUS, REPORT)
    assert quiet.sent == {} and monitor.trail == [(1., 2.)]          # trail kept even with nobody watching

    node = FakeNode(1)
    monitor = Monitor(node, VEHICLE, trail_period=0.)
    monitor.publish(Time(), 'field_enu', pose, PLAN, STATUS, REPORT)
    monitor.publish(Time(), 'field_enu', dict(pose, pose=(1., 3., 0.)), PLAN, STATUS, REPORT)
    markers = node.sent['/walk/viz/markers'][-1].markers
    assert markers[0].action == Marker.DELETEALL
    by_ns = {}
    for m in markers[1:]:
        by_ns.setdefault(m.ns, []).append(m)
    assert len(by_ns['vehicle']) == 5 and len(by_ns['plan']) == 3 and len(by_ns['corners']) == 4
    assert by_ns['plan'][0].color.a < 1 and by_ns['plan'][1].scale.x > by_ns['plan'][0].scale.x
    assert len(by_ns['deferred'][0].points) == 2
    assert '25%' in by_ns['status'][0].text and by_ns['status'][0].pose.position.y == pytest.approx(10.)
    assert {(t.header.frame_id, t.child_frame_id) for t in node.sent['/tf'][-1].transforms} == \
        {(MAP_ALIAS, 'field_enu'), ('field_enu', VEHICLE_FRAME)}
    assert node.sent['/walk/viz/pose'][-1].pose.position.z == pytest.approx(.5)
    assert len(node.sent['/walk/viz/trail'][-1].points) == 2
    # a new map frame (new localization run) starts a new trail
    monitor.publish(Time(), 'other_enu', pose, None, STATUS, {})
    assert monitor.trail == [(1., 2.)]
    assert [m.ns for m in node.sent['/walk/viz/markers'][-1].markers[1:]] == ['vehicle']*5+['status']
