"""Committed map geometry must retain the raw source and quality that justified it."""
from collections import deque
from threading import Lock
from types import SimpleNamespace as NS

import pytest

from pkg_harvester_localization.camera_color import CameraColorizer
from pkg_harvester_localization.harvest_geometry import PoseSupportError
from pose_quality import SCHEMA, require_mapping_support
from prepared_geometry import prepare_geometry, reuse_geometry


T = 1_000_000_000
STEP = 20_000_000


def fixture():
    camera = object.__new__(CameraColorizer)
    camera.lock = Lock()
    camera.images = [(T, 15, object()), (T + 2 * STEP, 16, object())]
    camera.clouds = {}
    camera.cloud_sequence = 7
    camera.prefetch_used = 4
    camera.prepared_cloud = object()
    camera.prepared_scan = object()
    camera.max_delta = 60_000_000
    camera.last_report = {}
    poses = [(T + k * STEP, 3, object(), object()) for k in range(-5, 16)]
    quality = {s: dict(schema=SCHEMA, chain=c, map_eligible=True)
               for s, c, _, _ in poses}
    nav = NS(poses=poses, pose_quality=quality, unsupported_intervals=[])
    return NS(nav=nav, camera=camera, cache_lock=Lock(), nav_lock=Lock(), navcfg={},
              clouds={T: camera.prepared_cloud, T + 2 * STEP: object()})


def project(snapshot, stamp):
    # Exercise the same quality and source-index contracts as the real projector.
    lo, hi = stamp - STEP // 2, stamp + STEP // 2
    quality = require_mapping_support(snapshot.nav.poses, snapshot.nav.pose_quality,
                                      snapshot.nav.unsupported_intervals, lo, hi)
    snapshot.camera.cloud_sequence += 1
    snapshot.camera.prefetch_used += 1
    snapshot.camera.last_report = dict(camera_stamp_ns=stamp)
    snapshot.camera.clouds[stamp] = object()
    return dict(cloud_stamp=stamp, pose_quality=quality, chain=3,
                geometry_query_ns=(lo, hi), rgb=object())


def test_reuse_once_with_appended_pose_and_same_stamp_refinement():
    n = fixture()
    prepared = prepare_geometry(n, T, project)
    assert n.camera.cloud_sequence == 7 and n.camera.prefetch_used == 4
    assert not n.camera.clouds and not n.camera.last_report
    n.nav.poses.append((T + 16 * STEP, 3, object(), object()))
    # A replacement logits payload at the same header uses the same raw geometry.
    assert reuse_geometry(n, T, prepared) is prepared.geometry
    assert n.camera.last_report == {'camera_stamp_ns': T}
    assert n.camera.cloud_sequence == 8 and n.camera.prefetch_used == 5
    assert n.camera.prepared_scan is None and n.camera.prepared_cloud is None
    assert reuse_geometry(n, T, prepared) is None
    assert n.camera.cloud_sequence == 8


@pytest.mark.parametrize('change', [
    'different_selected_stamp', 'sequence', 'replacement_cloud', 'replacement_raw_image',
    'image_index', 'lost_image_bracket', 'lost_cloud_bracket', 'nearer_cloud',
    'missing_quality', 'blocked_quality', 'imu_gap', 'same_chain_new_transform',
    'neighbor_chain', 'lost_pose_frontier',
])
def test_reuse_discards_stale_work_without_consuming_sources(change):
    n = fixture()
    if change == 'nearer_cloud':
        # The first valid pair is 2 ms before the camera. A later delivery wins.
        n.clouds[T - 2_000_000] = n.clouds.pop(T)
        def projected(s, t):
            g = project(s, t)
            g['cloud_stamp'] = T - 2_000_000
            return g
    else:
        projected = project
    p = prepare_geometry(n, T, projected)
    chosen = T
    if change == 'different_selected_stamp': chosen = T + 2 * STEP
    if change == 'sequence': n.camera.cloud_sequence += 1
    if change == 'replacement_cloud': n.clouds[T] = object()
    if change == 'replacement_raw_image': n.camera.images[0] = (T, 15, object())
    if change == 'image_index': n.camera.images[0] = (T, 25, n.camera.images[0][2])
    if change == 'lost_image_bracket': n.camera.images.clear()
    if change == 'lost_cloud_bracket': n.clouds.clear()
    if change == 'nearer_cloud': n.clouds[T] = object()
    if change == 'missing_quality': del n.nav.pose_quality[T]
    if change == 'blocked_quality':
        n.nav.pose_quality[T].update(map_eligible=False, reason='untrusted pose')
    if change == 'imu_gap':
        n.nav.unsupported_intervals.append(dict(start_ns=T, end_ns=None))
    if change == 'same_chain_new_transform':
        n.nav.poses[5] = (T, 3, object(), object())
    if change == 'neighbor_chain':
        n.nav.poses[1] = (T-4*STEP, 4, object(), object())
    if change == 'lost_pose_frontier':
        n.nav.poses = [row for row in n.nav.poses if row[0] < T + 150_000_000]
    before = (n.camera.cloud_sequence, n.camera.prefetch_used, n.camera.prepared_cloud)
    assert reuse_geometry(n, chosen, p) is None
    assert (n.camera.cloud_sequence, n.camera.prefetch_used, n.camera.prepared_cloud) == before
    assert not n.camera.clouds and not n.camera.last_report


def test_preparation_cannot_run_before_pose_frontier():
    n = fixture()
    n.nav.poses = [row for row in n.nav.poses if row[0] < T + 150_000_000]
    with pytest.raises(PoseSupportError, match='frontier'):
        prepare_geometry(n, T, lambda *_: pytest.fail('unconfirmed projection ran'))


def test_ready_refinement_can_supersede_newer_prepared_geometry():
    from native_node import LiveMap
    from dual_fusion import RefinementBuffer
    from sensor_msgs.msg import Image
    from time import monotonic_ns

    n = fixture()
    newer = T + 2 * STEP
    n.refinements = RefinementBuffer(.75)
    n.selected_stamp = -1
    n.replaced = 0
    n.ready_since = {}
    def image(t):
        m = Image()
        m.header.stamp.sec, m.header.stamp.nanosec = divmod(t, 10**9)
        return m
    refined = image(T)
    n.pending = deque([(image(T), 0), (image(newer), 0)])
    p = prepare_geometry(n, newer, project)
    n.refinements.add(T, refined, monotonic_ns(), -1)
    assert LiveMap.choose_ready(n)[0] is refined
    assert n.selected_stamp == T and n.selected_branch == 'segformer_unet'
    assert reuse_geometry(n, n.selected_stamp, p) is None
    assert n.camera.cloud_sequence == 7 and not n.camera.clouds


def test_only_one_geometry_attempt_per_commit_and_failed_work_keeps_last_valid_budget(monkeypatch):
    """A burst of new frame stamps after rapid rejection must not preempt the due update."""
    from collections import deque
    from io import StringIO
    from threading import Event
    import numpy as np
    import native_node
    from sensor_msgs.msg import Image

    class Clock:
        now = 10.0
        def monotonic(self): return self.now
        def monotonic_ns(self): return round(self.now * 1e9)

    clock = Clock()
    class Condition:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def wait(self, timeout): clock.now += timeout

    def image(t):
        msg = Image()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(t, 10**9)
        msg.data = bytes(512*512*16)
        return msg

    first, attempted, later, next_stamp = T, T+STEP, T+2*STEP, T+3*STEP
    node = NS(selected_ready_ns=None, prefetch_cloud=None, prefetch_stamp=attempted,
              geometry_preparations=0, camera=NS(), finish=Event(), failure=None,
              condition=Condition(), wait_reason='prediction', pending=deque([1]), replaced=0,
              rows=[], frame_file=StringIO(), context=NS(ok=lambda:False),
              navcfg=dict(frame_id='map', geodetic_origin=(0,0,0)),
              cfg=dict(map_rate_hz=5., session='test', roi_bottom=512),
              native=NS(observe=lambda *args:(None,'first observation audit')),
              sources={('image',first):{}, ('cloud',first):{}}, selected_branch='segformer')
    chosen, projected, guessed = [], [], []
    def choose():
        if not chosen:
            t = first
        elif len(chosen) == 1:
            t = later
        else:
            node.finish.set()
            return None
        chosen.append(t)
        return image(t), clock.monotonic_ns()

    def cold(t):
        projected.append(t)
        if t == later:
            # Leaves only 50 ms before next due time. The last valid estimate is 60 ms.
            node.prefetch_stamp = next_stamp
            clock.now += .150
            raise PoseSupportError('unsupported later frame')
        clock.now += .060
        points=np.zeros((1,4),np.float32)
        return dict(cloud_stamp=t, world=points, geometry_world=points,
                    origins=points, geometry_origins=points, rgb=points,
                    sources={k:np.zeros(1,int) for k in ('u','v','point_index','point_time_ns')},
                    chain=3, pose_quality={})

    def speculative(*args):
        guessed.append(args[1])
        node.prefetch_stamp = later
        clock.now += .001
        raise PoseSupportError('IMU gap in prepared frame')

    node.choose_ready, node.geometry_for = choose, cold
    monkeypatch.setattr(native_node, 'time', clock)
    monkeypatch.setattr(native_node, 'prepare_geometry', speculative)
    monkeypatch.setattr(native_node, 'Observation', lambda **kw:NS(**kw))
    monkeypatch.setattr(native_node, 'semantic_model_id', lambda cfg:'mock')
    monkeypatch.setattr(native_node, 'sampled_probabilities', lambda *args:np.zeros((1,4)))
    native_node.LiveMap.mapping_work(node)
    assert node.failure is None
    assert guessed == [attempted] and node.geometry_preparations == 1
    assert projected == [first,later]
    assert [r['reason'] for r in node.rows] == ['first observation audit','unsupported later frame']
