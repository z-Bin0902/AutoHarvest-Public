import copy
from pathlib import Path
import numpy as np
import pytest
from pkg_harvester_localization.harvest_map import load_config, HarvestMap, Annotations, self_mask, mount_rotation
from pkg_harvester_localization.harvest_geometry import PoseTimeline, PoseSupportError


def config():
    return load_config(Path(__file__).parents[1]/'config/harvest_mapping.yaml')


def observe(mapper, xs, t):
    p = np.array([[x, .125, .125, 10.] for x in xs], dtype=float).reshape(-1, 4)
    origins = np.tile([.125, .125, .125], (len(p), 1))
    mapper.observe(p, origins, t)


def test_self_filter_is_vehicle_relative_and_opt_in():
    c = config(); c['self_filter']['boxes'] = [{'min_m': [1., -1., -2.], 'max_m': [2., 1., -1.]}]
    upright = np.array([[1.5, 0, -1.5], [4, 0, -1.5]])
    raw = upright@mount_rotation(c)
    assert not self_mask(raw, c).any()
    np.testing.assert_array_equal(self_mask(raw, c, preview=True), [True, False])
    c['self_filter']['enabled'] = True
    np.testing.assert_array_equal(self_mask(raw, c), [True, False])


def test_only_repeated_free_rays_clear_and_baseline_is_preserved():
    m = HarvestMap(config()); observe(m, [1.125], 0.)
    original = m.arrays('baseline')['xyzi'].copy()
    for t in [1., 2.]: observe(m, [3.125], t)
    assert len(m.current) == 2
    observe(m, [3.125], 3.)
    assert len(m.current) == 1 and len(m.history) == 2
    assert m.stats['cleared_voxels'] == 1
    np.testing.assert_array_equal(m.arrays('baseline')['xyzi'][0], original[0])


def test_hit_overrides_clear_and_age_is_unknown_not_erasure():
    c = config(); c['stale_after_s'] = 5.
    m = HarvestMap(c); observe(m, [1.125], 0.)
    for t in [1., 2., 3.]: observe(m, [1.125, 3.125], t)
    assert len(m.current) == 2
    observe(m, [], 10.)
    assert len(m.current) == 2 and m.arrays('current')['stale'].all()
    assert (m.grid()['work_permission'] == -1).all()


def test_unknown_crop_obstacle_and_confirmation_are_separate():
    c = config(); data = Annotations(c).data
    polygon = [[0, -1], [4, -1], [4, 1], [0, 1]]
    data['regions'] = [{'label': 'crop', 'polygon': polygon}]
    data['harvest_events'] = [{'polygon': polygon, 'from_time_s': 5}]
    m = HarvestMap(c, Annotations(c, data)); observe(m, [1.125, 5.125], 0.)
    g = m.grid(); assert g['work_permission'].tolist() == [0, -1]
    assert not g['harvest_confirmed'].any()
    observe(m, [1.125, 5.125], 5.)
    assert m.grid()['harvest_confirmed'].tolist() == [True, False]
    data['regions'].insert(0, {'label': 'obstacle', 'polygon': polygon})
    assert Annotations(c, data).classify(np.array([[1., 0., 0.]])).item() == 3


def test_coordinate_origin_mismatch_and_rewind_rejected():
    c = config(); a = Annotations(c).data; a['geodetic_origin'] = [0, 0, 0]
    with pytest.raises(ValueError): Annotations(c, a)
    m = HarvestMap(c); observe(m, [1.125], 0.)
    with pytest.raises(ValueError): observe(m, [2.125], 0.)


def test_baseline_cutoff_does_not_invent_preharvest_coverage(tmp_path):
    c = config(); c['baseline_before_s'] = 1.
    m = HarvestMap(c); observe(m, [1.125], 0.); observe(m, [5.125], 2.)
    assert len(m.baseline) == 1
    result = m.save(tmp_path)
    assert result['baseline_points'] == 1 and result['history_points'] == 2
    with np.load(tmp_path/'current.npz') as data: assert len(data['observed_s']) == 2


def test_pose_support_does_not_extrapolate_or_bridge_gaps():
    c = config(); c['imu_clock_shift_s'] = 0.
    row = {'stamp_ns': 0, 'source_time_valid': True, 'position_type': 4, 'heading_flag_raw': 4,
           'satellites_used': 20, 'heading_deg': 90., 'latitude_deg': c['geodetic_origin'][0],
           'longitude_deg': c['geodetic_origin'][1], 'ellipsoid_height_m': c['geodetic_origin'][2]}
    nav = [row, dict(row, stamp_ns=200000000)]
    times = np.arange(0, 202000000, 2000000, dtype=np.int64)
    q = np.tile([0, 0, 0, 1.], (len(times), 1))
    poses = PoseTimeline(times, q, nav, c)
    world, origin = poses.transform(np.array([[1., 0, 0, 10]]), np.array([100000000]))
    assert np.isfinite(world).all() and origin.shape == (1, 3)
    with pytest.raises(PoseSupportError): poses.poses(np.array([201000000]))
    poses = PoseTimeline(times[::3], q[::3], nav, c)
    with pytest.raises(PoseSupportError): poses.poses(np.array([100000000]))


def test_supplied_reference_is_frozen_across_sessions(tmp_path):
    c = config(); first = HarvestMap(c); observe(first, [1.125], 0.); first.save(tmp_path)
    c['baseline_seed'] = str(tmp_path/'baseline.npz')
    second = HarvestMap(c); observe(second, [5.125], 0.)
    assert len(second.baseline) == 1 and len(second.current) == 1
    np.testing.assert_array_equal(second.arrays('baseline')['xyzi'], first.arrays('baseline')['xyzi'])
    assert second.arrays('baseline')['observed_s'].tolist() == [-1.]


def test_online_freshness_expires_without_changing_map_source_time():
    c = config(); c['stale_after_s'] = 5.
    m = HarvestMap(c); observe(m, [1.125], 0.)
    assert m.arrays('current', at_time=6.)['stale'].all()
    assert m.grid(at_time=6.)['work_permission'].tolist() == [-1]
    assert m.time == 0. and len(m.current) == 1
