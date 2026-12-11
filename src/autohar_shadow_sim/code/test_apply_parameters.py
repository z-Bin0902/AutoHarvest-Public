"""Round-trip and consistency checks for apply_parameters.py (CPU only, writes nothing)."""
import copy
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apply_parameters as ap

BASE = json.loads(Path(ap.SIM['base_config']).read_text())
VALUES = dict(BASE['navigation']['vehicle_geometry']['measured_values_m'])


def form_defaults():
    """The v3 payload the form produces before any edit, derived from the active configuration."""
    nav, proj = BASE['navigation'], BASE['projection']
    pos = nav['vehicle_geometry']['positions_C_m']
    ctl = ap.SIM['control']
    v = dict(VALUES, planning_overlap=ap.SIM['planning']['overlap_m'], **{k: ctl[k] for k in
             ['v_harvest', 'v_turn_cut', 'v_reverse', 'v_transit', 'accel', 'decel']})
    rl = np.array(nav['lidar_to_imu_rotation'], float).reshape(3, 3)
    assert np.allclose(rl, np.eye(3))
    return dict(schema='autohar.vehicle_sensor_parameters.user_input.v3', values=v,
                measurement=dict(nav['vehicle_geometry']['source_measurement']),
                sensors=dict(imu=dict(position_C_m=pos['imu'], mount_pitch_deg=nav['mount_pitch_deg'], mount_roll_deg=0,
                                      mount_yaw_deg=0, clock_shift_s=nav['imu_clock_shift_s']),
                             gnss=dict(antenna_C_m=pos['antenna'], antenna2_C_m=None, heading_offset_deg=nav['gnss_heading_offset_deg']),
                             lidar=dict(in_imu_m=nav['lidar_in_imu_m'], rotation_rpy_deg=[0, 0, 0]),
                             camera=dict(width=proj['expected_image_width'], height=proj['expected_image_height'], fx=proj['fx'],
                                         fy=proj['fy'], cx=proj['cx'], cy=proj['cy'], distortion_k1k2p1p2k3=proj['distortion_coefficients'],
                                         in_lidar_m=proj['camera_center_in_lidar_m'], extra_rotation_rpy_deg=[0, 0, 0],
                                         exposure_delay_ms=None, roi_bottom=BASE['roi_bottom'], intrinsics_source='nominal_8mm')))


class TestApply(unittest.TestCase):
    def run_apply(self, data):
        return ap.apply(data, BASE, ap.SIM, 'test')

    def test_defaults_reproduce_current_config(self):
        cfg, sim, vehicle, notes, pending = self.run_apply(form_defaults())
        self.assertEqual(ap.diff(BASE, cfg), [])
        self.assertEqual([d for d in ap.diff(ap.SIM, sim)], [])
        self.assertEqual(pending, [])
        np.testing.assert_allclose(vehicle['imu_to_left_antenna_m'], BASE['navigation']['imu_to_left_antenna_m'], atol=1e-9)

    def test_pitch_change_moves_lever_arms(self):
        d = form_defaults()
        d['sensors']['imu']['mount_pitch_deg'] = 12
        cfg, *_ = self.run_apply(d)
        paths = {p for p, _, _ in ap.diff(BASE, cfg)}
        self.assertIn('navigation.mount_pitch_deg', paths)
        self.assertIn('navigation.imu_to_left_antenna_m', paths)
        self.assertIn('navigation.fusion.lever_arm_imu_to_left_antenna_m', paths)
        r = ap.rpy(0, 12, 0)
        pos = BASE['navigation']['vehicle_geometry']['positions_C_m']
        expect = r.T @ (np.array(pos['antenna']) - pos['imu'])
        np.testing.assert_allclose(cfg['navigation']['imu_to_left_antenna_m'], expect, atol=1e-12)

    def test_camera_extrinsics_consistent(self):
        d = form_defaults()
        d['sensors']['camera'].update(in_lidar_m=[0.02, -0.01, -0.13], extra_rotation_rpy_deg=[0.5, 1.0, -0.7])
        cfg, *_ = self.run_apply(d)
        p = cfg['projection']
        r = np.array(p['r_camera_lidar']).reshape(3, 3)
        t = np.array(p['t_camera_lidar_m'])
        self.assertLess(np.abs(r @ r.T - np.eye(3)).max(), 1e-12)
        np.testing.assert_allclose(r @ np.array([0.02, -0.01, -0.13]) + t, 0, atol=1e-12)   # camera centre maps to origin
        axis = r.T @ [0, 0, 1]                                                                # optical axis in LiDAR frame
        self.assertAlmostEqual(math.degrees(math.asin(-axis[2])), 1.0, places=6)            # extra pitch tilts it down

    def test_roll_is_reported_not_applied(self):
        d = form_defaults()
        d['sensors']['imu']['mount_roll_deg'] = 1.5
        cfg, sim, vehicle, notes, pending = self.run_apply(d)
        self.assertTrue(pending)
        self.assertEqual(cfg['navigation']['mount_pitch_deg'], 13)

    def test_vehicle_change_only_touches_planning(self):
        d = form_defaults()
        d['values'].update(body_rear=2.2, planning_overlap=0.25, v_harvest=0.55)
        cfg, sim, vehicle, *_ = self.run_apply(d)
        self.assertEqual(vehicle['bounds_C_m']['body'][0], -2.2)   # body_rear set to 2.2 above
        self.assertEqual(sim['planning']['overlap_m'], 0.25)
        self.assertEqual(sim['control']['v_harvest'], 0.55)
        self.assertEqual(ap.diff(BASE['projection'], cfg['projection']), [])

    def test_speed_above_c8_limit_rejected(self):
        d = form_defaults()
        d['values'].update(v_harvest=0.7)
        with self.assertRaisesRegex(ValueError, 'v_max_mps'):
            self.run_apply(d)

    def test_invalid_geometry_rejected(self):
        d = form_defaults()
        d['values']['header_front_x'] = 1.0
        with self.assertRaises(ValueError):
            self.run_apply(d)

    def test_heading_constant_kept_at_verified_value(self):
        d = form_defaults()
        current = BASE['navigation']['gnss_heading_offset_deg']
        for a2 in ([1.33, 1.185, 2.98], [1.33, -1.215, 2.98], None):
            d['sensors']['gnss'].update(antenna_C_m=[1.33, -0.015, 2.98], antenna2_C_m=a2, heading_offset_deg=90)
            cfg, sim, vehicle, notes, pending = self.run_apply(d)
            self.assertEqual(cfg['navigation']['gnss_heading_offset_deg'], current)
            self.assertTrue(pending)
        d['sensors']['gnss']['heading_offset_deg'] = current
        cfg, sim, vehicle, notes, pending = self.run_apply(d)
        self.assertFalse(pending)

    G = dict(left_antenna_C_m=[1.33, -0.015, 2.98], right_antenna_C_m=[1.33, -1.215, 2.98])

    def install(self, inst, x=None, scope='same_as_37min'):
        d = form_defaults()
        d['measurement']['scope'] = scope
        d['sensors']['gnss'] = dict(self.G, installation=inst, heading_relation_deg=x)
        return self.run_apply(d)

    def test_standard_install_uses_left_antenna_and_plus_90(self):
        # future installs (scope other than the recording): conversion only, this replay cannot run them
        main, offset, inst, x, notes, pending = ap.gnss_installation(dict(self.G, installation='standard', heading_relation_deg=90), 'current_only')
        self.assertEqual((main[1], offset, inst, x), (-0.015, 0., 'standard', 90.))
        self.assertFalse(pending)
        main, offset, *_ , pending = ap.gnss_installation(dict(self.G, installation='standard', heading_relation_deg=None), 'current_only')
        self.assertEqual(offset, 0.)
        self.assertFalse(pending)

    def test_swapped_install_uses_right_antenna_and_plus_270(self):
        main, offset, inst, x, notes, pending = ap.gnss_installation(dict(self.G, installation='swapped', heading_relation_deg=270), 'current_only')
        self.assertEqual((main[1], offset), (-1.215, 180.))
        self.assertFalse(pending)
        cfg, sim, vehicle, notes, pending = self.install('swapped', 270)
        nav = cfg['navigation']
        self.assertEqual(nav['gnss_heading_offset_deg'], 180.)
        self.assertAlmostEqual(vehicle['positions_C_m']['antenna'][1], -1.215)
        self.assertLess(nav['imu_to_left_antenna_m'][1], -.5)      # position antenna 0.6 m right of the IMU
        self.assertEqual(nav['fusion']['lever_arm_imu_to_left_antenna_m'], nav['imu_to_left_antenna_m'])
        self.assertFalse(pending)

    def test_inconsistent_relation_reported(self):
        main, offset, *_, pending = ap.gnss_installation(dict(self.G, installation='standard', heading_relation_deg=270), 'current_only')
        self.assertEqual(offset, 180.)
        self.assertTrue(pending)

    def test_recording_scope_keeps_measured_swapped_install(self):
        cfg, sim, vehicle, notes, pending = self.install('standard', 90)
        self.assertEqual(cfg['navigation']['gnss_heading_offset_deg'], 180.)
        self.assertAlmostEqual(vehicle['positions_C_m']['antenna'][1], -1.215)
        self.assertTrue(pending)
        cfg2, *_, pending2 = self.install('swapped', 270)
        self.assertFalse(pending2)
        self.assertEqual(ap.diff(cfg, cfg2), [])

    def test_left_right_order_checked(self):
        with self.assertRaises(ValueError):
            ap.gnss_installation(dict(left_antenna_C_m=self.G['right_antenna_C_m'], right_antenna_C_m=self.G['left_antenna_C_m'],
                                      installation='standard', heading_relation_deg=90), 'current_only')

    def test_v2_sheet_accepted(self):
        v2 = dict(schema='autohar.tracked_vehicle_parameters.user_input.v2', values=dict(VALUES),
                  measurement=form_defaults()['measurement'])
        cfg, *_ = self.run_apply(v2)
        self.assertEqual(ap.diff(BASE, cfg), [])


if __name__ == '__main__':
    unittest.main()
