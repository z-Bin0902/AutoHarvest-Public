"""Main-vehicle virgin-field contract, independent of ROS and GPU workloads."""
import math
import unittest
from dataclasses import replace

import numpy as np

from pkg_harvester_autonomy.control_validation.vehicle import Vehicle
from pkg_harvester_autonomy.control_validation.virgin_field import (
    VirginConfig, VirginScene, PlanRejected, preflight, primitive_clearance,
    lift_envelope, audit)
from pkg_harvester_autonomy.reversible_coverage_demo import propagate


class TestVirginField(unittest.TestCase):
    def test_no_reserved_clear_area_and_exact_initial_components(self):
        scene = VirginScene()
        expected = np.zeros_like(scene.first_cut, dtype=bool)
        for polygon in scene.components(scene.pose):
            iy, ix = scene.cells(polygon)
            expected[iy, ix] = True
        np.testing.assert_array_equal(scene.first_cut == 0, expected)
        check = preflight()
        self.assertEqual(check['initial_reserved_headland_area_m2'], 0)
        self.assertEqual(check['initial_reserved_corridor_area_m2'], 0)
        self.assertFalse(check['boundary_contact_allowed'])
        self.assertFalse(check['executable'])

    def test_main_vehicle_template_failure_is_explicit_not_repaired(self):
        check = preflight()
        self.assertIn('OPENING_STRIP_NARROWER_THAN_BODY_PROJECTION', check['reasons'])
        self.assertIn('FIELD_TOO_SMALL_FOR_EXISTING_TWO_LAP_TEMPLATE', check['reasons'])
        self.assertAlmostEqual(check['body_projection_width_m'], 2.921)
        self.assertAlmostEqual(check['uncovered_body_side_m']['left'], .1331)
        result = audit()
        self.assertEqual(result['metrics']['decision'], 'REJECTED')
        self.assertEqual(result['metrics']['failure']['reason'], 'UNCUT_CROP')
        self.assertIsNone(result['metrics']['accepted_mission_path_length_m'])
        self.assertFalse(result['metrics']['complete_harvest'])
        self.assertEqual(result['vehicle']['cutting_width'], 2.85)

    def test_boundary_touching_and_zero_margin_rejected(self):
        with self.assertRaisesRegex(ValueError, 'POSITIVE_CLEARANCE_REQUIRED'):
            preflight(replace(VirginConfig(), safety_margin=0))
        rear = Vehicle().body_rectangle()[0]-Vehicle().front_x
        with self.assertRaises(PlanRejected) as caught:
            VirginScene(start=(-rear, 5, 0))
        self.assertEqual(caught.exception.evidence['reason'], 'BOUNDARY_CLEARANCE')

    def test_continuous_arc_wall_check_catches_between_endpoints(self):
        cfg = replace(VirginConfig(), length=10, width=10)
        box = (-.1, .1, -.2, .2)
        start = (8, 5, -math.pi/2)
        # Circle centre at x=10; both endpoints fit, but midpoint goes to x=12.
        end = propagate(start, 4*math.pi, .5)
        self.assertGreater(primitive_clearance(start, 0, 0, box, cfg), 0)
        self.assertGreater(primitive_clearance(end, 0, 0, box, cfg), 0)
        self.assertLess(primitive_clearance(start, 4*math.pi, .5, box, cfg), 0)

    def test_lift_envelope_includes_interior_lift_extremum(self):
        v = Vehicle()
        box = lift_envelope(v)
        for a in np.linspace(0, v.header_up, 301):
            current = v.header_rectangle(float(a))
            self.assertLessEqual(box[0], current[0]+1e-10)
            self.assertGreaterEqual(box[1], current[1]-1e-10)
        self.assertGreater(box[1], max(v.header_rectangle(0)[1], v.header_rectangle(v.header_up)[1]))

    def _thin_scene(self):
        # Deliberate test fixture, never an alternative set of main-car dimensions.
        class ThinFixture(Vehicle):
            def body_rectangle(self): return (-2.4, 1.7, -1.0, 1.0)
        return VirginScene(vehicle=ThinFixture(), start=(10, 10, 0))

    def test_forward_cuts_only_cutter_and_reverse_never_adds_harvest(self):
        scene = self._thin_scene()
        scene.move(5)
        cut = scene.first_cut.copy()
        # Raised header's projection is deliberately wider than the cutting line;
        # a reverse request must reject that unknown side area, never clear it.
        with self.assertRaises(PlanRejected):
            scene.move(-2)
        np.testing.assert_array_equal(scene.first_cut, cut)
        for i, sample in enumerate(scene.samples):
            if sample['gear'] < 0:
                self.assertEqual(sample['harvested_cells'], scene.samples[i-1]['harvested_cells'])

    def test_future_harvest_cannot_authorize_body_motion(self):
        scene = self._thin_scene()
        scene.first_cut[scene.first_cut < 0] = 100000
        with self.assertRaises(PlanRejected) as caught:
            scene.move(5)
        self.assertEqual(caught.exception.evidence['reason'], 'UNCUT_CROP')

    def test_front_axle_kinematics_and_rear_joint_signs(self):
        scene = self._thin_scene()
        # This fixture explicitly represents previously harvested ground solely
        # to isolate primitive kinematics; the real initializer never does this.
        scene.first_cut[:] = 0
        for distance, curvature in [(1, 1/6.5), (-1, 1/6.5), (1, -1/6.5)]:
            start = scene.pose
            scene.move(distance, curvature)
            expected = propagate(start, distance, curvature)
            np.testing.assert_allclose(scene.pose, expected, atol=1e-12)
            sample = scene.samples[-1]
            self.assertLess(sample['rear_wheel_yaw_right_rad']*curvature, 0)
            self.assertGreater(sample['rear_joint_right_rad']*curvature, 0)
        for a, b in zip(scene.samples, scene.samples[1:]):
            if a['gear'] != b['gear'] and a['gear'] != 0:
                self.assertEqual(a['s_m'], b['s_m'])
                self.assertTrue(a['stop_required'] and b['stop_required'])


if __name__ == '__main__': unittest.main()
