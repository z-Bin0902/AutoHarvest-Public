"""Focused standard-library tests for the reversible planning example."""
import math
import unittest
from dataclasses import replace

from pkg_harvester_autonomy.reversible_coverage_demo import (
    DemoConfig, footprint, plan, propagate, swept_clearance, turn_controls,
)


class ReversibleCoverageTests(unittest.TestCase):
    def test_turns_reach_opposing_row_without_pose_jump(self):
        for gap in (0.1, 2.5, 7.999, 8.0, 12.0):
            for side in (-1, 1):
                with self.subTest(gap=gap, side=side):
                    pose = (0, 0, 0)
                    controls = turn_controls(gap, 4, side)
                    for distance, curvature in controls:
                        self.assertLessEqual(abs(curvature), 1 / 4 + 1e-12)
                        pose = propagate(pose, distance, curvature)
                    self.assertAlmostEqual(pose[0], 0)
                    self.assertAlmostEqual(pose[1], side * gap)
                    self.assertAlmostEqual(pose[2], side * math.pi)
                    self.assertEqual(any(d < 0 for d, _ in controls), gap < 8)

    def test_default_path_kinematics_cusps_and_footprint(self):
        cfg = DemoConfig()
        result = plan(cfg)
        p = result["samples"]
        self.assertEqual(result["metrics"]["start_pose"], [10, 6.5, 0])
        self.assertGreater(result["metrics"]["reverse_length_m"], 0)
        self.assertEqual(result["metrics"]["gear_changes"], 18)
        self.assertEqual(result["metrics"]["rows"], 10)
        for a, b in zip(p, p[1:]):
            ds = b["s_m"] - a["s_m"]
            predicted = propagate((a["x"], a["y"], a["yaw"]), ds * b["gear"], b["curvature"])
            for actual, expected in zip((b["x"], b["y"], b["yaw"]), predicted):
                self.assertAlmostEqual(actual, expected, places=8)
            self.assertLessEqual(abs(b["steer_rad"]), math.radians(cfg.max_steer_deg) + 1e-10)
            if a["gear"] != b["gear"]:
                self.assertAlmostEqual(ds, 0)
                self.assertTrue(a["stop_required"] and b["stop_required"])
                self.assertEqual(a["speed_mps"], 0)
                self.assertEqual(b["speed_mps"], 0)
            elif ds > 1e-9:
                yaw_mid = (a["yaw"] + b["yaw"]) / 2
                projected = (b["x"] - a["x"]) * math.cos(yaw_mid) + (b["y"] - a["y"]) * math.sin(yaw_mid)
                self.assertGreater(projected * b["gear"], 0)
        for sample in p:
            for x, y in footprint((sample["x"], sample["y"], sample["yaw"]), cfg):
                self.assertGreaterEqual(min(x, cfg.length-x, y, cfg.width-y), cfg.safety_margin)

    def test_coarse_sampling_does_not_hide_collision(self):
        cfg = replace(DemoConfig(), headland=4, sample_spacing=100)
        with self.assertRaisesRegex(ValueError, "swept footprint"):
            plan(cfg)

    def test_exact_clearance_includes_between_endpoint_extrema(self):
        cfg = DemoConfig()
        start, distance, curvature = (50, 15, 0), 4 * math.pi / 2, 0.25
        exact = swept_clearance(start, distance, curvature, cfg)
        endpoint_only = min(min(x, cfg.length-x, y, cfg.width-y)
                            for pose in (start, propagate(start, distance, curvature))
                            for x, y in footprint(pose, cfg))
        dense = min(min(x, cfg.length-x, y, cfg.width-y)
                    for i in range(2001)
                    for x, y in footprint(propagate(start, distance*i/2000, curvature), cfg))
        self.assertLess(exact, endpoint_only - 0.1)
        self.assertAlmostEqual(exact, dense, places=5)

    def test_parameter_changes_and_single_row(self):
        cfg = replace(DemoConfig(), width=13)
        result = plan(cfg)
        self.assertEqual(result["metrics"]["rows"], 1)
        self.assertEqual(result["metrics"]["gear_changes"], 0)
        self.assertEqual(result["metrics"]["path_length_m"], 40)
        changed = plan(replace(DemoConfig(), wheelbase=3, max_steer_deg=30))
        self.assertAlmostEqual(changed["metrics"]["turning_radius_m"], 3/math.tan(math.pi/6))

    def test_invalid_inputs_fail_explicitly(self):
        for change in ({"max_steer_deg": 0}, {"headland": 31}, {"overlap": 1},
                       {"sample_spacing": 0}, {"wheelbase": float("nan")},
                       {"side_margin": -1}, {"width": 12}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan(replace(DemoConfig(), **change))


if __name__ == "__main__":
    unittest.main()
