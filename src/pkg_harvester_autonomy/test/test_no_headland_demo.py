"""Validate crop chronology, reversing and opening without pre-cleared headlands."""
import math
import unittest
from dataclasses import replace

import numpy as np

from pkg_harvester_autonomy.no_headland_demo import Config, Scene, plan, convex_hull
from pkg_harvester_autonomy.reversible_coverage_demo import propagate


class NoHeadlandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = plan(Config())

    def test_initial_clearance_is_only_actual_machine_footprint(self):
        scene = Scene(Config())
        expected = np.zeros_like(scene.first_cut, dtype=bool)
        for poly in scene.components(scene.pose):
            iy,ix = scene.cells(poly)
            expected[iy,ix] = True
        np.testing.assert_array_equal(scene.first_cut == 0, expected)
        self.assertLess(scene.initial_clear/scene.first_cut.size, 0.005)
        self.assertEqual(self.result["metrics"]["initial_reserved_headland_area_m2"], 0)

    def test_uncut_crop_cannot_be_cleared_by_reversing(self):
        scene = Scene(Config())
        scene.move(8)
        initial = scene.first_cut.copy()
        with self.assertRaisesRegex(ValueError, "Uncut crop"):
            scene.move(-5, 1/scene.cfg.radius)
        np.testing.assert_array_equal(scene.first_cut, initial)

    def test_straight_retrace_does_not_harvest(self):
        scene = Scene(Config())
        scene.move(10)
        mask = scene.first_cut >= 0
        scene.move(-8)
        np.testing.assert_array_equal(scene.first_cut >= 0, mask)

    def test_crop_history_replay_never_uses_future_harvest(self):
        result = self.result
        scene = Scene(Config())
        cut = np.asarray(result["crop"]["first_cut"]).reshape(scene.first_cut.shape)
        samples = result["samples"]
        # Audit every motion step against the time each crop cell was first cut.
        for index in range(1,len(samples)):
            a,b = samples[index-1],samples[index]
            if b["s_m"] == a["s_m"]:
                continue
            pa = tuple(a[k] for k in ("x","y","yaw"))
            pb = tuple(b[k] for k in ("x","y","yaw"))
            old,new = scene.components(pa),scene.components(pb)
            for j in range(1 if b["gear"] > 0 else 2):
                iy,ix = scene.cells(convex_hull(old[j]+new[j]))
                self.assertTrue(np.all((cut[iy,ix] >= 0) & (cut[iy,ix] <= index)))
            if b["gear"] < 0:
                self.assertEqual(a["harvested_cells"],b["harvested_cells"])
            else:
                iy,ix = np.nonzero(cut == index)
                hy,hx = scene.cells(convex_hull(old[1]+new[1]))
                cutter_cells=set(zip(hy.tolist(),hx.tolist()))
                self.assertTrue(all((y,x) in cutter_cells for y,x in zip(iy,ix)))

    def test_kinematics_and_stop_at_each_direction_change(self):
        result = self.result
        self.assertGreater(result["metrics"]["reverse_length_m"],0)
        self.assertGreater(result["metrics"]["harvested_crop_percent"],90)
        self.assertGreater(result["metrics"]["remaining_crop_area_m2"],0)
        self.assertGreaterEqual(result["metrics"]["min_swept_boundary_clearance_m"],0.1-1e-8)
        for a,b in zip(result["samples"],result["samples"][1:]):
            ds = b["s_m"]-a["s_m"]
            expected=propagate(tuple(a[k] for k in ("x","y","yaw")),ds*b["gear"],b["curvature"])
            for k,value in zip(("x","y","yaw"),expected):
                self.assertAlmostEqual(b[k],value,places=8)
            if a["gear"] != b["gear"] and a["gear"] != 0:
                self.assertEqual(ds,0)
                self.assertTrue(a["stop_required"] and b["stop_required"])
                self.assertEqual(a["speed_mps"],0)
                self.assertEqual(b["speed_mps"],0)

    def test_invalid_scene_and_boundary_violation(self):
        with self.assertRaises(ValueError):
            plan(replace(Config(),width=8))
        with self.assertRaisesRegex(ValueError,"Boundary violation"):
            Scene(Config()).move(70)


if __name__ == "__main__":
    unittest.main()
