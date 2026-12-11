"""Synthetic checks for map_regularize.py (CPU only)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # sibling test helpers
from autohar_planning_core import map_regularize as mr
from autohar_planning_core import planning_core as pc

C = .25


def canvas(h=240, w=320, fill=pc.RICE):
    lab = np.full((h, w), fill, np.uint8)
    conf = np.full((h, w), .95, np.float32)
    return lab, conf, np.zeros((h, w), bool)


class TestRegularize(unittest.TestCase):
    def test_island_inside_rice_relabelled(self):
        lab, conf, ex = canvas()
        lab[100:103, 100:103] = pc.HARVESTED          # 0.56 m^2 speck
        lab[10:200, 200:240] = pc.HARVESTED            # a real harvested strip stays
        out, why, st = mr.regularize(lab, conf, ex, (0, 0), C)
        self.assertTrue((out[100:103, 100:103] == pc.RICE).all())
        self.assertTrue((out[20:190, 205:235] == pc.HARVESTED).all())
        self.assertTrue((why[100:103, 100:103] == mr.ISLAND).all())

    def test_executed_cells_never_change(self):
        lab, conf, ex = canvas()
        lab[100:102, 100:102] = pc.SWEPT
        ex[100:102, 100:102] = True
        out, why, _ = mr.regularize(lab, conf, ex, (0, 0), C)
        self.assertTrue((out[100:102, 100:102] == pc.SWEPT).all())
        self.assertTrue((why[100:102, 100:102] == 0).all())

    def test_impassable_kept_as_observed_not_straightened(self):
        lab, conf, ex = canvas()
        rng = np.random.default_rng(3)
        rows = 120 + np.round(6 * np.sin(np.arange(320) / 40.)).astype(int)   # curved, 1 cell wide ridge
        lab[rows, np.arange(320)] = pc.BLOCKED
        out, why, st = mr.regularize(lab, conf, ex, (0, 0), C)
        self.assertTrue((out[rows, np.arange(320)] == pc.BLOCKED).all())     # nothing removed
        self.assertLessEqual(int(((out == pc.BLOCKED) & (lab != pc.BLOCKED)).sum()), 320)   # no band painted
        self.assertNotIn('ridges', st)

    def test_specks_removed_pinholes_and_notches_closed(self):
        lab, conf, ex = canvas(fill=pc.HARVESTED)
        lab[100:140, 50:150] = pc.BLOCKED               # 10 x 25 m impassable area
        lab[110, 70] = lab[120:122, 90:92] = pc.HARVESTED   # pinholes
        lab[100:104, 120:121] = pc.HARVESTED             # 0.25 m wide notch into the edge
        lab[30, 30] = lab[60:62, 200:202] = pc.BLOCKED   # specks in the harvested field
        lab[100:140, 160:220] = pc.BLOCKED               # second area ...
        lab[100:140, 172:184] = pc.ROAD                  # ... with a 3 m road through it: stays open
        out, why, st = mr.regularize(lab, conf, ex, (0, 0), C)
        self.assertEqual(out[110, 70], pc.BLOCKED)
        self.assertTrue((out[120:122, 90:92] == pc.BLOCKED).all())
        self.assertTrue((out[100:104, 120] == pc.BLOCKED).all())
        self.assertEqual(out[30, 30], pc.HARVESTED)
        self.assertTrue((out[60:62, 200:202] == pc.HARVESTED).all())
        self.assertTrue((out[100:140, 173:183] == pc.ROAD).all())
        self.assertTrue(((why == mr.OCC) | (why == mr.ISLAND))[[110, 30], [70, 30]].all())

    def test_history_decides_stray_and_flickering_cells(self):
        lab, conf, ex = canvas(fill=pc.HARVESTED)
        ev = np.zeros(lab.shape, np.float32)
        tall = np.zeros(lab.shape, bool)
        lab[100:104, :] = pc.BLOCKED                     # ridge, 1 m wide
        ev[100:104, :] = 10.
        lab[100:104, 60:64] = pc.HARVESTED               # latest frame says harvested, history says ridge
        lab[150:170, 100:140] = pc.BLOCKED               # large block, but reported passable far more often ...
        ev[150:170, 100:140] = -8.
        lab[150:170, 200:240] = pc.BLOCKED               # ... a tractor on harvested ground: tall, kept
        ev[150:170, 200:240] = -8.
        tall[150:170, 200:240] = True
        out, why, st = mr.regularize(lab, conf, ex, (0, 0), C, ev=ev, tall=tall)
        self.assertTrue((out[100:104, 60:64] == pc.BLOCKED).all())
        self.assertTrue((out[152:168, 102:138] == pc.HARVESTED).all())
        self.assertTrue((out[150:170, 200:240] == pc.BLOCKED).all())

    def test_road_gap_is_kept(self):
        lab, conf, ex = canvas()
        lab[120:126, :] = pc.BLOCKED
        lab[100:150, 150:170] = pc.ROAD                # an entrance road crossing the ridge
        out, why, _ = mr.regularize(lab, conf, ex, (0, 0), C)
        self.assertTrue((out[120:126, 152:168] == pc.ROAD).all())

    def test_edge_snapped_straight(self):
        lab, conf, ex = canvas()
        rng = np.random.default_rng(2)
        edge = 160 + rng.integers(-2, 3, lab.shape[0])  # ragged rice | harvested boundary
        for r in range(lab.shape[0]):
            lab[r, edge[r]:] = pc.HARVESTED
        out, why, st = mr.regularize(lab, conf, ex, (0, 0), C)
        cols = [np.flatnonzero(out[r] == pc.HARVESTED)[0] for r in range(20, 220)]
        self.assertLessEqual(np.ptp(cols), 2)
        self.assertGreater(np.ptp(edge[20:220]), 2)

    def test_small_hole_filled_large_unknown_kept(self):
        lab, conf, ex = canvas()
        lab[50:54, 50:54] = pc.NEVER                   # 1 m pocket
        lab[100:200, 100:200] = pc.NEVER               # 25 m pocket
        out, why, _ = mr.regularize(lab, conf, ex, (0, 0), C)
        self.assertTrue((out[50:54, 50:54] == pc.RICE).all())
        self.assertTrue((out[130:170, 130:170] == pc.NEVER).all())

    def test_grid_layer_falls_back_to_newer_observation(self):
        g = pc.PlanningGrid((0, 0, 40, 30))
        g.cls[:] = pc.RICE
        g.t_obs[:] = 0
        g.cls[40:42, 40:42] = pc.HARVESTED
        g.use_reg = True
        mr.regularize_window(g, 20, 15, 1.0, 30, 30)
        self.assertEqual(int(g.effective(np.array([40]), np.array([40]))[0]), pc.RICE)
        g.t_obs[40, 40] = 2.0                           # observed again after the run: raw wins
        self.assertEqual(int(g.effective(np.array([40]), np.array([40]))[0]), pc.HARVESTED)
        self.assertEqual(int(g.cls[40, 40]), pc.HARVESTED)  # raw layer untouched


if __name__ == '__main__':
    unittest.main()
