"""Hard impassable boundary and native-delta mapping rules (CPU-only, synthetic maps)."""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # sibling test helpers
from autohar_planning_core import planning_core as pc
from test_planning_core import CFG, VG, field

ROWS = np.dtype([('layer', 'u1'), ('kx', 'i4'), ('ky', 'i4'), ('semantic', 'u2'), ('flags', 'u2'), ('active', 'u1'),
                 ('confidence', 'f4'), ('observed_s', 'f4'), ('z', 'f4')])
UF, UNC, CON, PEND, CLEAR = 1, 2, 4, 8, 64


def rows(*cells):
    a = np.zeros(len(cells), ROWS)
    for i, (kx, sem, flags, active, z) in enumerate(cells):
        a[i] = (1, kx, 0, sem, flags, active, .8, 1., z)
    return a


def x_band(g, x0, x1, cls=pc.BLOCKED):
    X = (np.arange(g.shape[1]) + g.k0[0] + .5) * g.cell
    g.cls[:, (X >= x0) & (X <= x1)] = cls
    g.refresh()


def y_band(g, y0, y1, cls=pc.BLOCKED):
    Y = (np.arange(g.shape[0]) + g.k0[1] + .5) * g.cell
    g.cls[(Y >= y0) & (Y <= y1), :] = cls
    g.refresh()


class TestNativeDelta(unittest.TestCase):
    def setUp(self):
        self.g = pc.PlanningGrid((-5, -5, 5, 5))
        self.ix = lambda kx: (0 - self.g.k0[1], kx - self.g.k0[0])

    def test_pending_keeps_label_timeout_is_conflict(self):
        g = self.g
        g.apply_delta(rows((0, pc.RICE, CON | PEND, 1, 1.), (1, 65535, PEND | UF | UNC, 1, 1.), (2, 65535, UF | UNC, 1, 1.)), 1.)
        self.assertEqual(g.cls[self.ix(0)], pc.RICE)
        self.assertEqual(g.cls[self.ix(1)], pc.CONFLICT)
        self.assertEqual(g.cls[self.ix(2)], pc.UNKNOWN)

    def test_carved_cells_keep_label_except_tall_impassable(self):
        g = self.g
        g.apply_delta(rows((0, pc.HARVESTED, 0, 1, .2), (3, pc.RICE, 0, 1, 1.), (4, pc.BLOCKED, 0, 1, .3), (5, pc.BLOCKED, 0, 1, 2.6)), 1.)
        g.apply_delta(rows((0, 65535, UF | CLEAR, 0, .2), (3, pc.RICE, CLEAR, 0, 1.), (4, pc.BLOCKED, CLEAR, 0, .3),
                           (5, pc.BLOCKED, CLEAR, 0, 2.6)), 2., ground_z=0., tall_m=1.4)
        self.assertEqual(g.cls[self.ix(0)], pc.HARVESTED)
        self.assertEqual(g.cls[self.ix(3)], pc.RICE)
        self.assertEqual(g.cls[self.ix(4)], pc.BLOCKED)        # ridge stays a boundary
        self.assertEqual(g.cls[self.ix(5)], pc.UNKNOWN)        # tractor body moved away
        self.assertTrue(g.stale[self.ix(3)])
        g.apply_delta(rows((3, pc.HARVESTED, 0, 1, .2)), 3.)
        self.assertFalse(g.stale[self.ix(3)])
        self.assertEqual(g.cls[self.ix(3)], pc.HARVESTED)


class TestHardBoundary(unittest.TestCase):
    def setUp(self):
        self.geom = pc.Geometry(VG)
        self.clr = pc.boundary_clearance(CFG, self.geom)

    def test_clearance_from_measured_sheet(self):
        self.assertAlmostEqual(self.clr, self.geom.boundary_margin + self.geom.lateral_error)
        self.assertGreater(self.clr, 0)

    def test_band_and_window(self):
        g = field(lambda X, Y: X < -100)
        x_band(g, 10., 10.25)
        hb = pc.HardBoundary(g, 0., 0., 30., self.clr)
        f, b, _ = hb.masks(np.array([10.1, 9.8, 9.3, 0., 45.]), np.zeros(5))
        self.assertEqual(f.tolist(), [True, True, False, False, True])   # 45 m: outside the checked window
        self.assertEqual(b[:4].tolist(), [True, False, False, False])

    def test_thin_ridge_cannot_be_crossed(self):
        g = field(lambda X, Y: X < -100)
        x_band(g, 12., 12.2)          # one cell: the old sampled check let it slip between points
        xy = np.column_stack([np.arange(0, 25, .1), np.zeros(250)])
        ev = pc.evaluate_path(g, self.geom, [pc.segment(xy, np.zeros(250), 1, False, .9, 'T')], CFG)
        self.assertFalse(ev['feasible'])
        expect = 12. - self.geom.header_front - self.clr
        self.assertAlmostEqual(ev['boundary_hit_s'], expect, delta=.45)
        ok = pc.evaluate_path(g, self.geom, [pc.segment(xy[:60], np.zeros(60), 1, False, .9, 'T')], CFG)
        self.assertTrue(ok['feasible'])
        self.assertGreaterEqual(ok['clearance_m'] + g.cell / 2, self.clr)


class TestEscape(unittest.TestCase):
    def test_inside_impassable_may_only_move_away(self):
        geom = pc.Geometry(VG)
        g = field(lambda X, Y: (Y > 3.0) & (Y < 30) & (X < 80))
        y_band(g, -6., -1.0)                       # a wide ditch under the right part of the footprint
        pl = pc.Planner(CFG, geom)
        pl.step(0., g, (0., 0., 0.), True, '', True, '')
        self.assertTrue(pl.escape)
        self.assertGreater(pl.floor, 0)
        self.assertLess(pl.step(0., g, (0., 0., 0.), True, '', True, '')['boundary']['clearance'], 0)
        hb, k = pl.hard, geom.keepout_pts
        xs = np.arange(0., 5.01, .2)
        u = np.clip(xs / 4., 0, 1)
        lat = 2.5 * u * u * (3 - 2 * u)               # smooth turn away (rear corner swings right first)
        same = np.column_stack([xs, np.zeros(len(xs)), np.zeros(len(xs))])
        deeper = np.column_stack([xs, -xs * .2, np.full(len(xs), -math.atan(.2))])
        away = np.column_stack([xs, lat, np.arctan(np.gradient(lat, xs))])
        self.assertIsNone(hb.first_hit(same, k, pl.floor, xs, 6.))
        self.assertIsNone(hb.first_hit(away, k, pl.floor, xs, 6.))
        self.assertIsNotNone(hb.first_hit(deeper, k, pl.floor, xs, 6.))
        self.assertIsNotNone(hb.first_hit(np.column_stack([xs + 6.2, np.zeros(len(xs)), np.zeros(len(xs))]), k, pl.floor, xs + 6.2, 6.))


class TestBoundaryPlanning(unittest.TestCase):
    def setUp(self):
        self.geom = pc.Geometry(VG)
        self.clr = pc.boundary_clearance(CFG, self.geom)

    def test_edge_along_ridge_keeps_clearance(self):
        # crop left of y=-1.0; the field-boundary ridge converges onto the crop edge from x=10 to x=18,
        # ending 0.25 m beside it, where the header frame would ride
        g = field(lambda X, Y: (Y > -1.0) & (Y < 20) & (X < 60))
        ky, kx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
        X, Y = (kx + g.k0[0] + .5) * g.cell, (ky + g.k0[1] + .5) * g.cell
        top = np.interp(X, [10., 18.], [-3.0, -1.25])
        g.cls[(Y < top) & (Y > top - .5)] = pc.BLOCKED
        g.refresh()
        pl = pc.Planner(CFG, self.geom)
        pose = (0., .2, 0.)
        out = pl.step(0., g, pose, True, '', True, '')
        self.assertEqual(pl.state, 'EDGE_HARVEST', pl.reason)
        self.assertIn('边界让位', pl.reason)
        sg = out['path'][0]
        poses = np.column_stack([sg['xy'], sg['yaw']])
        hb = pl.hard
        self.assertFalse(hb.hits(poses, self.geom.keepout_pts).any())
        self.assertGreaterEqual(hb.clearance_at(poses, self.geom.keepout_pts) + g.cell / 2 + 1e-6, self.clr)
        # without the ridge the same pass puts the header frame over it
        g2 = field(lambda X, Y: (Y > -1.0) & (Y < 20) & (X < 60))
        far = pc.Planner(CFG, self.geom).step(0., g2, pose, True, '', True, '')['path'][0]['xy'][-1]
        self.assertLess(far[1] + self.geom.header[2], -1.25)
        self.assertGreater(sg['xy'][-1][1], far[1] + .3)

    def test_crop_beyond_ridge_is_outside_the_map(self):
        # vehicle in harvested ground, an impassable ridge, rice only on the far side
        g = field(lambda X, Y: X > 16)
        x_band(g, 12., 12.5)
        pl = pc.Planner(CFG, self.geom)
        out = pl.step(0., g, (0., 0., 0.), True, '', True, '')
        self.assertEqual(pl.state, 'IDLE', pl.reason)
        self.assertIsNone(out['maneuver'])
        g2 = field(lambda X, Y: X > 16)
        pl2 = pc.Planner(CFG, self.geom)
        pl2.step(0., g2, (0., 0., 0.), True, '', True, '')
        self.assertEqual(pl2.state, 'SEEK_CROP', pl2.reason)    # same crop without the ridge is a target

    def test_map_change_under_maneuver_stops_at_once(self):
        g = field(lambda X, Y: (Y > -1.2) & (Y < 30) & (X < 20) & (X > -40))
        pl = pc.Planner(CFG, self.geom)
        t = 0.
        for i, x in enumerate(np.arange(6.0, 20.0 - self.geom.cutter_x + .05, .1)):
            t = i * .1
            out = pl.step(t, g, (float(x), 0., 0.), True, '', True, '')
        self.assertEqual(pl.state, 'CORNER', pl.reason)
        # Use a measured straight strip for the map-change guard. The cheapest corner may now
        # begin with a short forward segment, where a patch at its end already overlaps the machine.
        pose = (float(x), 0., 0.)
        xy = np.column_stack((np.linspace(x,x+7.,48),np.zeros(48)))
        sg = pc.segment(xy, np.zeros(48), 1, True, .5, 'GUARD')
        m = out['maneuver']
        m.update(path=[sg],seg=0,hold=True)
        ix, iy, _ = g.index(np.array([x+5.5]), np.array([0.]))
        g.cls[iy,ix] = pc.BLOCKED
        g.refresh()
        m['checked'] = t + .05                       # the 1 s plan re-check is not due: the guard must act
        out = pl.step(t + .1, g, pose, True, '', True, '')
        self.assertFalse(pl.escape)
        self.assertTrue(out.get('stop'), pl.reason)
        self.assertEqual(pl.state, 'OBSTACLE_STOP')
        self.assertIsNone(pl.maneuver)


if __name__ == '__main__':
    unittest.main()
