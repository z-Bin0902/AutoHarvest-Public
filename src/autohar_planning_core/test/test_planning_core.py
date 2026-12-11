import copy
"""CPU-only checks for the shared planning/control core (vehicle runtime + simulations) on synthetic maps."""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # sibling test helpers
from autohar_planning_core import planning_core as pc

from autohar_planning_core import load_config

CFG = load_config(Path(__file__).resolve().parents[1] / 'config/planning.json')
VG = json.loads((Path(__file__).resolve().parents[2] / 'pkg_harvester_description/config/tracked_measured.json').read_text())


def field(rice_poly_fn, bounds=(-60, -60, 60, 60)):
    """Grid where rice_poly_fn(X, Y) marks rice, everything else harvested; all observed at t=0."""
    g = pc.PlanningGrid(bounds)
    ky, kx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    X = (kx + g.k0[0] + .5) * g.cell
    Y = (ky + g.k0[1] + .5) * g.cell
    g.cls[:] = np.where(rice_poly_fn(X, Y), pc.RICE, pc.HARVESTED)
    g.t_obs[:] = 0
    g.refresh()
    return g


class TestReedsShepp(unittest.TestCase):
    def test_endpoints_verified(self):
        rng = np.random.default_rng(3)
        found = 0
        for _ in range(300):
            s = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-math.pi, math.pi))
            g = (rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(-math.pi, math.pi))
            paths = pc.reeds_shepp(s, g, 4.0)
            self.assertTrue(paths, (s, g))
            found += len(paths)
            for segs in paths[:5]:
                runs = pc.sample_segments(segs, s, 4.0)
                end = runs[-1]['xy'][-1]
                self.assertLess(math.hypot(end[0] - g[0], end[1] - g[1]), .06)
                self.assertLess(abs(pc.wrap(runs[-1]['yaw'][-1] - g[2])), math.radians(1.5))
                for r in runs:
                    yaw = np.unwrap(r['yaw'])
                    ds = np.hypot(*np.diff(r['xy'], axis=0).T)
                    k = np.abs(np.diff(yaw)) / np.maximum(ds, 1e-9)
                    self.assertLessEqual(k[ds > 1e-3].max(initial=0), 1 / 4.0 + 1e-3)
        self.assertGreater(found, 300)

    def test_left_corner_contains_reverse_option(self):
        paths = pc.reeds_shepp((0, 0, 0), (2.0, -1.2, math.pi / 2), 4.0)
        self.assertTrue(any(any(l < 0 for _, l in p) for p in paths))


class TestPerception(unittest.TestCase):
    def setUp(self):
        self.geom = pc.Geometry(VG)

    def test_edge_left_and_row_end(self):
        # rice on the left of y=-1.2 (vehicle heading +x), ending at x=15
        g = field(lambda X, Y: (Y > -1.2) & (Y < 20) & (X < 15))
        e, _ = pc.detect_edge(g, (0., 0., 0.), CFG, self.geom)
        self.assertIsNotNone(e)
        self.assertEqual(e['side'], 1)
        self.assertAlmostEqual(e['a'], -1.25, delta=.15)
        self.assertLess(abs(e['b']), .02)
        self.assertAlmostEqual(e['x_end'], 15, delta=.6)
        self.assertAlmostEqual(e['overlap_actual'], .15, delta=.15)
        self.assertTrue(e['cutting_now'])

    def test_short_harvested_notch_is_not_a_row_end(self):
        # a 1 m harvested notch in the next strip (crop continues behind it), as left by an earlier cut
        g = field(lambda X, Y: (Y > -1.2) & (Y < 20) & ~((X > 8) & (X < 9)))
        e, _ = pc.detect_edge(g, (0., 0., 0.), CFG, self.geom)
        self.assertIsNone(e['x_end'])
        # a gap longer than row_end_notch_m is a row end even though crop resumes behind it
        g = field(lambda X, Y: (Y > -1.2) & (Y < 20) & ~((X > 8) & (X < 11)))
        e, _ = pc.detect_edge(g, (0., 0., 0.), CFG, self.geom)
        self.assertAlmostEqual(e['x_end'], 8, delta=.6)
        # a short gap of road (not an earlier cut) still ends the row
        g = field(lambda X, Y: (Y > -1.2) & (Y < 20) & ~((X > 8) & (X < 9)))
        ky, kx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
        X, Y = (kx + g.k0[0] + .5) * g.cell, (ky + g.k0[1] + .5) * g.cell
        g.cls[(Y > -1.2) & (Y < 20) & (X > 8) & (X < 9)] = pc.ROAD
        g.refresh()
        e, _ = pc.detect_edge(g, (0., 0., 0.), CFG, self.geom)
        self.assertAlmostEqual(e['x_end'], 8, delta=.6)

    def test_mirrored_side(self):
        cfg = json.loads(json.dumps(CFG))
        cfg['mission']['crop_side'] = -1
        g = field(lambda X, Y: (Y < 1.2) & (Y > -20))
        e, _ = pc.detect_edge(g, (0., 0., 0.), cfg, self.geom)
        self.assertEqual(e['side'], -1)
        self.assertAlmostEqual(e['a'], 1.25, delta=.15)
        self.assertIsNone(e['x_end'])

    def test_rotated_pose(self):
        yaw = math.radians(37)
        def rice(X, Y):
            v = pc.to_vehicle((5., -3., yaw), np.stack([X, Y], -1))
            return (v[..., 1] > -1.0) & (v[..., 1] < 20)
        g = field(rice)
        e, _ = pc.detect_edge(g, (5., -3., yaw), CFG, self.geom)
        self.assertAlmostEqual(e['a'], -1.0, delta=.2)
        self.assertAlmostEqual(e['heading'], yaw, delta=.03)

    def test_unknown_is_not_open(self):
        g = field(lambda X, Y: (Y > -1.2) & (Y < 20))
        g.cls[g.cls == pc.HARVESTED] = pc.NEVER
        g.refresh()
        e, _ = pc.detect_edge(g, (0., 0., 0.), CFG, self.geom)
        self.assertIsNone(e)


class TestPlannerController(unittest.TestCase):
    def setUp(self):
        self.geom = pc.Geometry(VG)

    def test_edge_following_commands(self):
        g = field(lambda X, Y: (Y > -1.0) & (Y < 20) & (X < 40))
        pl = pc.Planner(CFG, self.geom)
        ct = pc.TrackController(CFG, self.geom)
        pose = (0., 0., 0.)
        for i in range(60):
            out = pl.step(i * .1, g, pose, True, '', True, '')
            cmd = ct.step(i * .1, pose, out, ct.v)
        self.assertEqual(pl.state, 'EDGE_HARVEST')
        self.assertAlmostEqual(cmd['v'], CFG['control']['v_harvest'], delta=.08)
        self.assertGreater(cmd['w'], 0)          # boundary is 0.2 m left of target -> steer left
        self.assertLessEqual(abs(cmd['w']), abs(cmd['v']) / self.geom.min_radius + 1e-9)
        self.assertAlmostEqual(cmd['v_left'] + cmd['v_right'], 2 * cmd['v'], places=9)
        self.assertAlmostEqual((cmd['v_right'] - cmd['v_left']) / self.geom.gauge, cmd['w'], places=9)

    def test_off_centre_cutter_follows_with_right_end(self):
        vg = json.loads(json.dumps(VG))
        vg['positions_C_m']['cutter'] = [3.3, 0.11, 0.2]
        geom = pc.Geometry(vg)
        self.assertAlmostEqual(geom.right_end, 0.11 - geom.half_width)
        g = field(lambda X, Y: (Y > -1.0) & (Y < 20) & (X < 40))
        pl = pc.Planner(CFG, geom)
        out = pl.step(0., g, (0., 0., 0.), True, '', True, '')
        e = out['edge']
        far = out['path'][0]['xy'][-1]
        right_end_at_far = far[1] + geom.right_end
        self.assertAlmostEqual(right_end_at_far, e['a'] + e['b'] * far[0] - CFG['planning']['overlap_m'], delta=.02)
        self.assertAlmostEqual(e['overlap_actual'], e['a'] + e['b'] * geom.cutter_x - geom.right_end, places=9)

    def test_corner_plan_is_feasible_and_turns_left(self):
        # previous laps harvested around a rice block x<20, y in [-1.2, 30]
        g = field(lambda X, Y: (Y > -1.2) & (Y < 30) & (X < 20) & (X > -40))
        pl = pc.Planner(CFG, self.geom)
        states = []
        for i, x in enumerate(np.arange(6.0, 20.0 - self.geom.cutter_x + .05, .1)):   # until the cutter passes the row end
            out = pl.step(i * .1, g, (float(x), 0., 0.), True, '', True, '')
            states.append(pl.state)
        self.assertIn('EDGE_HARVEST', states)
        self.assertIn('ROW_END', states)
        self.assertEqual(pl.state, 'CORNER', pl.reason)
        m = out['maneuver']
        self.assertIsNotNone(m, pl.reason)
        self.assertTrue(m['eval']['feasible'])
        self.assertAlmostEqual(pc.wrap(m['target_heading']), math.pi / 2, delta=.05)
        gears = [s['gear'] for s in m['path']]
        self.assertIn(-1, gears)
        end = m['path'][-1]
        self.assertAlmostEqual(end['yaw'][-1], math.pi / 2, delta=.05)

    def test_gear_change_requires_confirmed_stop(self):
        ct = pc.TrackController(CFG, self.geom)
        xy1 = np.column_stack([np.linspace(0, -3, 31), np.zeros(31)])
        xy2 = np.column_stack([np.linspace(-3, 3, 61), np.zeros(61)])
        path = [pc.segment(xy1, np.zeros(31), -1, False, .5, 'R'), pc.segment(xy2, np.zeros(61), 1, True, .5, 'F')]
        plan = dict(path=path, maneuver=dict(seg=0))
        pose = (-2.85, 0., 0.)
        cmd = ct.step(0., pose, plan, 0.)
        self.assertEqual(ct.seg, 0)
        self.assertEqual(cmd['v'], 0.)
        for i in range(1, 8):
            cmd = ct.step(i * .1, pose, plan, 0.)
        self.assertEqual(ct.seg, 1)
        cmd = ct.step(.9, pose, plan, 0.)
        self.assertGreater(cmd['v'], 0)

    def test_blocked_stops(self):
        g = field(lambda X, Y: (Y > -1.0) & (Y < 20))
        g.cls[(np.arange(g.shape[0])[:, None] >= 0) & ((np.arange(g.shape[1]) + g.k0[0]) * g.cell >= 4.0)[None, :]
              & ((np.arange(g.shape[1]) + g.k0[0]) * g.cell <= 5.0)[None, :]] = pc.BLOCKED
        g.refresh()
        pl = pc.Planner(CFG, self.geom)
        out = pl.step(0., g, (0., 0., 0.), True, '', True, '')
        self.assertTrue(out.get('stop') or pl.state in ('OBSTACLE_STOP', 'IDLE', 'CORNER', 'ROW_END'), pl.state)

    def test_localization_gate(self):
        pl = pc.Planner(CFG, self.geom)
        out = pl.step(0., None, None, False, '定位缺口', True, '')
        self.assertEqual(pl.state, 'LOCALIZATION_WAIT')
        self.assertIsNone(out['path'])


class TestSpeedLimit(unittest.TestCase):
    def test_config_and_controller_never_exceed_c8_limit(self):
        from autohar_planning_core import C8_MAX_SPEED_MPS, check_speed_limits
        self.assertLessEqual(CFG['control']['v_max_mps'], C8_MAX_SPEED_MPS)
        for key in ('v_harvest', 'v_transit', 'v_turn_cut', 'v_reverse'):
            self.assertLessEqual(CFG['control'][key], CFG['control']['v_max_mps'])
        bad = copy.deepcopy(CFG); bad['control']['v_harvest'] = .7
        with self.assertRaisesRegex(ValueError, 'v_max_mps'):
            check_speed_limits(bad)
        bad = copy.deepcopy(CFG); bad['control']['v_max_mps'] = .8
        with self.assertRaises(ValueError):
            check_speed_limits(bad)
        geom = pc.Geometry(VG)
        controller = pc.TrackController(CFG, geom)
        xy = np.column_stack([np.linspace(0, 30, 301), np.zeros(301)])
        path = [pc.segment(xy, np.zeros(301), 1, True, 2.0, 'CUT')]   # a segment asking for 2 m/s
        v = 0.
        for k in range(200):
            v = controller.step(k * .05, (min(v * k * .05, 25.), 0., 0.), dict(path=path, maneuver=None), v)['v']
        self.assertLessEqual(abs(v), C8_MAX_SPEED_MPS + 1e-9)


class TestC8(unittest.TestCase):
    def test_mapping(self):
        geom = pc.Geometry(VG)
        p = pc.c8_preview(.5, .5, CFG, geom)   # measured map: 450 = 0.5 m/s
        self.assertEqual((p['forward'], p['reverse'], p['steer']), (450, 0, 0))
        self.assertEqual(pc.c8_preview(.9, .9, CFG, geom)['forward'], 540)   # saturates at 0.6 m/s
        w = .1
        p = pc.c8_preview(.5 - geom.gauge * w / 2, .5 + geom.gauge * w / 2, CFG, geom)
        self.assertEqual(p['steer'], 0x01)
        p = pc.c8_preview(-.5 - geom.gauge * w / 2, -.5 + geom.gauge * w / 2, CFG, geom)
        self.assertEqual((p['reverse'], p['steer']), (450, 0x10))
        p = pc.c8_preview(-.2, .2, CFG, geom)  # pivot request is invalid
        self.assertFalse(p['valid'])


if __name__ == '__main__':
    unittest.main()
