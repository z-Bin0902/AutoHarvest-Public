"""Checks of the synthetic closed-loop worlds (synthetic_world.py): class codes, planning-grid conventions, ridges,
start pose on observed open ground at the crop edge, noise switches. CPU only; writes only to a temporary directory."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_world as sw  # noqa: E402
import planning_core as pc  # noqa: E402

CFG = sw.load_config()
VEHICLE = sw.vehicle_geometry(CFG)
GEOM = pc.Geometry(VEHICLE)
WORLDS = {n: sw.build(n, cfg=CFG, vehicle=VEHICLE) for n in sw.scenarios()}


def centres(info, shape):
    c, k0 = info['cell'], info['k0']
    return np.meshgrid((k0[0] + np.arange(shape[1]) + .5) * c, (k0[1] + np.arange(shape[0]) + .5) * c)


def class_at(truth, info, xy):
    ix, iy, ok = pc.PlanningGrid(info['bounds']).index(np.array([xy[0]]), np.array([xy[1]]))
    assert ok[0]
    return int(truth[iy[0], ix[0]])


class TestSyntheticWorld(unittest.TestCase):
    def assert_start_ok(self, truth, info):
        g = pc.PlanningGrid(info['bounds'])
        pose = tuple(info['start_pose'])
        self.assertIn(class_at(truth, info, pose), pc.OPEN)                 # observed open ground (the ramp)
        pts = pc.to_world(pose, GEOM.keepout_pts)                           # body, body-header link, header
        ix, iy, ok = g.index(pts[:, 0], pts[:, 1])
        self.assertTrue(ok.all())
        self.assertTrue(pc.OPEN_LUT[truth[iy, ix]].all())
        dist = ndi.distance_transform_edt(truth != pc.BLOCKED) * g.cell     # cell centre to impassable cell centre
        self.assertGreater(dist[iy, ix].min() - g.cell * math.sqrt(.5), pc.boundary_clearance(CFG, GEOM))

    def test_class_codes_and_grid(self):
        for n, (truth, info) in WORLDS.items():
            with self.subTest(n):
                g = pc.PlanningGrid(info['bounds'])
                self.assertEqual(truth.dtype, np.uint8)
                self.assertTrue(set(np.unique(truth).tolist()) <= set(sw.CLASSES))
                self.assertEqual((pc.RICE, pc.ROAD, pc.HARVESTED, pc.BLOCKED, pc.NEVER), (0, 1, 2, 3, 255))
                self.assertEqual(truth.shape, g.shape)
                self.assertEqual(info['k0'], g.k0.tolist())
                self.assertEqual(info['cell'], g.cell)
                self.assertAlmostEqual(info['mission_rice_m2'], float((truth == pc.RICE).sum() * g.cell ** 2))
                self.assertGreater(info['mission_rice_m2'], 500.)
                # crop, ridges and road at least 15 m inside the bounds (the camera sees 30 m)
                ys, xs = np.nonzero((truth == pc.RICE) | (truth == pc.BLOCKED) | (truth == pc.ROAD))
                margin = min(ys.min(), xs.min(), truth.shape[0] - 1 - ys.max(), truth.shape[1] - 1 - xs.max()) * g.cell
                self.assertGreater(margin, 15.)

    def test_world_files_match_run_closed_loop(self):
        truth, info = WORLDS['a_rect_road']
        with tempfile.TemporaryDirectory() as d:
            sw.write_world(d, truth, info)
            z = np.load(Path(d) / 'world.npz')
            back = json.loads((Path(d) / 'world.json').read_text())
        self.assertTrue(np.array_equal(z['truth'], truth))
        for k in ('bounds', 'cell', 'k0', 'start_pose', 'mission_rice_m2'):
            self.assertIn(k, back)
        self.assertEqual(pc.PlanningGrid(back['bounds']).shape, z['truth'].shape)    # run_closed_loop asserts this

    def test_loop_preprocessing_is_identity(self):
        """run_closed_loop fills unobserved holes and drops impassable specks < 1 m^2: synthetic worlds (also with
        noise) have neither, so the loop runs exactly the generated truth."""
        worlds = dict(WORLDS, noisy=sw.build('a_rect_road', jagged=True, specks=8, mislabel=6, seed=3, cfg=CFG, vehicle=VEHICLE))
        for n, (truth, info) in worlds.items():
            with self.subTest(n):
                seen = truth != pc.NEVER
                self.assertFalse((ndi.binary_fill_holes(seen) & ~seen).any())
                lab, k = ndi.label(truth == pc.BLOCKED, structure=np.ones((3, 3)))
                self.assertGreaterEqual(float(np.bincount(lab.ravel())[1:].min() * info['cell'] ** 2), 1.)

    def test_start_pose_on_observed_ground(self):
        for n, (truth, info) in WORLDS.items():
            with self.subTest(n):
                self.assert_start_ok(truth, info)
                self.assertEqual(info['start_cleared_m2'], 0.)

    def test_start_at_crop_edge_on_mission_side(self):
        side = CFG['mission']['crop_side']
        off = GEOM.edge_offset(side, CFG['planning']['overlap_m'])
        for n, (truth, info) in WORLDS.items():
            with self.subTest(n):
                x, y, yaw = info['start_pose']
                c, d = np.array([x, y]), np.array([math.cos(yaw), math.sin(yaw)])
                nl = np.array([-d[1], d[0]])
                front = c + d * GEOM.header_front
                self.assertNotEqual(class_at(truth, info, front + d * .1), pc.RICE)   # header 0.3 m short of the crop
                self.assertEqual(class_at(truth, info, front + d * .6), pc.RICE)
                edge = front + d * 2. - nl * off                                       # crop boundary 1.7 m into the lane
                self.assertEqual(class_at(truth, info, edge + nl * side * .5), pc.RICE)
                self.assertNotEqual(class_at(truth, info, edge - nl * side * .5), pc.RICE)

    def test_ridges_enclose_plots(self):
        """Ground that is neither ridge nor road and reaches the map border never reaches the crop: the plots are
        closed by ridges, entered only over the start ramp."""
        for n, (truth, info) in WORLDS.items():
            with self.subTest(n):
                lab, _ = ndi.label((truth != pc.BLOCKED) & (truth != pc.ROAD))
                border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
                self.assertFalse(np.isin(np.unique(lab[truth == pc.RICE]), border).any())

    def test_ridge_band_and_gap(self):
        for n, east_gap in (('a_rect_road', 3.), ('d_narrow_headland', 1.)):
            with self.subTest(n):
                truth, info = WORLDS[n]
                X, Y = centres(info, truth.shape)
                c = info['cell']
                row = truth[int(np.argmin(abs(Y[:, 0] - 12.)))]
                xs = X[0]
                crop_end = xs[row == pc.RICE].max() + c / 2
                ridge = xs[(row == pc.BLOCKED) & (xs > crop_end)]
                self.assertAlmostEqual(crop_end, 40., delta=c)
                self.assertAlmostEqual(ridge.min() - c / 2 - crop_end, east_gap, delta=c)
                width = ridge.max() - ridge.min() + c
                self.assertAlmostEqual(width, info['params']['ridge_m'], delta=c)
                self.assertTrue(.5 <= info['params']['ridge_m'] <= 1.)

    def test_two_plots_connected_only_through_gap(self):
        truth, info = WORLDS['c_two_plots']
        a, b = np.mean(info['plots'][0], 0), np.mean(info['plots'][1], 0)
        g = pc.PlanningGrid(info['bounds'])
        (ia, ib), (ja, jb), _ = g.index(np.array([a[0], b[0]]), np.array([a[1], b[1]]))

        def joined(t):
            lab, _ = ndi.label(t != pc.BLOCKED)
            return lab[ja, ia] == lab[jb, ib]
        self.assertTrue(joined(truth))
        closed = truth.copy()
        X, Y = centres(info, truth.shape)
        closed[sw.inside(info['openings'][0], X, Y)] = pc.BLOCKED
        self.assertFalse(joined(closed))

    def test_obstacle_inside_crop(self):
        truth, info = WORLDS['e_obstacle']
        lab, n = ndi.label(truth == pc.BLOCKED, structure=np.ones((3, 3)))
        sizes = np.bincount(lab.ravel()) * info['cell'] ** 2
        small = [k for k in range(1, n + 1) if sizes[k] < 10.]
        self.assertEqual(len(small), 1)
        obstacle = lab == small[0]
        self.assertAlmostEqual(float(sizes[small[0]]), 4., delta=.5)
        ring = ndi.binary_dilation(obstacle) & ~obstacle
        self.assertTrue((truth[ring] == pc.RICE).all())

    def test_noise_switches(self):
        clean = WORLDS['a_rect_road'][0] == pc.RICE
        jag = sw.build('a_rect_road', jagged=True, seed=3, cfg=CFG, vehicle=VEHICLE)[0] == pc.RICE
        c = WORLDS['a_rect_road'][1]['cell']
        self.assertFalse(np.array_equal(clean, jag))
        self.assertLessEqual(float((ndi.distance_transform_edt(~clean) * c)[jag].max()), .5 + c)   # grows <= 0.5 m
        self.assertLessEqual(float((ndi.distance_transform_edt(clean) * c)[clean & ~jag].max()), .5 + c)
        noisy, info = sw.build('a_rect_road', jagged=True, specks=6, mislabel=6, seed=3, cfg=CFG, vehicle=VEHICLE)
        again, _ = sw.build('a_rect_road', jagged=True, specks=6, mislabel=6, seed=3, cfg=CFG, vehicle=VEHICLE)
        self.assertTrue(np.array_equal(noisy, again))                                          # seeded
        self.assertEqual(len(info['noise']['specks']), 6)
        self.assertEqual([p['kind'] for p in info['noise']['mislabel']], ['crop_as_harvested', 'bare_as_crop'] * 3)
        self.assert_start_ok(noisy, info)


if __name__ == '__main__':
    unittest.main()
