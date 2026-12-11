"""Micro-benchmark of HardBoundary construction and planner step on a synthetic field (Jetson CPU)."""
import time
import numpy as np
import planning_core as pc
from test_planning_core import CFG, VG, field
geom = pc.Geometry(VG)
g = field(lambda X, Y: (Y > -1.0) & (Y < 40) & (X < 80), bounds=(-120, -120, 120, 120))
rng = np.random.default_rng(0)
g.cls[rng.random(g.shape) < .01] = pc.BLOCKED
g.refresh()
for name, fn in [('effective 480^2', lambda: g.effective(*np.mgrid[100:580, 100:580])),
                 ('HardBoundary', lambda: pc.HardBoundary(g, 0., 0., 60., .2))]:
    t0 = time.perf_counter(); [fn() for _ in range(10)]; print(name, round((time.perf_counter() - t0) * 100, 2), 'ms')
pl = pc.Planner(CFG, geom)
ts = []
for i in range(40):
    g.version += 1
    t0 = time.perf_counter(); pl.step(i * .1, g, (i * .08, 0., 0.), True, '', True, ''); ts.append((time.perf_counter() - t0) * 1e3)
print('step ms p50/max', round(float(np.median(ts)), 1), round(max(ts), 1), pl.state)
