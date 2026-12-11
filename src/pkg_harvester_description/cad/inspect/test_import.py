# Copyright 2026 zbin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Test whether build123d can import the SolidWorks chassis STEP file."""
import time

import psutil


def rss():
    return psutil.Process().memory_info().rss / 1024 / 1024


print(f"[t=0] start; RSS={rss():.0f} MB", flush=True)
t0 = time.time()

from build123d import import_step  # noqa: E402
print(f"[t={time.time()-t0:.1f}s] imports done; RSS={rss():.0f} MB", flush=True)

paths = [
    r"E:/SW/轮式机模型/exports_for_urdf/底盘机架焊合.STEP",
    r"E:/SW/轮式机模型/exports_for_urdf/轮式机驾驶室装配1.STEP",
]
for p in paths:
    t1 = time.time()
    print(f"\nLoading {p} ...", flush=True)
    shape = import_step(p)
    print(f"  loaded in {time.time()-t1:.1f}s, RSS={rss():.0f} MB", flush=True)
    print(f"  type: {type(shape).__name__}", flush=True)
    bb = shape.bounding_box()
    print(f"  bbox.min: ({bb.min.X:.1f}, {bb.min.Y:.1f}, {bb.min.Z:.1f})", flush=True)
    print(f"  bbox.max: ({bb.max.X:.1f}, {bb.max.Y:.1f}, {bb.max.Z:.1f})", flush=True)
    print(f"  size:     ({bb.size.X:.1f}, {bb.size.Y:.1f}, {bb.size.Z:.1f})", flush=True)
    if hasattr(shape, 'children'):
        print(f"  children: {len(list(shape.children))}", flush=True)

print(f"\n[t={time.time()-t0:.1f}s] done; RSS={rss():.0f} MB", flush=True)
