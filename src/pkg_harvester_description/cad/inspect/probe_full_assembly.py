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

"""
Minimal STEP loader for the 1.1 GB full assembly.

Goal: get overall bbox + top-level children bboxes without mesh tessellation.
"""
import sys
import time

import psutil

STEP_PATH = r"E:\SW\轮式机模型\轮式机模型\轮式机整机装配-副本.STEP"


def mem_mb():
    return psutil.Process().memory_info().rss / 1024 / 1024


print(f"[t=0] start; RSS={mem_mb():.0f} MB", flush=True)
t0 = time.time()

# Use OCP directly for the lightest load
from OCP.STEPControl import STEPControl_Reader  # noqa: E402
from OCP.IFSelect import IFSelect_RetDone  # noqa: E402
from OCP.Bnd import Bnd_Box  # noqa: E402
from OCP.BRepBndLib import BRepBndLib  # noqa: E402

print(f"[t={time.time()-t0:.1f}s] imports done; RSS={mem_mb():.0f} MB", flush=True)

reader = STEPControl_Reader()
print(f"[t={time.time()-t0:.1f}s] reader created; RSS={mem_mb():.0f} MB", flush=True)

status = reader.ReadFile(STEP_PATH)
print(f"[t={time.time()-t0:.1f}s] ReadFile status={status}; RSS={mem_mb():.0f} MB", flush=True)
if status != IFSelect_RetDone:
    print("FAILED to read STEP file", flush=True)
    sys.exit(1)

n_roots = reader.NbRootsForTransfer()
print(
    f"[t={time.time()-t0:.1f}s] {n_roots} root(s); "
    f"transferring...; RSS={mem_mb():.0f} MB",
    flush=True,
)

reader.TransferRoots()
print(f"[t={time.time()-t0:.1f}s] transferred; RSS={mem_mb():.0f} MB", flush=True)

shape = reader.OneShape()
print(f"[t={time.time()-t0:.1f}s] OneShape; RSS={mem_mb():.0f} MB", flush=True)

# Overall bbox
bb = Bnd_Box()
BRepBndLib.Add_s(shape, bb, False)
xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
print(f"[t={time.time()-t0:.1f}s] Overall bbox (mm):")
print(f"  X: [{xmin:.1f}, {xmax:.1f}]  size={xmax-xmin:.1f}")
print(f"  Y: [{ymin:.1f}, {ymax:.1f}]  size={ymax-ymin:.1f}")
print(f"  Z: [{zmin:.1f}, {zmax:.1f}]  size={zmax-zmin:.1f}")
print(f"  RSS={mem_mb():.0f} MB", flush=True)

# Enumerate top-level children (compounds / solids)
# In SW assembly STEP, the top is usually a compound of sub-compounds (one per subassembly)
print(f"\n[t={time.time()-t0:.1f}s] Enumerating sub-shapes:")


def enumerate_compound(comp, depth=0, max_depth=2, max_items=50):
    """Report bounding boxes while walking a compound tree."""
    from OCP.TopoDS import TopoDS_Iterator
    it = TopoDS_Iterator(comp)
    items = []
    n = 0
    while it.More() and n < max_items:
        sub = it.Value()
        sub_type = sub.ShapeType()
        type_names = {
            0: "COMPOUND",
            1: "COMPSOLID",
            2: "SOLID",
            3: "SHELL",
            4: "FACE",
            5: "WIRE",
            6: "EDGE",
            7: "VERTEX",
        }
        type_name = type_names.get(sub_type, str(sub_type))
        # Compute bbox
        bb_sub = Bnd_Box()
        BRepBndLib.Add_s(sub, bb_sub, False)
        if not bb_sub.IsVoid():
            x0, y0, z0, x1, y1, z1 = bb_sub.Get()
            items.append({
                'depth': depth,
                'type': type_name,
                'bbox': (x0, y0, z0, x1, y1, z1),
                'size': (x1 - x0, y1 - y0, z1 - z0),
                'shape': sub,
            })
        it.Next()
        n += 1
    return items


items = enumerate_compound(shape, depth=0)
print(f"  found {len(items)} top-level sub-shapes")
for i, item in enumerate(items[:30]):
    x0, y0, z0, x1, y1, z1 = item['bbox']
    sx, sy, sz = item['size']
    print(
        f"  [{i:3d}] {item['type']:10s} "
        f"bbox X[{x0:8.1f},{x1:8.1f}] "
        f"Y[{y0:8.1f},{y1:8.1f}] Z[{z0:8.1f},{z1:8.1f}] "
        f"size=({sx:7.1f},{sy:7.1f},{sz:7.1f})"
    )
print(f"\n[t={time.time()-t0:.1f}s] done; RSS={mem_mb():.0f} MB", flush=True)
