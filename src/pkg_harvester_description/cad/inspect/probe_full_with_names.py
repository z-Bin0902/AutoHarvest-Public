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
Probe v2: use STEPCAFControl_Reader to load with product-structure labels.

Walks the full assembly tree, prints part names + bboxes.
"""
import sys
import time

import psutil

STEP_PATH = r"E:\SW\轮式机模型\轮式机模型\轮式机整机装配-副本.STEP"


def mem_mb():
    return psutil.Process().memory_info().rss / 1024 / 1024


print(f"[t=0] start; RSS={mem_mb():.0f} MB", flush=True)
t0 = time.time()

from OCP.STEPCAFControl import STEPCAFControl_Reader  # noqa: E402
from OCP.IFSelect import IFSelect_RetDone  # noqa: E402
from OCP.TDocStd import TDocStd_Document  # noqa: E402
from OCP.TCollection import TCollection_ExtendedString  # noqa: E402
from OCP.XCAFDoc import XCAFDoc_DocumentTool  # noqa: E402
from OCP.TDF import TDF_LabelSequence, TDF_Label  # noqa: E402
from OCP.TDataStd import TDataStd_Name  # noqa: E402
from OCP.Bnd import Bnd_Box  # noqa: E402
from OCP.BRepBndLib import BRepBndLib  # noqa: E402

print(f"[t={time.time()-t0:.1f}s] imports done; RSS={mem_mb():.0f} MB", flush=True)

doc = TDocStd_Document(TCollection_ExtendedString("doc"))
reader = STEPCAFControl_Reader()
reader.SetNameMode(True)
reader.SetLayerMode(False)
reader.SetColorMode(False)

print(f"[t={time.time()-t0:.1f}s] reader ready; RSS={mem_mb():.0f} MB", flush=True)
status = reader.ReadFile(STEP_PATH)
print(f"[t={time.time()-t0:.1f}s] ReadFile status={status}; RSS={mem_mb():.0f} MB", flush=True)
if status != IFSelect_RetDone:
    sys.exit(1)

ok = reader.Transfer(doc)
print(f"[t={time.time()-t0:.1f}s] Transfer ok={ok}; RSS={mem_mb():.0f} MB", flush=True)

shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())


def label_name(label):
    """Get name from a TDF label, or empty string."""
    try:
        attr = TDataStd_Name()
        if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
            return attr.Get().ToExtString()
    except Exception:
        pass
    return ""


# Get all top-level free shapes (root assemblies/parts)
free_labels = TDF_LabelSequence()
shape_tool.GetFreeShapes(free_labels)
print(f"[t={time.time()-t0:.1f}s] {free_labels.Length()} free shape labels", flush=True)


def bbox_safe(shape, max_extent=30000.0):
    """Return a validated bounding-box tuple, or None for a bad box."""
    try:
        bb = Bnd_Box()
        BRepBndLib.Add_s(shape, bb, False)
        if bb.IsVoid():
            return None
        x0, y0, z0, x1, y1, z1 = bb.Get()
        # Sanity check
        if any(abs(v) > max_extent for v in (x0, y0, z0, x1, y1, z1)):
            return None
        return (x0, y0, z0, x1, y1, z1)
    except Exception:
        return None


def walk(label, depth=0, max_depth=4, parent_loc=None, lines=None):
    """Recursively walk the assembly tree."""
    if lines is None:
        lines = []
    name = label_name(label) or "(unnamed)"
    is_assembly = shape_tool.IsAssembly_s(label)
    is_reference = shape_tool.IsReference_s(label)
    is_simple = shape_tool.IsSimpleShape_s(label)

    # Get shape (in world-frame; ShapeTool handles transforms)
    try:
        shape = shape_tool.GetShape_s(label)
    except Exception:
        shape = None

    bb = bbox_safe(shape) if shape is not None else None
    if bb:
        x0, y0, z0, x1, y1, z1 = bb
        sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
        bb_str = (
            f"X[{x0:8.1f},{x1:8.1f}] Y[{y0:8.1f},{y1:8.1f}] "
            f"Z[{z0:8.1f},{z1:8.1f}] size=({sx:7.1f},{sy:7.1f},{sz:7.1f})"
        )
    else:
        bb_str = "(bad bbox)"
    flags = f"A={int(is_assembly)} R={int(is_reference)} S={int(is_simple)}"
    indent = "  " * depth
    lines.append(f"{indent}[{depth}] {flags} {bb_str}  {name}")

    if depth >= max_depth:
        return lines

    # Walk children
    children = TDF_LabelSequence()
    if is_assembly:
        shape_tool.GetComponents_s(label, children)
    elif is_reference:
        # Reference points to a master label
        master = TDF_Label()
        if shape_tool.GetReferredShape_s(label, master):
            walk(master, depth + 1, max_depth, lines=lines)
        return lines

    for i in range(1, children.Length() + 1):
        walk(children.Value(i), depth + 1, max_depth, lines=lines)

    return lines


print(f"\n[t={time.time()-t0:.1f}s] Walking assembly tree (depth<=4):", flush=True)
all_lines = []
for i in range(1, free_labels.Length() + 1):
    lbl = free_labels.Value(i)
    walk(lbl, depth=0, max_depth=4, lines=all_lines)

print(f"  collected {len(all_lines)} entries", flush=True)
with open(r"E:\SW\harvester_model\cad\inspect\assembly_tree.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(all_lines))
print("  wrote to assembly_tree.txt", flush=True)

# Print top 60 lines to stdout for immediate visibility
print("\n--- first 60 entries ---", flush=True)
for line in all_lines[:60]:
    print(line, flush=True)
print(f"\n[t={time.time()-t0:.1f}s] done; RSS={mem_mb():.0f} MB", flush=True)
