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
Finalize SW2URDF raw export → production-quality harvester URDF.

Input:   E:/SW/sw2urdf02/  (SW2URDF raw output)
Output:  Z:/ws_AutoHar_v2.0/src/pkg_harvester_description/  (ROS-style package layout)

Cleanups applied:
  1. Strip trailing whitespace from link/joint/mesh-filename strings
  2. Flip header_lift_joint axis: (0,1,0) -> (0,-1,0)  [positive = lift up]
  3. Adjust header_lift_joint limits to [-0.087, 0.524] rad (-5°..30°)
  4. Remove invalid <limit> from fixed joints
  5. Reparent cabin/tank/header from base_link -> chassis_frame
  6. Drop header_body placeholder (7KB stub, no real geometry)
  7. Strip visual/collision from virtual base_link (keep tiny inertial)
  8. Replace mesh <collision> with primitives (cylinder for wheels, box from bbox for body parts)
  9. Rewrite mesh paths to package://harvester/meshes/visual/<name>.STL
 10. Copy STL files to pkg_harvester_description/meshes/visual/ (renaming tank_body  -> tank_body)
 11. Write package.xml + CMakeLists.txt for ROS2 (ament_cmake)
"""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import trimesh

# ============================================================================
# Configuration
# ============================================================================
SRC_URDF = Path(r"E:/SW/sw2urdf02/urdf/sw2urdf02.urdf")
SRC_MESHES_DIR = Path(r"E:/SW/sw2urdf02/meshes")
OUT_PKG = Path(r"Z:/ws_AutoHar_v2.0/src/pkg_harvester_description")
OUT_URDF = OUT_PKG / "urdf" / "harvester.urdf"
OUT_VISUAL_DIR = OUT_PKG / "meshes" / "visual"

# Must match the project folder; cad-explorer resolves package:// by folder name.
PACKAGE_NAME = "pkg_harvester_description"

LINKS_TO_DROP = ["header_body"]
REPARENT_TO_CHASSIS = ["cabin_body", "tank_body", "header_feeder_house"]
VIRTUAL_LINKS = {"base_link"}

# Wheels get cylinder collision (matches their physical shape).
# Cylinder default axis = Z; we rotate 90° about X (rpy = pi/2 0 0) so axis = Y.
WHEEL_COLLISIONS = {
    "drive_wheel_fl": dict(radius=0.547, length=0.485),
    "drive_wheel_fr": dict(radius=0.547, length=0.485),
    "steer_wheel_rl": dict(radius=0.317, length=0.255),
    "steer_wheel_rr": dict(radius=0.317, length=0.255),
}

# Mapping link name -> STL filename in SRC_MESHES_DIR (handle trailing-space case).
STL_OVERRIDES = {
    "tank_body": "tank_body .STL",  # source has trailing space; we rename on copy
}


# ============================================================================
# Helpers
# ============================================================================
def stl_bbox(stl_path: Path) -> tuple[list[float], list[float]]:
    """Return (center_xyz, size_xyz) in meters from an STL file."""
    m = trimesh.load(str(stl_path), force="mesh")
    if m.is_empty:
        return [0.0, 0.0, 0.0], [0.01, 0.01, 0.01]
    lo, hi = m.bounds[0], m.bounds[1]
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    size = [(hi[i] - lo[i]) for i in range(3)]
    return center, size


def src_stl_for_link(link_name: str) -> Path | None:
    """Locate the SW2URDF-exported STL for a given link."""
    fname = STL_OVERRIDES.get(link_name, f"{link_name}.STL")
    p = SRC_MESHES_DIR / fname
    return p if p.exists() else None


def set_element(
    parent: ET.Element,
    tag: str,
    attrib: dict[str, str],
    index: int | None = None,
) -> ET.Element:
    """Create or replace a child element with given tag + attrs at a specific position."""
    existing = parent.find(tag)
    if existing is not None:
        parent.remove(existing)
    elem = ET.Element(tag, attrib)
    if index is None:
        parent.append(elem)
    else:
        parent.insert(index, elem)
    return elem


# ============================================================================
# Main
# ============================================================================
def main() -> None:
    # ---- Step 0: read & sanitize ----
    raw = SRC_URDF.read_text(encoding="utf-8")
    raw = raw.replace('name="tank_body "', 'name="tank_body"')
    raw = raw.replace('link="tank_body "', 'link="tank_body"')
    raw = raw.replace("tank_body .STL", "tank_body.STL")

    root = ET.fromstring(raw)
    root.set("name", PACKAGE_NAME)

    # ---- Step 1: drop placeholder links + their joints ----
    dropped_links: list[str] = []
    dropped_joints: list[str] = []
    for joint in list(root.findall("joint")):
        child = joint.find("child")
        if child is not None and child.get("link") in LINKS_TO_DROP:
            root.remove(joint)
            dropped_joints.append(joint.get("name"))
    for link in list(root.findall("link")):
        if link.get("name") in LINKS_TO_DROP:
            root.remove(link)
            dropped_links.append(link.get("name"))
    print(f"[1] Dropped links={dropped_links} joints={dropped_joints}")

    # ---- Step 2: reparent cabin/tank/header to chassis_frame ----
    reparented: list[str] = []
    for joint in root.findall("joint"):
        child = joint.find("child")
        parent = joint.find("parent")
        if child is not None and parent is not None \
           and child.get("link") in REPARENT_TO_CHASSIS \
           and parent.get("link") == "base_link":
            parent.set("link", "chassis_frame")
            reparented.append(child.get("link"))
    print(f"[2] Reparented to chassis_frame: {reparented}")

    # ---- Step 3: fix header_lift_joint ----
    for joint in root.findall("joint"):
        if joint.get("name") == "header_lift_joint":
            axis = joint.find("axis")
            if axis is not None:
                axis.set("xyz", "0 -1 0")
            limit = joint.find("limit")
            if limit is not None:
                limit.set("lower", "-0.087")
                limit.set("upper", "0.524")
                limit.set("effort", "5000")
                limit.set("velocity", "0.5")
            print("[3] Fixed header_lift_joint axis=(0,-1,0), limits=[-0.087, 0.524]")

    # ---- Step 4: strip <limit> from fixed joints ----
    stripped: list[str] = []
    for joint in root.findall("joint"):
        if joint.get("type") == "fixed":
            limit = joint.find("limit")
            if limit is not None:
                joint.remove(limit)
                stripped.append(joint.get("name"))
    print(f"[4] Stripped <limit> from fixed joints: {stripped}")

    # ---- Step 5: clean virtual base_link ----
    for link in root.findall("link"):
        if link.get("name") in VIRTUAL_LINKS:
            for tag in ("visual", "collision", "inertial"):
                for elem in list(link.findall(tag)):
                    link.remove(elem)
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(inertial, "mass", value="0.001")
            ET.SubElement(inertial, "inertia",
                          ixx="1e-6", ixy="0", ixz="0",
                          iyy="1e-6", iyz="0", izz="1e-6")
            print(f"[5] Cleaned virtual link {link.get('name')}")

    # ---- Step 6: copy STL files (do this before computing bboxes for collision) ----
    OUT_VISUAL_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for stl in SRC_MESHES_DIR.glob("*.STL"):
        if stl.name.replace(" .STL", ".STL").replace(".STL", "") in LINKS_TO_DROP:
            continue
        new_name = stl.name.replace(" .STL", ".STL")  # normalize trailing space
        dst = OUT_VISUAL_DIR / new_name
        shutil.copy2(stl, dst)
        copied += 1
    print(f"[6] Copied {copied} STL files to {OUT_VISUAL_DIR}")

    # ---- Step 7: update mesh paths + replace collision with primitives ----
    for link in root.findall("link"):
        link_name = link.get("name")
        if link_name in VIRTUAL_LINKS:
            continue

        # Visual mesh path
        visual = link.find("visual")
        if visual is not None:
            mesh = visual.find(".//mesh")
            if mesh is not None:
                stl_basename = Path(mesh.get("filename", "")).name.replace(" .STL", ".STL")
                mesh.set("filename", f"package://{PACKAGE_NAME}/meshes/visual/{stl_basename}")

        # Collision: rebuild as primitive
        collision = link.find("collision")
        if collision is None:
            continue

        # Clear old collision children
        for child in list(collision):
            collision.remove(child)

        if link_name in WHEEL_COLLISIONS:
            # Cylinder, axis along Y (rotate 90° about X)
            p = WHEEL_COLLISIONS[link_name]
            ET.SubElement(collision, "origin", xyz="0 0 0", rpy="1.5708 0 0")
            geom = ET.SubElement(collision, "geometry")
            ET.SubElement(geom, "cylinder",
                          radius=f"{p['radius']:.4f}",
                          length=f"{p['length']:.4f}")
            print(f"[7] {link_name}: cylinder collision r={p['radius']}, h={p['length']}")
        else:
            # Box collision from STL bbox
            stl = src_stl_for_link(link_name)
            if stl is None:
                print(f"[7] WARN: STL not found for {link_name}, skipping collision")
                continue
            try:
                center, size = stl_bbox(stl)
                ET.SubElement(collision, "origin",
                              xyz=f"{center[0]:.4f} {center[1]:.4f} {center[2]:.4f}",
                              rpy="0 0 0")
                geom = ET.SubElement(collision, "geometry")
                ET.SubElement(geom, "box",
                              size=f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}")
                print(f"[7] {link_name}: box collision "
                      f"size=({size[0]:.2f}, {size[1]:.2f}, {size[2]:.2f}) "
                      f"center=({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})")
            except Exception as e:
                print(f"[7] WARN: bbox failed for {link_name}: {e}")

    # ---- Step 8: write URDF ----
    OUT_URDF.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ", level=0)
    tree.write(OUT_URDF, encoding="utf-8", xml_declaration=True)
    print(f"[8] Wrote URDF -> {OUT_URDF}")

    # ---- Step 9: write package.xml + CMakeLists.txt ----
    (OUT_PKG / "package.xml").write_text(
        f"""<?xml version="1.0"?>
<package format="3">
  <name>{PACKAGE_NAME}</name>
  <version>0.1.0</version>
  <description>
    Combine harvester URDF for ROS2 simulation.
  </description>
  <maintainer email="zbin@example.com">zbin</maintainer>
  <license>MIT</license>
  <buildtool_depend>ament_cmake</buildtool_depend>
  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
""", encoding="utf-8")
    (OUT_PKG / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.8)
project({PACKAGE_NAME})
find_package(ament_cmake REQUIRED)
install(DIRECTORY urdf meshes DESTINATION share/${{PROJECT_NAME}})
ament_package()
""", encoding="utf-8")
    print(f"[9] Wrote package.xml + CMakeLists.txt -> {OUT_PKG}")

    print("\nDone.")


if __name__ == "__main__":
    main()
