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
Combine harvester base assembly v3 — SW geometry + parametric wheels.

Strategy:
  - Use ACTUAL SW STEP geometry for chassis frame and cabin (real welded shapes, real dims).
  - Use parametric build123d for wheels (SW didn't export full tire+wheel).
  - Grain tank: simple box for now (SW STEP not exported by user).
  - Lift pivot: red horizontal cylinder indicator at the hinge axis.

Frame transform notes:
  SW master frame:   X = longitudinal (-X = forward), Y = vertical (up), Z = lateral.
  URDF base_link:    X = forward, Y = left, Z = up; origin = ground × wheelbase midpoint.
  Chassis sub-asm preserves SW master coords → apply a composite rotation+translation.
  Cabin sub-asm has its own origin (offset to a corner) → recenter via its bbox.

Limitation: STEP/B-rep does NOT support bitmap textures. Per-shape color is exported to
the GLB sidecar; that's all the "texture" we have. Surface detail (panel lines, tread
grooves, window glass) would need additional geometry features.
"""
from build123d import (
    Box, Cylinder, Compound, Color, Axis, Location, Vector,
    import_step,
)

# === SW STEP source paths ===
SW_CHASSIS = r"E:/SW/轮式机模型/exports_for_urdf/底盘机架焊合.STEP"
SW_CABIN = r"E:/SW/轮式机模型/exports_for_urdf/轮式机驾驶室装配1.STEP"

# === Wheels (parametric) ===
DRIVE_OD = 1167.0   # [SW-MEASURED]
DRIVE_WIDTH = 496.0    # [SW-MEASURED]
DRIVE_RIM_OD = 700.0
DRIVE_RIM_THK = 30.0

STEER_OD = 900.0    # [SW-EST]
STEER_WIDTH = 261.0    # [SW-MEASURED]
STEER_RIM_OD = 550.0
STEER_RIM_THK = 25.0

WHEELBASE = 2937.0   # [SW-MEASURED]
TRACK_FRONT = 1970.0   # [SW-MEASURED]
TRACK_REAR = 1599.0   # [SW-MEASURED]

# === Grain tank (parametric box, SW not exported) ===
TANK_L = 2418.0
TANK_W = 2222.0
TANK_H = 2500.0
TANK_X_CENTER = -700.0

# === Chassis frame "deck" height (top of chassis frame in URDF Z) ===
# Derived from drive wheel radius + 50 mm clearance + 500 mm frame box.
# For SW chassis import this is an approximate reference; SW geometry has its own bounds.
FRAME_TOP_Z = DRIVE_OD / 2 + 50.0 + 500.0   # 1133.5

# === Cabin placement (after recentering its bbox) ===
CABIN_X_CENTER = 800.0
CABIN_Y_CENTER = 0.0
# cabin bbox-center Z is set to FRAME_TOP_Z + half_cabin_height (computed at runtime)

# === Lift pivot indicator ===
PIVOT_X = 500.0
PIVOT_Y = 0.0
PIVOT_Z = FRAME_TOP_Z + 50.0
PIVOT_DIAMETER = 100.0
PIVOT_LENGTH = 320.0


# === SW master frame → URDF base_link transform ===
# Rotation matrix M = [[-1,0,0],[0,0,1],[0,1,0]]  (axis (0,1,1), angle 180°).
# Translation: SW(-1326.75, -595, 987) → URDF(0, 0, 0).
# Verification: SW front-axle (-2795,-595,987) → URDF (+1468.25, 0, 0). ✓
#               SW rear-axle  (+141.5,-595,987) → URDF (-1468.25, 0, 0). ✓
SW_TO_URDF = Location((-1326.75, -987, +595), (0, 1, 1), 180)


# === parametric wheel ===
def make_wheel(od, width, rim_od, rim_thk, name, tire_color=(0.10, 0.10, 0.12)):
    tire = Cylinder(radius=od / 2, height=width).rotate(Axis.X, 90)
    tire.label = f"{name}_tire"
    tire.color = Color(*tire_color)
    rim = Cylinder(radius=rim_od / 2, height=rim_thk).rotate(Axis.X, 90)
    rim.label = f"{name}_rim"
    rim.color = Color(0.72, 0.74, 0.76)
    return Compound(children=[tire, rim], label=name)


def gen_step():
    children = []

    # --- SW chassis (real geometry) ---
    chassis = import_step(SW_CHASSIS)
    chassis = chassis.locate(SW_TO_URDF)
    chassis.label = "chassis"
    chassis.color = Color(0.40, 0.42, 0.45)
    children.append(chassis)

    # --- SW cabin (real geometry, recentered) ---
    cabin = import_step(SW_CABIN)
    bb = cabin.bounding_box()
    bbox_center = Vector(
        (bb.min.X + bb.max.X) / 2,
        (bb.min.Y + bb.max.Y) / 2,
        (bb.min.Z + bb.max.Z) / 2,
    )
    cabin_height_local = bb.max.Z - bb.min.Z  # assume local Z = up
    target = Vector(CABIN_X_CENTER, CABIN_Y_CENTER, FRAME_TOP_Z + cabin_height_local / 2)
    cabin = cabin.translate(target - bbox_center)
    cabin.label = "cabin"
    cabin.color = Color(0.75, 0.78, 0.82)
    children.append(cabin)

    # --- Grain tank (parametric box) ---
    tank = Box(TANK_L, TANK_W, TANK_H)
    tank.label = "grain_tank"
    tank.color = Color(0.92, 0.65, 0.18)
    tank.position = (TANK_X_CENTER, 0.0, FRAME_TOP_Z + TANK_H / 2)
    children.append(tank)

    # --- Lift pivot indicator (axis along Y) ---
    pin = Cylinder(radius=PIVOT_DIAMETER / 2, height=PIVOT_LENGTH).rotate(Axis.X, 90)
    pin.label = "lift_pivot_pin"
    pin.color = Color(0.88, 0.22, 0.22)
    pin.position = (PIVOT_X, PIVOT_Y, PIVOT_Z)
    children.append(pin)

    # --- Wheels ---
    half_wb = WHEELBASE / 2
    half_tf = TRACK_FRONT / 2
    half_tr = TRACK_REAR / 2

    fl = make_wheel(DRIVE_OD, DRIVE_WIDTH, DRIVE_RIM_OD, DRIVE_RIM_THK, "drive_wheel_fl")
    fl = fl.translate((+half_wb, +half_tf, DRIVE_OD / 2))
    children.append(fl)

    fr = make_wheel(DRIVE_OD, DRIVE_WIDTH, DRIVE_RIM_OD, DRIVE_RIM_THK, "drive_wheel_fr")
    fr = fr.translate((+half_wb, -half_tf, DRIVE_OD / 2))
    children.append(fr)

    rl = make_wheel(STEER_OD, STEER_WIDTH, STEER_RIM_OD, STEER_RIM_THK, "steer_wheel_rl")
    rl = rl.translate((-half_wb, +half_tr, STEER_OD / 2))
    children.append(rl)

    rr = make_wheel(STEER_OD, STEER_WIDTH, STEER_RIM_OD, STEER_RIM_THK, "steer_wheel_rr")
    rr = rr.translate((-half_wb, -half_tr, STEER_OD / 2))
    children.append(rr)

    return Compound(children=children, label="harvester_base_v3")
