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
Combine harvester chassis: main frame + 4 upper posts (cabin / tank support).

Coordinate system: ROS/URDF — +X forward, +Y left, +Z up.
Origin: chassis frame geometric center (assembly will translate to mount height).
Units: millimeters.

Shape detail level: low. Frame is a single box (no I-beam profile or hollow tube),
posts are simple square sections. Goal is recognizable silhouette, not manufacturing detail.
"""
from build123d import Box, Compound, Color

# --- Frame ---
FRAME_LENGTH = 4080.0
FRAME_WIDTH = 1500.0
FRAME_HEIGHT = 500.0

# --- Posts (4 vertical members above frame, for cabin/tank support) ---
POST_SIZE = 80.0
POST_HEIGHT = 600.0
POST_INSET_X = 100.0   # back from frame end


def gen_step():
    parts = []

    frame = Box(FRAME_LENGTH, FRAME_WIDTH, FRAME_HEIGHT)
    frame.label = "chassis_frame"
    frame.color = Color(0.35, 0.37, 0.40)
    parts.append(frame)

    for i, (sx, sy) in enumerate([(+1, +1), (+1, -1), (-1, +1), (-1, -1)]):
        post = Box(POST_SIZE, POST_SIZE, POST_HEIGHT)
        post.label = f"chassis_post_{i+1}"
        post.color = Color(0.35, 0.37, 0.40)
        post.position = (
            sx * (FRAME_LENGTH / 2 - POST_INSET_X),
            sy * (FRAME_WIDTH / 2 - POST_SIZE / 2),
            FRAME_HEIGHT / 2 + POST_HEIGHT / 2,
        )
        parts.append(post)

    return Compound(children=parts, label="chassis")
