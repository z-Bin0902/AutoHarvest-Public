"""GPU point-cloud view with original point indices and a LiDAR XY grid."""
import ctypes

import cv2
import numpy as np
from OpenGL import GL
from PyQt5 import QtCore, QtGui, QtWidgets


def camera_matrices(azimuth, elevation, distance, target, width, height):
    az, el = np.radians([azimuth, elevation])
    direction = np.array([np.cos(el) * np.cos(az),
                          np.cos(el) * np.sin(az), np.sin(el)])
    forward = -direction
    side = np.cross(forward, [0., 0., 1.])
    side /= np.linalg.norm(side)
    up = np.cross(side, forward)
    eye = np.asarray(target) + distance * direction
    view = np.eye(4)
    view[:3, :3] = [side, up, -forward]
    view[:3, 3] = -view[:3, :3] @ eye
    near, far = max(.01, distance * .001), max(1000., distance * 10.)
    f = 1. / np.tan(np.radians(45.) / 2)
    projection = np.zeros((4, 4))
    projection[0, 0] = f / max(width / max(height, 1), .01)
    projection[1, 1] = f
    projection[2, 2] = (far + near) / (near - far)
    projection[2, 3] = 2 * far * near / (near - far)
    projection[3, 2] = -1
    return projection, view


def screen_points(points, projection, view, width, height):
    homogeneous = np.column_stack((points, np.ones(len(points))))
    clip = homogeneous @ (projection @ view).T
    in_front = clip[:, 3] > 0
    ndc = clip[:, :3] / np.where(in_front, clip[:, 3], 1.)[:, None]
    visible = in_front & np.all(np.abs(ndc) <= 1, axis=1)
    pixels = np.column_stack(((ndc[:, 0] + 1) * width / 2,
                              (1 - ndc[:, 1]) * height / 2))
    return pixels, ndc[:, 2], visible


def color_values(frame, indices, mode, display_rotation=None):
    if mode == "intensity" and "intensity" in frame.fields.dtype.names:
        values = np.asarray(frame.fields["intensity"][indices], dtype=float)
    elif mode == "height":
        rotation = np.eye(3) if display_rotation is None else display_rotation
        values = (frame.xyz[indices] @ rotation.T)[:, 2]
    else:
        values = np.linalg.norm(frame.xyz[indices], axis=1)
    finite = np.isfinite(values)
    low, high = np.percentile(values[finite], [2, 98]) if np.any(finite) else (0., 1.)
    high = max(high, low + 1e-6)
    fraction = np.clip((np.where(finite, values, low) - low) / (high - low), 0, 1)
    hsv = np.zeros((len(values), 1, 3), dtype=np.uint8)
    hsv[:, 0, 0] = np.rint(fraction * 150).astype(np.uint8)
    hsv[:, 0, 1:] = 255
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).reshape(-1, 3) if len(values) else np.empty((0, 3), dtype=np.uint8)
    rgb[~finite] = 160
    return np.ascontiguousarray(rgb), float(low), float(high)


class CloudCanvas(QtWidgets.QOpenGLWidget):
    picked = QtCore.pyqtSignal(int)

    def __init__(self):
        super().__init__()
        surface = QtGui.QSurfaceFormat()
        surface.setVersion(2, 1)
        surface.setProfile(QtGui.QSurfaceFormat.CompatibilityProfile)
        surface.setDepthBufferSize(24)
        self.setFormat(surface)
        self.setMinimumSize(400, 300)
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.indices = np.empty(0, dtype=int)
        self.frame = None
        self.buffers = None
        self.gpu_dirty = True
        self.grid = True
        self.axes = True
        self.grid_extent = 20.
        self.point_size = 2.
        self.azimuth, self.elevation, self.distance = 200., 24., 35.
        self.target = np.zeros(3)
        self.center = np.zeros(3)
        self.rotation = np.eye(3)
        self.display_rotation = np.eye(3)
        self.selected = None
        self.mouse_start = self.mouse_last = None
        self.was_dragged = False
        self.renderer = ""

    def initializeGL(self):
        GL.glClearColor(.13, .135, .145, 1.)
        self.buffers = [int(value) for value in GL.glGenBuffers(2)]
        self.renderer = GL.glGetString(GL.GL_RENDERER).decode(errors="replace")
        self.context().aboutToBeDestroyed.connect(self.cleanup)
        self.gpu_dirty = True

    def cleanup(self):
        if self.buffers is not None:
            self.makeCurrent()
            GL.glDeleteBuffers(2, self.buffers)
            self.buffers = None
            self.doneCurrent()

    def set_cloud(self, frame, indices, colors, display_rotation=None):
        first = self.frame is None
        self.frame = frame
        self.indices = indices
        self.display_rotation = np.eye(3) if display_rotation is None else np.asarray(display_rotation)
        self.points = np.ascontiguousarray(frame.xyz[indices] @ self.display_rotation.T, dtype=np.float32)
        self.colors = np.ascontiguousarray(colors, dtype=np.uint8)
        extent = np.max(np.abs(self.points[:, :2])) if len(indices) else 10.
        self.grid_extent = max(10., np.ceil(extent / 5) * 5)
        self.gpu_dirty = True
        if first:
            self.fit_view(close_up=True)
        self.update()

    def matrices(self):
        return camera_matrices(self.azimuth, self.elevation, self.distance,
                               self.target, self.width(), self.height())

    def fit_view(self, close_up=False):
        if not len(self.points):
            return
        self.target = (self.points.min(axis=0) + self.points.max(axis=0)) / 2
        _, view = self.matrices()
        relative = (self.points - self.target) @ view[:3, :3].T
        tangent = np.tan(np.radians(45.) / 2)
        aspect = max(self.width() / max(self.height(), 1), .01)
        required = np.maximum(np.abs(relative[:, 0]) / (tangent * aspect),
                              np.abs(relative[:, 1]) / tangent) + relative[:, 2]
        self.distance = max(2., float(np.max(required)) * (0.67 if close_up else 1.12))
        self.update()

    def paintGL(self):
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(True)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_POINT_SMOOTH)
        GL.glUseProgram(0)
        projection, view = self.matrices()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixf(np.ascontiguousarray(projection.T, dtype=np.float32))
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadMatrixf(np.ascontiguousarray(view.T, dtype=np.float32))
        if self.grid:
            GL.glDepthMask(False)
            GL.glLineWidth(1.)
            GL.glColor3f(.25, .27, .29)
            step = max(1., np.ceil(self.grid_extent / 60))
            GL.glBegin(GL.GL_LINES)
            for value in np.arange(-self.grid_extent, self.grid_extent + step * .5, step):
                GL.glVertex3f(value, -self.grid_extent, 0)
                GL.glVertex3f(value, self.grid_extent, 0)
                GL.glVertex3f(-self.grid_extent, value, 0)
                GL.glVertex3f(self.grid_extent, value, 0)
            GL.glEnd()
            GL.glDepthMask(True)
        if len(self.points) and self.buffers:
            if self.gpu_dirty:
                for buffer, array in zip(self.buffers, [self.points, self.colors]):
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buffer)
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, array.nbytes, array, GL.GL_STATIC_DRAW)
                self.gpu_dirty = False
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            GL.glEnableClientState(GL.GL_COLOR_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buffers[0])
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, ctypes.c_void_p(0))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buffers[1])
            GL.glColorPointer(3, GL.GL_UNSIGNED_BYTE, 0, ctypes.c_void_p(0))
            GL.glPointSize(self.point_size * self.devicePixelRatioF())
            GL.glDrawArrays(GL.GL_POINTS, 0, len(self.points))
            GL.glDisableClientState(GL.GL_COLOR_ARRAY)
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        if self.axes:
            GL.glLineWidth(2.)
            GL.glBegin(GL.GL_LINES)
            for vector, color in zip(np.eye(3), [(1., .15, .1), (.1, 1., .2), (.2, .45, 1.)]):
                GL.glColor3f(*color)
                GL.glVertex3f(0, 0, 0)
                GL.glVertex3f(*(vector * 2))
            for vector, color in zip(self.rotation, [(1., .4, .3), (.3, 1., .4), (.4, .6, 1.)]):
                GL.glColor3f(*color)
                GL.glVertex3f(*self.center)
                GL.glVertex3f(*(self.center + vector * .6))
            GL.glEnd()
        if self.selected is not None and self.frame is not None:
            point = self.display_rotation @ self.frame.xyz[self.selected]
            if np.all(np.isfinite(point)):
                GL.glDisable(GL.GL_DEPTH_TEST)
                GL.glPointSize(8. * self.devicePixelRatioF())
                GL.glColor3f(1., 1., 1.)
                GL.glBegin(GL.GL_POINTS)
                GL.glVertex3f(*point)
                GL.glEnd()
                GL.glEnable(GL.GL_DEPTH_TEST)

    def pick(self, position):
        if not len(self.points):
            return
        projection, view = self.matrices()
        pixels, depth, visible = screen_points(
            self.points, projection, view, self.width(), self.height())
        distance = np.sum((pixels - [position.x(), position.y()]) ** 2, axis=1)
        nearby = np.flatnonzero(visible & (distance <= max(5., self.point_size)**2))
        if len(nearby):
            # The closest screen center wins; depth resolves coincident centers.
            order = np.lexsort((depth[nearby], distance[nearby]))
            self.picked.emit(int(self.indices[nearby[order[0]]]))

    def mousePressEvent(self, event):
        self.mouse_start = self.mouse_last = event.pos()
        self.was_dragged = False

    def mouseMoveEvent(self, event):
        if self.mouse_last is None:
            return
        delta = event.pos() - self.mouse_last
        self.mouse_last = event.pos()
        self.was_dragged |= (event.pos() - self.mouse_start).manhattanLength() > 3
        if event.buttons() & QtCore.Qt.LeftButton:
            self.azimuth -= delta.x() * .35
            self.elevation = float(np.clip(self.elevation + delta.y() * .35, -85, 85))
        elif event.buttons() & (QtCore.Qt.RightButton | QtCore.Qt.MiddleButton):
            _, view = self.matrices()
            scale = 2 * self.distance * np.tan(np.radians(45.) / 2) / max(self.height(), 1)
            self.target += (-delta.x() * view[0, :3] + delta.y() * view[1, :3]) * scale
        self.update()

    def mouseReleaseEvent(self, event):
        if not self.was_dragged and event.button() == QtCore.Qt.LeftButton:
            self.pick(event.pos())
        self.mouse_start = self.mouse_last = None

    def wheelEvent(self, event):
        factor = .85 if event.angleDelta().y() > 0 else 1 / .85
        self.distance = float(np.clip(self.distance * factor, .1, 5000))
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.fit_view(close_up=True)


class CloudView(QtWidgets.QWidget):
    picked = QtCore.pyqtSignal(int)

    def __init__(self, geometry=None):
        super().__init__()
        self.geometry = geometry
        self.camera_center_lidar = np.zeros(3)
        self.camera_rotation_lidar = np.eye(3)
        self.frame = None
        self.source_indices = np.empty(0, dtype=int)
        self.setStyleSheet(
            "QWidget {background:#212327; color:#e6e9ed;}"
            "QComboBox,QDoubleSpinBox,QPushButton {background:#353940; padding:4px;}"
            "QLabel {padding:3px;}")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        layout.addLayout(bar)
        bar.addWidget(QtWidgets.QLabel("坐标"))
        self.coordinate_frame = QtWidgets.QComboBox()
        self.coordinate_frame.addItem("雷达原始", "lidar")
        if geometry is not None:
            self.coordinate_frame.addItem(
                f"安装参考（{geometry['lidar_mount_rpy_deg'][1]:g}°补偿）", "reference")
            self.coordinate_frame.setCurrentIndex(1)
        bar.addWidget(self.coordinate_frame)
        bar.addWidget(QtWidgets.QLabel("着色"))
        self.color_mode = QtWidgets.QComboBox()
        self.color_mode.addItem("强度", "intensity")
        self.color_mode.addItem("距离", "range")
        self.color_mode.addItem("高度 Z", "height")
        bar.addWidget(self.color_mode)
        bar.addWidget(QtWidgets.QLabel("点大小"))
        self.point_size = QtWidgets.QDoubleSpinBox()
        self.point_size.setRange(1, 6)
        self.point_size.setSingleStep(.5)
        self.point_size.setValue(2)
        bar.addWidget(self.point_size)
        bar.addWidget(QtWidgets.QLabel("范围 / m"))
        self.max_range = QtWidgets.QDoubleSpinBox()
        self.max_range.setRange(0, 5000)
        self.max_range.setSpecialValueText("全部")
        self.max_range.setSingleStep(5)
        bar.addWidget(self.max_range)
        self.grid_box = QtWidgets.QCheckBox("XY 网格")
        self.grid_box.setChecked(True)
        bar.addWidget(self.grid_box)
        fit = QtWidgets.QPushButton("主体视角")
        bar.addWidget(fit)
        overview = QtWidgets.QPushButton("全景")
        bar.addWidget(overview)
        bar.addStretch()
        self.canvas = CloudCanvas()
        self.canvas.picked.connect(self.picked.emit)
        layout.addWidget(self.canvas, 1)
        self.legend = QtWidgets.QLabel()
        self.legend.setWordWrap(True)
        layout.addWidget(self.legend)
        hint = QtWidgets.QLabel(
            "左键拖动旋转 · 右键平移 · 滚轮缩放 · 单击选点 · 双击主体视角\n"
            "X 前/红，Y 左/绿，Z 上/蓝。网格是所选坐标系的 Z=0 参考平面，原点仍在雷达。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.coordinate_frame.currentIndexChanged.connect(self.change_coordinate_frame)
        self.color_mode.currentIndexChanged.connect(self.rebuild)
        self.max_range.valueChanged.connect(self.rebuild)
        self.point_size.valueChanged.connect(self.set_point_size)
        self.grid_box.toggled.connect(self.set_grid)
        fit.clicked.connect(lambda: self.canvas.fit_view(close_up=True))
        overview.clicked.connect(lambda: self.canvas.fit_view(close_up=False))

    def set_point_size(self, value):
        self.canvas.point_size = value
        self.canvas.update()

    def set_grid(self, value):
        self.canvas.grid = value
        self.canvas.update()

    def refresh(self, frame, center, rotation):
        self.camera_center_lidar = np.asarray(center)
        self.camera_rotation_lidar = np.asarray(rotation)
        display = self.display_rotation()
        self.canvas.center = display @ self.camera_center_lidar
        self.canvas.rotation = self.camera_rotation_lidar @ display.T
        if frame is not self.frame:
            self.frame = frame
            self.rebuild()
        self.canvas.update()

    def display_rotation(self):
        if self.geometry is not None and self.coordinate_frame.currentData() == "reference":
            return np.asarray(self.geometry["r_reference_lidar"]).reshape(3, 3)
        return np.eye(3)

    def change_coordinate_frame(self, *_):
        display = self.display_rotation()
        self.canvas.center = display @ self.camera_center_lidar
        self.canvas.rotation = self.camera_rotation_lidar @ display.T
        self.rebuild()
        self.canvas.fit_view(close_up=True)

    def rebuild(self, *_):
        if self.frame is None:
            return
        points = self.frame.xyz
        mask = np.all(np.isfinite(points), axis=1)
        limit = self.max_range.value()
        if limit > 0:
            mask &= np.linalg.norm(points, axis=1) <= limit
        self.source_indices = np.flatnonzero(mask)
        rgb, low, high = color_values(
            self.frame, self.source_indices, self.color_mode.currentData(), self.display_rotation())
        self.canvas.set_cloud(self.frame, self.source_indices, rgb, self.display_rotation())
        self.legend.setText(
            (self.coordinate_frame.currentText() + "  |  显示 %s / %s 个原始点（无抽样）  |  %s：%.3f → %.3f，红→黄→绿→蓝→紫"
            "  |  显示色域按 2%%–98%% 分位截断") % (
                len(self.source_indices), len(points), self.color_mode.currentText(), low, high))

    def select(self, index):
        self.canvas.selected = index
        self.canvas.update()
