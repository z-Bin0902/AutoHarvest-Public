"""Local Qt viewer for static LiDAR-camera pairs; no ROS graph or bag player."""
import argparse
from pathlib import Path
import sys

from PyQt5 import QtCore, QtGui, QtWidgets
import cv2
import numpy as np

from ament_index_python.packages import get_package_share_directory
from .cloud_view import CloudView
from .mount_geometry import load_mount_geometry, projection_parameters
from .static_projection import (
    camera_transform, export_candidate, load_dataset, pick_projected, render_frame,
)


class ImageView(QtWidgets.QGraphicsView):
    clicked = QtCore.pyqtSignal(float, float)

    def __init__(self):
        super().__init__()
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.item = self.scene().addPixmap(QtGui.QPixmap())
        self.setDragMode(self.ScrollHandDrag)
        self.setTransformationAnchor(self.AnchorUnderMouse)
        self.setBackgroundBrush(QtGui.QColor("#17202b"))
        self.auto_fit = True
        self.press_position = None

    def set_image(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        qimage = QtGui.QImage(rgb.data, width, height, rgb.strides[0],
                             QtGui.QImage.Format_RGB888).copy()
        self.item.setPixmap(QtGui.QPixmap.fromImage(qimage))
        self.setSceneRect(0, 0, width, height)
        if self.auto_fit:
            self.fit_image()

    def fit_image(self):
        self.auto_fit = True
        self.fitInView(self.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit_image()

    def wheelEvent(self, event):
        self.auto_fit = False
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        scale = self.transform().m11()
        if 0.05 <= scale * factor <= 15:
            self.scale(factor, factor)
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.press_position = event.pos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if (event.button() == QtCore.Qt.LeftButton and self.press_position is not None
                and (event.pos() - self.press_position).manhattanLength() <= 3):
            point = self.mapToScene(event.pos())
            self.clicked.emit(point.x(), point.y())
        self.press_position = None
        super().mouseReleaseEvent(event)


class Viewer(QtWidgets.QMainWindow):
    def __init__(self, dataset, output=None, mount_file=None):
        super().__init__()
        self.dataset = Path(dataset).resolve()
        self.output = Path(output).resolve() if output else self.dataset / "candidates"
        self.frames, self.config, self.status = load_dataset(self.dataset)
        if mount_file is None:
            mount_file = Path(get_package_share_directory("autohar_lidar_camera_preview")) / "config" / "rigid_mount.yaml"
        self.mount_geometry = load_mount_geometry(mount_file)
        parameters = projection_parameters(self.mount_geometry)
        for key in ["expected_lidar_frame", "expected_camera_frame"]:
            if parameters[key] != self.config[key]:
                raise ValueError("Mount frame convention differs from the source dataset.")
        self.config.update(parameters)
        self.selected_index = None
        self.cloud = None
        self.cloud_dirty = True
        self.last_export = None
        self.setWindowTitle("AutoHar 雷达与相机投影")
        self.resize(1420, 920)
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QVBoxLayout(root)
        center_mm = np.asarray(self.mount_geometry["camera_center_in_lidar_m"]) * 1000
        angles = self.mount_geometry["camera_relative_rpy_deg"]
        heading = QtWidgets.QLabel(
            "相机光心在雷达系 (前、左、上)  (%g, %g, %g) mm" % tuple(center_mm)
            + "    横滚、俯仰、偏航  (%g°, %g°, %g°)" % tuple(angles))
        heading.setStyleSheet("font-size: 19px; font-weight: 600; padding: 8px")
        layout.addWidget(heading)
        self.warning = QtWidgets.QLabel(
            f"外参来源 {self.config['extrinsics_source']}  ·  估算内参  ·  采集会话 {self.status}")
        self.warning.setStyleSheet("background: #fff1cf; color: #643f00; padding: 8px")
        layout.addWidget(self.warning)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row, 1)
        self.tabs = QtWidgets.QTabWidget()
        self.image_view = ImageView()
        self.tabs.addTab(self.image_view, "图像与投影")
        self.cloud_holder = QtWidgets.QWidget()
        self.cloud_layout = QtWidgets.QVBoxLayout(self.cloud_holder)
        self.tabs.addTab(self.cloud_holder, "三维原始点云")
        row.addWidget(self.tabs, 1)
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(335)
        controls = QtWidgets.QVBoxLayout(panel)
        row.addWidget(panel)
        form = QtWidgets.QFormLayout()
        controls.addLayout(form)
        self.frame_box = QtWidgets.QComboBox()
        for frame in self.frames:
            self.frame_box.addItem("%s · %s 个原始点" % (frame.label, len(frame.xyz)))
        form.addRow("固定配对", self.frame_box)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["原始点叠加", "只看原图"])
        form.addRow("显示", self.mode)
        self.dot_size = QtWidgets.QComboBox()
        self.dot_size.addItems(["1 像素", "3 像素", "5 像素"])
        form.addRow("点大小", self.dot_size)
        self.opacity = QtWidgets.QDoubleSpinBox()
        self.opacity.setRange(0, 1)
        self.opacity.setSingleStep(.1)
        self.opacity.setValue(.9)
        form.addRow("点不透明度", self.opacity)
        fit = QtWidgets.QPushButton("图像适应窗口")
        fit.clicked.connect(self.image_view.fit_image)
        controls.addWidget(fit)
        controls.addWidget(QtWidgets.QLabel(
            "图像：滚轮放大，拖动平移，点击投影点查看数据。"))
        controls.addWidget(QtWidgets.QLabel(
            "外参微调（默认 0，用于误差检查，度）"))
        rotation_form = QtWidgets.QFormLayout()
        controls.addLayout(rotation_form)
        self.rpy = []
        for label in ["绕 X / Roll", "绕 Y / Pitch", "绕 Z / Yaw"]:
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-180, 180)
            spin.setDecimals(3)
            spin.setSingleStep(.05)
            rotation_form.addRow(label, spin)
            self.rpy.append(spin)
        controls.addWidget(QtWidgets.QLabel("相机中心位置（雷达系，米）"))
        center_form = QtWidgets.QFormLayout()
        controls.addLayout(center_form)
        self.center = []
        for label, value in zip(["X 前", "Y 左", "Z 上"],
                                self.config["camera_center_in_lidar_m"]):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-10, 10)
            spin.setDecimals(4)
            spin.setSingleStep(.001)
            spin.setValue(value)
            center_form.addRow(label, spin)
            self.center.append(spin)
        reset = QtWidgets.QPushButton("恢复已确认安装参数")
        reset.clicked.connect(self.reset_parameters)
        controls.addWidget(reset)
        self.save_button = QtWidgets.QPushButton("保存候选参数与全部帧对照")
        self.save_button.clicked.connect(self.save_candidate)
        controls.addWidget(self.save_button)
        controls.addWidget(QtWidgets.QLabel(
            "内参固定：fx=%.2f，fy=%.2f\ncx=%.1f，cy=%.1f，D=0（估算）" % (
                self.config["fx"], self.config["fy"], self.config["cx"], self.config["cy"])))
        self.point_information = QtWidgets.QPlainTextEdit()
        self.point_information.setReadOnly(True)
        self.point_information.setPlaceholderText("点击图像投影点或三维点，查看原始数据。")
        controls.addWidget(self.point_information, 1)
        for label in panel.findChildren(QtWidgets.QLabel):
            label.setWordWrap(True)
        self.statistics = QtWidgets.QLabel()
        self.statistics.setWordWrap(True)
        layout.addWidget(self.statistics)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.render)
        for widget in self.rpy + self.center + [self.opacity]:
            widget.valueChanged.connect(self.schedule_render)
        for box in [self.mode, self.dot_size]:
            box.currentIndexChanged.connect(self.schedule_render)
        self.frame_box.currentIndexChanged.connect(self.frame_changed)
        self.image_view.clicked.connect(self.pick_image)
        self.tabs.currentChanged.connect(self.tab_changed)
        self.render()

    @property
    def frame(self):
        return self.frames[self.frame_box.currentIndex()]

    def values(self):
        return ([x.value() for x in self.rpy], [x.value() for x in self.center])

    def schedule_render(self, *_):
        self.cloud_dirty = True
        self.timer.start()

    def frame_changed(self, *_):
        self.selected_index = None
        self.point_information.clear()
        self.timer.stop()
        self.cloud_dirty = True
        self.render()

    def reset_parameters(self):
        for spin in self.rpy:
            spin.setValue(0)
        for spin, value in zip(self.center, self.config["camera_center_in_lidar_m"]):
            spin.setValue(value)
        self.timer.stop()
        self.cloud_dirty = True
        self.render()

    def render(self):
        rpy, center = self.values()
        rotation, translation = camera_transform(self.config, rpy, center)
        image, self.pixels, self.depths, self.indices = render_frame(
            self.frame, self.config, rotation, translation,
            self.dot_size.currentIndex(), self.opacity.value(),
            self.mode.currentIndex() == 0, self.status)
        self.base_image = image
        self.update_selection()
        delta_ms = (self.frame.cloud_stamp_ns - self.frame.image_stamp_ns) / 1e6
        self.statistics.setText(
            "%s  |  原始点 %d  |  视野内可见像素 %d  |  帧头时间差 %.3f ms（不等于曝光偏差）"
            "  |  来源 lidar_link → camera_optical_link" % (
                self.frame.label, len(self.frame.xyz), len(self.indices), delta_ms))
        if self.tabs.currentIndex() == 1:
            self.refresh_cloud()

    def update_selection(self):
        image = self.base_image.copy()
        if self.selected_index is not None:
            point = self.frame.xyz[self.selected_index]
            details = self.frame.point_details(self.selected_index)
            reference = np.asarray(self.mount_geometry["r_reference_lidar"]).reshape(3, 3) @ point
            lines = ["原始点索引：%d" % self.selected_index,
                     "雷达距离：%.4f m" % np.linalg.norm(point),
                     "安装参考 XYZ：%.4f, %.4f, %.4f m" % tuple(reference)]
            match = np.flatnonzero(self.indices == self.selected_index)
            if len(match):
                i = match[0]
                u, v = self.pixels[i]
                cv2.drawMarker(image, (int(u), int(v)), (255, 0, 255),
                               cv2.MARKER_CROSS, 24, 2)
                lines += ["图像像素：(%d, %d)" % (u, v),
                          "相机深度：%.4f m" % self.depths[i]]
            else:
                lines.append("该点当前不在可见投影中（视野/深度/遮挡）。")
            for key, value in details.items():
                lines.append("%s: %s" % (key, repr(value)))
            self.point_information.setPlainText("\n".join(lines))
        self.image_view.set_image(image)
        if self.cloud is not None and not self.cloud_dirty:
            self.cloud.select(self.selected_index)

    def pick_image(self, x, y):
        if self.mode.currentIndex() != 0:
            return
        self.select_point(pick_projected(
            self.pixels, self.depths, self.indices, x, y))

    def select_point(self, index):
        self.selected_index = index
        if index is None:
            self.point_information.setPlainText("点击位置附近没有可见投影点。")
        self.update_selection()

    def tab_changed(self, index):
        if index == 1:
            self.refresh_cloud()

    def refresh_cloud(self):
        if self.cloud is None:
            self.cloud = CloudView(self.mount_geometry)
            self.cloud.picked.connect(self.select_point)
            self.cloud_layout.addWidget(self.cloud)
        if self.cloud_dirty:
            rpy, center = self.values()
            rotation, _ = camera_transform(self.config, rpy, center)
            self.cloud.refresh(self.frame, np.asarray(center), rotation)
            self.cloud_dirty = False
        self.cloud.select(self.selected_index)

    def save_candidate(self):
        try:
            rpy, center = self.values()
            self.last_export = export_candidate(
                self.output, self.frames, self.config, rpy, center,
                self.dot_size.currentIndex(), self.opacity.value(), self.status)
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "保存失败", str(exc))
            return
        QtWidgets.QMessageBox.information(
            self, "候选已保存",
            "参数与三帧投影已保存到：\n%s\n\n状态仍为未标定候选。" % self.last_export)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Directory containing report.json, nominal_parameters.yaml and CDR pairs")
    parser.add_argument("--output", type=Path, help="Candidate directory (default: DATASET/candidates)")
    parser.add_argument("--mount", type=Path, help="Rigid mount geometry YAML (default: installed rigid_mount.yaml)")
    args = parser.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
    app.setApplicationName("AutoHar 静态投影")
    try:
        viewer = Viewer(args.dataset, args.output, args.mount)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    viewer.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
