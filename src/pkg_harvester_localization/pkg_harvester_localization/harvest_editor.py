"""Adjust the vehicle self-mask and annotate land use without editing source data."""
import argparse
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
from .harvest_map import load_config, Annotations, self_mask, mount_rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--samples', required=True)
    parser.add_argument('--map', required=True)
    parser.add_argument('--output-config', required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from PyQt5 import QtCore, QtWidgets
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.widgets import PolygonSelector
    from autohar_lidar_camera_preview.cloud_view import CloudCanvas
    config = load_config(args.config)
    annotations = Annotations(config).data
    with np.load(args.samples) as data:
        samples = {key: data[key].copy() for key in data.files}
    with np.load(args.map) as data:
        map_points = data['xyzi'].copy()
    output = Path(args.output_config).expanduser().resolve()
    if output == Path(args.config).resolve() and '/share/' in str(output):
        raise SystemExit('Save a work configuration under data/analysis, not the installed default.')

    class Editor(QtWidgets.QWidget):
        def __init__(self):
            super().__init__(); self.resize(1300, 900)
            self.setWindowTitle('割台剔除与收获地图标注')
            self.config = copy.deepcopy(config); self.annotations = copy.deepcopy(annotations)
            self.operations = []
            layout = QtWidgets.QVBoxLayout(self); tabs = QtWidgets.QTabWidget(); layout.addWidget(tabs, 1)
            roi = QtWidgets.QWidget(); roi_layout = QtWidgets.QVBoxLayout(roi)
            controls = QtWidgets.QHBoxLayout(); self.sample = QtWidgets.QComboBox()
            for value in samples['time_s']:
                self.sample.addItem(f'录制后 {value/60:.1f} 分钟')
            controls.addWidget(self.sample)
            self.enable = QtWidgets.QCheckBox('启用过滤（已确认范围）'); self.enable.setChecked(config['self_filter']['enabled']); controls.addWidget(self.enable)
            self.after = QtWidgets.QCheckBox('只看剔除后的点'); controls.addWidget(self.after)
            fit = QtWidgets.QPushButton('完整显示'); controls.addWidget(fit); roi_layout.addLayout(controls)
            bounds = QtWidgets.QHBoxLayout(); self.spins = []
            for axis, title in enumerate(['X 前后', 'Y 左右', 'Z 上下']):
                bounds.addWidget(QtWidgets.QLabel(title))
                pair = []
                for bound in ['min_m', 'max_m']:
                    spin = QtWidgets.QDoubleSpinBox(); spin.setRange(-30, 30); spin.setDecimals(2); spin.setSingleStep(.05)
                    spin.setValue(config['self_filter']['boxes'][0][bound][axis]); pair.append(spin); bounds.addWidget(spin)
                    spin.valueChanged.connect(self.draw_roi)
                self.spins.append(pair)
            roi_layout.addLayout(bounds)
            self.cloud = CloudCanvas(); roi_layout.addWidget(self.cloud, 1)
            self.roi_info = QtWidgets.QLabel(); roi_layout.addWidget(self.roi_info)
            roi_layout.addWidget(QtWidgets.QLabel('以雷达原点为基准，车辆前/左/上为正，单位米。红点是框内候选；默认范围只是预览。\n切换多个时段确认没有误删地面/作物，再勾选启用并保存。此界面编辑第一个框；配置文件支持多个框。'))
            self.sample.currentIndexChanged.connect(self.draw_roi); self.after.toggled.connect(self.draw_roi)
            fit.clicked.connect(lambda: self.cloud.fit_view(close_up=False))
            tabs.addTab(roi, '割台过滤框')
            semantic = QtWidgets.QWidget(); semantic_layout = QtWidgets.QVBoxLayout(semantic)
            row = QtWidgets.QHBoxLayout(); self.kind = QtWidgets.QComboBox()
            for text, value in [('道路', 'road'), ('作物／可收割工作区', 'crop'), ('其他障碍', 'obstacle'), ('未知区域', 'unknown'), ('已收割（人工确认）', 'harvested')]:
                self.kind.addItem(text, value)
            row.addWidget(self.kind)
            row.addWidget(QtWidgets.QLabel('收割确认生效时间（录制后秒）'))
            self.event_time = QtWidgets.QDoubleSpinBox(); self.event_time.setRange(0, 100000000); self.event_time.setValue(6693.1); row.addWidget(self.event_time)
            draw = QtWidgets.QPushButton('开始圈选'); row.addWidget(draw)
            undo = QtWidgets.QPushButton('撤销本次圈选'); row.addWidget(undo); semantic_layout.addLayout(row)
            figure = Figure(figsize=(10, 7)); self.axes = figure.add_subplot(111)
            self.figure_canvas = FigureCanvasQTAgg(figure); semantic_layout.addWidget(NavigationToolbar2QT(self.figure_canvas, self)); semantic_layout.addWidget(self.figure_canvas, 1)
            ids = np.arange(0, len(map_points), max(1, int(np.ceil(len(map_points)/120000))))
            self.axes.scatter(map_points[ids, 0], map_points[ids, 1], c=map_points[ids, 2], s=.25, cmap='terrain', rasterized=True)
            self.axes.set_aspect('equal'); self.axes.set_xlabel('East (m)'); self.axes.set_ylabel('North (m)')
            self.patches = []
            self.selector = PolygonSelector(self.axes, self.polygon_done, useblit=True); self.selector.set_active(False)
            self.active_kind = None
            draw.clicked.connect(self.start_polygon); undo.clicked.connect(self.undo)
            semantic_layout.addWidget(QtWidgets.QLabel('先用工具栏缩放定位，再点击“开始圈选”；逐点点击，点回起点结束。作物属于可作业区域。\n这是人工确认的区域地类，不是自动物体识别。未知不会自动当作道路；已收割必须填写实际生效时间。'))
            tabs.addTab(semantic, '道路、作物与作业状态')
            save = QtWidgets.QPushButton('保存配置和标注（原始数据不变）'); layout.addWidget(save); save.clicked.connect(self.save)
            self.status = QtWidgets.QLabel(str(output)); self.status.setWordWrap(True); layout.addWidget(self.status)
            self.draw_roi(); self.cloud.fit_view(close_up=False); self.draw_regions()

        def read_bounds(self):
            self.config['self_filter']['boxes'][0] = {'min_m': [pair[0].value() for pair in self.spins], 'max_m': [pair[1].value() for pair in self.spins]}
            return all(pair[0].value() < pair[1].value() for pair in self.spins)

        def draw_roi(self, *_):
            if not hasattr(self, 'cloud'):
                return
            valid = self.read_bounds(); index = self.sample.currentIndex()
            begin, end = samples['offsets'][index:index+2]
            points = samples['xyzi'][begin:end, :3]
            mask = self_mask(points, self.config, preview=True) if valid else np.zeros(len(points), dtype=bool)
            xyz = points@mount_rotation(self.config).T
            colors = np.full((len(points), 3), [90, 210, 220], dtype=np.uint8); colors[mask] = [255, 70, 40]
            ids = np.flatnonzero(~mask) if self.after.isChecked() else np.arange(len(points))
            self.cloud.set_cloud(SimpleNamespace(xyz=xyz), ids, colors[ids])
            self.roi_info.setText(f'候选框内 {mask.sum():,} / {len(points):,} 点；保存前请确认范围。' if valid else '范围错误：每个轴的最小值必须小于最大值。')

        def start_polygon(self):
            self.active_kind = self.kind.currentData(); self.selector.set_active(True)
            self.status.setText('圈选中：'+self.kind.currentText()+'；完成后保存。')

        def polygon_done(self, vertices):
            if self.active_kind is None or len(vertices) < 3:
                return
            if self.active_kind == 'harvested':
                key = 'harvest_events'; record = {'polygon': vertices, 'from_time_s': self.event_time.value(), 'source': 'manual_confirmation'}
            else:
                key = 'regions'; record = {'polygon': vertices, 'label': self.active_kind, 'source': 'manual_land_use_annotation'}
            self.annotations.setdefault(key, []).append(record); self.operations.append(key)
            self.active_kind = None; self.selector.set_active(False); self.draw_regions()

        def undo(self):
            if self.operations:
                self.annotations[self.operations.pop()].pop(); self.draw_regions()

        def draw_regions(self):
            from matplotlib.patches import Polygon
            for patch in self.patches: patch.remove()
            self.patches = []
            colors = {'road': '#69a8ff', 'crop': '#41ca56', 'obstacle': '#ff5555', 'unknown': '#aaaaaa', 'harvested': '#dfbd58'}
            for key in ['regions', 'harvest_events']:
                for region in self.annotations.get(key, []):
                    label = region.get('label', 'harvested')
                    patch = Polygon(region['polygon'], closed=True, facecolor=colors[label], edgecolor=colors[label], alpha=.25)
                    self.axes.add_patch(patch); self.patches.append(patch)
            self.figure_canvas.draw_idle()

        def save(self):
            if not self.read_bounds():
                self.status.setText('保存失败：过滤框最小值必须小于最大值。'); return
            self.config['self_filter']['enabled'] = self.enable.isChecked()
            output.parent.mkdir(parents=True, exist_ok=True)
            annotation_path = output.with_suffix('.annotations.json')
            Annotations(self.config, self.annotations)
            annotation_path.write_text(json.dumps(self.annotations, indent=2))
            self.config['annotations'] = str(annotation_path)
            output.write_text(yaml.safe_dump(self.config, sort_keys=False))
            self.status.setText('已保存：'+str(output)+'。重新运行建图时使用此配置；已有地图没有被直接改写。')

    app = QtWidgets.QApplication([]); window = Editor()
    if args.check:
        # Read-only UI smoke check: no implicit save and no inferred self-mask enable.
        for index in [0, len(samples['time_s'])-1]:
            window.sample.setCurrentIndex(index); window.after.setChecked(True); window.after.setChecked(False)
        assert window.cloud.points.shape == window.cloud.colors.shape
        assert window.enable.isChecked() == config['self_filter']['enabled']
        print('Editor controls and preview data checked; no files saved, OpenGL not rendered.')
    else:
        window.show(); raise SystemExit(app.exec_())


if __name__ == '__main__':
    main()
