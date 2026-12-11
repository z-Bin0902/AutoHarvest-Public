"""View harvest maps and replay causal, frame-timed historical accumulation."""
import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np


class Playback:
    def __init__(self, duration, speed=32., now=None):
        self.duration = float(duration); self.speed = float(speed)
        self.position = 0.; self.playing = False
        self.wall = time.monotonic() if now is None else now

    def advance(self, now=None):
        now = time.monotonic() if now is None else now
        if self.playing:
            self.position = min(self.duration, self.position+max(0., now-self.wall)*self.speed)
            if self.position >= self.duration: self.playing = False
        self.wall = now
        return self.position

    def seek(self, value, now=None):
        self.position = float(np.clip(value, 0., self.duration)); self.playing = False
        self.wall = time.monotonic() if now is None else now

    def play(self, now=None):
        if self.position >= self.duration: self.position = 0.
        self.wall = time.monotonic() if now is None else now; self.playing = True

    def pause(self, now=None):
        self.advance(now); self.playing = False

    def set_speed(self, value, now=None):
        self.advance(now); self.speed = float(value)


def clock_text(value):
    return f'{int(value//3600):02d}:{int(value%3600//60):02d}:{value%60:04.1f}'


def history_at(data, time_s):
    """Caller sorts by first-observation time once; exclude every future frame."""
    return int(np.searchsorted(data['observed_s'], time_s, side='right'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory'); parser.add_argument('--check', action='store_true')
    parser.add_argument('--layer', choices=['history', 'current', 'baseline'], default='history')
    parser.add_argument('--color', choices=['height', 'semantic'], default='height')
    parser.add_argument('--play', action='store_true')
    parser.add_argument('--speed', type=int, choices=[1, 2, 4, 8, 16, 32, 64], default=32)
    parser.add_argument('--start-seconds', type=float, default=0.)
    args = parser.parse_args()
    if args.check: os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from PyQt5 import QtCore, QtWidgets
    import cv2
    from autohar_lidar_camera_preview.cloud_view import CloudCanvas
    directory = Path(args.directory)
    report = json.loads((directory/'result.json').read_text())
    audit_path = directory/'audit.json'
    frames = np.array([row['time_s'] for row in json.loads(audit_path.read_text()) if row['accepted']]) if audit_path.exists() else np.empty(0)

    class Viewer(QtWidgets.QWidget):
        def __init__(self):
            super().__init__(); self.resize(1350, 880); self.setWindowTitle('收获地图：过滤后总图与过程回放')
            self.cache = {}; self.color_cache = {}; self.render_tag = None; self.visible_count = 0
            self.clock = Playback(max(0., report['time_s']), args.speed)
            layout = QtWidgets.QVBoxLayout(self); row = QtWidgets.QHBoxLayout()
            self.layer = QtWidgets.QComboBox()
            for label, key in [('全程历史总图', 'history'), ('当前地图（射线证据更新）', 'current'), ('参考图（早期观测／固定基准）', 'baseline'), ('过程回放（历史观测累积）', 'play')]: self.layer.addItem(label, key)
            self.layer.setCurrentIndex(self.layer.findData(args.layer)); row.addWidget(self.layer)
            self.color = QtWidgets.QComboBox(); self.color.addItems(['地类：道路蓝／作物绿／障碍红／未知灰', '高度色标'])
            self.color.setCurrentIndex(1 if args.color == 'height' else 0); row.addWidget(self.color)
            self.stale = QtWidgets.QCheckBox('当前图仅显示新近观测'); row.addWidget(self.stale)
            fit = QtWidgets.QPushButton('完整显示'); row.addWidget(fit); layout.addLayout(row)
            controls = QtWidgets.QHBoxLayout(); self.play_button = QtWidgets.QPushButton('播放'); controls.addWidget(self.play_button)
            self.restart = QtWidgets.QPushButton('从头播放'); controls.addWidget(self.restart)
            self.speed = QtWidgets.QComboBox()
            for value in [1, 2, 4, 8, 16, 32, 64]: self.speed.addItem(f'{value}×', value)
            self.speed.setCurrentIndex(self.speed.findData(args.speed)); controls.addWidget(self.speed)
            self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.slider.setTracking(False)
            self.slider.setRange(0, int(np.ceil(self.clock.duration*10))); controls.addWidget(self.slider, 1)
            self.position_text = QtWidgets.QLabel(); controls.addWidget(self.position_text); layout.addLayout(controls)
            self.canvas = CloudCanvas(); layout.addWidget(self.canvas, 1)
            self.info = QtWidgets.QLabel(); self.info.setWordWrap(True); layout.addWidget(self.info)
            mask = '已启用' if report['self_filter_enabled'] else '未启用'
            layout.addWidget(QtWidgets.QLabel('割台过滤：'+mask+' | '+directory.name+'\n过程回放按各帧首次入图时间累积；当前图的逐次清除过程未记录。左键旋转，右键/中键平移，滚轮缩放。'))
            self.layer.currentIndexChanged.connect(self.change_layer); self.color.currentIndexChanged.connect(self.update_map); self.stale.toggled.connect(self.update_map)
            fit.clicked.connect(lambda: self.canvas.fit_view(close_up=False))
            self.play_button.clicked.connect(self.toggle); self.restart.clicked.connect(self.from_start)
            self.speed.currentIndexChanged.connect(self.set_speed); self.slider.sliderPressed.connect(self.pause)
            self.slider.valueChanged.connect(self.seek)
            self.timer = QtCore.QTimer(self); self.timer.setInterval(100); self.timer.timeout.connect(self.tick)
            self.change_layer(); self.canvas.fit_view(close_up=False)
            if args.play:
                self.layer.setCurrentIndex(self.layer.findData('play')); self.clock.seek(args.start_seconds); self.clock.play(); self.update_map()
            self.timer.start()

        def load(self, key):
            if key not in self.cache:
                with np.load(directory/(key+'.npz')) as data: self.cache[key] = {name: data[name].copy() for name in data.files}
                if key == 'history':
                    order = np.argsort(self.cache[key]['observed_s'], kind='stable')
                    self.cache[key] = {name: value[order] for name, value in self.cache[key].items()}
                points = self.cache[key]['xyzi']
                if len(points):
                    lo, hi = np.percentile(points[:, 2], [2, 98])
                    bins = np.round(np.clip((points[:, 2]-lo)/max(hi-lo, 1e-6), 0, 1)*255).astype(np.uint8)
                    self.color_cache[key] = cv2.applyColorMap(bins[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1].copy()
                else: self.color_cache[key] = np.empty((0, 3), dtype=np.uint8)
            return self.cache[key]

        def change_layer(self, *_):
            self.clock.pause()
            enabled = self.layer.currentData() == 'play'
            for control in [self.play_button, self.restart, self.speed, self.slider]: control.setEnabled(enabled)
            self.update_map()

        def toggle(self):
            if self.clock.playing: self.clock.pause()
            else: self.clock.play()
            self.update_map()

        def from_start(self):
            self.clock.seek(0.); self.clock.play(); self.update_map()

        def pause(self):
            self.clock.pause(); self.update_map()

        def set_speed(self, *_):
            self.clock.set_speed(self.speed.currentData()); self.update_map()

        def seek(self, value):
            self.clock.seek(value/10.); self.update_map()

        def tick(self):
            if self.layer.currentData() == 'play' and self.clock.playing:
                self.clock.advance(); self.update_map()

        def update_map(self, *_):
            mode = self.layer.currentData(); key = 'history' if mode == 'play' else mode
            data = self.load(key); self.stale.setEnabled(key == 'current')
            count = history_at(data, self.clock.position) if mode == 'play' else len(data['xyzi'])
            points = data['xyzi'][:count]; self.visible_count = count
            ids = np.flatnonzero(~data['stale'][:count]) if key == 'current' and self.stale.isChecked() else np.arange(count)
            ids = ids[::max(1, int(np.ceil(len(ids)/250000)))]
            tag = (mode, count, self.color.currentIndex(), self.stale.isChecked())
            if tag != self.render_tag:
                if self.color.currentIndex() == 0:
                    palette = np.array([[150, 150, 150], [70, 140, 255], [60, 210, 70], [255, 60, 50]], dtype=np.uint8)
                    colors = palette[data['semantic'][ids]]
                else: colors = self.color_cache[key][ids]
                self.canvas.set_cloud(SimpleNamespace(xyz=points[:, :3]), ids, colors); self.render_tag = tag
            status = self.layer.currentText()
            if mode == 'play':
                self.position_text.setText(clock_text(self.clock.position)+' / '+clock_text(self.clock.duration))
                self.play_button.setText('暂停' if self.clock.playing else ('重播' if self.clock.position >= self.clock.duration else '播放'))
                self.slider.blockSignals(True); self.slider.setValue(round(self.clock.position*10)); self.slider.blockSignals(False)
                status += f' | {self.clock.speed:g}× | 已入图 {np.searchsorted(frames, self.clock.position, side="right"):,}/{len(frames):,} 帧'
            else: self.position_text.setText('')
            self.info.setText(f'{status} | 显示 {len(ids):,}/{count:,} 点\n高度色标在该图内固定。作物属于工作区域；地类层不等同已经验证的碰撞检测。')

    app = QtWidgets.QApplication([]); window = Viewer()
    if args.check:
        window.timer.stop()
        for layer in range(3):
            window.layer.setCurrentIndex(layer)
            for color in range(2): window.color.setCurrentIndex(color)
        window.layer.setCurrentIndex(3); window.clock.pause()
        durations = []
        for t in [0., 1200., window.clock.duration, 1200., 0.]:
            start = time.monotonic(); window.clock.seek(t); window.update_map(); durations.append(time.monotonic()-start)
            data = window.load('history'); n = window.visible_count
            assert n == history_at(data, window.clock.position)
            assert not n or data['observed_s'][n-1] <= window.clock.position
            assert n == len(data['observed_s']) or data['observed_s'][n] > window.clock.position
            assert len(window.canvas.points) <= 250000 and window.canvas.points.shape == window.canvas.colors.shape
        window.from_start(); assert window.clock.playing
        window.layer.setCurrentIndex(0); assert not window.clock.playing
        print(json.dumps({'status': 'passed', 'checks': ['three static layers', 'height and semantic colors', 'no future frames', 'forward and backward seek', '250000 display cap', 'restart', 'pause on mode switch'], 'seek_seconds': durations, 'opengl_rendered': False}))
    else:
        window.show(); raise SystemExit(app.exec_())


if __name__ == '__main__': main()
