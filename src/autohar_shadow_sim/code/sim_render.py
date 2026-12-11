"""1920x1080 source-time video of the shadow-mode loop. Display only; never a control path."""
import json
import math
import subprocess
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import planning_core as pc

W, H = 1920, 1080
BG = (11, 19, 33)
PANEL = (20, 33, 54)
EDGE = (42, 61, 84)
TEXT = (237, 243, 250)
MUTED = (163, 181, 202)
CYAN = (97, 223, 236)
AMBER = (255, 197, 117)
GREEN = (125, 228, 165)
MAGENTA = (236, 102, 214)
ORANGE = (255, 160, 80)
YELLOW = (255, 220, 90)
RED = (235, 80, 90)
SKY = (140, 190, 255)
KEEPOUT = (150, 36, 92)      # clearance band around impassable cells (hard keep-out)
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
MONO = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
CAM = (600, 458)
CAM1 = (16, 92)
CAM2 = (16, 600)
BEV = (632, 92, 640)
PLOT = (632, 770, 640, 290)
CMD = (1288, 64, 616, 500)
STATE = (1288, 576, 616, 488)
SCALE = 640 / 56.0
BEV_C = (320, 457)
HEADER_TEXT = {'工作': '降下 · 割刀运转', '抬升': '抬升 · 不割', '保持': '保持当前状态'}


def mmss(t):
    t = max(0., t)
    return '%02d:%04.1f' % (int(t // 60), t % 60)


def poly(img, pts, color, th=2, closed=False):
    pts = np.asarray(pts, float)
    if pts.ndim != 2 or len(pts) < 2:
        return
    ok = np.isfinite(pts).all(1)
    if ok.all():
        runs = [pts]
    else:
        idx = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        runs = [pts[a:b] for a, b in zip(idx[::2], idx[1::2])]
    arrs = [np.clip(np.rint(r), -20000, 20000).astype(np.int32) for r in runs if len(r) > 1]
    if arrs:
        cv2.polylines(img, arrs, closed, color, th, cv2.LINE_AA)


def dashed(img, pts, color, th=2, dash=12., gap=8.):
    pts = np.asarray(pts, float)
    pts = pts[np.isfinite(pts).all(1)] if len(pts) else pts
    if len(pts) < 2:
        return
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if s[-1] < 1:
        return
    starts = np.arange(0, s[-1], dash + gap)
    ends = np.minimum(starts + dash, s[-1])
    q = starts[:, None] + (ends - starts)[:, None] * np.linspace(0, 1, 4)[None, :]
    arr = np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], -1)
    arr = np.clip(np.rint(arr), -20000, 20000).astype(np.int32)
    cv2.polylines(img, list(arr), False, color, th, cv2.LINE_AA)


class Text:
    """Cached anti-aliased glyph masks blended straight into the RGB frame."""
    def __init__(self):
        self.cache = {}

    def __call__(self, frame, xy, text, font, color):
        if not text:
            return
        key = (text, id(font))
        m = self.cache.get(key)
        if m is None:
            x0, y0, x1, y1 = font.getbbox(text)
            im = Image.new('L', (max(1, x1 + 2), max(1, y1 + 2)), 0)
            ImageDraw.Draw(im).text((0, 0), text, font=font, fill=255)
            m = np.asarray(im, np.uint16)[..., None]
            if len(self.cache) > 30000:
                self.cache.clear()
            self.cache[key] = m
        x, y = int(xy[0]), int(xy[1])
        h, w = m.shape[:2]
        x1, y1 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
        if x1 <= x or y1 <= y or x < 0 or y < 0:
            return
        a = m[:y1 - y, :x1 - x]
        region = frame[y:y1, x:x1].astype(np.uint16)
        frame[y:y1, x:x1] = ((region * (255 - a) + np.array(color, np.uint16) * a) // 255).astype(np.uint8)


def rounded(d, box, r, fill, outline=None):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=1)


class SimRenderer:
    def __init__(self, cfg, base, out, encode=True, snapshot_times=()):
        self.cfg = cfg
        self.base = base
        self.out = out
        nav = base['navigation']
        vg = nav['vehicle_geometry']
        k = base['projection']
        self.R_CI = np.asarray(vg['rotation_C_from_IMU'], float)
        self.t_imu = np.asarray(vg['positions_C_m']['imu'], float)
        self.lidar_in_imu = np.asarray(nav['lidar_in_imu_m'], float)
        self.Rcl = np.asarray(k['r_camera_lidar'], float).reshape(3, 3)
        self.tcl = np.asarray(k['t_camera_lidar_m'], float)
        self.fx, self.fy, self.cx, self.cy = k['fx'], k['fy'], k['cx'], k['cy']
        self.iw, self.ih = k['expected_image_width'], k['expected_image_height']
        self.duration = (base['end_ns'] - base['start_ns']) / 1e9
        self.f = {n: ImageFont.truetype(FONT, n) for n in (13, 14, 15, 16, 17, 19, 22)}
        self.b = {n: ImageFont.truetype(BOLD, n) for n in (16, 19, 22, 26, 30, 34)}
        self.mono = ImageFont.truetype(MONO, 14)
        self.T = Text()
        self.hist = deque(maxlen=400)
        self.cam_raw = self.cam_seg = None
        self.cam_info = None
        self.snapshot_times = sorted(snapshot_times)
        self.index = 0
        self.overview = None
        self.overview_tick = -100
        self.static = self._static()
        self.encoder = None
        if encode:
            self.log = (out / 'encode.log').open('w')
            cmd = [base['ffmpeg'], '-hide_banner', '-loglevel', 'warning', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                   '-s', f'{W}x{H}', '-r', str(int(cfg['tick_hz'])), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                   '-preset', 'veryfast', '-crf', '23', '-threads', '3', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                   str(out / 'shadow_sim.mp4')]
            (out / 'encoder_command.json').write_text(json.dumps(cmd))
            self.encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.log)

    def attach(self, core):
        self.core = core
        self.grid = core.grid
        self.geom = core.geom

    # ------------------------------------------------------------ static layer
    def _static(self):
        im = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((16, 8), '在线语义分割 → 语义建图 → 规划 → 控制命令 · 影子模式闭环仿真', font=self.b[26], fill=TEXT)
        d.text((16, 44), '20261008 实采 37 分钟原包按接收时间因果回放 · 冻结 SegFormer-B0 TensorRT · IMU＋GNSS ESKF · 实测双履带几何 · 命令仅可视化，不下发车辆',
               font=self.f[14], fill=MUTED)
        d.text((W - 380, 48), '影子模式 · 10 Hz 决策', font=self.f[14], fill=MUTED)
        for (x, y), title in [(CAM1, '原始相机 · 割台延伸线（实际位置） · 规划割台边'), (CAM2, '在线语义分割（冻结 SegFormer-B0）')]:
            rounded(d, (x - 6, y - 26, x + CAM[0] + 6, y + CAM[1] + 6), 10, PANEL, EDGE)
            d.text((x + 2, y - 24), title, font=self.f[16], fill=TEXT)
        x, y, s = BEV
        rounded(d, (x - 6, y - 26, x + s + 6, y + s + 6), 10, PANEL, EDGE)
        d.text((x + 2, y - 24), '在线语义地图（规整层）· 车头向上', font=self.f[16], fill=TEXT)
        x, y, w, h = PLOT
        rounded(d, (x - 6, y - 26, x + w + 6, y + h + 6), 10, PANEL, EDGE)
        d.text((x + 2, y - 24), '虚拟命令 vs 实际运动 · 最近 40 s', font=self.f[16], fill=TEXT)
        d.text((x + 470, y - 24), '黄：命令  白：实际', font=self.f[14], fill=MUTED)
        for box, title in [(CMD, '虚拟控制命令 · 只可视化，不下发'), (STATE, '车辆状态 · 录包实际运动（不受命令影响）')]:
            x, y, w, h = box
            rounded(d, (x, y, x + w, y + h), 10, PANEL, EDGE)
            d.text((x + 16, y + 10), title, font=self.f[16], fill=MUTED)
        x, y, w, h = CMD
        d.text((x + 24, y + 140), '线速度 v', font=self.f[15], fill=MUTED)
        d.text((x + 24, y + 214), '角速度 ω', font=self.f[15], fill=MUTED)
        d.text((x + 196, y + 314), '曲率指示', font=self.f[13], fill=MUTED)
        for i, n in enumerate(['左履带', '右履带']):
            d.text((x + 356 + i * 110, y + 186), n, font=self.f[14], fill=MUTED)
        gauge = self.base['navigation']['vehicle_geometry']['planning']['geometric_track_gauge_m']
        d.text((x + 360, y + 388), 'm/s · 轨距 %.2f m 理想差速' % gauge, font=self.f[13], fill=MUTED)
        d.text((x + 24, y + 330), '割台意图', font=self.f[15], fill=MUTED)
        d.text((x + 24, y + 455), 'C8 帧预览', font=self.f[14], fill=MUTED)
        return np.asarray(im).copy()

    # ------------------------------------------------------------ camera
    def set_camera(self, raw_small, seg_small, record_ns, stamp_ns, seg_ms):
        self.cam_raw = raw_small
        self.cam_seg = seg_small
        self.cam_info = dict(record_ns=record_ns, stamp_ns=stamp_ns, seg_ms=seg_ms)

    def project_C(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 3)
        pI = (pts - self.t_imu) @ self.R_CI
        pL = pI - self.lidar_in_imu
        q = pL @ self.Rcl.T + self.tcl
        z = q[:, 2]
        uv = np.full((len(pts), 2), np.nan)
        ok = z > .5
        uv[ok, 0] = (self.fx * q[ok, 0] / z[ok] + self.cx) * CAM[0] / self.iw
        uv[ok, 1] = (self.fy * q[ok, 1] / z[ok] + self.cy) * CAM[1] / self.ih
        return uv

    def _predict(self, cmd, P, horizon):
        v, w = cmd['v'], cmd['w']
        if abs(v) < .02:
            return None
        n = 40
        dt = horizon / n
        x, y, th = P
        out = [(x, y, th)]
        for _ in range(n):
            x += v * dt * math.cos(th + w * dt / 2)
            y += v * dt * math.sin(th + w * dt / 2)
            th += w * dt
            out.append((x, y, th))
        return np.asarray(out)

    def _cam_overlays(self, img, st, full):
        g = self.geom
        for y in (g.right_end, g.left_end):
            xs = g.cutter_x + np.arange(80) * .3
            uv = self.project_C(np.column_stack([xs, np.full(80, y), np.full(80, .2)]))
            poly(img, uv, (8, 19, 35), 6)
            poly(img, uv, CYAN, 3)
        pose = st['pose']
        if pose is None:
            return
        P = (pose['x'], pose['y'], pose['yaw'])
        e = st['plan'].get('edge')
        if e is not None:
            xs = np.linspace(max(g.cutter_x, e['x_lo']), e['x_hi'], 30)
            dashed(img, self.project_C(np.column_stack([xs, e['a'] + e['b'] * xs, np.zeros(30)])), GREEN, 3, 14, 9)
        if not full:
            return
        path = st['plan'].get('path')
        if path:
            for sg in path:
                if sg['gear'] < 0:
                    continue
                local = pc.to_vehicle(P, sg['xy'])
                yaw = sg['yaw'] - P[2]
                for side in (-1, 1):
                    lat = g.cutter_y + side * g.half_width
                    ex = local[:, 0] + g.cutter_x * np.cos(yaw) - lat * np.sin(yaw)
                    ey = local[:, 1] + g.cutter_x * np.sin(yaw) + lat * np.cos(yaw)
                    keep = ex > g.cutter_x - .05
                    dashed(img, self.project_C(np.column_stack([ex[keep], ey[keep], np.full(keep.sum(), .2)])), MAGENTA, 3, 16, 10)
        pred = self._predict(st['cmd'], P, 8.0)
        if pred is not None:
            local = pc.to_vehicle(P, pred[:, :2])
            yaw = pred[:, 2] - P[2]
            cx = local[:, 0] + g.cutter_x * np.cos(yaw) - g.cutter_y * np.sin(yaw)
            cy = local[:, 1] + g.cutter_x * np.sin(yaw) + g.cutter_y * np.cos(yaw)
            poly(img, self.project_C(np.column_stack([cx, cy, np.full(len(cx), .2)])), YELLOW, 4)

    # ------------------------------------------------------------ BEV
    def _bev(self, st):
        s = BEV[2]
        pose = st['pose'] or self.core.prev_pose
        if pose is None:
            return np.full((s, s, 3), BG, np.uint8)
        X, Y, yaw = pose['x'], pose['y'], pose['yaw']
        c, sn, cell = math.cos(yaw), math.sin(yaw), self.grid.cell
        cxp, cyp = BEV_C
        A = np.array([[sn / (SCALE * cell), -c / (SCALE * cell),
                       (X + (cyp / SCALE) * c - (cxp / SCALE) * sn) / cell - self.grid.k0[0] - .5],
                      [-c / (SCALE * cell), -sn / (SCALE * cell),
                       (Y + (cyp / SCALE) * sn + (cxp / SCALE) * c) / cell - self.grid.k0[1] - .5]])
        img = cv2.warpAffine(self.grid.rgb, A, (s, s), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
        ko = cv2.warpAffine(self.grid.keepout.view(np.uint8), A, (s, s), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        img[ko] = (img[ko].astype(np.uint16) * 3 // 10 + np.array(KEEPOUT, np.uint16) * 7 // 10).astype(np.uint8)
        P = (X, Y, yaw)

        def px(world):
            v = pc.to_vehicle(P, np.asarray(world, float).reshape(-1, 2))
            return np.column_stack([cxp - v[:, 1] * SCALE, cyp - v[:, 0] * SCALE])
        for r in (10, 20, 30):
            cv2.circle(img, BEV_C, int(r * SCALE), (40, 56, 76), 1, cv2.LINE_AA)
        trail = np.asarray(self.core.trail)
        if len(trail) > 1:
            poly(img, px(trail[-600:]), (210, 220, 230), 1)
        plan = st['plan']
        if plan.get('front') is not None:
            dashed(img, px(plan['front']['world']), GREEN, 2, 8, 6)
        e = plan.get('edge')
        if e is not None:
            for q in px(e['points_world'])[::2]:
                cv2.circle(img, (int(q[0]), int(q[1])), 2, GREEN, -1, cv2.LINE_AA)
            xs = np.array([max(-5, e['x_lo'] - 3), e['x_hi'] + 3])
            poly(img, np.column_stack([cxp - (e['a'] + e['b'] * xs) * SCALE, cyp - xs * SCALE]), GREEN, 2)
        path = plan.get('path')
        if path:
            for sg in path:
                q = px(sg['xy'])
                if sg['gear'] < 0:
                    dashed(img, q, ORANGE, 3, 10, 6)
                else:
                    poly(img, q, MAGENTA if sg['cut'] else SKY, 3)
        m = plan.get('maneuver')
        if m:
            q = px([m['path'][-1]['xy'][0]])[0]
            hd = m['target_heading'] - yaw
            a = (q[0] - 16 * math.sin(hd), q[1] - 16 * math.cos(hd))
            cv2.arrowedLine(img, (int(q[0]), int(q[1])), (int(a[0]), int(a[1])), MAGENTA, 3, cv2.LINE_AA, tipLength=.5)
        g = self.geom
        for yy in (g.right_end, g.left_end):
            poly(img, [(cxp - yy * SCALE, cyp - g.cutter_x * SCALE), (cxp - yy * SCALE, cyp - (g.cutter_x + 22) * SCALE)], CYAN, 1)
        pred = self._predict(st['cmd'], P, 6.0)
        if pred is not None:
            poly(img, px(pred[:, :2]), YELLOW, 4)
        tgt = st['cmd'].get('target')
        if tgt is not None:
            q = px([tgt])[0]
            cv2.circle(img, (int(q[0]), int(q[1])), 6, YELLOW, 2, cv2.LINE_AA)
        if st['pose'] is not None:
            ov = img.copy()
            for name, fill in [('body', (50, 66, 88)), ('header', (92, 80, 52))]:
                pts = g.polygons[name]
                q = np.column_stack([cxp - pts[:, 1] * SCALE, cyp - pts[:, 0] * SCALE])
                cv2.fillPoly(ov, [np.rint(q).astype(np.int32)], fill)
            img = cv2.addWeighted(ov, .55, img, .45, 0)
            for name, col in [('body', (200, 214, 230)), ('left_track', (120, 135, 150)), ('right_track', (120, 135, 150)), ('header', AMBER)]:
                pts = g.polygons[name]
                poly(img, np.column_stack([cxp - pts[:, 1] * SCALE, cyp - pts[:, 0] * SCALE]), col, 2, True)
            cl = g.polygons['cutting_line']
            poly(img, np.column_stack([cxp - cl[:, 1] * SCALE, cyp - cl[:, 0] * SCALE]), (255, 255, 255), 3)
        dim = np.array(BG, np.uint16) * 7 // 10
        img[s - 54:] = (img[s - 54:].astype(np.uint16) * 3 // 10 + dim).astype(np.uint8)
        img[:28, :560] = (img[:28, :560].astype(np.uint16) * 3 // 10 + dim).astype(np.uint8)
        return img

    def _overview(self):
        if self.index - self.overview_tick < 20:
            return self.overview
        self.overview_tick = self.index
        rgb = self.grid.rgb
        seen = np.argwhere((rgb[::4, ::4] != np.array(pc.CLASS_RGB[pc.NEVER], np.uint8)).any(2)) * 4
        if len(seen) < 10:
            self.overview = None
            return None
        lo = np.maximum(seen.min(0) - 20, 0)
        hi = seen.max(0) + 24
        crop = rgb[lo[0]:hi[0], lo[1]:hi[1]][::-1]
        h, w = crop.shape[:2]
        k = 176 / max(h, w)
        small = cv2.resize(crop, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        self.overview = (small, lo, hi, k)
        return self.overview

    # ------------------------------------------------------------ plots
    def _plots(self):
        w, h = PLOT[2], PLOT[3]
        img = np.full((h, w, 3), PANEL, np.uint8)
        hist = list(self.hist)
        if len(hist) < 2:
            return img
        arr = np.array([[r[0]] + [np.nan if v is None else v for v in r[1:5]] for r in hist], float)
        xs = 44 + (w - 52) * (1 - (arr[-1, 0] - arr[:, 0]) / 40.)
        for top, ht, lim, ic, ia in [(16, 120, 1.2, 1, 2), (152, 120, 12., 3, 4)]:
            mid = top + ht // 2
            cv2.rectangle(img, (44, top), (w - 8, top + ht), (28, 44, 66), -1)
            cv2.line(img, (44, mid), (w - 8, mid), (60, 78, 100), 1)
            for col, c in [(ia, (210, 220, 230)), (ic, YELLOW)]:
                ys = mid - np.clip(arr[:, col] / lim, -1, 1) * (ht / 2 - 4)
                poly(img, np.column_stack([xs, ys]), c, 2)
        xi = xs.astype(int)
        for i in range(1, len(hist)):
            cv2.rectangle(img, (xi[i - 1], 280), (max(xi[i - 1] + 1, xi[i]), 288), pc.STATE_RGB[hist[i][5]], -1)
        return img

    # ------------------------------------------------------------ frame
    def frame(self, st):
        t = st['t']
        cmd, row, pose = st['cmd'], st['row'], st['pose']
        a = row['act']
        self.hist.append((t, cmd['v'], None if a is None else a['v'], math.degrees(cmd['w']),
                          None if a is None else a['w'], row['state']))
        frame = self.static.copy()
        for (x, y), im, full in [(CAM1, self.cam_raw, True), (CAM2, self.cam_seg, False)]:
            view = frame[y:y + CAM[1], x:x + CAM[0]]
            view[:] = im if im is not None else (24, 36, 56)
            self._cam_overlays(view, st, full)
        x0, y0, s = BEV
        frame[y0:y0 + s, x0:x0 + s] = self._bev(st)
        ov = self._overview()
        if ov is not None:
            small, lo, hi, k = ov
            h, w = small.shape[:2]
            ox, oy = x0 + 8, y0 + s - h - 62
            frame[oy - 2:oy + h + 2, ox - 2:ox + w + 2] = (60, 78, 100)
            frame[oy:oy + h, ox:ox + w] = small
            if pose is not None:
                ix = (math.floor(pose['x'] / self.grid.cell) - self.grid.k0[0] - lo[1]) * k
                iy = (hi[0] - (math.floor(pose['y'] / self.grid.cell) - self.grid.k0[1])) * k
                cv2.circle(frame, (int(ox + ix), int(oy + iy)), 4, (255, 255, 255), -1, cv2.LINE_AA)
        px0, py0, pw, ph = PLOT
        frame[py0:py0 + ph, px0:px0 + pw] = self._plots()
        self._panels(frame, st)
        self._text(frame, st)
        if self.encoder is not None:
            if self.encoder.poll() is not None:
                raise RuntimeError('Video encoder exited; see encode.log')
            self.encoder.stdin.write(frame.tobytes())
        while self.snapshot_times and t >= self.snapshot_times[0] - 1e-6:
            name = 'snapshot_%07.1f.png' % self.snapshot_times.pop(0)
            cv2.imwrite(str(self.out / name), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if self.index % 600 == 0 and self.encoder is not None:
            cv2.imwrite(str(self.out / 'preview_latest.jpg'), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.index += 1
        return frame

    def _panels(self, frame, st):
        cmd = st['cmd']
        x, y, w, h = CMD
        bx, by, bh = x + 360, y + 210, 150
        for i, val in enumerate([cmd['v_left'], cmd['v_right']]):
            cx = bx + i * 110
            cv2.rectangle(frame, (cx, by), (cx + 46, by + bh), (30, 46, 70), -1)
            cv2.line(frame, (cx - 6, by + bh // 2), (cx + 52, by + bh // 2), (90, 110, 135), 1)
            hh = int(np.clip(val / 1.0, -1, 1) * (bh / 2 - 2))
            col = GREEN if val >= 0 else ORANGE
            cv2.rectangle(frame, (cx + 4, by + bh // 2 - max(hh, 0)), (cx + 42, by + bh // 2 - min(hh, 0)), col, -1)
        dx, dy, r = x + 245, y + 290, 62
        cv2.ellipse(frame, (dx, dy), (r, r), 0, 180, 360, (40, 58, 84), 10, cv2.LINE_AA)
        kmax = 1 / self.geom.min_radius
        k = cmd['kappa'] if abs(cmd['v']) > .01 else 0.
        ang = math.radians(270 - np.clip(k / kmax, -1, 1) * 80)
        cv2.line(frame, (dx, dy), (int(dx + r * math.cos(ang)), int(dy + r * math.sin(ang))), YELLOW, 5, cv2.LINE_AA)
        cv2.circle(frame, (dx, dy), 7, YELLOW, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x + 16, y + 42), (x + 26, y + 92), pc.STATE_RGB[st['row']['state']], -1)

    def _text(self, F, st):
        T = self.T
        t, cmd, row, pose = st['t'], st['cmd'], st['row'], st['pose']
        T(F, (W - 380, 6), mmss(t) + ' / ' + mmss(self.duration), self.b[30], AMBER)
        ci = self.cam_info
        if ci is None:
            T(F, (CAM1[0] + 12, CAM1[1] + 10), '无相机画面（保存轨迹开发模式或录包尚无图像）', self.f[16], MUTED)
        else:
            age = (st['tau'] - ci['record_ns']) / 1e9
            msg = '图像接收 %.1f s 前 · 分割 %d ms' % (age, round(ci['seg_ms'] or 0))
            if age > self.cfg['timing']['camera_stale_s']:
                msg = '源图像中断 %.0f s，保留最近图像；没有补造观测' % age
            cv2.rectangle(F, (CAM2[0] + 6, CAM2[1] + 6), (CAM2[0] + 360, CAM2[1] + 30), (7, 17, 29), -1)
            T(F, (CAM2[0] + 12, CAM2[1] + 8), msg, self.f[14], AMBER if age > 1 else TEXT)
        lx, ly = CAM1[0] + 8, CAM1[1] + CAM[1] - 26
        cv2.rectangle(F, (lx - 4, ly - 2), (lx + 586, ly + 22), (7, 17, 29), -1)
        for i, (c, n) in enumerate([(CYAN, '割台延伸线(实际)'), (MAGENTA, '规划割台左右边'), (YELLOW, '命令预测刀口 8 s'), (GREEN, '作物边界')]):
            cv2.rectangle(F, (lx + i * 146, ly + 8), (lx + i * 146 + 16, ly + 12), c, -1)
            T(F, (lx + i * 146 + 22, ly), n, self.f[14], TEXT)
        x0, y0, s = BEV
        mp = row['map']
        T(F, (x0 + 330, y0 - 24), '更新 %d 次 · 图像→入图 %s s' % (mp['updates'], '—' if mp['lat'] is None else '%.2f' % mp['lat']),
          self.f[14], MUTED)
        bnd = row.get('bnd') or {}
        unk = '' if bnd.get('unk') is None else ' · 30 m 内未知 %.1f%%' % (100 * bnd['unk'])
        T(F, (x0 + 8, y0 + 4), ('前方 ↑ · 圈距 10 m · 降饱和 = 规整推断格' if self.grid.use_reg else '前方 ↑ · 圈距 10 m · 白框为车体/割台') + unk,
          self.f[14], TEXT)
        if pose is None:
            T(F, (x0 + 170, y0 + 300), '定位不可用：保留地图，不推算车辆位置', self.f[17], AMBER)
        for i, (k, n) in enumerate([(pc.RICE, '未收水稻'), (pc.HARVESTED, '已收获'), (pc.SWEPT, '执行扫掠'), (pc.ROAD, '道路'),
                                    (pc.BLOCKED, '不可通行'), (None, '安全带'), (pc.UNKNOWN, '未知')]):
            px = x0 + 12 + i * 89
            cv2.rectangle(F, (px, y0 + s - 21), (px + 12, y0 + s - 9), KEEPOUT if k is None else pc.CLASS_RGB[k], -1)
            T(F, (px + 17, y0 + s - 25), n, self.f[14], TEXT)
        for i, (c, n) in enumerate([(MAGENTA, '规划·割'), (SKY, '规划·抬台'), (ORANGE, '规划·后退'), (YELLOW, '命令预测'),
                                    (GREEN, '作物边界'), (CYAN, '割台延伸')]):
            px = x0 + 12 + i * 104
            cv2.rectangle(F, (px, y0 + s - 44), (px + 12, y0 + s - 39), c, -1)
            T(F, (px + 17, y0 + s - 51), n, self.f[14], TEXT)
        px0, py0, pw, ph = PLOT
        T(F, (px0 + 4, py0 + 16), 'v', self.f[15], TEXT)
        T(F, (px0 + 4, py0 + 152), 'ω', self.f[15], TEXT)
        T(F, (px0 + 2, py0 + 34), '±1.2', self.f[13], MUTED)
        T(F, (px0 + 2, py0 + 170), '±12', self.f[13], MUTED)
        # command panel
        x, y, w, h = CMD
        P = self.cfg['planning']
        state = row['state']
        T(F, (x + 36, y + 40), pc.STATE_LABELS[state], self.b[30], pc.STATE_RGB[state])
        reason = row['reason'] or ''
        T(F, (x + 36, y + 80), reason[:40], self.f[15], TEXT)
        T(F, (x + 36, y + 100), reason[40:80], self.f[15], TEXT)
        v = cmd['v']
        T(F, (x + 24, y + 160), '%+.2f' % v, self.b[34], YELLOW)
        T(F, (x + 140, y + 176), 'm/s · ' + ('前进' if v > .005 else '后退' if v < -.005 else '停车'), self.f[17], TEXT)
        w_deg = math.degrees(cmd['w'])
        T(F, (x + 24, y + 234), '%+.1f' % w_deg, self.b[34], YELLOW)
        T(F, (x + 140, y + 250), '°/s · ' + ('左转' if w_deg > .05 else '右转' if w_deg < -.05 else '直行'), self.f[17], TEXT)
        R = cmd['radius']
        T(F, (x + 24, y + 290), '转弯半径 ' + ('∞' if R is None or abs(R) > 500 else '%.1f m' % abs(R)), self.f[15], TEXT)
        T(F, (x + 24, y + 310), '≥ %.0f m · 不原地转向' % self.geom.min_radius, self.f[13], MUTED)
        for i, val in enumerate([cmd['v_left'], cmd['v_right']]):
            T(F, (x + 354 + i * 110, y + 364), '%+.2f' % val, self.b[19], TEXT)
        head = st['header']
        T(F, (x + 24, y + 350), HEADER_TEXT[head], self.b[22], GREEN if head == '工作' else AMBER if head == '抬升' else MUTED)
        rc = row['cmd']
        planline = ''
        if row.get('man'):
            m = row['man']
            planline = '计划 #%d %s · %s · R%.0f · 段 %s/%s%s' % (
                m['id'], '转角' if m['kind'] == 'CORNER' else '寻边', m['word'], m['R'], (rc['seg'] or 0) + 1, rc['segs'],
                ' · 剩 %.1f m' % rc['rem'] if rc['rem'] is not None else '')
        elif row.get('path'):
            planline = '沿边局部路径 · 前视 %.1f m · 剩 %.1f m' % ((cmd.get('lookahead') or 0), rc['rem'] or 0)
        T(F, (x + 24, y + 410), planline[:46], self.f[15], TEXT)
        T(F, (x + 24, y + 432), (rc['note'] or (row.get('replan') or ''))[:44], self.f[15], AMBER)
        T(F, (x + 104, y + 457), st['c8']['walk'], self.mono, MUTED)
        T(F, (x + 104, y + 476), st['c8']['steer_frame'], self.mono, MUTED)
        if not st['c8']['valid']:
            T(F, (x + 470, y + 474), '协议层拒绝', self.f[14], RED)
        # vehicle state
        x, y, w, h = STATE
        a = row['act']
        items = []
        if a is None:
            items.append(('定位', row.get('pose_reason') or '不可用', RED))
        else:
            items += [('实际速度', '%+.2f m/s' % a['v'], TEXT), ('实际角速度', '%+.1f °/s' % a['w'], TEXT),
                      ('左/右履带(反算)', '%+.2f / %+.2f m/s' % (a['vl'], a['vr']), TEXT),
                      ('航向(ENU)', '%.1f°' % a['yaw'], TEXT),
                      ('车辆中心 C', 'E %.1f  N %.1f m' % (a['x'], a['y']), TEXT),
                      ('定位链 / 时延', '#%d · %d ms' % (a['chain'], round(a['age'] * 1000)), TEXT),
                      ('质量门控', '通过' if a['q'] else '未通过', GREEN if a['q'] else RED)]
        e = row.get('edge')
        if e:
            ov = e['ov']
            items.append(('刀口右端→作物边界', '%+.2f m（目标 +%.2f）' % (ov, P['overlap_m']),
                          GREEN if abs(ov - P['overlap_m']) < .15 else AMBER))
            items.append(('偏差解释', ('漏割风险 %.2f m' % -ov) if ov < 0 else ('多压已收侧 %.2f m' % (ov - P['overlap_m']))
                          if ov > P['overlap_m'] + .15 else '接近目标重叠', MUTED))
        else:
            items.append(('作物边界', '未检测到有效边界', MUTED))
        tr = row.get('track')
        if tr:
            items.append(('实际偏离规划', '横向 %+.2f m · 航向 %+.1f°' % (tr['lateral'], tr['heading']), TEXT))
            items.append(('命令−实际', 'Δv %+.2f m/s · Δω %+.1f °/s' % (tr['dv'], tr['dw']), TEXT))
        items.append(('算力 (Jetson)', '分割 %s · 建图 %s · 规划 %d · 控制 %.1f ms' % (
            '—' if mp['seg_ms'] is None else '%d' % round(mp['seg_ms']), '—' if mp['map_ms'] is None else '%d' % round(mp['map_ms']),
            round(row['ms']['plan']), row['ms']['ctrl']), MUTED))
        if bnd.get('clr') is not None:
            req, clr, pc_ = bnd['req'], bnd['clr'], bnd.get('pclr')
            fmt = lambda v: ('压入 %.2f m' % -v) if v < 0 else '%.2f m' % min(v, 9.99)
            path = '' if pc_ is None else ' · 路径 ' + fmt(pc_)
            items.append(('不可通行边界余量', '%s（要求 ≥ %.2f）%s' % (fmt(clr), req, path),
                          RED if clr < req - .13 else AMBER if clr < req + .3 else GREEN))
        else:
            items.append(('割台反馈', '录包无割台/作业反馈；扫掠按前进推断', MUTED))
        for i, (k, val, col) in enumerate(items):
            yy = y + 44 + i * 33
            T(F, (x + 24, yy), k, self.f[15], MUTED)
            T(F, (x + 196, yy - 2), val, self.f[17], col)

    def close(self):
        if self.encoder is not None:
            self.encoder.stdin.close()
            code = self.encoder.wait(timeout=600)
            self.log.close()
            if code:
                raise RuntimeError('Video encoding failed (%s)' % code)
