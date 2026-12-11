#!/usr/bin/env python3
"""Bounded rectangular coverage with exact forward/reverse bicycle primitives.

Standalone, standard-library-only planning and kinematic path replay. This is a
restricted turn-template planner, not a general Reeds-Shepp shortest-path solver.
The rear axle midpoint is the pose reference; yaw always describes the body.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DemoConfig:
    length: float = 60.0
    width: float = 36.0
    headland: float = 10.0
    side_margin: float = 5.0
    swath_width: float = 3.0
    overlap: float = 0.10
    wheelbase: float = 2.8
    max_steer_deg: float = 35.0
    body_front: float = 3.6
    body_rear: float = 1.0
    body_width: float = 2.4
    safety_margin: float = 0.2
    sample_spacing: float = 0.10
    forward_speed: float = 1.0
    reverse_speed: float = 0.5

    @property
    def radius(self):
        return self.wheelbase / math.tan(math.radians(self.max_steer_deg))

    @property
    def footprint_width(self):
        # Conservative bounding rectangle includes the example cutting width.
        return max(self.body_width, self.swath_width)

    def validate(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("All parameters must be finite numbers")
        positive = (self.length, self.width, self.headland, self.swath_width,
                    self.wheelbase, self.body_front, self.body_rear,
                    self.body_width, self.sample_spacing,
                    self.forward_speed, self.reverse_speed)
        if min(positive) <= 0:
            raise ValueError("Dimensions, spacing and speed magnitudes must be positive")
        if not 0 < self.max_steer_deg < 80 or not 0 <= self.overlap < 1:
            raise ValueError("Require 0 < max_steer_deg < 80 and 0 <= overlap < 1")
        if min(self.side_margin, self.safety_margin) < 0:
            raise ValueError("Margins must be nonnegative")
        if self.body_front < self.wheelbase:
            raise ValueError("body_front must include the front axle")
        if self.length <= 2 * self.headland:
            raise ValueError("Headlands leave no working length")
        if self.width - 2 * self.side_margin < self.swath_width:
            raise ValueError("Side margins leave less than one swath")


def propagate(pose, signed_distance, curvature):
    """Exact integration of dx/ds=cos(yaw), dy/ds=sin(yaw), dyaw/ds=k."""
    x, y, yaw = pose
    next_yaw = yaw + signed_distance * curvature
    if abs(curvature) < 1e-12:
        return (x + signed_distance * math.cos(yaw),
                y + signed_distance * math.sin(yaw), yaw)
    return (x + (math.sin(next_yaw) - math.sin(yaw)) / curvature,
            y + (math.cos(yaw) - math.cos(next_yaw)) / curvature, next_yaw)


def footprint(pose, cfg):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + a * c - b * s, y + a * s + b * c)
            for a in (-cfg.body_rear, cfg.body_front)
            for b in (-cfg.footprint_width / 2, cfg.footprint_width / 2)]


def swept_clearance(start, distance, curvature, cfg):
    """Exact rectangle/wall clearance over a constant-curvature primitive.

    Check endpoints AND every corner's x/y extrema on the arc. Collision safety
    is independent of the spacing used to display/export the path.
    """
    poses = [start, propagate(start, distance, curvature)]
    if abs(curvature) >= 1e-12:
        lo, hi = sorted((start[2], poses[-1][2]))
        for a in (-cfg.body_rear, cfg.body_front):
            for b in (-cfg.footprint_width / 2, cfg.footprint_width / 2):
                for phase in (math.atan2(1 / curvature - b, a),
                              math.atan2(-a, 1 / curvature - b)):
                    for n in range(math.ceil((lo - phase) / math.pi),
                                   math.floor((hi - phase) / math.pi) + 1):
                        angle = phase + n * math.pi
                        poses.append(propagate(start, (angle - start[2]) / curvature,
                                               curvature))
    return min(min(x, cfg.length - x, y, cfg.width - y)
               for pose in poses for x, y in footprint(pose, cfg))


def turn_controls(gap, radius, side):
    """Join parallel opposing rows at the same x: (0,0,0)->(0,side*gap,side*pi).

    For gap < 2R, use F-left / R-right / F-left (mirrored for side=-1).
    Let a=acos((2R-gap)/(4R)), b=pi-2a. Signed arc lengths are Ra,-Rb,Ra.
    This family connects the poses exactly without violating radius R.
    Wider rows use a forward semicircle of radius gap/2.
    """
    if gap <= 0 or radius <= 0 or side not in (-1, 1):
        raise ValueError("Require positive gap/radius and side +/-1")
    if gap >= 2 * radius:
        return [(math.pi * gap / 2, side * 2 / gap)]
    a = math.acos((2 * radius - gap) / (4 * radius))
    b = math.pi - 2 * a
    return [(radius * a, side / radius),
            (-radius * b, -side / radius),
            (radius * a, side / radius)]


def plan(cfg):
    cfg.validate()
    available = cfg.width - 2 * cfg.side_margin - cfg.swath_width
    effective = cfg.swath_width * (1 - cfg.overlap)
    count = max(1, math.ceil(available / effective) + 1)
    if count > 1000:
        raise ValueError("Demo limited to 1000 rows; reduce width or overlap")
    centers = [cfg.side_margin + cfg.swath_width / 2 +
               (available * i / (count - 1) if count > 1 else 0)
               for i in range(count)]
    pose = (cfg.headland, centers[0], 0.0)
    start_pose = pose
    samples, segments = [], []
    cumulative = 0.0

    def append(distance, curvature, kind, row):
        nonlocal pose, cumulative
        clearance = swept_clearance(pose, distance, curvature, cfg)
        if clearance < cfg.safety_margin - 1e-9:
            raise ValueError(
                f"Infeasible {kind} at row {row}: swept footprint clearance "
                f"{clearance:.3f} m < safety margin {cfg.safety_margin:.3f} m; "
                "increase headland/side_margin or change vehicle geometry")
        n = max(1, math.ceil(abs(distance) / cfg.sample_spacing))
        if len(samples) + n + 1 > 1_000_000:
            raise ValueError("Demo limited to 1 million samples; increase sample_spacing")
        gear = 1 if distance > 0 else -1
        steer = math.atan(cfg.wheelbase * curvature)
        switching = bool(samples and samples[-1]["gear"] != gear)
        if switching:
            samples[-1].update(stop_required=True, speed_mps=0.0)
        first = len(samples)
        for i in range(n + 1):
            x, y, yaw = propagate(pose, distance * i / n, curvature)
            stop = i == 0 and (switching or not samples)
            samples.append(dict(
                x=x, y=y, yaw=yaw, gear=gear, curvature=curvature,
                steer_rad=steer, s_m=cumulative + abs(distance) * i / n,
                speed_mps=0.0 if stop else
                (cfg.forward_speed if gear > 0 else -cfg.reverse_speed),
                stop_required=stop, segment=len(segments), kind=kind, row=row))
        segments.append(dict(
            kind=kind, row=row, gear=gear, signed_length_m=distance,
            curvature=curvature, steer_rad=steer, first=first,
            last=len(samples) - 1, swept_clearance_m=clearance))
        cumulative += abs(distance)
        pose = (samples[-1]["x"], samples[-1]["y"], samples[-1]["yaw"])

    for row in range(count):
        append(cfg.length - 2 * cfg.headland, 0.0, "harvest", row)
        if row + 1 < count:
            side = 1 if row % 2 == 0 else -1
            for distance, curvature in turn_controls(
                    centers[row + 1] - centers[row], cfg.radius, side):
                append(distance, curvature, "turn", row)
            target_x = cfg.length - cfg.headland if row % 2 == 0 else cfg.headland
            target_yaw = math.pi if row % 2 == 0 else 0.0
            if (math.hypot(pose[0] - target_x, pose[1] - centers[row + 1]) > 1e-7
                    or abs(math.remainder(pose[2] - target_yaw, 2 * math.pi)) > 1e-7):
                raise ValueError("Turn template did not reach next row pose")
    samples[-1].update(stop_required=True, speed_mps=0.0)
    reverse = sum(-s["signed_length_m"] for s in segments if s["gear"] < 0)
    switches = sum(a["gear"] != b["gear"] for a, b in zip(segments, segments[1:]))
    metrics = dict(
        rows=count, turning_radius_m=cfg.radius, path_length_m=cumulative,
        forward_length_m=cumulative - reverse, reverse_length_m=reverse,
        gear_changes=switches, min_swept_boundary_clearance_m=min(
            s["swept_clearance_m"] for s in segments),
        start_pose=list(start_pose), end_pose=list(pose),
        nominal_work_area_m2=(cfg.length - 2 * cfg.headland)
        * (cfg.width - 2 * cfg.side_margin),
        coverage_scope="Interior nominal swath strips only; headlands/side margins excluded")
    return dict(config=asdict(cfg), metrics=metrics, segments=segments, samples=samples)


def render_svg(result):
    cfg = DemoConfig(**result["config"])
    scale = 12
    def xy(x, y):
        return 40 + x * scale, 30 + (cfg.width - y) * scale
    width, height = cfg.length * scale + 80, cfg.width * scale + 100
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             'role="img" aria-label="Forward and reverse coverage path">',
             '<rect width="100%" height="100%" fill="#f8fafc"/>',
             f'<rect x="40" y="30" width="{cfg.length*scale}" '
             f'height="{cfg.width*scale}" fill="white" stroke="#334155" stroke-width="2"/>']
    wx, wy = xy(cfg.headland, cfg.width - cfg.side_margin)
    parts.append(f'<rect x="{wx}" y="{wy}" width="{(cfg.length-2*cfg.headland)*scale}" '
                 f'height="{(cfg.width-2*cfg.side_margin)*scale}" fill="#e5f2e6"/>')
    for seg in result["segments"]:
        color = "#d97706" if seg["gear"] < 0 else (
            "#16803c" if seg["kind"] == "harvest" else "#2563eb")
        coords = " ".join(f"{xy(p['x'], p['y'])[0]:.3f},{xy(p['x'], p['y'])[1]:.3f}"
                          for p in result["samples"][seg["first"]:seg["last"]+1])
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                     'stroke-width="2"/>')
        p = result["samples"][seg["first"]]
        if p["stop_required"] and seg["first"] > 0:
            x, y = xy(p["x"], p["y"])
            parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="#dc2626"/>')
    for name, p in (("START", result["samples"][0]), ("END", result["samples"][-1])):
        x, y = xy(p["x"], p["y"])
        parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#111827"/>'
                     f'<text x="{x+6}" y="{y-6}" font-size="12">{name}</text>')
    parts.append(f'<text x="40" y="{height-28}" font-family="sans-serif" font-size="13">'
                 'Green: harvest | Blue: forward turn | Orange: reverse | Red: stop / shift</text></svg>')
    return "\n".join(parts)


HTML = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>收获路线 · 倒车规划验证</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:16px system-ui;margin:24px auto;max-width:1100px;padding:0 20px;background:#f8fafc;color:#17324d}
h1{font-size:25px}button,select{padding:8px 14px;margin:4px;border:1px solid #cbd5e1;border-radius:6px;background:white}
canvas{width:100%;background:white;border:1px solid #cbd5e1;border-radius:10px}input{width:100%}
.cards{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}.card{padding:12px 18px;background:white;border-radius:8px}
.muted{color:#64748b;font-size:14px}#state{min-height:28px;font-variant-numeric:tabular-nums}</style>
<h1>空白田块中的收获路线：前进与倒车</h1>
<p>绿色：作业直线　蓝色：前进转弯　橙色：倒车　红点：停车换向　灰色车体箭头：车头朝向</p>
<div id="metrics" class="cards"></div><canvas id="view" width="1200" height="720"></canvas>
<div><button id="play">播放</button><button id="reset">回到起点</button>
<label>播放倍率 <select id="rate"><option>1</option><option>5</option><option selected>10</option><option>20</option></select></label></div>
<input id="scrub" type="range" min="0" value="0" step="1"><p id="state"></p>
<p class="muted">低速自行车运动学路径回放；播放在换向点短暂停留。速度是参考值，尚未进行加减速、转向速率或闭环跟踪仿真。
浅绿色为名义作业区，边缘留作机动空间；本案例不验证作物碾压约束，也不统计全田收获率。单位：米、度。</p>
<script>
const D=__DATA__, C=D.config, P=D.samples, S=D.segments, M=D.metrics;
const canvas=document.getElementById('view'),ctx=canvas.getContext('2d'),scrub=document.getElementById('scrub');
const scale=Math.min((canvas.width-100)/C.length,(canvas.height-100)/C.width);
const ox=(canvas.width-C.length*scale)/2,oy=(canvas.height-C.width*scale)/2;
const xy=(x,y)=>[ox+x*scale,oy+(C.width-y)*scale];
document.getElementById('metrics').innerHTML=[['作业行',M.rows],['最小转弯半径',M.turning_radius_m.toFixed(2)+' m'],
['总路径',M.path_length_m.toFixed(1)+' m'],['倒车距离',M.reverse_length_m.toFixed(1)+' m'],
['换向',M.gear_changes+' 次'],['车体距边界最小值',M.min_swept_boundary_clearance_m.toFixed(2)+' m']]
.map(([a,b])=>`<div class="card">${a}<br><b>${b}</b></div>`).join('');
scrub.max=P.length-1;
function line(points,color,width){ctx.beginPath();points.forEach((p,i)=>{const [x,y]=xy(p.x,p.y);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()}
function draw(index){const p=P[index];ctx.clearRect(0,0,canvas.width,canvas.height);
const [wx,wy]=xy(C.headland,C.width-C.side_margin);ctx.fillStyle='#e5f2e6';ctx.fillRect(wx,wy,(C.length-2*C.headland)*scale,(C.width-2*C.side_margin)*scale);
ctx.strokeStyle='#e2e8f0';ctx.lineWidth=1;ctx.font='13px system-ui';ctx.fillStyle='#64748b';
for(let x=0;x<=C.length;x+=5){let [a,b]=xy(x,0),[c,d]=xy(x,C.width);ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.stroke();ctx.fillText(x,a-6,b+20)}
for(let y=0;y<=C.width;y+=5){let [a,b]=xy(0,y),[c,d]=xy(C.length,y);ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.stroke();ctx.fillText(y,a-30,b+5)}
ctx.strokeStyle='#334155';ctx.lineWidth=2;ctx.strokeRect(ox,oy,C.length*scale,C.width*scale);
for(const s of S){line(P.slice(s.first,s.last+1),s.gear<0?'#d97706':s.kind==='harvest'?'#16803c':'#2563eb',2);
if(s.first>0&&P[s.first].stop_required){let [x,y]=xy(P[s.first].x,P[s.first].y);ctx.beginPath();ctx.arc(x,y,3,0,2*Math.PI);ctx.fillStyle='#dc2626';ctx.fill()}}
for(const [name,q] of [['起点',P[0]],['终点',P[P.length-1]]]){const [x,y]=xy(q.x,q.y);ctx.fillStyle='#111827';ctx.fillText(name,x+8,y-8)}
const [x,y]=xy(p.x,p.y);ctx.save();ctx.translate(x,y);ctx.rotate(-p.yaw);
const fw=Math.max(C.body_width,C.swath_width);ctx.fillStyle='#64748b88';ctx.strokeStyle='#334155';ctx.lineWidth=2;
ctx.fillRect(-C.body_rear*scale,-fw/2*scale,(C.body_front+C.body_rear)*scale,fw*scale);
ctx.strokeRect(-C.body_rear*scale,-fw/2*scale,(C.body_front+C.body_rear)*scale,fw*scale);
ctx.strokeStyle='#111827';ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(C.body_front*scale,0);ctx.lineTo((C.body_front-.6)*scale,-.4*scale);ctx.moveTo(C.body_front*scale,0);ctx.lineTo((C.body_front-.6)*scale,.4*scale);ctx.stroke();ctx.restore();
document.getElementById('state').textContent=`${p.stop_required?'停车点 · ':''}${p.gear>0?'前进':'倒车'} | ${p.kind==='harvest'?'收获段':'转弯段'} | x=${p.x.toFixed(2)}, y=${p.y.toFixed(2)}, 车头=${(p.yaw*180/Math.PI).toFixed(1)}° | 转角=${(p.steer_rad*180/Math.PI).toFixed(1)}° | 参考速度=${p.speed_mps.toFixed(1)} m/s | 路程=${p.s_m.toFixed(1)} m`;
scrub.value=index;}
let index=0,running=false,last=0,acc=0;
function pause(){running=false;document.getElementById('play').textContent='播放'}
document.getElementById('play').onclick=()=>{if(index===P.length-1)index=0;running=!running;last=0;acc=0;document.getElementById('play').textContent=running?'暂停':'播放';draw(index)};
document.getElementById('reset').onclick=()=>{pause();index=0;acc=0;draw(index)};
scrub.oninput=()=>{pause();index=+scrub.value;acc=0;draw(index)};
function frame(t){if(running&&last){acc+=(t-last)/1000*(+document.getElementById('rate').value);
while(index<P.length-1){const p=P[index],q=P[index+1],ds=q.s_m-p.s_m;
const hold=p.stop_required&&p.gear!==q.gear?1:0;
const duration=hold+ds/(q.gear>0?C.forward_speed:C.reverse_speed);
if(acc<duration)break;acc-=duration;index++;}draw(index);if(index===P.length-1)pause();}last=t;requestAnimationFrame(frame)}
draw(0);requestAnimationFrame(frame);
</script></html>'''


def write_outputs(result, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "trajectory.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(result["metrics"], indent=2), encoding="utf-8")
    with (output / "trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["samples"][0]))
        writer.writeheader()
        writer.writerows(result["samples"])
    (output / "preview.svg").write_text(render_svg(result), encoding="utf-8")
    (output / "preview.html").write_text(
        HTML.replace("__DATA__", json.dumps(result, separators=(",", ":"))), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON with DemoConfig parameters")
    parser.add_argument("--output", type=Path, default=Path("data/planning/reversible_demo"))
    args = parser.parse_args()
    try:
        cfg = DemoConfig(**json.loads(args.config.read_text(encoding="utf-8"))) if args.config else DemoConfig()
        result = plan(cfg)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    write_outputs(result, args.output)
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
    print("Preview:", (args.output / "preview.html").resolve())


if __name__ == "__main__":
    main()
