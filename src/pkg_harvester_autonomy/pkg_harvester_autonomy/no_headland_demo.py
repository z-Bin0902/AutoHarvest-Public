#!/usr/bin/env python3
"""Harvest-state-aware opening and coverage on an initially uncut rectangle.

No initially cleared headlands. Only the initial body/header footprint is free.
Forward cutter sweeps clear crop; reversing cannot create free space.
Crop checks use a cell-centre grid and <= sample_spacing motion increments.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

try:
    from .reversible_coverage_demo import propagate, swept_clearance, turn_controls
except ImportError:
    from reversible_coverage_demo import propagate, swept_clearance, turn_controls


@dataclass(frozen=True)
class Config:
    length: float = 60.0
    width: float = 36.0
    wheelbase: float = 2.0
    max_steer_deg: float = 26.56505117707799
    body_front: float = 2.2
    body_rear: float = 0.6
    body_width: float = 1.8
    header_forward: float = 2.4
    header_depth: float = 0.4
    swath_width: float = 4.5
    overlap: float = 0.1
    safety_margin: float = 0.1
    sample_spacing: float = 0.05
    crop_resolution: float = 0.1
    forward_speed: float = 1.0
    reverse_speed: float = 0.5

    @property
    def radius(self):
        return self.wheelbase / math.tan(math.radians(self.max_steer_deg))

    def validate(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Parameters must be finite")
        if min(v for k, v in asdict(self).items() if k not in
               ("overlap", "safety_margin")) <= 0:
            raise ValueError("Dimensions, speeds and resolutions must be positive")
        if not 0 <= self.overlap < 0.5 or not 0 < self.max_steer_deg < 80:
            raise ValueError("Invalid overlap or steering limit")
        if self.safety_margin < 0 or self.body_front < self.wheelbase:
            raise ValueError("Invalid safety margin or axle geometry")
        if self.header_forward - self.header_depth/2 < self.body_front - 1e-9:
            raise ValueError("Header must be ahead of the body")
        if self.swath_width <= self.body_width:
            raise ValueError("Opening example requires a header wider than the body")
        if self.crop_resolution > 0.25 or self.sample_spacing > 0.1:
            raise ValueError("Use crop_resolution <= 0.25 m, sample_spacing <= 0.1 m")


def rectangle(pose, xlo, xhi, width):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x+a*c-b*s, y+a*s+b*c) for a, b in
            ((xlo, -width/2), (xhi, -width/2), (xhi, width/2), (xlo, width/2))]


def convex_hull(points):
    points = sorted(set(points))
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower, upper = [], []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


class Scene:
    def __init__(self, cfg):
        cfg.validate()
        self.cfg = cfg
        r, w, f = cfg.radius, cfg.swath_width, cfg.header_forward+cfg.header_depth/2
        # A geometric path offset, NOT an initially cleared area.
        self.outer_offset = math.hypot(r+w/2, f)-r+cfg.safety_margin
        self.pose = (cfg.body_rear+cfg.safety_margin, self.outer_offset, 0.0)
        self.xs = np.arange(cfg.crop_resolution/2, cfg.length, cfg.crop_resolution)
        self.ys = np.arange(cfg.crop_resolution/2, cfg.width, cfg.crop_resolution)
        if len(self.xs)*len(self.ys) > 2_000_000:
            raise ValueError("Example limited to 2 million crop cells")
        self.first_cut = np.full((len(self.ys), len(self.xs)), -1, dtype=np.int32)
        self.samples, self.segments = [], []
        self.distance = 0.0
        self.clearances = []
        # Only the actual two component footprints are initially crop-free.
        for polygon in self.components(self.pose):
            iy, ix = self.cells(polygon)
            self.first_cut[iy, ix] = 0
        self.initial_clear = int(np.count_nonzero(self.first_cut == 0))
        self.add_sample(0, 0, "initial", True)

    def components(self, pose):
        c = self.cfg
        return [rectangle(pose, -c.body_rear, c.body_front, c.body_width),
                rectangle(pose, c.header_forward-c.header_depth/2,
                          c.header_forward+c.header_depth/2, c.swath_width)]

    def cells(self, polygon):
        vertices = np.asarray(polygon)
        x0, y0 = vertices.min(axis=0)
        x1, y1 = vertices.max(axis=0)
        ix = np.flatnonzero((self.xs >= x0-1e-9) & (self.xs <= x1+1e-9))
        iy = np.flatnonzero((self.ys >= y0-1e-9) & (self.ys <= y1+1e-9))
        xx, yy = np.meshgrid(self.xs[ix], self.ys[iy])
        inside = np.ones(xx.shape, dtype=bool)
        for a, b in zip(polygon, polygon[1:]+polygon[:1]):
            inside &= (b[0]-a[0])*(yy-a[1])-(b[1]-a[1])*(xx-a[0]) >= -1e-9
        yi, xi = np.nonzero(inside)
        return iy[yi], ix[xi]

    def add_sample(self, gear, curvature, phase, stop=False):
        self.samples.append(dict(x=self.pose[0], y=self.pose[1], yaw=self.pose[2],
                                 gear=gear, curvature=curvature,
                                 steer_rad=math.atan(self.cfg.wheelbase*curvature),
                                 s_m=self.distance, phase=phase, stop_required=stop,
                                 speed_mps=0.0 if stop else (self.cfg.forward_speed
                                 if gear > 0 else -self.cfg.reverse_speed),
                                 harvested_cells=int(np.count_nonzero(self.first_cut > 0))))

    def move(self, distance, curvature=0.0, phase="opening"):
        if abs(distance) < 1e-8:
            return
        cfg = self.cfg
        if abs(curvature) > 1/cfg.radius+1e-9:
            raise ValueError("Curvature exceeds vehicle steering limit")
        # Reuse exact continuous wall check with a conservative combined rectangle.
        from types import SimpleNamespace
        envelope = SimpleNamespace(length=cfg.length, width=cfg.width,
                                   body_front=cfg.header_forward+cfg.header_depth/2,
                                   body_rear=cfg.body_rear,
                                   footprint_width=max(cfg.body_width, cfg.swath_width))
        clearance = swept_clearance(self.pose, distance, curvature, envelope)
        if clearance < cfg.safety_margin-1e-8:
            raise ValueError(f"Boundary violation in {phase}: clearance={clearance:.3f} m")
        gear = 1 if distance > 0 else -1
        if self.samples[-1]["gear"] not in (0, gear):
            self.samples[-1]["stop_required"] = True
            self.samples[-1]["speed_mps"] = 0.0
        self.add_sample(gear, curvature, phase, self.samples[-1]["stop_required"])
        first = len(self.samples)-1
        n = max(1, math.ceil(abs(distance)/cfg.sample_spacing))
        start = self.pose
        for i in range(1, n+1):
            newpose = propagate(start, distance*i/n, curvature)
            previous, current = self.components(self.pose), self.components(newpose)
            newly_cut = (np.array([], dtype=int), np.array([], dtype=int))
            if gear > 0:
                iy, ix = self.cells(convex_hull(previous[1]+current[1]))
                new = self.first_cut[iy, ix] < 0
                newly_cut = (iy[new], ix[new])
                self.first_cut[newly_cut] = len(self.samples)
            # Body is always crop-constrained. Raised header on reverse must also
            # remain over harvested cells; reverse never clears crop.
            for component in range(1 if gear > 0 else 2):
                iy, ix = self.cells(convex_hull(previous[component]+current[component]))
                blocked = self.first_cut[iy, ix] < 0
                if np.any(blocked):
                    self.first_cut[newly_cut] = -1
                    j = int(np.flatnonzero(blocked)[0])
                    raise ValueError(
                        f"Uncut crop blocks {phase}, gear={gear}, pose="
                        f"({newpose[0]:.2f},{newpose[1]:.2f},{math.degrees(newpose[2]):.1f}deg), "
                        f"crop=({self.xs[ix[j]]:.2f},{self.ys[iy[j]]:.2f})")
            self.pose = newpose
            self.distance += abs(distance)/n
            self.add_sample(gear, curvature, phase)
        self.segments.append(dict(first=first, last=len(self.samples)-1, gear=gear,
                                  curvature=curvature, signed_length_m=distance,
                                  phase=phase, swept_clearance_m=clearance))
        self.clearances.append(clearance)

    def straight_to(self, value, axis, phase):
        direction = math.cos(self.pose[2]) if axis == 0 else math.sin(self.pose[2])
        if abs(abs(direction)-1) > 1e-8:
            raise ValueError("Straight target must lie along current cardinal heading")
        self.move((value-self.pose[axis])/direction, 0, phase)


def plan(cfg):
    scene = Scene(cfg)
    r = cfg.radius
    spacing = cfg.swath_width*(1-cfg.overlap)
    m = scene.outer_offset
    if min(cfg.length, cfg.width) <= 2*(m+spacing+r)+cfg.swath_width:
        raise ValueError("Field too small for this two-lap opening template")
    front = cfg.header_forward+cfg.header_depth/2+cfg.safety_margin
    for lap in range(2):
        margin = m+lap*spacing
        phase = f"opening_{lap+1}"
        # Harvest to each boundary first, then reverse in the cut strip to make
        # a forward harvesting quarter-turn. The corner is NOT initially empty.
        for axis, limit, turn_start in (
                (0, cfg.length-front, cfg.length-margin-r),
                (1, cfg.width-front, cfg.width-margin-r),
                (0, front, margin+r),
                (1, front, margin+r)):
            scene.straight_to(limit, axis, phase)
            scene.straight_to(turn_start, axis, phase)
            scene.move(math.pi*r/2, 1/r, phase)
        if lap == 0:
            # Harvesting S transition into the second perimeter pass.
            a = math.acos(1-spacing/(2*r))
            scene.move(r*a, 1/r, "open_next_band")
            scene.move(r*a, -1/r, "open_next_band")

    # The opening passes have now cut the turning space needed by interior rows.
    margin = m+spacing
    xlo, xhi = margin+r/2, cfg.length-margin-r/2
    scene.straight_to(xhi, 0, "interior_entry")
    inner_span = cfg.width-2*margin
    count = math.ceil(inner_span/spacing)
    gap = inner_span/count
    for row in range(count):
        side = 1 if row % 2 == 0 else -1
        for distance, curvature in turn_controls(gap, r, side):
            scene.move(distance, curvature, "interior_turn")
        scene.straight_to(xlo if row % 2 == 0 else xhi, 0, "interior_harvest")

    scene.samples[-1]["stop_required"] = True
    scene.samples[-1]["speed_mps"] = 0.0
    segments = scene.segments
    harvested = int(np.count_nonzero(scene.first_cut > 0))
    crop_total = int(scene.first_cut.size-scene.initial_clear)
    reverse = sum(-s["signed_length_m"] for s in segments if s["gear"] < 0)
    metrics = dict(path_length_m=scene.distance, reverse_length_m=reverse,
                   gear_changes=sum(a["gear"] != b["gear"] for a,b in zip(segments,segments[1:])),
                   harvested_crop_percent=100*harvested/crop_total,
                   initial_clear_area_m2=scene.initial_clear*cfg.crop_resolution**2,
                   initial_reserved_headland_area_m2=0,
                   remaining_crop_area_m2=(crop_total-harvested)*cfg.crop_resolution**2,
                   min_swept_boundary_clearance_m=min(scene.clearances),
                   turning_radius_m=r, crop_resolution_m=cfg.crop_resolution,
                   uncut_crop_collision_cells=0, interior_rows=count,
                   start_pose=[scene.samples[0][k] for k in ("x","y","yaw")])
    return dict(config=asdict(cfg), metrics=metrics, samples=scene.samples,
                segments=segments, crop=dict(nx=len(scene.xs),ny=len(scene.ys),
                                           first_cut=scene.first_cut.ravel().tolist()))


HTML = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>从未收获田块中开出转弯空间</title>
<style>body{font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 20px;color:#19332b;background:#f5f7f5}
h1{font-size:26px}canvas{width:100%;background:white;border:1px solid #aab8ae;border-radius:8px}
.cards{display:flex;gap:12px;flex-wrap:wrap;margin:15px 0}.cards>div{background:white;padding:10px 16px;border-radius:8px}
button,select{padding:9px 13px;margin:5px;border:1px solid #b9c8bd;background:white;border-radius:6px}
input{width:100%}.note{font-size:14px;color:#52655b}#state{min-height:48px}</style>
<h1>没有初始转弯空间：先收割开路，再进行内部作业</h1>
<p>金色：未收获作物　浅绿：截至当前已收获　灰色：初始机器占地<br>
蓝线：已走过的前进路径　橙线：已走过的倒车路径　深灰：车身　绿色横条：割台</p>
<div class="cards" id="metrics"></div><canvas id="map" width="1200" height="760"></canvas>
<div><button id="play">播放</button><button id="initial">初始状态</button>
<button id="opened">开出转弯空间后</button><button id="final">最终状态</button>
<label>播放倍率<select id="rate"><option>1</option><option>5</option><option>10</option><option selected>20</option><option>50</option></select></label></div>
<input id="progress" aria-label="仿真进度" type="range" min="0" value="0" step="1">
<p id="state"></p><p class="note">仅初始车身和割台占地已清空。前进时割台扫过的区域才被收获；倒车不能清空作物。
边界采用连续包络检查，作物检查采用 0.1 米网格和不超过 0.05 米的运动步长。换向需停车。
本例展示从零地头开路的可行路线，尚未完成边角补收、速度优化或闭环控制。</p>
<script>
const D=__DATA__,C=D.config,P=D.samples,S=D.segments,M=D.metrics,G=D.crop;
const canvas=document.getElementById('map'),ctx=canvas.getContext('2d'),slider=document.getElementById('progress');
const cropCanvas=document.createElement('canvas');cropCanvas.width=G.nx;cropCanvas.height=G.ny;
const cg=cropCanvas.getContext('2d'),pixels=cg.createImageData(G.nx,G.ny);
const scale=Math.min((canvas.width-110)/C.length,(canvas.height-110)/C.width),ox=(canvas.width-C.length*scale)/2,oy=(canvas.height-C.width*scale)/2;
const xy=(x,y)=>[ox+x*scale,oy+(C.width-y)*scale];
document.getElementById('metrics').innerHTML=[['初始预留地头','0 m²'],['初始机器占地',M.initial_clear_area_m2.toFixed(2)+' m²'],
['最终收获比例',M.harvested_crop_percent.toFixed(2)+'%'],['剩余作物',M.remaining_crop_area_m2.toFixed(1)+' m²'],
['倒车距离',M.reverse_length_m.toFixed(1)+' m'],['换向',M.gear_changes+' 次']].map(([a,b])=>`<div>${a}<br><b>${b}</b></div>`).join('');
slider.max=P.length-1;
const phaseName={initial:'初始占地',opening_1:'第一圈开边',open_next_band:'收割接入第二圈',opening_2:'第二圈拓宽',interior_entry:'进入内部作业',interior_turn:'已收区域中掉头',interior_harvest:'内部收获'};
function draw(i){const p=P[i];ctx.clearRect(0,0,canvas.width,canvas.height);
for(let y=0;y<G.ny;y++)for(let x=0;x<G.nx;x++){let cut=G.first_cut[y*G.nx+x],j=((G.ny-1-y)*G.nx+x)*4;
let color=cut===0?[180,190,190]:cut>0&&cut<=i?[212,234,211]:[231,186,87];
pixels.data[j]=color[0];pixels.data[j+1]=color[1];pixels.data[j+2]=color[2];pixels.data[j+3]=255;}
cg.putImageData(pixels,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(cropCanvas,ox,oy,C.length*scale,C.width*scale);
ctx.strokeStyle='#33483f';ctx.lineWidth=2;ctx.strokeRect(ox,oy,C.length*scale,C.width*scale);ctx.font='13px system-ui';ctx.fillStyle='#43574d';
for(let x=0;x<=C.length;x+=5){let[a,b]=xy(x,0);ctx.fillText(x,a-5,b+20)}for(let y=0;y<=C.width;y+=5){let[a,b]=xy(0,y);ctx.fillText(y,a-28,b+4)}
for(const seg of S){if(seg.first>i)break;ctx.beginPath();for(let n=seg.first;n<=Math.min(seg.last,i);n++){let[x,y]=xy(P[n].x,P[n].y);n===seg.first?ctx.moveTo(x,y):ctx.lineTo(x,y)}ctx.strokeStyle=seg.gear<0?'#d65823':'#2765b5';ctx.lineWidth=1.6;ctx.stroke();}
const[x,y]=xy(p.x,p.y);ctx.save();ctx.translate(x,y);ctx.rotate(-p.yaw);
ctx.fillStyle='#3e4a50';ctx.fillRect(-C.body_rear*scale,-C.body_width/2*scale,(C.body_front+C.body_rear)*scale,C.body_width*scale);
ctx.fillStyle=p.gear<0?'#6c7c72':'#177c42';ctx.fillRect((C.header_forward-C.header_depth/2)*scale,-C.swath_width/2*scale,C.header_depth*scale,C.swath_width*scale);
ctx.strokeStyle='white';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(C.body_front*scale,0);ctx.lineTo((C.body_front-.5)*scale,-.3*scale);ctx.moveTo(C.body_front*scale,0);ctx.lineTo((C.body_front-.5)*scale,.3*scale);ctx.stroke();ctx.restore();
const cropCount=G.first_cut.filter(v=>v!==0).length;
document.getElementById('state').textContent=`${phaseName[p.phase]} | ${p.gear===0?'静止':p.gear>0?'前进收割':'倒车（不收割）'}${p.stop_required?' · 停车点':''} | 当前已收获 ${(100*p.harvested_cells/cropCount).toFixed(2)}% | 路程 ${p.s_m.toFixed(1)} m | 车头 ${(p.yaw*180/Math.PI).toFixed(1)}°`;
slider.value=i;}
let index=0,running=false,last=0,acc=0;
function stop(){running=false;document.getElementById('play').textContent='播放'}
function jump(i){stop();index=i;acc=0;draw(i)}
document.getElementById('initial').onclick=()=>jump(0);
document.getElementById('opened').onclick=()=>jump(P.findIndex(p=>p.phase==='interior_entry'));
document.getElementById('final').onclick=()=>jump(P.length-1);
slider.oninput=()=>jump(+slider.value);
document.getElementById('play').onclick=()=>{if(index===P.length-1)index=0;running=!running;last=0;acc=0;document.getElementById('play').textContent=running?'暂停':'播放';draw(index)};
function frame(t){if(running&&last){acc+=(t-last)/1000*(+document.getElementById('rate').value);while(index<P.length-1){let a=P[index],b=P[index+1];let dt=(b.s_m-a.s_m)/(b.gear>0?C.forward_speed:C.reverse_speed)+(a.gear!==b.gear&&a.gear!==0?1:0);if(acc<dt)break;acc-=dt;index++;}draw(index);if(index===P.length-1)stop();}last=t;requestAnimationFrame(frame)}draw(0);requestAnimationFrame(frame);
</script></html>'''


def write_outputs(result, output):
    output.mkdir(parents=True, exist_ok=True)
    (output/"trajectory.json").write_text(json.dumps(result), encoding="utf-8")
    (output/"metrics.json").write_text(json.dumps(result["metrics"], indent=2), encoding="utf-8")
    (output/"preview.html").write_text(HTML.replace("__DATA__",json.dumps(result,separators=(",",":"))),encoding="utf-8")
    with (output/"trajectory.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(result["samples"][0]))
        writer.writeheader()
        writer.writerows(result["samples"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path, default=Path("data/planning/no_headland_demo"))
    args = p.parse_args()
    cfg = Config(**json.loads(args.config.read_text(encoding="utf-8"))) if args.config else Config()
    result = plan(cfg)
    write_outputs(result, args.output)
    print(json.dumps(result["metrics"],indent=2))


if __name__ == "__main__":
    main()
