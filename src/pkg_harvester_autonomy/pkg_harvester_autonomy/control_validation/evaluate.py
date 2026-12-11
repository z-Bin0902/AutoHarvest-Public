"""EMPTY-FIELD DIAGNOSTIC ONLY, not the requested virgin-field harvest planner.

Creates a NEW output directory, refuses overwrite. Standard library + PyYAML;
does not import ROS, NumPy, torch, datasets or the training environments.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import datetime

from pkg_harvester_autonomy.coverage_planner import FieldSpec, CoverageSpec, generate_segments
from .planning import checked_segments, planning_metrics, local_xy
from .vehicle import Vehicle, transform_rectangle


def trajectory(segments, field, reference):
    v=Vehicle();result=[]
    for i,s in enumerate(segments):
        header=0.0 if s['kind']=='swath' else .524
        for p in s['poses']:
            b=v.base_pose(p) if reference=='front_axle' else p
            result.append(dict(x=p[0],y=p[1],yaw=p[2],segment=i,kind=s['kind'],gear=1,
                               reference=reference,header_target_rad=header,
                               body=[local_xy(field,q) for q in transform_rectangle(b,v.body_rectangle())],
                               header=[local_xy(field,q) for q in transform_rectangle(b,v.header_rectangle(header))]))
    return result


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoHarvest 几何与控制审计</title><style>
body{font:16px system-ui,sans-serif;background:#eef2f6;color:#162b3e;margin:0;padding:24px;max-width:1280px;margin:auto}h1{font-size:26px}p{line-height:1.7}button,select{font:inherit;padding:8px;margin:4px}canvas{width:100%;background:white;border-radius:12px}input{width:100%}.cards{display:flex;gap:12px;flex-wrap:wrap}.card{background:white;padding:16px;border-radius:10px;min-width:150px}.warn{color:#9b321d}small{line-height:1.6}#note{min-height:3em}</style>
<h1>AutoHarvest 车辆包络与作业状态</h1>
<p>已有覆盖算法的几何审计。田块硬边界假设为 80 × 23.5 m；车身与割台使用保守矩形，切割线安装位置仍是假设。这里没有 Gazebo 动力学或实车轨迹。</p>
<select id="mode"><option value="baseline">原配置路径（base_footprint 解释）</option><option value="smoke">独立内缩测试场景（前轴参考）</option></select><button id="play">播放</button><button id="reset">回到起点</button>
<p id="note" class="warn"></p><div class="cards" id="cards"></div><br><canvas id="view" width="1200" height="570"></canvas>
<input id="progress" type="range" min="0" value="0"><p id="state"></p>
<small>金色：尚未被示意割台扫过；绿色：此前直道切割线扫过；蓝色：车身；紫色：割台；红边：矩形越出假定田界。倒车与压苗约束未接入本场景。播放按采样点推进，不代表实际车速。内缩场景的起点和作业区不同，只用于后续低风险测试，不能作为覆盖效率提升对照。</small>
<script>const D=__DATA__;const C=document.querySelector('#view'),ctx=C.getContext('2d'),slider=document.querySelector('#progress'),mode=document.querySelector('#mode');let playing=false;
function xy(p){return [65+p[0]*13,450-p[1]*13]}
function poly(ps,fill,stroke){ctx.beginPath();ps.forEach((p,i)=>{let a=xy(p);i?ctx.lineTo(...a):ctx.moveTo(...a)});ctx.closePath();if(fill){ctx.fillStyle=fill;ctx.fill()}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1.8;ctx.stroke()}}
function draw(){let d=D[mode.value],i=+slider.value;slider.max=d.trajectory.length-1;i=Math.min(i,+slider.max);let t=d.trajectory[i],m=d.metrics;ctx.clearRect(0,0,C.width,C.height);poly([[0,0],[80,0],[80,23.5],[0,23.5]],'#f5dd94','#263b46');ctx.save();let o=xy([0,23.5]);ctx.beginPath();ctx.rect(o[0],o[1],80*13,23.5*13);ctx.clip();
for(let n=1;n<=i;n++){let a=d.trajectory[n-1],b=d.trajectory[n];if(a.segment!==b.segment||b.kind!=='swath')continue;let off=d.reference==='front_axle'?D.vehicle.cutting_x-D.vehicle.front_x:D.vehicle.cutting_x;let pa=[a.x+20+off*Math.cos(a.yaw),a.y+1.425+off*Math.sin(a.yaw)],pb=[b.x+20+off*Math.cos(b.yaw),b.y+1.425+off*Math.sin(b.yaw)];ctx.beginPath();ctx.moveTo(...xy(pa));ctx.lineTo(...xy(pb));ctx.strokeStyle='#70b995';ctx.lineWidth=2.85*13;ctx.lineCap='butt';ctx.stroke()}ctx.restore();
ctx.beginPath();d.trajectory.forEach((p,j)=>{let a=xy([p.x+20,p.y+1.425]);j?ctx.lineTo(...a):ctx.moveTo(...a)});ctx.strokeStyle='#bdc9d1';ctx.lineWidth=1;ctx.stroke();ctx.beginPath();d.trajectory.slice(0,i+1).forEach((p,j)=>{let a=xy([p.x+20,p.y+1.425]);j?ctx.lineTo(...a):ctx.moveTo(...a)});ctx.strokeStyle='#244c6b';ctx.lineWidth=2;ctx.stroke();
for(let name of ['body','header']){let p=t[name],outside=p.some(q=>q[0]<0||q[0]>80||q[1]<0||q[1]>23.5);poly(p,name==='body'?'#24577fa0':'#8759aaa0',outside?'#e23e21':'#243c52')}
let q=xy([t.x+20,t.y+1.425]);ctx.beginPath();ctx.moveTo(...q);ctx.lineTo(q[0]+24*Math.cos(t.yaw),q[1]-24*Math.sin(t.yaw));ctx.strokeStyle='black';ctx.lineWidth=3;ctx.stroke();
document.querySelector('#state').textContent=`采样点 ${i+1}/${d.trajectory.length} · 第 ${t.segment+1} 段 · ${t.kind==='swath'?'直道作业 / 割台下降':'地头转弯 / 割台抬升'} · 方向：前进`;
document.querySelector('#cards').innerHTML=`<div class="card">计划路程<br><b>${m.path_length_m.toFixed(2)} m</b></div><div class="card">全田几何覆盖<br><b>${(100*m.whole_field.coverage_fraction).toFixed(2)}%</b></div><div class="card">全田漏收估算<br><b>${m.whole_field.missed_m2.toFixed(2)} m²</b></div><div class="card">车身采样最小间距<br><b>${m.envelope.sampled_margin_m.body.toFixed(3)} m</b></div>`;
document.querySelector('#note').textContent=mode.value==='baseline'?'原算法会生成这条路径；新增包络门禁对同一路径明确拒绝。历史测试通过不等于边界可行。':'独立测试路线通过矩形插值包络检查，但只覆盖部分区域，未检查压苗或执行能力。';}
slider.oninput=()=>{playing=false;draw()};mode.onchange=()=>{slider.value=0;draw()};document.querySelector('#reset').onclick=()=>{slider.value=0;playing=false;draw()};document.querySelector('#play').onclick=()=>{playing=!playing};setInterval(()=>{if(playing){slider.value=Math.min(+slider.max,+slider.value+5);if(+slider.value===+slider.max)playing=false;draw()}},70);draw();</script></html>'''


def main(args=None):
    import yaml
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--empty-field-diagnostic',action='store_true',
                    help='Explicitly select the old control-only diagnostic; never an executable harvest plan')
    ap.add_argument('--coverage-config',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    opt=ap.parse_args(args)
    if not opt.empty_field_diagnostic:
        ap.error('Use control_validation.evaluate_virgin for the actual no-headland task; this diagnostic requires --empty-field-diagnostic')
    raw=opt.coverage_config.read_bytes();cfg=yaml.safe_load(raw)['local_planner']['ros__parameters']
    fc=cfg['field'];cc=cfg['coverage']
    field=FieldSpec((fc['origin_x'],fc['origin_y']),fc['length'],fc['width'],fc['angle'])
    cov=CoverageSpec(**cc)
    # The evidence viewer has a fixed viewport for this audited scenario.
    if asdict(field)!=asdict(FieldSpec(origin=(-20.0,-1.425))):
        raise ValueError('Viewer currently supports the audited 80x23.5 m field only')
    baseline=generate_segments(field,cov)
    bounds=(cov.headland,field.length-cov.headland,0,field.width)
    bm=planning_metrics(baseline,field,bounds,reference='base_footprint')
    inner=FieldSpec(origin=(field.origin[0],field.origin[1]+7),length=field.length,width=field.width-14)
    ic=CoverageSpec(headland=22,turning_radius=cov.turning_radius,point_spacing=.2,turn_spacing=.2)
    smoke=checked_segments(inner,ic,boundary=field)
    sm=planning_metrics(smoke,field,bounds)
    opt.output.mkdir(parents=True,exist_ok=False)
    data=dict(vehicle=asdict(Vehicle()),baseline=dict(reference='base_footprint',metrics=bm,trajectory=trajectory(baseline,field,'base_footprint')),
              smoke=dict(reference='front_axle',metrics=sm,trajectory=trajectory(smoke,field,'front_axle')))
    evidence=dict(captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),environment=platform.platform(),
                  config_sha256=hashlib.sha256(raw).hexdigest(),field=asdict(field),baseline_spec=asdict(cov),
                  baseline=bm,same_path_guard=dict(decision='REJECTED',geometry_metrics_unchanged=True,
                  reason='ENVELOPE_OUTSIDE under a hard-field-boundary assumption'),
                  inset_smoke=sm,inset_comparison_is_not_performance_comparison=True,
                  simulation_run=False,real_hardware_run=False)
    (opt.output/'metrics.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (opt.output/'trajectory.json').write_text(json.dumps(data,ensure_ascii=False))
    (opt.output/'preview.html').write_text(HTML.replace('__DATA__',json.dumps(data,ensure_ascii=False)))
    # Shareable static SVG, no screenshot needed to interpret the evidence.
    chunks=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="970" viewBox="0 0 1200 970">',
            '<rect width="1200" height="970" fill="#f4f6f9"/>',
            '<text x="35" y="38" font-family="sans-serif" font-size="24">AutoHarvest geometry audit — no dynamics validation</text>']
    for row,(name,item) in enumerate([('Baseline: same path rejected',data['baseline']),('Separate inset smoke route',data['smoke'])]):
        ox,oy,scale=100,390+row*480,9
        point=lambda p:f'{ox+p[0]*scale:.2f},{oy-p[1]*scale:.2f}'
        chunks.append(f'<text x="35" y="{65+row*480}" font-family="sans-serif" font-size="17">{name}</text>')
        chunks.append(f'<rect x="{ox}" y="{oy-23.5*scale}" width="{80*scale}" height="{23.5*scale}" fill="#f5dd94" stroke="#233846"/>')
        path=' '.join(point((p['x']+20,p['y']+1.425)) for p in item['trajectory'])
        chunks.append(f'<polyline points="{path}" fill="none" stroke="#26715b" stroke-width="1.8"/>')
        for p in item['trajectory'][::35]:
            for kind,color in [('body','#24577f'),('header','#8759aa')]:
                outside=any(x<0 or x>80 or y<0 or y>23.5 for x,y in p[kind])
                pts=' '.join(point(q) for q in p[kind]);color='#d63b24' if outside else color
                chunks.append(f'<polygon points="{pts}" fill="none" stroke="{color}" stroke-width=".65" opacity=".6"/>')
    chunks.append('</svg>');(opt.output/'geometry.svg').write_text('\n'.join(chunks))
    print(json.dumps({k:dict(path_length_m=v['path_length_m'],whole_field=v['whole_field'],
                            min_margin=v['envelope']['sampled_margin_m']) for k,v in [('baseline',bm),('inset_smoke',sm)]},indent=2))


if __name__=='__main__':main()
