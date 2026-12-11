"""Write a new CPU audit of the main vehicle in a fully unharvested field."""
import argparse
from dataclasses import replace
import datetime
import hashlib
import json
from pathlib import Path
import platform

from .vehicle import Vehicle, transform_rectangle
from .virgin_field import VirginConfig, audit


HTML = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoHarvest · 无预留地头检查</title><style>
body{font:16px system-ui,sans-serif;color:#20372e;background:#f4f6f2;max-width:1200px;margin:24px auto;padding:0 20px}h1{font-size:26px}p{line-height:1.65}canvas{width:100%;background:white;border:1px solid #b6c4b7;border-radius:8px}button,label{font:inherit;margin:8px;padding:8px}strong{color:#ad3628}.cards{display:flex;gap:16px;flex-wrap:wrap}.cards p{background:white;padding:14px;border-radius:8px}small{line-height:1.7}</style>
<h1>完全未收获田块 · 不预留地头或通道</h1>
<p><strong>当前主车模板被拒绝，禁止作为执行路线。</strong>整车包络必须留在田内并保持正间距。初始仅机器自身占地为空；其他位置都有作物。图中路线偏移不代表清空田块。</p>
<div class="cards"><p>预留空区<br><b>0 m²</b></p><p>车身投影宽 / 配置割幅<br><b>2.921 / 2.85 m</b></p><p>边界要求<br><b>至少 0.10 m</b></p><p>执行状态<br><b>PLANNING_INFEASIBLE</b></p></div>
<button id="initial">初始状态</button><button id="failure">显示被拒绝的一步</button>
<label><input type="checkbox" id="body" checked>车身包络</label><label><input type="checkbox" id="header" checked>割台包络</label>
<canvas id="map" width="1200" height="720"></canvas><p id="state"></p>
<small>金色：未收获；灰色：初始机器占地；蓝框：车身；紫框：割台；绿线：假设切割线；红叉：首次受阻的作物网格。边界按圆弧连续极值检查，作物检查使用 0.05 m 网格及 ≤0.025 m 步长。车身为保守二维投影、切割线安装位置未实测；拒绝当前模型与模板，不等于证明真实车辆不存在任何可行路线。此结果没有动力学或真实硬件验证。</small>
<script>const D=__DATA__, C=document.querySelector('#map'), X=C.getContext('2d');let failure=false;
function polygon(poly,map,fill,stroke){X.beginPath();poly.forEach((p,i)=>{let q=map(p);i?X.lineTo(...q):X.moveTo(...q)});X.closePath();if(fill){X.fillStyle=fill;X.fill()}if(stroke){X.strokeStyle=stroke;X.lineWidth=2;X.stroke()}}
function box(p,b){return [[b[0],b[2]],[b[1],b[2]],[b[1],b[3]],[b[0],b[3]]].map(([x,y])=>[p[0]+x*Math.cos(p[2])-y*Math.sin(p[2]),p[1]+x*Math.sin(p[2])+y*Math.cos(p[2])])}
function panel(map){let c=D.config,p=failure?D.metrics.failure.attempted_pose:D.start;
polygon([[0,0],[c.length,0],[c.length,c.width],[0,c.width]],map,'#f1d17e','#304c36');
for(let b of [D.body_box_front,D.header_box_front])polygon(box(D.start,b),map,'#c7cdca',null);
for(let [id,b,color] of [['body',D.body_box_front,'#1d6a9e'],['header',D.header_box_front,'#86549d']])if(document.querySelector('#'+id).checked)polygon(box(p,b),map,null,color);
let v=D.vehicle,u=v.cutting_x-v.front_x;let line=[v.cutting_y-v.cutting_width/2,v.cutting_y+v.cutting_width/2].map(b=>map([p[0]+u*Math.cos(p[2])-b*Math.sin(p[2]),p[1]+u*Math.sin(p[2])+b*Math.cos(p[2])]));X.beginPath();X.moveTo(...line[0]);X.lineTo(...line[1]);X.strokeStyle='#13803b';X.lineWidth=3;X.stroke();
if(failure){let q=map(D.metrics.failure.crop_xy);X.beginPath();X.moveTo(q[0]-7,q[1]-7);X.lineTo(q[0]+7,q[1]+7);X.moveTo(q[0]+7,q[1]-7);X.lineTo(q[0]-7,q[1]+7);X.strokeStyle='#d13225';X.lineWidth=3;X.stroke()}}
function draw(){X.clearRect(0,0,C.width,C.height);X.fillStyle='#20372e';X.font='18px system-ui';X.fillText('完整田块：只有起始机器占地为空',35,30);panel(p=>[50+p[0]*13,350-p[1]*13]);X.fillStyle='#20372e';X.fillText('起点放大：观察车身、割台与尚未收获的作物',35,400);X.save();X.beginPath();X.rect(35,420,720,270);X.clip();panel(p=>[55+p[0]*80,740-p[1]*80]);X.restore();X.fillStyle='#20372e';X.font='16px system-ui';X.fillText('这是几何探查中的拒绝位置，',790,470);X.fillText('没有下发该步或任何作业目标。',790,500);document.querySelector('#state').textContent=failure?`探查约前进 0.05 m 时拒绝：车身保守投影触及尚未收获网格 (${D.metrics.failure.crop_xy.map(x=>x.toFixed(3)).join(', ')})，坐标相对于田块原点。`:'初始状态：全田未收获，仅机器实际初始占地按交接说明视为空区。';}
document.querySelector('#initial').onclick=()=>{failure=false;draw()};document.querySelector('#failure').onclick=()=>{failure=true;draw()};for(let id of ['body','header'])document.querySelector('#'+id).onchange=draw;draw();</script></html>'''


def write_outputs(result, output, config_bytes):
    output.mkdir(parents=True, exist_ok=False)
    evidence = dict(captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    environment=platform.platform(), config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                    main_task=True, simulation_run=False, real_hardware_run=False,
                    **{k:result[k] for k in ('config','vehicle','preflight','metrics')})
    (output/'metrics.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    (output/'audit.json').write_text(json.dumps(result, ensure_ascii=False))
    if (result['config']['length'], result['config']['width'], result['vehicle']['cutting_width']) != (80.0, 23.5, 2.85):
        # Export general-case data, but do not mislabel it with the fixed audit view.
        return
    start = [result['samples'][0][k] for k in ('x','y','yaw')]
    data = {k:result[k] for k in ('config','vehicle','metrics','body_box_front','header_box_front')}
    data['start'] = start
    # This focused viewer is intentionally specific to the rejected audited case.
    if result['metrics']['failure'] and 'attempted_pose' in result['metrics']['failure']:
        (output/'preview.html').write_text(HTML.replace('__DATA__', json.dumps(data, ensure_ascii=False)))
    chunks = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="820" viewBox="0 0 1200 820">',
              '<rect width="1200" height="820" fill="#f4f6f2"/>',
              '<g font-family="sans-serif" fill="#20372e">',
              '<text x="35" y="36" font-size="25">完全未收获田块 · 无预留地头 · 车身不得接触田界</text>',
              '<text x="35" y="72" font-size="18" fill="#ad3628">当前主车模板被拒绝：图中仅初始机器占地为空，未生成可执行路线。</text>']
    c = result['config']
    failure = result['metrics']['failure'] or {}
    attempted = failure.get('attempted_pose', start)
    def panel(ox, oy, scale):
        point = lambda p: f'{ox+p[0]*scale:.3f},{oy-p[1]*scale:.3f}'
        def poly(points, fill, stroke):
            chunks.append(f'<polygon points="{" ".join(point(p) for p in points)}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        poly([(0,0),(c['length'],0),(c['length'],c['width']),(0,c['width'])], '#f1d17e', '#304c36')
        for box in (result['body_box_front'], result['header_box_front']):
            poly(transform_rectangle(start, box), '#c7cdca', 'none')
        for box, color in [(result['body_box_front'],'#1d6a9e'),(result['header_box_front'],'#86549d')]:
            poly(transform_rectangle(attempted, box), 'none', color)
        v = result['vehicle']
        x = attempted[0]+v['cutting_x']-v['front_x']
        a, b = point((x, attempted[1]+v['cutting_y']-v['cutting_width']/2)), point((x, attempted[1]+v['cutting_y']+v['cutting_width']/2))
        chunks.append(f'<polyline points="{a} {b}" stroke="#13803b" stroke-width="3"/>')
        if 'crop_xy' in failure:
            x, y = [float(q) for q in point(failure['crop_xy']).split(',')]
            chunks.append(f'<path d="M{x-7} {y-7} L{x+7} {y+7} M{x+7} {y-7} L{x-7} {y+7}" stroke="#d13225" stroke-width="3"/>')
    panel(50, 400, 13)
    chunks += ['<text x="35" y="438" font-size="18">起点放大：红叉为首次受阻的未收获作物网格</text>',
               '<defs><clipPath id="detail"><rect x="35" y="456" width="730" height="292"/></clipPath></defs>', '<g clip-path="url(#detail)">']
    panel(55, 780, 80)
    chunks += ['</g>', '<text x="790" y="495" font-size="17">蓝框：车身保守投影</text>',
               '<text x="790" y="530" font-size="17">紫框：割台　绿线：假设切割线</text>',
               '<text x="790" y="565" font-size="17">车宽 2.921 m / 割幅 2.85 m</text>',
               '<text x="790" y="600" font-size="17">模板所需短边 &gt; 25.590 m</text>',
               '<text x="790" y="635" font-size="17">当前田宽 23.5 m</text>',
               '<text x="35" y="785" font-size="15">仅 CPU 几何审计；切割线待核实，作物为离散近似。此拒绝不构成真实车辆普遍不可行证明。</text>', '</g></svg>']
    (output/'virgin_field.svg').write_text('\n'.join(chunks))


def main(args=None):
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coverage-config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    options = parser.parse_args(args)
    raw = options.coverage_config.read_bytes()
    parameters = yaml.safe_load(raw)['local_planner']['ros__parameters']
    f, c = parameters['field'], parameters['coverage']
    cfg = VirginConfig(length=f['length'], width=f['width'], origin_x=f['origin_x'],
                       origin_y=f['origin_y'], angle=f['angle'], radius=c['turning_radius'], overlap=c['overlap'])
    vehicle = replace(Vehicle(), cutting_width=c['swath_width'])
    result = audit(cfg, vehicle)
    write_outputs(result, options.output, raw)
    print(json.dumps(dict(preflight=result['preflight'], metrics=result['metrics']), ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
