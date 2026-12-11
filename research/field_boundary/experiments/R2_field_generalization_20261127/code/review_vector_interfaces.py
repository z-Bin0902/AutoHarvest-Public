"""Trace shortlisted training-mask gaps to the source polygons inside small review windows."""
import base64
import csv
import hashlib
import html
import io
import json
import os
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'diagnostics'
RELEASE = ROOT.parents[3] / 'field_boundary_fusion_R2_20261127'
CLASSES = {'weishouge': 0, 'daolu': 1, 'yishouge': 2, 'wufatongguoquyu': 3}
CLASS_NAMES = ['未收作物', '道路', '已收区', '不可通行区']
PAIR_TYPES = {
    (0, 2): '接茬线', (0, 1): '道路边', (1, 2): '道路边',
    (0, 3): '不可通行区边', (2, 3): '不可通行区边',
}
COLOURS = np.array([[234, 173, 53], [102, 129, 164], [80, 153, 105],
                    [158, 115, 149], [62, 68, 74]], dtype=np.uint8)
AGREEMENT_PX = .05


def polygon_intersections(shapes):
    polygons = []
    for shape in shapes:
        if shape['label'] in CLASSES and (shape.get('shape_type') or 'polygon') == 'polygon':
            points = np.asarray(shape['points'], dtype=float)
            if len(points) >= 3 and np.isfinite(points).all():
                polygons.append((CLASSES[shape['label']], points))

    @lru_cache(maxsize=2048)
    def intervals(horizontal, scan, category):
        spans = []
        for label, points in polygons:
            if label != category:
                continue
            start = points if horizontal else points[:, ::-1]
            end = np.roll(start, -1, axis=0)
            hits = (start[:, 1] > scan) != (end[:, 1] > scan)
            a, b = start[hits], end[hits]
            along = a[:, 0] + (scan-a[:, 1])/(b[:, 1]-a[:, 1])*(b[:, 0]-a[:, 0])
            along.sort()
            assert not len(along) % 2
            spans.extend(zip(along[::2], along[1::2]))
        merged = []
        for lo, hi in sorted(spans):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        return merged

    return intervals


def vector_gap(intervals, x, y, horizontal, first, second):
    axis, scan = (x, y) if horizontal else (y, x)
    differences = []
    for offset in (0., .5):
        one = intervals(horizontal, scan+offset, first)
        two = intervals(horizontal, scan+offset, second)
        left = [b for a, b in one if a < axis-1 and abs(b-axis) < 2]
        right = [a for a, b in two if b > axis+1 and abs(a-axis) < 2]
        if len(left) != 1 or len(right) != 1:
            return None
        differences.append(float(right[0]-left[0]))
    return differences


def make_preview(photo, semantics, candidates, box):
    size = (288, 216)
    raw = photo.crop(box).convert('RGB')
    overlay = np.array(raw)
    overlay[candidates] = [18, 239, 245]
    labels = COLOURS[np.minimum(semantics, 4)]
    strip = Image.new('RGB', (size[0]*3, size[1]))
    for col, (im, method) in enumerate(((raw, Image.Resampling.BICUBIC),
            (Image.fromarray(overlay), Image.Resampling.NEAREST),
            (Image.fromarray(labels), Image.Resampling.NEAREST))):
        strip.paste(im.resize(size, method), (col*size[0], 0))
    buf = io.BytesIO()
    strip.save(buf, format='PNG', optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def examine(row, item, role):
    sample = row['相机帧']
    assert role[sample] == 'train' and int(row['该类已确认边界像素']) == 0
    path = RELEASE / item['path']
    raw_json = (path/'annotation.json').read_bytes()
    assert hashlib.sha256(raw_json).hexdigest() == item['sha256']
    source = json.loads(raw_json)
    intervals = polygon_intersections(source['shapes'])
    kind = row['优先复核类别']
    x, y = int(row['复核像素x（零起点）']), int(row['复核像素y（零起点）'])
    horizontal = row['两侧已知像素方向'] == '水平'
    mask_path = (OUTPUT/row['语义标注相对路径']).resolve()
    photo_path = (OUTPUT/row['原图相对路径']).resolve()
    with Image.open(mask_path) as im:
        native = np.asarray(im)
    h, w = native.shape
    assert (h, w) == (source['imageHeight'], source['imageWidth'])
    x0, y0 = int(np.clip(x-56, 0, w-112)), int(np.clip(y-42, 0, h-84))
    box = (x0, y0, x0+112, y0+84)
    clip = native[y0:y0+84, x0:x0+112]
    with Image.open(path/'source_mask.png') as im:
        stored = np.asarray(im.crop(box))
    with Image.open(mask_path.with_name('boundary.png')) as im:
        boundary = np.asarray(im.crop(box))
    bits = {'接茬线': 1, '道路边': 2, '不可通行区边': 4}
    assert not (((boundary != 255) & ((boundary & bits[kind]) != 0)).any())
    found = np.zeros(clip.shape, dtype=bool)
    centre = {}
    for cy, cx in zip(*np.nonzero((clip == 255) & (stored == 255))):
        if not (0 < cx < clip.shape[1]-1 and 0 < cy < clip.shape[0]-1):
            continue
        for horizontal_scan, dx, dy in ((True, 1, 0), (False, 0, 1)):
            first, second = int(clip[cy-dy, cx-dx]), int(clip[cy+dy, cx+dx])
            if PAIR_TYPES.get(tuple(sorted((first, second)))) != kind:
                continue
            if (int(stored[cy-dy, cx-dx]), int(stored[cy+dy, cx+dx])) != (first, second):
                continue
            gap = vector_gap(intervals, cx+x0, cy+y0, horizontal_scan, first, second)
            if gap is None or max(abs(d) for d in gap) > AGREEMENT_PX:
                continue
            found[cy, cx] = True
            if (x, y, horizontal) == (cx+x0, cy+y0, horizontal_scan):
                centre = {'gap': max(abs(d) for d in gap), 'first': first, 'second': second}
    intervals.cache_clear()
    assert centre and found[y-y0, x-x0], sample
    with Image.open(photo_path) as photo:
        preview = make_preview(photo, clip, found, box)
    return dict(sample=sample, kind=kind, x=x, y=y, **centre, count=int(found.sum()), preview=preview,
                source=path/'annotation.json', photo=photo_path, mask=mask_path)


def file_link(path, label):
    return f'<a href="{quote(os.path.relpath(path, OUTPUT))}">{label}</a>'


def main():
    rows = list(csv.DictReader((OUTPUT/'标注优先复核.csv').open(encoding='utf-8-sig')))
    roles = {r['sample_id']: r['role'] for r in csv.DictReader((ROOT/'split/work_area_split.csv').open(encoding='utf-8-sig'))}
    items = {r['id']: r for r in map(json.loads, (RELEASE/'annotations.jsonl').open())}
    results = [examine(row, items[row['相机帧']], roles) for row in rows]
    biggest = max(v['gap'] for v in results)
    doc = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>18 个训练标注位置的原始多边形核验</title><style>
    body{font:16px/1.65 system-ui,sans-serif;color:#233943;margin:30px auto;max-width:970px;padding:0 20px}h1,h2{line-height:1.35}
    h2{margin:1.8em 0 .6em;border-top:1px solid #ccdada;padding-top:.7em}p{margin:.5em 0}
    details{padding:10px 0;border-bottom:1px solid #dbe4e5}summary{cursor:pointer}a{color:#08676d;margin-right:1em}
    img{width:100%;display:block}.titles{display:grid;grid-template-columns:repeat(3,1fr);font-size:14px;color:#3f5660}
    .small{color:#50656e;font-size:14px}</style><main><h1>原始多边形与训练边界的对照</h1>''']
    doc.append(f'<p>在优先复核的 {len(results)} 张训练图上，每张取一处此前发现的单像素未知带。每个复核点两侧类别均与原标注相符，原始多边形沿核验方向的间距或重叠量最大为 {biggest:.4f} 个原图像素。现有训练边界在这些位置均缺少对应类别的标记。</p>')
    doc.append('<p>在每个复核点附近的 112 × 84 像素窗口内，青色标出有原始多边形支持的位置。筛选要求是训练掩膜和来源掩膜均出现一个未知像素，两侧为相应的已知类别，且原始多边形在相隔半像素的两条平行扫描线上的端点距离均不超过 0.05 像素。窗口外和只在单侧有支撑的位置不作推断。</p><p class="small">这些窗口取自优先复核名单，可用于确认标签生成过程。实际地物交界仍需对照原图。训练掩膜中黄色为未收作物，绿色为已收区，蓝灰色为道路，紫色为不可通行区，深灰色为未知。</p>')
    previous = None
    for v in results:
        first = previous != v['kind']
        if first:
            previous = v['kind']
            doc.append('<h2>'+html.escape(previous)+'</h2>')
        link = ' '.join((file_link(v['photo'],'原始全图'), file_link(v['source'],'原始多边形'), file_link(v['mask'],'训练语义标签')))
        doc.append(f'<details{" open" if first else ""}><summary>{html.escape(v["sample"])}　像素 ({v["x"]}, {v["y"]})</summary>'
                   f'<p>{CLASS_NAMES[v["first"]]}与{CLASS_NAMES[v["second"]]}，复核点端点距离 {v["gap"]:.4f} 像素。窗口中有 {v["count"]} 个像素满足上述筛选条件。</p>'
                   f'<div class="titles"><span>相机原图局部</span><span>有多边形支持的候选共边</span><span>现有训练语义标签</span></div>'
                   f'<img alt="原图、候选共边和训练掩膜" src="data:image/png;base64,{v["preview"]}"><p>{link}</p></details>')
    doc.append('</main></html>')
    dest = OUTPUT/'原始多边形共边核验.html'
    temp = dest.with_suffix('.part')
    temp.write_text(''.join(doc), encoding='utf-8')
    temp.replace(dest)
    print(len(results), 'training frames, maximum gap', biggest,
          'candidate pixels in windows', [v['count'] for v in results])


if __name__ == '__main__':
    main()
