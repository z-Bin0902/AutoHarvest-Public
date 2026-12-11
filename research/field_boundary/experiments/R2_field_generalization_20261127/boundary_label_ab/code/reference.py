"""Freeze the independent RGB-only read and its per-class scoring masks."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from common import OUT, digest, load, write

ROOT = OUT / 'south_review'
KEYS = ('cut', 'road', 'blocked')
COLORS = ((252, 65, 154), (31, 199, 255), (255, 190, 48))


def rectangles(tiles):
    for tile in tiles:
        col = 'ABCD'.index(tile[0])
        row = int(tile[1]) - 1
        assert 0 <= row < 4
        x, y = 8 + 100*col, 32 + 70*row
        yield (x, y, x+99, y+69)


def make_arrays(obj):
    truth = np.zeros((3, 320, 416), dtype=bool)
    support = np.zeros_like(truth)
    for j, key in enumerate(KEYS):
        entry = obj[key]
        assert entry['confirmed'] and len(set(entry['tiles'])) == len(entry['tiles'])
        for x, y, endx, endy in rectangles(entry['tiles']):
            support[j, y:endy+1, x:endx+1] = True
        canvas = Image.new('L', (416, 320), 0)
        for line in entry['lines']:
            assert len(line) >= 2 and all(0 <= x < 416 and 0 <= y < 320 for x,y in line)
            ImageDraw.Draw(canvas).line([tuple(pt) for pt in line], fill=1, width=1)
        truth[j] = (np.asarray(canvas) != 0) & support[j]
        assert (not entry['lines']) or truth[j].any()
    return truth, support


def normalize(rows):
    frames = load(ROOT/'panel.json')['frames']
    assert [r[0] for r in rows] == [f['review_id'] for f in frames]
    obj = {'schema':'autohar-south-reference-v1', 'reviewer_type':'ai_visual', 'reviewer':'Codex, AI 原图独立视觉复核',
           'panel_sha256':digest(ROOT/'panel.json'), 'complete':True, 'confirmed_entries':len(rows)*3,
           'coordinates':'416x320 working pixel centers. Native x=(x+0.5)*1624/416-0.5; native y=(y-1+0.5)*1240/318-0.5.',
           'scoring_support':'4 by 4 fixed tiles. Tile A1 is x=8..107, y=32..101 inclusive. Tile spacing 100 by 70. Marked tiles are fully assessed for that class, including visible absence. Unmarked areas are unknown.',
           'method':'AI 独立查看匿名实拍 RGB、亮度调整的放大图和原图坐标格，在查看本次两组模型的预测或测试边界之前锁定。旧标签仅以整帧类别有无参与抽样。折线落在所选格子内的部分用于评分。',
           'definitions':{'cut':'未收站秆与已收作业面的可见接面','road':'作业面与道路直接接触的可见接面','blocked':'作业面与可辨认的沟槽、水体、陡坎或其他不可通行区直接接触的可见接面'},
           'references':{}, 'notes':{}}
    for row in rows:
        ident = row[0]
        entry = {}
        for j, key in enumerate(KEYS):
            tile_rows = row[1+2*j].split('/')
            assert len(tile_rows) == 4
            tiles = [c+str(i+1) for i,cols in enumerate(tile_rows) for c in cols if c != '-']
            lines = [[[int(n) for n in p.split(',')] for p in seg.split()] for seg in row[2+2*j].split('|') if seg.strip()]
            entry[key] = dict(tiles=tiles, lines=lines, confirmed=True)
        make_arrays(entry)
        obj['references'][ident] = entry
        obj['notes'][ident] = row[7]
    return obj


def preview(obj, target):
    target.mkdir(parents=True, exist_ok=True)
    pos = []
    for ident, entry in obj['references'].items():
        truth, support = make_arrays(entry)
        if not truth.any(): continue
        frame = Image.new('RGB',(832,640))
        frame.paste(Image.open(ROOT/'blind'/(ident+'.jpg')),(0,2))
        frame = ImageEnhance.Brightness(frame).enhance(1.16)
        original = np.asarray(frame)
        pic = original.copy()
        for j,color in enumerate(COLORS):
            mask = np.repeat(np.repeat(truth[j],2,axis=0),2,axis=1)
            pic[mask] = color
        comp = Image.new('RGB',(832,345),'white')
        for j,p in enumerate((frame,Image.fromarray(pic))):
            comp.paste(p.resize((416,320),Image.Resampling.LANCZOS),(416*j,22))
        ImageDraw.Draw(comp).text((7,2),ident+'     RAW                                                        AI reference, reviewed tiles only',fill='black')
        comp.save(target/(ident+'.jpg'),quality=96);pos.append(ident)
    print('Positive frames',pos,flush=True)


def freeze(obj):
    path = ROOT/'AI独立描线.json'
    lock = ROOT/'reference_lock.json'
    if lock.exists():
        assert load(path) == obj and load(lock)['reference_sha256'] == digest(path)
        return
    write(path,obj)
    masks = ROOT/'reference_masks'; masks.mkdir(exist_ok=True)
    hashes = {}
    for ident, entry in obj['references'].items():
        truth,support = make_arrays(entry)
        f = masks/(ident+'.npz')
        np.savez_compressed(f,truth=truth,support=support)
        hashes[ident] = digest(f)
    panel = load(ROOT/'panel.json')['frames']
    stats = {}
    for j,key in enumerate(KEYS):
        assessed = []
        positive = []
        ntiles = pixels = 0
        for rec in panel:
            ident = rec['review_id']
            with np.load(masks/(ident+'.npz')) as f:
                area = int(f['support'][j].sum())
                n = int(f['truth'][j].sum())
            if area:
                assessed.append(ident)
                ntiles += len(obj['references'][ident][key]['tiles'])
            if n:
                positive.append(ident)
                pixels += n
        stats[key] = dict(assessed_frames=assessed, positive_frames=positive,
                          positive_sessions=sorted({r['session'] for r in panel if r['review_id'] in positive}),
                          tiles=ntiles, support_pixels=ntiles*7000, reference_pixels=pixels)
    write(lock,dict(reference_sha256=digest(path),panel_sha256=obj['panel_sha256'],mask_sha256=hashes,
                    reference_type='independent AI on raw RGB, no human signoff',support=stats))
    print(json.dumps(stats,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input_json',type=Path)
    parser.add_argument('--preview',type=Path)
    parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    result=normalize(load(args.input_json))
    if args.preview: preview(result,args.preview)
    if args.freeze: freeze(result)
