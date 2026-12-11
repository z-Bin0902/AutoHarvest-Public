"""Publish native-coordinate LabelMe sidecars and an image/region index for independent review."""
import html
import json
import os
from pathlib import Path
from urllib.parse import quote
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
P=D.parents[1]
DATA=next(x for x in D.parents if (x/'field_boundary_fusion_R2_20261127').is_dir())
NAMES={'c':'weishouge','r':'daolu','h':'yishouge','b':'wufatongguoquyu','p':'blocked_person','v':'blocked_external_vehicle','d':'blocked_ditch_bank'}
def main():
    rows=[json.loads(l) for l in (P/'train.jsonl').read_text().splitlines()]
    old={r['sample_id']:r for r in rows}
    data=json.loads((D/'label_manifest.json').read_text())
    headings={'old':'原训练集的子类补标','new':'补入训练的原图和标注','field':'留出路段的原图和标注'}
    body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>不可通行区细分试标</title><style>body{max-width:1100px;margin:42px auto;padding:0 20px;font:16px/1.65 system-ui;color:#20342c}a{color:#145c60}img{width:100%;height:auto}td,th{padding:6px 12px;text-align:left}table{border-collapse:collapse;border-top:2px solid;border-bottom:2px solid}thead{border-bottom:1px solid}h2{margin-top:36px}summary{cursor:pointer}</style><h1>不可通行区细分试标</h1>',
          '<p>红色为人员，青色为外部车辆或农机，橙色为沟渠或陡坎。补入训练和留出路段的区域底色表示未收割作物、道路、已收区和其余已确认的不可通行区。只标能辨认的内部，留白由 255 表示。各图下方依次列出三个子类的实测位置数。原训练帧的子类与既有人工不可通行区取交集。</p>',
          '<p>试标由 Codex 对照原始 RGB 完成，尚待独立人工复核。每条记录可打开相机原图、原图坐标的 LabelMe 文件和实际训练或评分使用的掩膜。旧图的 LabelMe 文件保存目视选区，使用其掩膜时还须与原人工父类相交。车体自身和难以判断的路肩留空。移动中的人和行人携带物分别判断。</p>']
    for group,h in headings.items():
        body.append('<h2>'+h+'</h2>')
        for page in sorted(D.glob('labels_'+group+'_*.jpg')):body.append(f'<a href="{quote(page.name)}"><img loading="lazy" src="{quote(page.name)}" alt="{h}叠图"></a>')
        body.append('<details><summary>逐帧原图、可编辑选区和监督掩膜</summary><table><thead><tr><th>样本</th><th>人员 / 车辆农机 / 沟坎实测点</th><th>图像</th><th>标注</th></tr></thead><tbody>')
        for a in (a for a in data['assets'] if a['group']==group):
            sid=a['id'];w,h=a['source_size']; dst=D/'labelme'/group/(sid+'.json');dst.parent.mkdir(exist_ok=True,parents=True)
            base=(DATA/'field_boundary_fusion_R2_20261127'/old[sid]['frame_dir']) if group=='old' else (D/'sensor_cache/samples'/sid)
            img=base/'image.png';assert img.is_file()
            shapes=[]
            for r in a['polygons']:
                pts=np.round((np.array(r['points'])+.5)*[1624/w,1240/h]-.5).astype(int)
                shapes.append(dict(label=NAMES[r['tag']],points=pts.tolist(),group_id=None,description='Codex 目视试标，待人工复核',
                       shape_type='polygon',flags={'intersect_original_parent3':group=='old'}))
            obj=dict(version='5.5.0',flags={'pilot_pending_human_review':True},shapes=shapes,
                    imagePath=os.path.relpath(img,dst.parent),imageData=None,imageHeight=1240,imageWidth=1624)
            dst.write_text(json.dumps(obj,ensure_ascii=False,indent=1))
            mask=D/'labels'/(sid+'.npz')
            url=lambda path: quote(os.path.relpath(path,D))
            body.append(f'<tr><td>{html.escape(a["review_id"])}</td><td>{"/".join(map(str,a["support_by_subtype"]))}</td><td><a href="{url(img)}">原图</a></td><td><a href="{url(dst)}">LabelMe</a> · <a href="{url(mask)}">掩膜</a></td></tr>')
        body.append('</tbody></table></details>')
    body.append('<p><a href="label_manifest.json">含多边形、实测样本数和掩膜 SHA-256 的逐帧登记</a></p></html>')
    (D/'不可通行区细分试标.html').write_text('\n'.join(body))
if __name__=='__main__':main()
