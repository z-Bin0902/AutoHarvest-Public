"""Package the visually checked original photographs and verify that provenance and archive agree."""
import csv,hashlib,json,os,zipfile
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageStat
from geo_inventory import OUT,source_rows
from area_split import write

def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    folder=OUT/'annotation_candidates';items=json.loads((folder/'source_manifest.json').read_text())
    targets=list(csv.DictReader((folder/'候选清单.csv').open(encoding='utf-8-sig')))
    assert [r['编号'] for r in targets]==[r['candidate'] for r in items]
    known={(r['session'],r['camera_stamp_ns']) for r in source_rows()}
    refs={(r['session'],r['camera']['stamp_ns']) for r in items}
    assert known.isdisjoint(refs) and len(refs)==len(items)
    assert len({r['image_sha256'] for r in items})==len(items)
    assert all(abs(r['lidar_delta_ms'])<=60 and len(r['lidar_cdr_sha256'])==64 and len(r['camera_cdr_sha256'])==64 for r in items)
    count=len(items);cw,ch=230,206;cols=5
    sheet=Image.new('RGB',(cols*cw,((count+cols-1)//cols)*ch),(250,251,249));d=ImageDraw.Draw(sheet)
    f=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',14)
    names=['候选清单.csv','source_manifest.json','标注说明.txt','候选预览.jpg']
    for i,row in enumerate(items):
        path=folder/row['image'];assert hashfile(path)==row['image_sha256']
        with Image.open(path) as im:
            assert im.size==(1624,1240)
            im.thumbnail((224,170),Image.Resampling.LANCZOS);image=im.copy()
        x=(i%cols)*cw;y=(i//cols)*ch;sheet.paste(image,(x+3,y+2))
        d.text((x+4,y+174),row['candidate']+'  '+row['visual_target'],font=f,fill=(26,48,57))
        names.append(row['image'])
    sheet.save(folder/'候选预览.jpg',quality=90,optimize=True)
    temp=folder/'标注包.working'
    with zipfile.ZipFile(temp,'w') as zf:
        for name in names:
            zf.write(folder/name,name,compress_type=zipfile.ZIP_STORED if name.endswith(('.png','.jpg')) else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as zf:
        assert set(zf.namelist())==set(names) and zf.testzip() is None
        assert all(hashlib.sha256(zf.read(r['image'])).hexdigest()==r['image_sha256'] for r in items)
    dest=folder/'下一轮标注包.zip';os.replace(temp,dest)
    counts={}
    for row in items:counts[row['suggested_use']]=counts.get(row['suggested_use'],0)+1
    write(folder/'发布校验.json',dict(frames=count,disjoint_from_labelled=True,all_raw_refs_verified=True,per_image_sha256_verified=True,
         max_abs_lidar_offset_ms=max(abs(r['lidar_delta_ms']) for r in items),archive_sha256=hashfile(dest),bytes=dest.stat().st_size,proposed_groups=counts))
    print('Verified',count,'source-matched images;',counts,flush=True)
if __name__=='__main__':main()
