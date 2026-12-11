"""Show the same new-route photographs, pilot labels and all eight four-class predictions."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
import importlib.util
spec=importlib.util.spec_from_file_location('archived_layer_video',D.parent/'layer_ablation80/video.py')
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
PALETTE=previous.PALETTE
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
CELLS=('old_coarse','expanded_coarse','old_fine','expanded_fine')
NAMES=('原数据 · 四类','补数据 · 四类','原数据 · 细分','补数据 · 细分')
def main():
    plan=json.loads((D/'split_plan.json').read_text())
    source={r['id']:r for r in json.loads((D/'new_sensor_manifest.json').read_text())}
    rows=sorted(plan['field_test'],key=lambda s:source[s]['camera']['stamp_ns'])
    score=json.loads((D/'scores.json').read_text())['regions']['new_field']['runs']
    totals={k+'_'+arm:np.zeros((4,4),'int64') for k in CELLS for arm in ('camera','joint')}
    out=D/'新路段八种预测同屏.mp4';tmp=D/'新路段八种预测同屏.partial.mp4'
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
         '-video_size','1656x686','-framerate','2','-i','pipe:0','-an','-c:v','libx264','-threads','3',
         '-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    fonts={s:ImageFont.truetype(FONT,s) for s in (15,17,19,26)}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        for n,sid in enumerate(rows):
            t=(source[sid]['camera']['stamp_ns']-source[rows[0]]['camera']['stamp_ns'])/1e9
            canvas=Image.new('RGB',(1656,686),'#f7f7f2');draw=ImageDraw.Draw(canvas)
            draw.text((14,5),'新作业路段的四类分割对照',font=fonts[26],fill='#173f38')
            draw.text((450,14),f'种子 2411　　{sid}　　距首幅 {t:.1f} 秒　　{n+1} / {len(rows)} 幅',font=fonts[17],fill='#29433d')
            for j,(label,color) in enumerate(zip(('未收割作物','道路','已收区','不可通行区','作业边界'),[*PALETTE,[255,255,255]])):
                x=15+j*112;draw.rectangle((x,54,x+13,67),fill=tuple(map(int,color)),outline='#54675f')
                draw.text((x+19,46),label,font=fonts[15],fill='#20332d')
            draw.text((590,44),'上排仅相机，下排相机加当前点云。预测着色限于有标签的实测位置。',font=fonts[17],fill='#334e47')
            rgb0=Image.open(D/'sensor_cache/samples'/sid/'image.png').convert('RGB')
            rgb=np.pad(np.asarray(rgb0.resize((416,318),Image.Resampling.BILINEAR)),((1,1),(0,0),(0,0)))
            with np.load(D/'labels'/(sid+'.npz')) as z:target=z['parent']
            gt=previous.picture(rgb,target)[0]
            with np.load(D/'predictions'/(sid+'.npz')) as pr:
                f=pr['flat'];y=pr['target'];keep=y<4
                np.testing.assert_array_equal(target.ravel()[f],y)
                for row,arm in enumerate(('camera','joint')):
                    yy=81+row*288
                    pics=[rgb0.resize((416,318),Image.Resampling.BILINEAR) if row==0 else gt.crop((0,1,416,319))]
                    for k in CELLS:
                        name=k+'_'+arm;pred=pr[name]
                        totals[name]+=np.bincount(4*y[keep].astype('int64')+pred[keep],minlength=16).reshape(4,4)
                        mask=np.full((320,416),255,'uint8');mask.ravel()[f[keep]]=pred[keep]
                        pics.append(previous.picture(rgb,mask)[0].crop((0,1,416,319)))
                    for col,(title,pic) in enumerate(zip((('原始相机图' if row==0 else '目视试标区域'),*NAMES),pics)):
                        x=14+col*329
                        draw.text((x,yy),title,font=fonts[19],fill='#203c33')
                        canvas.paste(pic.resize((318,243),Image.Resampling.NEAREST),(x,yy+32))
            draw.text((15,652),'每幅停留 3 秒。白线从相邻已知四类区域导出，空缺处保留原图背景。',font=fonts[15],fill='#415b53')
            if sid=='H12':canvas.save(D/'新路段同屏样例.jpg',quality=94)
            for _ in range(6):ff.stdin.write(canvas.tobytes())
        ff.stdin.close()
        if ff.wait():raise RuntimeError('ffmpeg failed')
    for name,cm in totals.items():
        np.testing.assert_array_equal(cm,score['2411/'+name]['default']['confusion'])
    tmp.replace(out)
    result=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,nb_frames,width,height,duration','-of','json',str(out)]))['streams'][0]
    assert result['codec_name']=='h264' and int(result['nb_frames'])==6*len(rows)
    (D/'video_check.json').write_text(json.dumps(dict(media=result,checked_all_eight_confusions=True,seed=2411),indent=2))
if __name__=='__main__':main()
