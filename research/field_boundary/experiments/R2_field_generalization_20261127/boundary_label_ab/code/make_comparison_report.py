"""Create the portable paired-experiment report and verify all predictions from disk."""
import base64
import csv
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from common import OUT, NAMES, SEEDS, digest, load, write

R=OUT/'south_review'
E=OUT/'evaluation'
KEYS=('cut','road','blocked')
COLORS=((255,75,161),(37,207,255),(255,188,45))
FIG='南区三类边界对照.png'
CSV='三类边界指标.csv'
HTML='南区边界标签对照报告.html'
LABELS=('原图','AI 独立描线','旧标签模型','恢复标签模型')


def encode(data):
    return base64.b64encode(data).decode('ascii')


def overlay(mask,color,alpha):
    a=Image.fromarray(mask.astype(np.uint8),'P')
    a.putpalette([0,0,0,*color]+[0]*762)
    a.info['transparency']=bytes([0,alpha])
    return a


def image64(im,kind='PNG'):
    stream=io.BytesIO()
    if kind=='PNG':im.save(stream,kind,optimize=True,bits=1)
    else:im.save(stream,kind,quality=91,subsampling=0)
    return encode(stream.getvalue())


def enlarged_reference(mask):
    return np.asarray(Image.fromarray(mask.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(3)))>0


def disk2(mask):
    h,w=mask.shape
    padded=np.pad(mask,2)
    return np.logical_or.reduce([padded[2+dy:2+dy+h,2+dx:2+dx+w]
                for dy in range(-2,3) for dx in range(-2,3) if dx*dx+dy*dy<=4])


def rgb(ident):
    pic=Image.new('RGB',(416,320))
    with Image.open(R/'blind'/(ident+'.jpg')) as im:
        pic.paste(im.resize((416,318),Image.Resampling.LANCZOS),(0,1))
    # All four panels share one display gamma. Model scoring uses unadjusted RGB.
    return pic.point([round(255*((n/255)**.77)) for n in range(256)]*3)


def font(size,medium=False):
    options=[('/System/Library/Fonts/STHeiti Medium.ttc' if medium else '/System/Library/Fonts/STHeiti Light.ttc'),
             '/System/Library/Fonts/Hiragino Sans GB.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
    return ImageFont.truetype(next(s for s in options if Path(s).exists()),size)


def samples_by_length(panel_runs, reviews):
    chosen={}
    for j,key in enumerate(KEYS):
        ordered=sorted((rec['counts'][j][3],rec['review_id']) for rec in panel_runs if rec['counts'][j][3]>0)
        chosen[key]=ordered[(len(ordered)-1)//2][1]
        assert chosen[key] in reviews['support'][key]['positive_frames']
    return chosen


def static_figure(figures, selected):
    gap=12;pw=384;ph=295;margin=30
    w=margin*2+4*pw+3*gap
    h=128+3*(ph+43)+48
    page=Image.new('RGB',(w,h),'#f7f8f6');draw=ImageDraw.Draw(page)
    ink='#1a3030';muted='#445956'
    draw.text((margin,20),'南区实拍中的三类边界',fill=ink,font=font(34,True))
    draw.text((margin,67),'同一个 RGB 模型，训练边界标签分别使用旧版和多边形恢复版。示例取各类核准线长度居中的一帧。',fill=muted,font=font(19))
    for col,txt in enumerate(LABELS):
        draw.text((margin+col*(pw+gap),105),txt,fill=ink,font=font(19,True))
    y=138
    for j,key in enumerate(KEYS):
        rid=selected[key]
        draw.rounded_rectangle((margin,y+3,margin+13,y+15),radius=3,fill=COLORS[j])
        draw.text((margin+22,y),NAMES[j]+'  '+rid,fill=ink,font=font(18,True))
        for col,im in enumerate(figures[key]):
            page.paste(im.resize((pw,ph),Image.Resampling.LANCZOS),(margin+col*(pw+gap),y+28))
        y+=ph+43
    draw.text((margin,y+1),'右侧三列压暗未核准区。彩线标出人工可读的 AI 参考线或模型阈值预测，参考线仅在图中加粗。图示取随机种子 2411。'.replace('人工可读的 ',''),fill=muted,font=font(17))
    page.save(OUT/FIG,optimize=True)


def render():
    scores=load(E/'summary.json');audit=load(OUT/'integrity.json')
    lock=load(R/'reference_lock.json');reference=load(R/'AI独立描线.json')
    assert scores['reference_sha256']==lock['reference_sha256']==digest(R/'AI独立描线.json')
    assert digest(R/'panel.json')==lock['panel_sha256']==scores['panel_sha256']
    recs=load(R/'panel.json')['frames']
    runs={(s,arm):load(E/f'{s}_{arm}.json') for s in SEEDS for arm in ('old','restored')}
    frame_rows={k:{v['review_id']:v for v in r['frames']} for k,r in runs.items()}
    selected=samples_by_length(runs[(SEEDS[0],'old')]['frames'],lock)
    frames={};figures={};neg={k:{a:[] for a in ('old','restored')} for k in KEYS}
    for item in recs:
        rid=item['review_id'];src=rgb(rid)
        masks=R/'reference_masks'/(rid+'.npz')
        assert digest(masks)==lock['mask_sha256'][rid]
        with np.load(masks) as f:
            support,truth=f['support'],f['truth']
        rec={'rgb':image64(src,'JPEG'),'note':reference['notes'][rid],'session':item['session'],
             'sample':item['sample_id'],'classes':{}}
        estimates={}
        for pair in runs:
            s,arm=pair
            assert runs[pair]['weights_sha256']==audit['training_runs'][f'{s}_{arm}']['sha256']
            with Image.open(E/'predictions'/f'{s}_{arm}'/(rid+'.png')) as im:
                bits=np.array(im)
            assert bits.shape==(320,416) and bits.max()<=7
            estimates[pair]=bits
        for j,key in enumerate(KEYS):
            area=support[j];gt=truth[j];n=int(gt.sum());sz=int(area.sum())
            shade=overlay(~area,(15,21,24),163)
            ref_overlay=overlay(enlarged_reference(gt)&area,COLORS[j],254)
            itemset={'shade':image64(shade),'ref':image64(ref_overlay),'refPixels':n,'tiles':sz//7000,'runs':{}}
            tiles=reference['references'][rid][key]['tiles']
            assert sz==7000*len(tiles)
            panels=[]
            if rid==selected[key]:
                raw=src.convert('RGBA'); shaded=Image.alpha_composite(raw,shade.convert('RGBA'))
                panels=[raw.copy(),Image.alpha_composite(shaded,ref_overlay.convert('RGBA'))]
            near_ref=disk2(gt)
            for s in SEEDS:
                for arm in ('old','restored'):
                    pair=(s,arm);estimate=((estimates[pair]&(1<<j))!=0)&area
                    recomputed=[int((estimate&near_ref).sum()),int(estimate.sum()),int((gt&disk2(estimate)).sum()),n]
                    assert recomputed==frame_rows[pair][rid]['counts'][j],(rid,key,s,arm)
                    if sz and not n:
                        neg[key][arm].append((s,recomputed[1],sz))
                    layer=overlay(estimate,COLORS[j],202)
                    itemset['runs'][f'{s}_{arm}']={'png':image64(layer),'counts':recomputed}
                    if panels and s==SEEDS[0]:panels.append(Image.alpha_composite(shaded,layer.convert('RGBA')))
            if panels:figures[key]=[v.convert('RGB') for v in panels]
            rec['classes'][key]=itemset
        frames[rid]=rec
    static_figure(figures,selected)
    data={'frames':frames,'samples':selected,'seeds':list(SEEDS),'name':dict(zip(KEYS,NAMES))}
    static=[]
    form=[]
    negd={}
    for k,name in zip(KEYS,NAMES):
        v=scores['classes'][k];m=scores['support'][k];negd[k]={}
        for arm in ('old','restored'):
            per=[]
            for s in SEEDS:
                counts=[(n,a) for aseed,n,a in neg[k][arm] if aseed==s]
                per.append(sum(n for n,_ in counts)/sum(a for _,a in counts))
            negd[k][arm]=float(np.mean(per))
        old,new=np.array(v['old_mean'])*100,np.array(v['restored_mean'])*100
        before_after=lambda idx:f'{old[idx]:.2f}% → {new[idx]:.2f}%'
        static.append('<tr><th>'+name+'</th><td>'+str(len(m['positive_frames']))+' / '+str(len(m['positive_sessions']))+
                      '</td><td>'+before_after(0)+'</td><td>'+before_after(1)+'</td><td><b>'+before_after(2)+'</b></td><td>'+
                      f'{v["paired_delta_pp"][2]:+.2f}</td></tr>')
        for seed_slot,s in enumerate(SEEDS):
            for arm in ('old','restored'):
                run=runs[(s,arm)];values=run['precision_recall_bf1'][KEYS.index(k)];counts=run['counts'][KEYS.index(k)]
                form.append([name,s,{'old':'旧标签','restored':'恢复标签'}[arm],*map(lambda x:round(100*x,6),values),
                             *counts,len(m['assessed_frames']),len(m['positive_frames']),len(m['positive_sessions']),m['tiles']])
        for arm,vals in [('三次旧标签均值',old),('三次恢复标签均值',new)]:
            form.append([name,'三次均值',arm,*[round(x,6) for x in vals],'','','','',len(m['assessed_frames']),len(m['positive_frames']),len(m['positive_sessions']),m['tiles']])
    with (OUT/CSV).open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file);writer.writerow(['类别','随机种子','训练标签','精确率（%）','召回率（%）','边界F1（%）','命中的预测像素','预测像素','命中的参考像素','参考像素','已评帧','有确认线的帧','有确认线的录包','核准格子']);writer.writerows(form)
    table2=[]
    for k,name in zip(KEYS,NAMES):
        v=scores['classes'][k];m=lock['support'][k]
        table2.append('<tr><th>'+name+'</th><td>'+' / '.join(f'{p[2]:+.2f}' for p in v['paired_deltas_by_seed_pp'])+
             '</td><td>'+f'{100*negd[k]["old"]:.2f}% → {100*negd[k]["restored"]:.2f}%</td><td>'+
             str(len(m['assessed_frames']))+' 帧 · '+str(m['tiles'])+' 格 · '+str(m['reference_pixels'])+' 线像素</td></tr>')
    semantic=scores['semantic_mean_miou']
    replacements={'__PRIMARY__':''.join(static),'__DETAILS__':''.join(table2),
                  '__OLD_SEM__':f'{100*semantic["old"]:.2f}%','__NEW_SEM__':f'{100*semantic["restored"]:.2f}%',
                  '__PAYLOAD__':json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')}
    page=Path(__file__).with_name('comparison_template.html').read_text()
    for token,value in replacements.items():
        assert page.count(token)==1,token
        page=page.replace(token,value)
    (OUT/HTML).write_text(page,encoding='utf-8')
    write(E/'report_checks.json',dict(compared_prediction_masks=36*len(runs),per_class_counts_recomputed=36*len(runs)*3,
            rendered_examples=selected,negative_frame_prediction_share=negd,
            html_sha256=digest(OUT/HTML),png_sha256=digest(OUT/FIG),csv_sha256=digest(OUT/CSV)))
    print('Verified and rendered',OUT/HTML,flush=True)


if __name__=='__main__':
    render()
