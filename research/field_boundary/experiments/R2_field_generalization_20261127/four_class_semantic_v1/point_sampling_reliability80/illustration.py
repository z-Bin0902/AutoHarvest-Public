"""Draw the same northern grid cell used to explain the previous sampler, after weights are locked."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from paths import OUT, PROJECT, cache_path, contract, manifest, read
from prepare import RELEASE, SCALE, candidate_edges, nearest_graph, point_features, spread_graph

SAMPLE='AH_20261117_144741_048392937_BJ_032'
GX,GY=2,10

def show_predictions(rgb,sem):
    seed=2411
    weights={i['arm']:i['sha256'] for i in read(OUT/'weights_locked.json')['models'] if i['seed']==seed}
    masks=[sem]
    for arm in ('attention','spread','quality'):
        with np.load(OUT/'example_predictions'/(arm+'.npz'),allow_pickle=False) as f:
            assert str(f['sample_id'])==SAMPLE and int(f['seed'])==seed and str(f['weight_sha256'])==weights[arm]
            pred=f['prediction']
        assert pred.shape==sem.shape and np.all(pred<4)
        masks.append(pred)
    palette=np.array([[230,173,50],[104,126,160],[82,157,110],[153,121,142]],np.uint8)
    valid=sem<4
    canvas=Image.new('RGB',(1432,662),'white')
    pen=ImageDraw.Draw(canvas)
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    def text(x,y,s,sz):
        pen.text((x,y),s,font=ImageFont.truetype(font,sz),fill='#233a40')
    text(18,4,'同一北区画面的四类分割',30)
    for i,lab in enumerate(('未收割作物','道路','已收区','不可通行区')):
        x=18+i*183;pen.rectangle((x,62,x+17,76),fill=tuple(palette[i]),outline='#5c6c70')
        text(x+25,50,lab,19)
    text(800,51,'暗部为无标注区域，白框为下排放大位置',19)
    res=getattr(Image,'Resampling',Image)
    rect=(max(0,GX*16-32),GY*16-32,max(0,GX*16-32)+110,GY*16-32+80)
    pw,ph=342,263;zoom_height=246
    for j,(y,title) in enumerate(zip(masks,('人工区域标注','原模型','只改取点','只改图块权重'))):
        x=18+354*j
        text(x,89,title,23)
        blended=rgb.astype(np.float32)*.48+palette[np.minimum(y,3)].astype(np.float32)*.52
        blended[~valid]=rgb[~valid].astype(np.float32)*.38
        edge=np.zeros(y.shape,bool)
        edge[:,1:]|=valid[:,1:]&valid[:,:-1]&(y[:,1:]!=y[:,:-1])
        edge[1:]|=valid[1:]&valid[:-1]&(y[1:]!=y[:-1])
        blended[edge]=blended[edge]*.35
        overlay=Image.fromarray(np.rint(blended).astype(np.uint8))
        canvas.paste(overlay.resize((pw,ph),res.LANCZOS),(x,130))
        pen.rectangle((x+rect[0]*pw/416,130+rect[1]*ph/320,x+rect[2]*pw/416,130+rect[3]*ph/320),outline='white',width=2)
        canvas.paste(overlay.crop(rect).resize((pw,zoom_height),res.NEAREST),(x,404))
    canvas.save(OUT/'同一北区画面的分割对照.png',optimize=True)

def make():
    if not (OUT/'weights_locked.json').exists():
        raise RuntimeError('Lock checkpoints before opening the northern example')
    p,lock=contract()
    row=next(r for r in manifest('test',p,lock) if r['sample_id']==SAMPLE)
    with np.load(PROJECT/'cache_416x320'/row['cache_file'],allow_pickle=False) as z:
        rgb,sem,reference=z['rgb'],z['sem'],z['patch_to_point']
    with np.load(RELEASE/row['frame_dir']/'fusion.npz',allow_pickle=False) as z:
        uv=(z['uv']+.5)*SCALE-.5+[0,1];source=z['source_index'];_,jump,_=point_features(z)
    old,_,oldslots=nearest_graph(uv,source)
    new,_,newslots=spread_graph(uv,source,jump,old,oldslots,int(row['lidar_stamp_ns']))
    with np.load(cache_path(row),allow_pickle=False) as z:
        assert np.array_equal(newslots,z['patch_to_point'])
    assert np.array_equal(oldslots,reference)
    _,rows,keys=candidate_edges(uv)
    index=GY*26+GX
    sets=[rows[keys==index],old[oldslots[index][oldslots[index]>=0]],new[newslots[index][newslots[index]>=0]]]
    xy=np.floor(uv+.5).astype(np.int32)
    labels=sem[xy[:,1].clip(0,319),xy[:,0].clip(0,415)]
    counts=[tuple(int((labels[k]==c).sum()) for c in (0,2)) for k in sets]
    assert counts[:2]==[(115,46),(16,0)] and sum(counts[2])==16
    page=Image.new('RGB',(1452,435),'white')
    dr=ImageDraw.Draw(page)
    path='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    def text(x,y,s,size):
        dr.text((x,y),s,font=ImageFont.truetype(path,size),fill='#1d343a')
    text(16,5,'同一个图块，改变取点后能否同时读到作物两侧的回波？',29)
    colors={0:'#ffb324',2:'#19e2db'}
    dr.ellipse((18,61,29,72),fill=colors[0],outline='#5e4719');text(38,47,'未收割作物',20)
    dr.ellipse((188,61,199,72),fill=colors[2],outline='#1f5555');text(209,47,'已收区',20)
    text(355,47,'蓝框为训练图上 16 × 16 像素的图块',20)
    xs=(16,374,732,1090);pw,ph=344,251;top=95
    im=Image.fromarray(rgb)
    res=getattr(Image,'Resampling',Image)
    ow=int(ph*416/320);pad=(pw-ow)//2
    page.paste(im.resize((ow,ph),res.LANCZOS),(xs[0]+pad,top))
    bx,by=GX*16,GY*16
    box=(xs[0]+pad+bx*ow/416,top+by*ph/320,xs[0]+pad+(bx+16)*ow/416,top+(by+16)*ph/320)
    dr.rectangle(box,outline='white',width=4);dr.rectangle(box,outline='#83c1ff',width=2)
    cw,ch=50,36;x0,y0=bx+8-cw//2,by+8-ch//2
    crop=im.crop((x0,y0,x0+cw,y0+ch)).resize((pw,ph),res.BICUBIC)
    text(xs[0],351,'相机原图',23);text(xs[0],390,'蓝框标出放大位置',18)
    for j,(indices,title) in enumerate(zip(sets,('共同视场中的候选','原取点','新取点')),1):
        x=xs[j];page.paste(crop,(x,top))
        dr.rectangle((x+(bx-x0)*pw/cw,top+(by-y0)*ph/ch,x+(bx+16-x0)*pw/cw,top+(by+16-y0)*ph/ch),outline='#a9d7ff',width=2)
        for idx in indices:
            u,v=uv[idx];px=x+(u+.5-x0)*pw/cw;py=top+(v+.5-y0)*ph/ch
            dr.ellipse((px-2.5,py-2.5,px+2.5,py+2.5),fill=colors[int(labels[idx])],outline='#29434a',width=1)
        text(x,351,title,23);text(x,390,f'未收割 {counts[j-1][0]} 点，已收 {counts[j-1][1]} 点',18)
    page.save(OUT/'同一作物交界的取点对照.png',optimize=True)
    show_predictions(rgb,sem)
    return counts

if __name__=='__main__':
    print(make())
