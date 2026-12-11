"""Give each shortlisted training frame one traceable native-pixel location and a visual comparison."""
import base64,csv,html,io,os
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from geo_inventory import OUT

ORDER=['接茬线','道路边','不可通行区边']
PAIR=np.array([[-1,1,0,2,-1],[1,-1,1,-1,-1],[0,1,-1,2,-1],[2,-1,2,-1,-1],[-1,-1,-1,-1,-1]],np.int8)
PALETTE=np.array([[230,173,50],[104,126,160],[82,157,110],[153,121,142],[60,64,71]],np.uint8)
def sample(lab,kind):
    a=np.minimum(lab,4)
    horizontal=np.zeros(a.shape,bool);vertical=np.zeros_like(horizontal)
    horizontal[:,1:-1]=(a[:,1:-1]==4)&(PAIR[a[:,:-2],a[:,2:]]==kind)
    vertical[1:-1,:]=(a[1:-1,:]==4)&(PAIR[a[:-2,:],a[2:,:]]==kind)
    all_gaps=horizontal|vertical
    yy,xx=np.nonzero(all_gaps)
    near=(yy>=.43*a.shape[0])&(yy<.86*a.shape[0])&(xx>60)&(xx<a.shape[1]-60)
    if near.any():xx,yy=xx[near],yy[near]
    bins=yy//32*((a.shape[1]+31)//32)+xx//32
    local=bins==np.bincount(bins).argmax();xx,yy=xx[local],yy[local]
    take=np.argmin((xx-np.median(xx))**2+(yy-np.median(yy))**2);x,y=int(xx[take]),int(yy[take])
    direction='水平' if horizontal[y,x] else '垂直'
    assert lab[y,x]==255 and all_gaps[y,x]
    return a,all_gaps,x,y,direction
def preview(orig,mask,all_gaps,x,y):
    x0=int(np.clip(x-56,0,orig.width-112));y0=int(np.clip(y-42,0,orig.height-84))
    box=(x0,y0,x0+112,y0+84);size=(304,228)
    context=orig.resize(size,Image.Resampling.LANCZOS);pen=ImageDraw.Draw(context)
    pen.rectangle((x0*size[0]/orig.width,y0*size[1]/orig.height,(x0+112)*size[0]/orig.width,(y0+84)*size[1]/orig.height),outline=(255,35,105),width=2)
    enlarged=orig.crop(box).resize(size,Image.Resampling.BICUBIC)
    colour=PALETTE[mask[y0:y0+84,x0:x0+112]].copy()
    colour[all_gaps[y0:y0+84,x0:x0+112]]=(255,30,100)
    pixel=Image.fromarray(colour).resize(size,Image.Resampling.NEAREST)
    strip=Image.new('RGB',(3*size[0],size[1]))
    for j,part in enumerate((context,enlarged,pixel)):strip.paste(part,(j*size[0],0))
    buf=io.BytesIO();strip.save(buf,format='JPEG',quality=89,optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
def main():
    folder=OUT/'diagnostics';index=folder/'标注优先复核.csv';rows=list(csv.DictReader(index.open(encoding='utf-8-sig')))
    doc=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>训练标注逐帧复核</title><style>body{max-width:960px;margin:26px auto;padding:0 16px;font:16px/1.65 system-ui,sans-serif;color:#203840}img{width:100%;display:block}h1,h2{line-height:1.35}h2{border-top:1px solid #c9d7d5;padding-top:18px;margin-top:28px}h3{margin:25px 0 6px;font-size:17px}p{margin:6px 0}a{color:#136b73}.dim{color:#4e6570;font-size:14px}</style><h1>训练标注逐帧复核</h1><p>以下训练帧的目标类别在原边界标签中为空。每帧挑出一个实际的未知像素，它两侧恰为相关的两个已知类别。坐标以原图左上角为原点，按零起点计。</p><p>每组从左到右为全图位置、原图细节、语义标注细节。亮粉色为候选的单像素缝隙，灰色为其余未知区域。请对照原图确认可见共边、田埂、遮挡或确实无法判定的情况。</p>''']
    previous=''
    for row in rows:
        k=row['优先复核类别'];impath=row['原图相对路径'];sem=row['语义标注相对路径']
        with Image.open(folder/sem) as m:lab=np.array(m)
        a,g,x,y,dirs=sample(lab,ORDER.index(k))
        with Image.open(folder/impath) as image:data=preview(image.convert('RGB'),a,g,x,y)
        row.update({'复核像素x（零起点）':x,'复核像素y（零起点）':y,'两侧已知像素方向':dirs})
        if previous!=k:doc.append('<h2>'+html.escape(k)+'</h2>');previous=k
        sid=html.escape(row['相机帧']);n=row['相隔1个未知像素的水平或垂直端点对']
        doc.append(f'<h3>{sid}</h3><img alt="{k} · 原图和标注对照" src="data:image/jpeg;base64,{data}"><p class="dim">原图像素 ({x}, {y})，{dirs}两侧为相关类别。全帧共有 {n} 处端点对。　<a href="{html.escape(impath)}">打开原始相机图</a>　<a href="{html.escape(sem)}">打开原始语义掩膜</a></p>')
    doc.append('</html>');tmp=folder/'复核页.working';tmp.write_text(''.join(doc),encoding='utf-8');tmp.replace(folder/'标注复核页.html')
    temp=index.with_suffix('.expanded')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    os.replace(temp,index);print('Verified review coordinates for',len(rows),'original images.',flush=True)
if __name__=='__main__':main()
