"""Count very short unknown runs between relevant known classes without converting them into labels."""
import csv,json,os
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from geo_inventory import OUT,RELEASE,source_rows
from area_split import write

PAIRS=np.array([[-1,1,0,2],[1,-1,1,-1],[0,1,-1,2],[2,-1,2,-1]])
cv2.setNumThreads(1)
def crossings(mask):
    counts=np.zeros((4,3),np.int64)
    for view in (mask,mask.T):
        y,x=np.nonzero((view[:,:-1]<4)&(view[:,1:]==255))
        for gap in range(1,5):
            end=x+gap+1;good=end<view.shape[1]
            y,x,end=y[good],x[good],end[good]
            other=view[y,end];found=other<4
            cls=PAIRS[view[y[found],x[found]],other[found]]
            counts[gap-1]+=np.bincount(cls[cls>=0],minlength=3)
            y,x=y[~found],x[~found]
    return counts
def frame(rec):
    mask=cv2.imread(str(RELEASE/rec['path']/'semantic.png'),0)
    assert mask.shape==(1240,1624)
    return rec['sample_id'],np.asarray(rec['boundary_positive_pixels'])>0,crossings(mask)
def rectangle_test():
    a,b=Image.new('1',(17,14)),Image.new('1',(17,14))
    ImageDraw.Draw(a).rectangle((0,0,8,13),fill=1)
    ImageDraw.Draw(b).rectangle((8,0,16,13),fill=1)
    x,y=np.asarray(a),np.asarray(b)
    mask=np.where(x&~y,0,np.where(y&~x,2,255)).astype(np.uint8)
    assert crossings(mask).sum()==14 and np.all(mask[:,8]==255) and mask.max()==255
    assert not np.any((mask[:,:-1]==0)&(mask[:,1:]==2))
    return dict(shared_vertices=True,shared_column_pixels=14,strict_horizontal_cut_transitions=0,
                cut_pairs_across_one_unknown_pixel=int(crossings(mask)[0,0]))
def review(folder,train,rows,values):
    current={r['sample_id']:r for r in rows}
    names=('接茬线','道路边','不可通行区边')
    picks=[];chosen=set()
    for k in range(3):
        possible=[(sid,int(gap[0,k])) for sid,pos,gap in values if sid in train and not pos[k] and gap[0,k]>=32]
        possible.sort(key=lambda v:(-v[1],v[0]));seen={};local=[]
        for sid,n in possible:
            r=current[sid];s=r['session'];t=r['camera_stamp_ns']
            if sid in chosen or len(seen.get(s,[]))>=3 or any(abs(t-u)<20e9 for u in seen.get(s,[])):continue
            seen.setdefault(s,[]).append(t);chosen.add(sid);local.append((k,sid,n))
            if len(local)>=6:break
        picks.extend(local)
    with (folder/'标注优先复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f);out.writerow(['优先复核类别','相机帧','原始会话','该类已确认边界像素','相隔1个未知像素的水平或垂直端点对','原图相对路径','语义标注相对路径'])
        for k,sid,n in picks:
            r=current[sid];p=RELEASE/r['path']
            out.writerow([names[k],sid,r['session'],r['boundary_positive_pixels'][k],n,os.path.relpath(p/'image.png',folder),os.path.relpath(p/'semantic.png',folder)])
    palette=np.array([[230,173,50],[104,126,160],[82,157,110],[153,121,142],[60,64,71]],np.uint8)
    table=np.full((5,5),-1,np.int8);table[:4,:4]=PAIRS
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    panel=Image.new('RGB',(960,3*269+36),'white');draw=ImageDraw.Draw(panel)
    for i,h in enumerate(('Location in original frame','Camera detail','Native semantic mask')):
        draw.text((320*i+5,6),h,font=font,fill=(27,44,61))
    for k in range(3):
        best=None
        for _,sid,_ in (p for p in picks if p[0]==k):
            d=RELEASE/current[sid]['path'];lab=cv2.imread(str(d/'semantic.png'),0);a=np.minimum(lab,4);g=np.zeros(a.shape,bool)
            g[:,1:-1]|=(a[:,1:-1]==4)&(table[a[:,:-2],a[:,2:]]==k)
            g[1:-1,:]|=(a[1:-1,:]==4)&(table[a[:-2,:],a[2:,:]]==k)
            yy,xx=np.nonzero(g);near=(yy>=int(.43*a.shape[0]))&(yy<int(.86*a.shape[0]))&(xx>60)&(xx<a.shape[1]-60)
            rank=int(near.sum())
            if not near.any():near=np.ones(len(yy),bool)
            if best is None or rank>best[0]:best=(rank,sid,d,a,g,yy[near],xx[near])
        _,sid,d,a,g,yy,xx=best
        bins=yy//32*((a.shape[1]+31)//32)+xx//32
        mask=bins==np.bincount(bins).argmax();cx,cy=int(np.median(xx[mask])),int(np.median(yy[mask]))
        x=int(np.clip(cx-48,0,a.shape[1]-96));y=int(np.clip(cy-36,0,a.shape[0]-72))
        orig=Image.open(d/'image.png').convert('RGB');thumb=orig.resize((320,240),Image.Resampling.LANCZOS)
        pen=ImageDraw.Draw(thumb);pen.rectangle((x*320/orig.width,y*240/orig.height,(x+96)*320/orig.width,(y+72)*240/orig.height),outline=(255,40,105),width=2)
        src=orig.crop((x,y,x+96,y+72)).resize((320,240),Image.Resampling.BICUBIC)
        rgb=palette[a[y:y+72,x:x+96]].copy();rgb[g[y:y+72,x:x+96]]=(255,25,100)
        layer=Image.fromarray(rgb).resize((320,240),Image.Resampling.NEAREST)
        top=36+k*269
        for j,img in enumerate((thumb,src,layer)):panel.paste(img,(320*j,top))
        draw.text((5,top+242),('Cut','Road','Blocked')[k]+'   '+sid,font=font,fill=(27,44,61))
    panel.save(folder/'标注缝隙对照.png')
    return len(picks)
def main():
    folder=OUT/'diagnostics';folder.mkdir(exist_ok=True)
    c=json.loads((OUT/'split/cohorts.json').read_text());ids={'train':set(c['train_levels']['all_train']),'validation':set(c['validation'])}
    assert not (ids['train']|ids['validation'])&set(c['heldout'])
    rows=[r for r in source_rows() if r['sample_id'] in ids['train']|ids['validation']]
    with ProcessPoolExecutor(max_workers=3) as ex: values=list(ex.map(frame,rows,chunksize=12))
    result={'definition':'In native semantic.png along a row or column only, examine two known endpoints of a categorical boundary with only 1 to 4 unknown pixels between them. A candidate gap is not ground truth. Excludes the northern holdout.',
            'synthetic_rectangles':rectangle_test(),'boundary_order':['cut','road','blocked'],'subsets':{}}
    for name,subset in ids.items():
        use=[(pos,gap) for sid,pos,gap in values if sid in subset]
        pos=np.stack([v[0] for v in use]);gap=np.stack([v[1] for v in use])
        result['subsets'][name]=dict(frames=len(use),strict_positive_frames=pos.sum(0).tolist(),
            no_strict_positive_but_one_px_gap_frames=((~pos)&(gap[:,0,:]>0)).sum(0).tolist(),
            no_strict_positive_and_32_one_px_endpoint_pairs=((~pos)&(gap[:,0,:]>=32)).sum(0).tolist(),
            no_strict_positive_and_100_one_px_endpoint_pairs=((~pos)&(gap[:,0,:]>=100)).sum(0).tolist(),
            no_strict_positive_but_one_to_four_px_gap_frames=((~pos)&(gap.sum(1)>0)).sum(0).tolist(),
            one_to_four_px_gap_endpoint_pairs_by_gap=gap.sum(0).tolist())
    result['priority_review_frames']=review(folder,ids['train'],rows,values)
    write(folder/'short_unknown_gaps.json',result);print(result['subsets'],flush=True)
if __name__=='__main__':main()
