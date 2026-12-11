"""Render the four-class predictions on their common observed support, including derived field boundaries."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from diagnose_inputs import BASE, HERE, digest, read, rows, save, targets
from score_probe import confusion
from terrain import RELEASE
from visual_surfaces import PALETTE, font
sys.path.insert(0,str(RELEASE/"tools"))
from fusion import boundary_mask

ARMS = ("camera","mixed","ground","separated")
LABELS = ("当前 RGB","人工标注","仅相机","相机＋原混合粗糙度","相机＋近地表起伏","相机＋近地表起伏和上方结构")
W, H = 1304, 816
FPS = 4


def observed_boundaries(mask):
    # Mark only pairs of directly neighboring known pixels, using the same three field boundary classes.
    lookup=np.array([[0,2,1,4,0],[2,0,2,0,0],[1,2,0,4,0],[4,0,4,0,0],[0,0,0,0,0]],dtype="u1")
    cls=np.minimum(mask,4)
    bits=np.zeros_like(mask)
    horizontal=lookup[cls[:,:-1],cls[:,1:]]
    vertical=lookup[cls[:-1,:],cls[1:,:]]
    bits[:,:-1]|=horizontal
    bits[:,1:]|=horizontal
    bits[:-1,:]|=vertical
    bits[1:,:]|=vertical
    strict=boundary_mask(mask)
    tested=strict<255
    np.testing.assert_array_equal(bits[tested],strict[tested])
    assert not np.any(bits[mask>=4])
    return bits>0,int(np.count_nonzero(tested&(strict>0)))


def picture(rgb, mask):
    valid=mask<4
    dest=(.47*rgb).astype("u1")
    dest[valid]=np.rint(.80*PALETTE[mask[valid]]+.20*rgb[valid]).astype("u1")
    visible,strict=observed_boundaries(mask)
    dest[visible]=[255,255,255]
    return Image.fromarray(dest), int(visible.sum()), strict


def main():
    records, truth=rows("validation"),targets()
    path=BASE/"camera/validation_rgb.npy"
    assert digest(path)==read(BASE/"camera_audit.json")["splits"]["validation"]["files"][path.name]
    rgb=np.load(path,mmap_mode="r")
    assert rgb.shape==(*truth.shape,3)
    chosen=max(read(HERE/"visual_selection.json")["samples"],key=lambda a:min(a["road_and_blocked_support_in_crop"]))["sample_id"]
    cms={arm:np.zeros((4,4),"i8") for arm in ARMS}
    dest=OUT/"南区分割对照.mp4"
    tmp=OUT/".south-comparison.part.mp4"
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}",
         "-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-threads","4","-preset","fast","-crf","19",
         "-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    order=sorted(range(len(records)),key=lambda i:(records[i]["session"],records[i]["camera_stamp_ns"],records[i]["sample_id"]))
    boundary_counts=dict.fromkeys(("truth",*ARMS),0)
    strict_counts=dict.fromkeys(("truth",*ARMS),0)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        try:
            start_time={}
            for number,i in enumerate(order,1):
                row=records[i]
                sid=row["sample_id"]
                canvas=Image.new("RGB",(W,H),"#f5f5f0")
                draw=ImageDraw.Draw(canvas)
                draw.text((16,5),"南区四类分割　地表与上方结构分层对照",font=font(25,True),fill="#18343c")
                start_time.setdefault(row["session"],row["camera_stamp_ns"])
                delta=(row["camera_stamp_ns"]-start_time[row["session"]])/1e9
                draw.text((17,42),f'{number:03d}/370　{row["session"]}　距该录包首个验证帧 {delta:.1f} s　种子 2411',font=font(15),fill="#455b63")
                x=17
                for name,color in zip(("未收割作物","道路","已收区","不可通行区","相邻像素作业边界"),[*PALETTE,[255,255,255]]):
                    draw.rectangle((x,76,x+14,89),fill=tuple(map(int,color)),outline="#53656b")
                    draw.text((x+20,70),name,font=font(16),fill="#18343c")
                    x+=int(draw.textlength(name,font=font(16)))+50
                draw.text((x+14,70),"预测仅在有实测回波且人工标注有效处着色",font=font(16),fill="#455b63")
                gt=truth[i]
                target_pic,bc,strict=picture(rgb[i],gt)
                boundary_counts["truth"]+=bc
                strict_counts["truth"]+=strict
                pics=[Image.fromarray(rgb[i]),target_pic]
                with np.load(OUT/"predictions_2411"/(sid+".npz"),allow_pickle=False) as f:
                    flat,y=f["flat"],f["target"]
                    np.testing.assert_array_equal(gt.ravel()[flat],y)
                    valid=y<4
                    for arm in ARMS:
                        pred=f[arm]
                        cms[arm]+=confusion(y[valid],pred[valid])
                        dense=np.full(gt.shape,255,"u1")
                        dense.ravel()[flat[valid]]=pred[valid]
                        img,bc,strict=picture(rgb[i],dense)
                        boundary_counts[arm]+=bc
                        strict_counts[arm]+=strict
                        pics.append(img)
                for j,pic in enumerate(pics):
                    r,c=divmod(j,3)
                    left,top=16+428*c,103+352*r
                    draw.text((left,top),LABELS[j],font=font(18,True),fill="#18343c")
                    canvas.paste(pic,(left,top+28))
                if sid==chosen:
                    canvas.save(OUT/"图像与预测样例.png")
                ff.stdin.write(canvas.tobytes())
        finally:
            ff.stdin.close()
        if ff.wait():
            raise RuntimeError("comparison video encode failed")
    result=read(OUT/"scores.json")["runs"]["2411"]["all"]
    assert all(cms[k].tolist()==result[k]["default"]["confusion"] for k in ARMS)
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                    "-show_entries","stream=codec_name,width,height,nb_read_frames,r_frame_rate,duration","-of","json",
                    str(tmp)]))["streams"][0]
    assert (info["codec_name"],info["width"],info["height"],int(info["nb_read_frames"]))==("h264",W,H,len(records))
    assert abs(float(info["duration"])-len(records)/FPS)<.02
    tmp.replace(dest)
    save(OUT/"video_check.json",dict(seed=2411,stream=info,verified_confusions=list(ARMS),sample_id=chosen,
           derived_boundary_pixels=boundary_counts,full_cross_boundary_pixels=strict_counts,video_sha256=digest(dest),
           boundary="White pixels have a directly observed four-connected field class transition: 0↔2, field↔road, or field↔impassable. Exact agreement with the original boundary_mask wherever the complete five-pixel cross is observed. No connection across missing returns.",
           order="session and camera timestamp, 4 sampled frames/s"))


if __name__=="__main__":
    main()
