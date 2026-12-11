"""Plot the actual model-input features on a returned training image with all four labels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties
from PIL import Image
import cv2
import numpy as np
import subprocess
from paths import HERE,DS,SUP,H,W
from geometry import I

def main():
    font=subprocess.check_output(["fc-match","-f","%{file}","Noto Sans CJK SC:lang=zh-cn"],text=True)
    plt.rcParams.update({"font.family":FontProperties(fname=font).get_name(),"axes.unicode_minus":False,"font.size":10})
    sid="M02";thumb=cv2.resize(np.asarray(Image.open(SUP/sid/"image.png").convert("RGB")),(W,H-2),interpolation=cv2.INTER_AREA)
    figure,axes=plt.subplots(2,3,figsize=(13,7.7),layout="constrained")
    with np.load(HERE/"几何缓存"/(sid+".npz")) as f:
        flat,meas=f["flat"],f["measured"].astype(np.float32)
        loc,lv,hist,hv=f["local"],f["local_features"],f["historical"],f["history_features"]
    def layer(ax,idx,values,title,cmap,vmin,vmax,unit):
        ax.imshow(thumb,alpha=.45)
        p=ax.scatter(idx%W,idx//W-1,c=values,s=1.7,linewidths=0,cmap=cmap,vmin=vmin,vmax=vmax,rasterized=True)
        ax.set_title(title);figure.colorbar(p,ax=ax,orientation="horizontal",fraction=.055,pad=.03,label=unit)
    axes[0,0].imshow(thumb);axes[0,0].set_title("当前 RGB · 返标第 1339 张")
    layer(axes[0,1],flat,meas[:,0]*50,"当前实测光轴深度","turbo_r",0,20,"米，20 米及以上同色")
    layer(axes[0,2],np.r_[loc,hist],np.r_[lv[:,0],hv[:,0]]*10,"新增近距深度","turbo_r",0,10,"米，当前邻域及经核对的历史观测")
    jump=meas[:,12:14].any(1)
    axes[1,0].imshow(thumb);axes[1,0].scatter(flat[jump]%W,flat[jump]//W-1,s=2,c="#dc275d",linewidths=0)
    axes[1,0].set_title("同线斜距突变 · 红点")
    h=meas[:,I["ground_valid"]]>0
    layer(axes[1,1],flat[h],meas[h,I["height_above_ground"]]*4,"相对局部地面的高度","viridis",-.3,2,"米，端点以外取端点颜色")
    k=meas[:,I["plane_valid"]]>0
    layer(axes[1,2],flat[k],meas[k,I["plane_roughness"]],"跨线邻域去坡粗糙度","magma",0,.30,"米，0.30 米及以上同色")
    for ax in axes.flat:ax.axis("off");ax.set(xlim=(-.5,W-.5),ylim=(H-2-.5,-.5))
    figure.suptitle("同一相机帧进入两种融合网络的几何观测",fontsize=16)
    figure.savefig(HERE/"返标实帧几何输入.png",dpi=145);plt.close(figure)
if __name__=="__main__":main()

