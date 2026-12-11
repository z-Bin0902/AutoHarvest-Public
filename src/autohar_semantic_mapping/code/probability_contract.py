"""Sample the exact align_corners=False restored logits at visible source pixels."""
import numpy as np

def sampled_probabilities(boxed,pixels,original_shape=(1240,1624)):
    h,w=original_shape;bh,bw=boxed.shape[:2]
    scale=min(bh/h,bw/w);rh=max(1,round(h*scale));rw=max(1,round(w*scale))
    top=(bh-rh)//2;left=(bw-rw)//2
    uv=np.asarray(pixels)
    if boxed.shape!=(512,512,4) or uv.ndim!=2 or uv.shape[1]!=2:raise ValueError('Invalid logits/pixel shape')
    if np.any(uv<0) or np.any(uv[:,0]>=w) or np.any(uv[:,1]>=h):raise ValueError('Pixel outside original raster')
    x=np.clip((uv[:,0].astype(np.float32)+.5)*np.float32(rw/w)-.5,0,rw-1)
    y=np.clip((uv[:,1].astype(np.float32)+.5)*np.float32(rh/h)-.5,0,rh-1)
    x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);x1=np.minimum(x0+1,rw-1);y1=np.minimum(y0+1,rh-1)
    wx=(x-x0).astype(np.float32)[:,None];wy=(y-y0).astype(np.float32)[:,None]
    a=boxed[top+y0,left+x0]*(1-wx)+boxed[top+y0,left+x1]*wx
    b=boxed[top+y1,left+x0]*(1-wx)+boxed[top+y1,left+x1]*wx
    logits=a*(1-wy)+b*wy
    p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    return p.astype(np.float32)
