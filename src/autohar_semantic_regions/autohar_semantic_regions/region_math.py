"""Batched finite linear quantiles for small region distributions."""
import numpy as np


def quantiles(values, q=(.1,.5,.9), axis=0):
    a=np.asarray(values,dtype=float)
    a=np.moveaxis(a,axis,0)
    shape=a.shape[1:];columns=int(np.prod(shape))
    a=a.reshape(len(a),columns)
    if not len(a):return np.full((len(q),)+shape,np.nan)
    a=np.where(np.isfinite(a),a,np.nan)
    sizes=np.isfinite(a).sum(axis=0)
    ordered=np.sort(a,axis=0)
    pos=np.maximum(sizes-1,0)[None,:]*np.asarray(q)[:,None]
    lo=np.floor(pos).astype(int);hi=np.ceil(pos).astype(int)
    cols=np.arange(columns)[None,:]
    result=ordered[lo,cols]*(1-(pos-lo))+ordered[hi,cols]*(pos-lo)
    result[:,sizes==0]=np.nan
    return result.reshape((len(q),)+shape)


def feature_distance(delta):
    """Same joint geometry and reflection criterion at local and regional scales."""
    d=np.nan_to_num(np.asarray(delta),nan=0.)
    return np.maximum(np.linalg.norm(d[...,:3],axis=-1),np.max(d[...,3:],axis=-1))


def lookup_cells(keys,query):
    origin=keys.min(axis=0);extent=keys.max(axis=0)-origin+1
    stride=np.array([extent[1],1]);linear=(keys-origin)@stride
    shape=query.shape[:-1];flat=query.reshape(-1,2)
    idx=np.searchsorted(linear,(flat-origin)@stride);safe=np.minimum(idx,len(keys)-1)
    valid=(idx<len(keys))&np.all(flat==keys[safe],axis=1)
    return np.where(valid,idx,len(keys)).reshape(shape)
