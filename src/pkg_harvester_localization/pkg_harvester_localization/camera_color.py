"""Bounded camera association and measured-RGB input for online global maps."""
from bisect import bisect_left
from pathlib import Path
import threading
import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory
from autohar_segformer.images import decode_rgb
from autohar_lidar_camera_preview.mount_geometry import load_mount_geometry, projection_parameters
from autohar_lidar_camera_preview.projection import project_points, validate_nominal_geometry
from .harvest_geometry import read_points, PoseSupportError
from .harvest_map import CameraColorMap, mount_rotation, self_mask


def stamp(message):
    return int(message.header.stamp.sec)*10**9+int(message.header.stamp.nanosec)


class CameraColorizer:
    def __init__(self, config, projection=None, mount=None, *, kernels=None):
        self.kernels = kernels
        self.prepared_cloud = self.prepared_scan = None
        self.prefetch_used = 0
        share=Path(get_package_share_directory('autohar_lidar_camera_preview'))/'config'
        self.projection=projection or yaml.safe_load((share/'nominal_8mm_1624x1240.yaml').read_text())['/**']['ros__parameters']
        self.projection=dict(self.projection)
        mount_fields = projection_parameters(mount or load_mount_geometry(share/'rigid_mount.yaml'))
        # A complete saved profile carries the geometry used for that run.
        if mount is not None or not projection or not mount_fields.keys() <= projection.keys():
            self.projection.update(mount_fields)
        p=self.projection
        self.rotation,_,self.translation=validate_nominal_geometry(p['r_camera_lidar'],p['camera_center_in_lidar_m'],p['t_camera_lidar_m'])
        self.cfg=config;self.width=int(p['expected_image_width']);self.height=int(p['expected_image_height'])
        self.roi_bottom=int(config.get('camera_roi_bottom',868));self.limit=int(config.get('camera_buffer_size',32))
        if not 0<self.roi_bottom<=self.height or not 2<=self.limit<=128:raise ValueError('Invalid camera ROI or buffer size')
        self.max_delta=round(float(p['max_pair_delta_s'])*1e9)
        self.images=[];self.lock=threading.Lock();self.received=0;self.rejected=0;self.clouds={};self.cloud_sequence=0;self.last_report=None

    def add_image(self, message):
        if (message.header.frame_id!=self.projection['expected_camera_frame'] or
                message.width!=self.width or message.height!=self.height):
            self.rejected+=1;return
        t=stamp(message)
        with self.lock:
            self.received+=1;i=bisect_left([x[0] for x in self.images],t)
            row=(t,self.received-1,message)
            if i<len(self.images) and self.images[i][0]==t:self.images[i]=row
            else:self.images.insert(i,row)
            if len(self.images)>self.limit:del self.images[:len(self.images)-self.limit]

    def pair(self, cloud_stamp):
        with self.lock:
            if not self.images or self.images[-1][0]<cloud_stamp:
                raise PoseSupportError('Waiting for camera timestamp to bracket scan')
            row=min(self.images,key=lambda x:abs(x[0]-cloud_stamp))
        if abs(row[0]-cloud_stamp)>self.max_delta:
            raise PoseSupportError('Camera/LiDAR pair exceeds 60 ms; no RGB points inserted')
        return row

    def _scan_indices(self, points, times):
        # Other PointCloud2 field types retain their original NumPy promotion rules.
        if self.kernels is not None and points.dtype == np.float32 and times.dtype == np.float64:
            enabled = self.cfg['self_filter']['enabled']
            upright = points[:, :3] @ mount_rotation(self.cfg).T if enabled else None
            boxes = self.cfg['self_filter']['boxes'] if enabled else ()
            return self.kernels.scan_indices(points, times, self.cfg['range_m'], upright, boxes)
        ranges=np.linalg.norm(points[:,:3],axis=1)
        good=np.isfinite(points).all(1)&np.isfinite(times)&(ranges>=self.cfg['range_m'][0])&(ranges<=self.cfg['range_m'][1])
        removed=self_mask(points[:,:3],self.cfg)&good;ids=np.flatnonzero(good&~removed)
        return ids,int(removed.sum())

    def _visible_pixels(self, local):
        if self.kernels is not None:
            return self.kernels.visible_pixels(local, self.rotation, self.translation, self.projection,
                                              self.width, self.height, self.roi_bottom,
                                              float(self.cfg['range_m'][1]))
        p=self.projection
        uv,depth,inside=project_points(local,self.rotation,self.translation,p['fx'],p['fy'],p['cx'],p['cy'],self.width,self.height,.5,float(self.cfg['range_m'][1]))
        bins=(uv[:,1]//2)*((self.width+1)//2)+uv[:,0]//2
        z=np.full(((self.width+1)//2)*((self.height+1)//2),np.inf);np.minimum.at(z,bins,depth)
        visible=(depth<=z[bins]+.15+.003*depth)&(uv[:,1]<self.roi_bottom)
        return inside[visible],uv[visible]

    def prepare_scan(self, message):
        if message.header.frame_id!=self.cfg['input_lidar_frame']:raise ValueError('Unexpected LiDAR frame')
        points,times=read_points(message)
        if len(points)>400000:raise ValueError('Scan exceeds bounded camera mapping input')
        ids,removed=self._scan_indices(points,times)
        ns=np.rint(times[ids]*1e9).astype(np.int64);t=stamp(message)
        if len(ns) and (ns.min()<t-1000000 or ns.max()>t+150000000):raise ValueError('Point timestamps outside scan support')
        return points[ids],ns,removed,ids

    def prefetch_scan(self, message):
        # Only the map worker accesses this slot. Failed speculative work is retried
        # under the normal validation path if that exact message is finally selected.
        self.prepared_cloud, self.prepared_scan = message, None
        try:
            self.prepared_scan = self.prepare_scan(message)
        except Exception:
            return False
        return True

    def select_scan(self, message):
        prepared = self.prepared_scan if self.prepared_cloud is message else None
        self.prepared_cloud = self.prepared_scan = None
        if prepared is not None:self.prefetch_used+=1
        points,ns,removed,ids = prepared if prepared is not None else self.prepare_scan(message)
        t=stamp(message)
        if len(self.clouds)>=self.cfg.get('max_pending_scans',16):raise RuntimeError('Camera pending scans exceed bound')
        self.clouds[t]=(self.cloud_sequence,ids);self.cloud_sequence+=1
        return points,ns,removed

    def colorize(self, cloud_stamp, world, origins, point_times, camera_pose):
        image_stamp,image_index,message=self.pair(cloud_stamp)
        origin,rotation=camera_pose(image_stamp)
        local=(world[:,:3].astype(np.float64)-origin)@rotation
        inside,uv=self._visible_pixels(local)
        if not len(inside):raise PoseSupportError('No visible camera ROI points')
        image=decode_rgb(message)
        if image.shape!=(self.height,self.width,3):raise ValueError('Invalid decoded camera dimensions')
        take=np.linspace(0,len(inside)-1,min(len(inside),self.cfg['max_points_per_scan']),dtype=int)
        inside=inside[take];uv=uv[take];rgb=image[uv[:,1],uv[:,0]]
        sequence,source_ids=self.clouds[cloud_stamp]
        source=np.zeros(len(inside),dtype=[(k,'<i8') for k in CameraColorMap.SOURCE_FIELDS])
        source['camera_index']=image_index;source['cloud_index']=sequence;source['point_index']=source_ids[inside]
        source['camera_stamp_ns']=image_stamp;source['lidar_stamp_ns']=cloud_stamp;source['point_time_ns']=point_times[inside]
        source['u']=uv[:,0];source['v']=uv[:,1]
        self.last_report={'camera_stamp_ns':image_stamp,'pair_delta_ms':(image_stamp-cloud_stamp)/1e6,'colored_points':len(inside),'all_rgb':True}
        return world[inside],origins[inside],rgb,source

    def discard(self, cloud_stamp):
        self.clouds.pop(cloud_stamp,None)
