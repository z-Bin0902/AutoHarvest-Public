"""Independent map cache and image preview. Neither blocks inference or mapping."""
from bindings import *
from collections import OrderedDict,deque
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from pathlib import Path
import threading,time,traceback,io
import numpy as np,cv2
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from sensor_msgs.msg import Image,PointCloud2
from std_msgs.msg import String
from autohar_segformer.images import decode_rgb
from raw_messages import LazyMessage
from delta_contract import values
from rigid_reference import ReferenceBuffer,validate_contract

class Viewer(Node):
    def __init__(self,out,cfg):
        super().__init__('semantic_viewer');self.out=out;self.cfg=cfg;self.failure=None;self.finish=threading.Event()
        cv2.setNumThreads(1);self.lock=threading.Lock();self.images=OrderedDict();self.pending=None
        self.maps=[{},{}];self.batches=deque(maxlen=128);self.seq=0;self.pose=None;self.seg={};self.mapping={};self.jpeg={}
        self.snapshots=[];self.last_snapshot=-1;self.preview_count=0
        self.references=ReferenceBuffer(cfg['navigation']);self.map_stamp=None
        self.latest_quality=None;self.saved_map_reference=None
        self.create_subscription(PointCloud2,'/semantic_mapping/delta',self.receive_delta,10)
        self.create_subscription(String,'/semantic_navigation/poses',self.receive_pose,QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(String,'/segformer/status',lambda m:self.status('seg',m),10)
        self.create_subscription(String,'/semantic_mapping/status',lambda m:self.status('mapping',m),10)
        self.create_subscription(Image,'/camera/image_raw',self.receive_image,QoSProfile(depth=4,reliability=ReliabilityPolicy.RELIABLE),raw=True)
        self.create_subscription(Image,'/segformer/boxed_logits',self.receive_logits,QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE))
        self.preview=threading.Thread(target=self.preview_work,name='image-preview');self.preview.start()
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                u=urlparse(self.path)
                if u.path=='/':
                    page=(ROOT/'code/viewer.html').read_text()
                    script=(ROOT/'code/reference_view.js').read_text()
                    data=page.replace('</script></html>','</script><script>'+script+'</script></html>').encode()
                    mime='text/html; charset=utf-8'
                elif u.path=='/state':
                    q=parse_qs(u.query);data=json.dumps(owner.state(int(q.get('since',['-1'])[0]),int(q.get('layer',['1'])[0])),separators=(',',':')).encode();mime='application/json'
                elif u.path in ['/original.jpg','/overlay.jpg']:
                    with owner.lock:data=owner.jpeg.get(u.path[1:],b'')
                    mime='image/jpeg'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
                self.send_header('Cache-Control','no-store');self.end_headers()
                try:self.wfile.write(data)
                except (BrokenPipeError,ConnectionResetError):pass
        self.server=ThreadingHTTPServer(('127.0.0.1',cfg.get('viewer_port',8797)),Handler)
        self.http=threading.Thread(target=self.server.serve_forever,daemon=True);self.http.start()
        write(out/'viewer_url.json',dict(url=f'http://127.0.0.1:{self.server.server_port}',model=cfg['model_id']))

    def status(self,name,msg):
        d=json.loads(msg.data)
        with self.lock:setattr(self,name,d)
    def receive_pose(self,msg):
        d=json.loads(msg.data)
        validate_contract(d,self.cfg['navigation']['frame_id'])
        with self.lock:
            self.latest_quality=d.get('navigation_status')
            if not d['poses']:
                self.pose=None
                return
            self.references.add(d['poses'])
            s=self.references.latest();p=s['points'][self.cfg.get('display_pose_reference','imu')]
            self.pose=[p[0],p[1],s['yaw_rad'],(s['stamp_ns']-self.cfg['start_ns'])/1e9,s['chain']]
    def receive_delta(self,msg):
        a=values(msg);groups=[[],[]]
        for r in a:
            row=[int(r['kx']),int(r['ky']),int(r['kz']),float(r['x']),float(r['y']),float(r['z']),
                 int(r['semantic']),float(r['confidence']),int(r['flags']),int(r['active']),float(r['observed_s']),int(r['rgb'])]
            groups[int(r['layer'])].append(row)
        t=(stamp(msg)-self.cfg['start_ns'])/1e9
        with self.lock:
            self.map_stamp=stamp(msg)
            for layer,rows in enumerate(groups):
                for row in rows:self.maps[layer][tuple(row[:3])]=row
            self.seq+=1;self.batches.append((self.seq,groups))
            bucket=int(t//60)
            if bucket>self.last_snapshot:
                self.last_snapshot=bucket
                self.snapshots.append(dict(time_s=t,points=[r[:] for r in self.maps[1].values()],pose=self.pose))
    def state(self,since,layer):
        layer=1 if layer else 0
        with self.lock:
            full=since<0 or (self.batches and since<self.batches[0][0]-1)
            rows=list(self.maps[layer].values()) if full else [r for s,g in self.batches if s>since for r in g[layer]]
            map_reference,reference_error=self.references.at(self.map_stamp)
            latest_reference=self.references.latest()
            if map_reference is not None:self.saved_map_reference=map_reference
            elif self.saved_map_reference is not None and self.saved_map_reference['stamp_ns']==self.map_stamp:
                map_reference=self.saved_map_reference
            if self.latest_quality is None or self.latest_quality.get('reason') in ['input_silent','no_initialized_pose','navigation_source_frontier_stalled']:
                latest_reference=None
            for reference in (map_reference,latest_reference):
                if reference is not None:
                    reference['source_time_s']=(reference['stamp_ns']-self.cfg['start_ns'])/1e9
            return dict(seq=self.seq,full=bool(full),rows=rows,pose=self.pose,seg=self.seg,mapping=self.mapping,
                        model='SegFormer B0 · TensorRT FP16',session=self.cfg['session'],voxel_m=.25,
                        playback_rate=self.cfg.get('playback_rate',1.0),
                        map_reference=map_reference,latest_reference=latest_reference,
                        reference_error=reference_error,default_reference=self.cfg.get('display_pose_reference','imu'),
                        default_pose_time=self.cfg.get('display_pose_time','latest'),pose_quality=self.latest_quality,
                        display_bounds_m=self.cfg['video_bounds_m'],viewport_mode='fixed_until_user_action')
    def receive_image(self,raw):
        m=LazyMessage(raw,Image,image=True)
        with self.lock:
            self.images[stamp(m)]=m
            while len(self.images)>64:self.images.popitem(last=False)
    def receive_logits(self,msg):
        with self.lock:self.pending=msg
    def preview_work(self):
        last_saved=-1
        try:
            while not self.finish.wait(1/self.cfg['display_rate_hz']):
                with self.lock:
                    msg=self.pending;self.pending=None
                    image=self.images.get(stamp(msg)) if msg is not None else None
                if image is None:continue
                rgb=decode_rgb(image);box=np.frombuffer(msg.data,np.float32).reshape(512,512,4)
                h,w=rgb.shape[:2];scale=min(512/h,512/w);rh=round(h*scale);rw=round(w*scale);top=(512-rh)//2;left=(512-rw)//2
                restored=cv2.resize(box[top:top+rh,left:left+rw],(w,h),interpolation=cv2.INTER_LINEAR)
                labels=restored.argmax(2);labels[self.cfg['roi_bottom']:]=4
                colored=np.asarray(COLORS,np.uint8)[labels];overlay=cv2.addWeighted(rgb,.5,colored,.5,0)
                pairs={}
                for name,arr in [('original.jpg',rgb),('overlay.jpg',overlay)]:
                    small=cv2.resize(arr,(812,620),interpolation=cv2.INTER_AREA)
                    ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(small,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,88])
                    if not ok:raise ValueError('Preview encoding failed')
                    pairs[name]=encoded.tobytes()
                with self.lock:self.jpeg=pairs;self.preview_count+=1
                t=stamp(msg);bucket=int((t-self.cfg['start_ns'])/1e9//60)
                if bucket>last_saved:
                    last_saved=bucket;d=self.out/'examples'/str(t);d.mkdir(parents=True,exist_ok=True)
                    cv2.imwrite(str(d/'original.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));cv2.imwrite(str(d/'overlay.png'),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
                    ids=labels.astype(np.uint16);ids[ids==4]=65535;np.save(d/'labels.npy',ids)
        except Exception:self.failure=traceback.format_exc();self.get_logger().error(self.failure)
    def close(self):
        self.finish.set();self.preview.join(timeout=15);self.server.shutdown();self.server.server_close();self.http.join(timeout=3)
        write(self.out/'viewer_final.json',self.state(-1,1));write(self.out/'viewer_snapshots.json',self.snapshots)
        write(self.out/'viewer_summary.json',dict(delta_batches=self.seq,preview_frames=self.preview_count,
            geometry_records=len(self.maps[0]),xy_records=len(self.maps[1]),failure=self.failure))
