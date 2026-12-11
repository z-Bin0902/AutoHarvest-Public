"""Full source-time video; stored metric labels never imply per-frame/map accuracy."""
from bindings import *
import math,subprocess
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont

BG=np.array([16,26,38],np.uint8)
PALETTE=np.array(COLORS+[[183,136,255]],np.uint8)
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'

class VideoRenderer:
    def __init__(self,cfg,out):
        self.cfg=cfg;self.out=out;self.fps=cfg['video_fps'];self.index=0;self.last_source=None
        self.image=np.full((374,490,3),BG,np.uint8);self.overlay=self.image.copy()
        self.reference=None;self.current_reference=None;self.current_quality=None
        self.map_stamp=None;self.map_count=0;self.seg_count=0
        self.status='等待原始相机数据';self.perf={};self.image_record_ns=None;self.preview_count=0
        lo=np.floor(np.array(cfg['video_bounds_m'][:2])/.25).astype(int)
        hi=np.ceil(np.array(cfg['video_bounds_m'][2:])/.25).astype(int)
        self.lo=lo;self.hi=hi;self.raster=np.full((hi[1]-lo[1]+1,hi[0]-lo[0]+1,3),BG,np.uint8)
        self.map_image=None;self.dirty=True;self.outside=0;self.path=[];self.seen=None
        self.stats_tick=None;self.stats_image=None;self.snapshot_done=False
        self.base=Image.new('RGB',(1600,900),tuple(BG));d=ImageDraw.Draw(self.base)
        self.font=ImageFont.truetype(FONT,19);self.small=ImageFont.truetype(FONT,15)
        title=cfg.get('scene_title','标志性场景')
        d.text((24,12),title+' · SegFormer 语义建图',font=ImageFont.truetype(FONT,27),fill='white')
        d.text((24,53),'录包 '+cfg['session']+' · SegFormer-B0 · IMU＋GNSS ESKF',font=self.small,fill='#b6c8dc')
        d.text((24,83),'原始相机',font=self.font,fill='white');d.text((24,496),'模型预测叠加',font=self.font,fill='white')
        d.text((542,83),'当前片段累计地图｜视野外保留，视野内融合更新',font=self.font,fill='white')
        d.text((1040,16),'定位连续性修复 · 原始数据只读',font=self.font,fill='#f4d472')
        d.text((1040,48),'原图 · 模型预测 · 世界坐标累计地图',font=self.small,fill='#b6c8dc')
        for i,(name,col) in enumerate(zip(NAMES+['冲突 / 待确认'],PALETTE)):
            x=550+i*170;d.rectangle((x,730,x+11,741),fill=tuple(col));d.text((x+17,722),name,font=self.small,fill='#d6e4ef')
        d.text((550,858),'白色：当前图像时刻车辆中心 C；金圈：最后入图位置。固定米制尺度。',font=self.small,fill='#9eb1c4')
        self.base_array=np.array(self.base)
        self.log=(out/'encode.log').open('w')
        cmd=[cfg['ffmpeg'],'-hide_banner','-loglevel','warning','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1600x900','-r',str(self.fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast',
            '-crf','22','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'semantic_mapping_full.mp4')]
        write(out/'encoder_command.json',cmd)
        self.encoder=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=self.log)
        self.ledger=(out/'video_frames.jsonl').open('w')

    def update_map(self,delta,reference,t):
        a=delta[delta['layer']==1]
        x=a['kx']-self.lo[0];y=self.hi[1]-a['ky'];ok=(x>=0)&(y>=0)&(x<self.raster.shape[1])&(y<self.raster.shape[0])
        self.outside+=int((~ok).sum());a=a[ok];x=x[ok];y=y[ok]
        cls=np.where(a['semantic']==65535,4,a['semantic']).astype(int)
        cls=np.where((a['flags']&12)!=0,5,cls)
        colors=PALETTE[cls];colors[a['active']==0]=BG
        self.raster[y,x]=colors;self.dirty=True;self.reference=reference;self.map_stamp=int(t);self.map_count+=1
        if len(x):
            bounds=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]
            if self.seen is None:self.seen=bounds
            else:self.seen=[min(self.seen[0],bounds[0]),min(self.seen[1],bounds[1]),max(self.seen[2],bounds[2]),max(self.seen[3],bounds[3])]
        if reference:self.path.append(reference['points'][self.cfg.get('display_pose_reference','imu')][:2])

    def update_pose(self,reference,quality):
        self.current_reference=reference;self.current_quality=quality

    def update_image(self,rgb,boxed,record_ns,source,status,perf):
        h,w=rgb.shape[:2];scale=min(512/h,512/w);rh=round(h*scale);rw=round(w*scale)
        top=(512-rh)//2;left=(512-rw)//2
        # Restore continuous logits directly to the display raster. Mapping
        # independently samples the original image pixel coordinates unchanged.
        restored=cv2.resize(boxed[top:top+rh,left:left+rw],(490,374),interpolation=cv2.INTER_LINEAR)
        labels=restored.argmax(2).astype(np.uint8)
        source_y=(np.arange(374)+.5)*h/374-.5
        labels[source_y>=self.cfg['roi_bottom']]=4
        self.image=cv2.resize(rgb,(490,374),interpolation=cv2.INTER_AREA)
        self.overlay=cv2.addWeighted(self.image,.52,PALETTE[labels],.48,0)
        self.image_record_ns=int(record_ns);self.last_source=source;self.status=status;self.perf=perf;self.seg_count+=1
        snapshot_ns=self.cfg['start_ns']+round((self.cfg['gif_start_s']+2.5)*1e9)
        if not self.snapshot_done and record_ns>=snapshot_ns:
            full_logits=cv2.resize(boxed[top:top+rh,left:left+rw],(w,h),interpolation=cv2.INTER_LINEAR)
            full_labels=full_logits.argmax(2).astype(np.uint16);full_labels[self.cfg['roi_bottom']:]=65535
            color=PALETTE[np.where(full_labels==65535,4,full_labels)]
            for name,pixels in [('original',rgb),('segmentation',color),
                    ('segmentation_overlay',cv2.addWeighted(rgb,.52,color,.48,0))]:
                cv2.imwrite(str(self.out/(name+'.png')),cv2.cvtColor(pixels,cv2.COLOR_RGB2BGR))
            np.savez_compressed(self.out/'prediction_labels.npz',semantic=full_labels,
                image_source=json.dumps(source),roi_bottom=self.cfg['roi_bottom'],model_id=self.cfg['model_id'])
            self.stats_tick=None;frame=self.draw((record_ns-self.cfg['start_ns'])/1e9)
            cv2.imwrite(str(self.out/'representative.png'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(self.out/'current_map.png'),cv2.cvtColor(frame[80:752,540:1590],cv2.COLOR_RGB2BGR))
            write(self.out/'representative_source.json',dict(camera=source,map_stamp_ns=self.map_stamp,
                model_id=self.cfg['model_id'],frame_id=self.cfg['navigation']['frame_id'],
                origin=self.cfg['navigation']['geodetic_origin'],snapshot_source_time_s=(record_ns-self.cfg['bag_start_ns'])/1e9))
            self.snapshot_done=True

    def draw(self,t):
        a=self.base_array.copy();a[113:487,24:514]=self.image;a[526:900,24:514]=self.overlay
        if self.dirty or self.map_image is None:
            if self.seen and self.cfg.get('video_viewport')!='fixed':
                x0,y0,x1,y1=self.seen;pad=24
                x0=max(0,x0-pad);y0=max(0,y0-pad);x1=min(self.raster.shape[1],x1+pad);y1=min(self.raster.shape[0],y1+pad)
            else:x0,y0,x1,y1=0,0,self.raster.shape[1],self.raster.shape[0]
            crop=self.raster[y0:y1,x0:x1];h,w=crop.shape[:2];s=min(1032/w,595/h);mw=max(1,round(w*s));mh=max(1,round(h*s))
            self.map_image=np.full((595,1032,3),BG,np.uint8)
            self.map_geom=(s,(1032-mw)//2,(595-mh)//2,x0,y0)
            ox,oy=self.map_geom[1:3]
            self.map_image[oy:oy+mh,ox:ox+mw]=cv2.resize(crop,(mw,mh),interpolation=cv2.INTER_NEAREST)
            self.dirty=False
        a[121:716,542:1574]=self.map_image
        s,ox,oy,x0,y0=self.map_geom
        def pix(p):return (round(542+ox+(p[0]/.25-self.lo[0]-x0)*s),round(121+oy+(self.hi[1]-p[1]/.25-y0)*s))
        if len(self.path)>1:cv2.polylines(a,[np.array([pix(p) for p in self.path[::max(1,len(self.path)//1800)]],np.int32)],False,(187,200,208),1,cv2.LINE_AA)
        if self.reference:
            x,y=pix(self.reference['points'][self.cfg.get('display_pose_reference','imu')])
            cv2.circle(a,(x,y),10,(244,193,77),2,cv2.LINE_AA)
        if self.current_reference:
            geometry=self.current_reference.get('vehicle_geometry')
            if geometry:
                for name,pts in geometry['polygons_enu_m'].items():
                    points=np.array([pix(x) for x in pts],np.int32)
                    col=(245,193,88) if name in ['header','cutting_line'] else (190,213,231)
                    cv2.polylines(a,[points],name!='cutting_line',col,1,cv2.LINE_AA)
            p=self.current_reference['points'][self.cfg.get('display_pose_reference','imu')];yaw=self.current_reference['yaw_rad'];x,y=pix(p)
            poly=np.array([[15,0],[-10,-7],[-6,0],[-10,7]],float)
            r=np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])
            poly=np.rint(poly@r.T+[x,y]).astype(np.int32)
            cv2.fillPoly(a,[poly],(250,250,250));cv2.polylines(a,[poly],True,(16,26,38),2)
        mins=int(t//60);sec=t%60;duration=self.cfg['duration_s'];total=f'{int(duration//60):02d}:{duration%60:04.1f}'
        cv2.putText(a,f'{mins:02d}:{sec:04.1f} / {total}',(1260,104),cv2.FONT_HERSHEY_SIMPLEX,.7,(244,212,114),1,cv2.LINE_AA)
        if self.stats_tick!=int(t) or self.stats_image is None:
            self.stats_tick=int(t);tile=Image.new('RGB',(1050,94),tuple(BG));d=ImageDraw.Draw(tile)
            source_hz=self.perf.get('source_hz',0);throughput=self.perf.get('pipeline_fps',0);map_hz=self.perf.get('map_source_hz',0)
            d.text((0,0),f'原始相机 {source_hz:.2f} Hz   离线处理 {throughput:.2f} 帧/s   建图 {map_hz:.2f} 次/源秒',font=self.font,fill='white')
            d.text((0,35),f"分割 {self.perf.get('predictor_ms',0):.1f} ms/帧   地图 {self.perf.get('map_ms',0):.1f} ms/次   已分割 {self.seg_count:,} 帧 / 建图 {self.map_count:,} 次",font=self.small,fill='#b6c8dc')
            delay=0 if self.image_record_ns is None else t-(self.image_record_ns-self.cfg['start_ns'])/1e9
            status=self.status if delay<.35 else f'源图像间隔 {delay:.1f} 秒，保留最近图像；没有补造观测'
            d.text((0,67),status[:65],font=self.small,fill='#f4d472');self.stats_image=np.array(tile)
        a[758:852,550:1600]=self.stats_image
        picture=Image.fromarray(a);d=ImageDraw.Draw(picture)
        d.text((560,130),'北 N ↑  东 E →    米制 ENU',font=self.small,fill='#cbdce8')
        qt=self.current_quality
        ready=bool(qt and qt['map_eligible'])
        quality_label=('旧版未检查定位质量' if self.cfg.get('navigation_variant')=='v3_baseline' else
            '定位入图：'+('允许' if ready else '暂缓')+' / '+(qt['reason'] if qt else '无有效支撑'))
        d.text((560,155),quality_label,
               font=self.small,fill='#7ae2b1' if ready else '#f4c14d')
        current_s=None if self.current_reference is None else (self.current_reference['stamp_ns']-self.cfg['bag_start_ns'])/1e9
        map_s=None if self.map_stamp is None else (self.map_stamp-self.cfg['bag_start_ns'])/1e9
        d.text((560,178),f'原包定位时刻 {current_s:.2f} s' if current_s is not None else '当前时刻无定位',font=self.small,fill='white')
        d.text((560,201),f'最后入图时刻 {map_s:.2f} s' if map_s is not None else '尚未入图',font=self.small,fill='#f4c14d')
        meter=round(100/(s/.25)/5)*5;length=round(meter*s/.25)
        d.line((560,700,560+length,700),fill='white',width=2);d.text((560,675),f'{meter} m',font=self.small,fill='white')
        return np.asarray(picture)

    def fill_to(self,record_ns):
        target=math.ceil((int(record_ns)-self.cfg['start_ns'])/1e9*self.fps-1e-6)
        while self.index<target:
            t=self.index/self.fps;frame=self.draw(t)
            if self.encoder.poll() is not None:raise RuntimeError('Video encoder exited; see encode.log')
            self.encoder.stdin.write(frame.tobytes())
            self.ledger.write(json.dumps(dict(frame=self.index,video_time_s=t,camera=self.last_source,
                map_stamp_ns=self.map_stamp,current_pose_stamp_ns=None if self.current_reference is None else self.current_reference['stamp_ns'],
                pose_quality=self.current_quality,map_viewport=list(self.map_geom)),separators=(',',':'))+'\n')
            if self.index%600==0:
                cv2.imwrite(str(self.out/'preview_latest.jpg'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
            self.index+=1

    def close(self,complete,end_ns):
        if complete:self.fill_to(end_ns)
        self.encoder.stdin.close();code=self.encoder.wait(timeout=180);self.log.close();self.ledger.close()
        if code:raise RuntimeError(f'Video encoding failed ({code})')
        self.stats_tick=None
        final=self.draw(max(0,(end_ns-self.cfg['start_ns'])/1e9))
        cv2.imwrite(str(self.out/'final_frame.png'),cv2.cvtColor(final,cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(self.out/'final_semantic_raster.png'),cv2.cvtColor(self.raster,cv2.COLOR_RGB2BGR))
        write(self.out/'video_summary.json',dict(completed=complete,frames=self.index,fps=self.fps,
            duration_s=self.index/self.fps,resolution=[1600,900],outside_display_bounds_updates=self.outside,
            source_clock='original recorder timestamps',constant_rate_resampling='hold most recent real image; no interpolation',
            model=self.cfg['model_id'],evaluation_metrics_displayed=False))
