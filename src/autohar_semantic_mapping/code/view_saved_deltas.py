"""Viewer-only replay of saved real map deltas, without model/ROS/sensors.

Reuses the exact live HTML/JS; used to test viewport behavior independently of
the already verified ROS replay. Times refer to the original saved run.
"""
from bindings import *
import argparse,copy,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
import numpy as np
from PIL import Image
import io

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--duration',type=float,default=80.)
    args=ap.parse_args();src=Path(args.source);cfg=read(src/'run_config.json')
    deltas=[]
    for p in sorted((src/'deltas').glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            offset=0
            for t,n in zip(z['stamps'],z['counts']):
                a=z['records'][offset:offset+n];offset+=int(n);groups=[[],[]]
                for r in a:
                    row=[int(r['kx']),int(r['ky']),int(r['kz']),float(r['x']),float(r['y']),float(r['z']),
                        int(r['semantic']),float(r['confidence']),int(r['flags']),int(r['active']),float(r['observed_s']),int(r['rgb'])]
                    groups[int(r['layer'])].append(row)
                deltas.append((int(t),groups))
    import csv
    from rigid_reference import ReferenceBuffer
    refs=ReferenceBuffer(cfg['navigation'])
    rows=[(int(r['stamp_ns']),int(r['chain_id']),[float(r[k]) for k in ['imu_e_m','imu_n_m','imu_u_m']],
            [float(r[k]) for k in ['qx','qy','qz','qw']]) for r in csv.DictReader((src/'navigation/trajectory.csv').open())]
    quality=[json.loads(l) for l in (src/'navigation/pose_quality.jsonl').read_text().splitlines()]
    images={}
    for name,file in [('original.jpg','original.png'),('overlay.jpg','segmentation_overlay.png')]:
        buf=io.BytesIO();Image.open(src/file).resize((812,620)).save(buf,format='JPEG');images[name]=buf.getvalue()
    begin=time.monotonic();maps=[{},{}]
    def state(since,layer):
        # Repeated requests do not advance data: source time progresses at 1x.
        elapsed=min(args.duration,(time.monotonic()-begin));front=cfg['start_ns']+int(elapsed*1e9)
        n=sum(t<=front for t,_ in deltas)
        for _,groups in deltas[:n]:
            for l in [0,1]:
                for row in groups[l]:maps[l][tuple(row[:3])]=row
        refs.rows.clear();refs.add([r for r in rows if front-10_000_000_000<=r[0]<=front])
        t=deltas[n-1][0] if n else None
        mr,err=refs.at(t);lr=refs.latest()
        for r in [mr,lr]:
            if r:r['source_time_s']=(r['stamp_ns']-cfg['bag_start_ns'])*1e-9
        qs=[q for q in quality if q['stamp_ns']<=front]
        return dict(seq=n,full=True,rows=list(maps[layer].values()),pose=None,seg={'processed':round(elapsed*10)},
            mapping={},saved_display_replay=True,model='SegFormer B0; saved real deltas',session=cfg['session']+' / saved display replay',
            map_reference=mr,latest_reference=lr,reference_error=err,default_reference='imu',default_pose_time='latest',
            pose_quality=qs[-1] if qs else None,display_bounds_m=cfg['video_bounds_m'])
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            u=urlparse(self.path)
            if u.path=='/':
                page=(ROOT/'code/viewer.html').read_text();js=(ROOT/'code/reference_view.js').read_text()
                data=page.replace('</script></html>','</script><script>'+js+'</script></html>').encode();mime='text/html; charset=utf-8'
            elif u.path=='/state':
                query=parse_qs(u.query);data=json.dumps(state(int(query.get('since',[-1])[0]),int(query.get('layer',[1])[0]))).encode();mime='application/json'
            elif u.path[1:] in images:data=images[u.path[1:]];mime='image/jpeg'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.end_headers()
            try:self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
    # One server thread serializes access to the saved-state iterator.
    from http.server import HTTPServer
    server=HTTPServer(('127.0.0.1',8809),Handler);server.timeout=.2
    print('Saved-delta viewer only; no inference or source sensor replay',flush=True)
    try:
        while time.monotonic()-begin<args.duration:server.handle_request()
    finally:server.server_close()

if __name__=='__main__':main()
