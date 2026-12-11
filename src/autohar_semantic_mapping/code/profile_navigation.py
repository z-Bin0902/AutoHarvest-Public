from bindings import *
import csv,sqlite3,cProfile,pstats,time
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu
from autohar_data_capture_interfaces.msg import GnssNav
from navigation_v3 import NavigationMap

out=ROOT/'results/bag_20261027T090845Z';cfg=read(out/'replay_config.json')
with (out/'source_messages.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['kind'] in ('imu','gnss')]
messages=[]
for number in sorted({r['file'] for r in rows}):
    path=Path(cfg['bag'])/f'rosbag2_{number}.db3';con=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
    selected=[r for r in rows if r['file']==number]
    for i in range(0,len(selected),768):
        batch=selected[i:i+768];ids=[int(r['id']) for r in batch]
        data=dict(con.execute('SELECT id,data FROM messages WHERE id IN ('+','.join('?' for _ in ids)+')',ids))
        messages.extend((r,deserialize_message(data[int(r['id'])],Imu if r['kind']=='imu' else GnssNav)) for r in batch)
    con.close()
messages.sort(key=lambda v:int(v[0]['record_ns']))
nav=NavigationMap(cfg['navigation'],'fused',ROOT/'evidence/navigation_profile',cfg['start_ns'])
pr=cProfile.Profile();pr.enable();start=time.monotonic()
for r,m in messages:nav.push(r['kind'],m,int(r['record_ns']))
nav.finish();pr.disable();elapsed=time.monotonic()-start;nav.close()
with (ROOT/'evidence/navigation_profile.txt').open('w') as f:
    f.write(f'{len(messages)} messages; {elapsed:.3f} seconds\n{nav.counts}\n');pstats.Stats(pr,stream=f).sort_stats('cumulative').print_stats(35)
print(elapsed,nav.counts)
