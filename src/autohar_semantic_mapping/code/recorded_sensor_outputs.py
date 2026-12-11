"""Replay recorded auxiliary sensor outputs at original intervals; no hardware I/O."""
from bindings import *
import argparse,base64,sqlite3,time,yaml
import rclpy
from rclpy.node import Node
from rclpy.serialization import deserialize_message,serialize_message
from diagnostic_msgs.msg import DiagnosticArray
from rosidl_runtime_py.utilities import get_message
from rclpy.qos import QoSProfile,ReliabilityPolicy
TOPIC_NAMES={'/camera/camera_info','/camera/frame_trigger_association','/camera/trigger_event',
 '/camera/hardware_trigger_ready','/gnss/nav/raw','/gnss/rmc','/diagnostics'}
def sensor_diagnostics(payload):
    # Retained software replays can include their old controller on this shared topic.
    msg=deserialize_message(payload,DiagnosticArray)
    kept=[s for s in msg.status if s.name!='c8/control']
    if len(kept)==len(msg.status):return payload
    if not kept:return None
    msg.status=kept
    return serialize_message(msg)

def prepare_extra(cfg,out):
    m=yaml.safe_load((Path(cfg['bag'])/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    start=cfg['start_ns']+round(cfg['source_start_offset_s']*1e9)-3_000_000_000
    end=cfg['start_ns']+round(cfg['source_start_offset_s']*1e9)+round(cfg['source_duration_limit_s']*1e9)+1_000_000_000
    records=[];types={};filtered_control_messages=0
    for f in m['files']:
        t=f['starting_time']['nanoseconds_since_epoch']
        if t>end or t+f['duration']['nanoseconds']<start:continue
        path=Path(cfg['bag'])/f['path'];con=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
        try:
            for tid,name,typ in con.execute('SELECT id,name,type FROM topics'):
                if name not in TOPIC_NAMES:continue
                types[name]=typ
                for mid,t,payload in con.execute('SELECT id,timestamp,data FROM messages WHERE topic_id=? AND timestamp BETWEEN ? AND ? ORDER BY timestamp,id',(tid,start,end)):
                    if name=='/diagnostics':
                        filtered=sensor_diagnostics(payload)
                        if filtered!=payload:filtered_control_messages+=1
                        if filtered is None:continue
                        payload=filtered
                    records.append(dict(topic=name,record_ns=t,file=f['path'],message_id=mid,payload=base64.b64encode(payload).decode()))
        finally:con.close()
    records.sort(key=lambda r:(r['record_ns'],r['file'],r['message_id']))
    path=out/'auxiliary_messages.json';write(path,dict(types=types,records=records,filtered_control_messages=filtered_control_messages))
    return path
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output
    data=read(out/'auxiliary_messages.json');rclpy.init();node=Node('recorded_auxiliary_sensor_outputs')
    pubs={k:node.create_publisher(get_message(t),k,QoSProfile(depth=100,reliability=ReliabilityPolicy.RELIABLE)) for k,t in data['types'].items()}
    write(out/'auxiliary_ready.json',dict(ready=True,messages=len(data['records']),topics=data['types'],filtered_control_messages=data['filtered_control_messages']))
    deadline=time.monotonic()+90
    while not (out/'player_wall_origin.json').exists():
        if time.monotonic()>deadline:raise RuntimeError('Main player did not establish wall clock')
        time.sleep(.02)
    origin=read(out/'player_wall_origin.json');counts={};maximum_lag=0
    try:
        for row in data['records']:
            target=origin['mono_ns']+row['record_ns']-origin['record_ns']
            left=(target-time.monotonic_ns())/1e9
            if left>0:time.sleep(left)
            maximum_lag=max(maximum_lag,(time.monotonic_ns()-target)/1e6)
            pubs[row['topic']].publish(base64.b64decode(row['payload']))
            counts[row['topic']]=counts.get(row['topic'],0)+1
            rclpy.spin_once(node,timeout_sec=0)
        time.sleep(.1)
    finally:
        write(out/'auxiliary_summary.json',dict(counts=counts,expected=len(data['records']),sent=sum(counts.values()),
            maximum_lag_ms=maximum_lag,physical_driver_io=False))
        node.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
