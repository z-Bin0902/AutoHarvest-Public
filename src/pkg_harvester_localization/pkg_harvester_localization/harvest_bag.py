"""Replay any compatible new ROS2 bag into the packaged navigation/map node."""
from pathlib import Path
import argparse,datetime,json,os,subprocess,sys,time,uuid
import yaml
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from rosbag2_interfaces.srv import Pause,Resume
from ament_index_python.packages import get_package_share_directory
from . import gnss_installation

TOPICS={'/imu/data':'sensor_msgs/msg/Imu','/gnss/nav':'autohar_data_capture_interfaces/msg/GnssNav','/iv_points':'sensor_msgs/msg/PointCloud2'}

def inspect_bag(path):
    supplied=Path(path).expanduser().resolve();bag=supplied/'rosbag2' if (supplied/'rosbag2/metadata.yaml').is_file() else supplied
    meta=yaml.safe_load((bag/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    if meta['storage_identifier']!='sqlite3':raise ValueError('Current Jetson supports sqlite3 recording bags; unsupported storage: '+meta['storage_identifier'])
    counts={};types={}
    for item in meta['topics_with_message_count']:
        t=item['topic_metadata'];types[t['name']]=t['type'];counts[t['name']]=int(item['message_count'])
    for name,typ in TOPICS.items():
        if types.get(name)!=typ or counts.get(name,0)<=0:raise ValueError('Bag missing compatible nonempty topic: '+name+' '+typ)
    for name in meta['relative_file_paths']:
        file=(bag/name).resolve()
        if file.parent!=bag or not file.is_file():raise ValueError('Missing/unsupported split bag path: '+str(file))
    invalid=next((p/'INVALID' for p in [bag,supplied,bag.parent] if (p/'INVALID').is_file()),None)
    return bag,{'bag':str(bag),'start_ns':int(meta['starting_time']['nanoseconds_since_epoch']),'duration_ns':int(meta['duration']['nanoseconds']),'counts':{k:counts[k] for k in TOPICS},'validity':'INVALID' if invalid else 'not_reclassified','source_invalid_marker':str(invalid) if invalid else None,'metadata_only_preflight':True,'no_prior_cache_or_trajectory':True}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bag',required=True);p.add_argument('--method',choices=['direct','fused'],default='fused');p.add_argument('--rate',type=float,default=8.);p.add_argument('--config');p.add_argument('--output');p.add_argument('--no-gui',action='store_true');p.add_argument('--domain-id',type=int,default=int(os.environ.get('ROS_DOMAIN_ID','86')));p.add_argument('--inspect-only',action='store_true');p.add_argument('--gnss-installation',choices=['auto','standard','swapped'],default='auto',help='antenna layout of the recording; auto = by start time (swapped before 2026-10-31)')
    args=p.parse_args()
    if not 0<args.rate<1000:p.error('--rate must be positive and finite, below1000')
    if not 0<=args.domain_id<=232:p.error('--domain-id must be in0..232')
    bag,source=inspect_bag(args.bag)
    if args.inspect_only:print(json.dumps(source,ensure_ascii=False,indent=2));return
    if not args.no_gui and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):p.error('No graphical display. Run in Jetson desktop terminal, or pass --no-gui for terminal/RViz use.')
    share=Path(get_package_share_directory('pkg_harvester_localization'));config=Path(args.config).expanduser().resolve() if args.config else share/'config/harvest_navigation.yaml'
    output=Path(args.output).expanduser().resolve() if args.output else Path.cwd()/'data/maps'/(args.method+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    if output.exists():p.error('Output already exists; choose a new directory')
    if output==bag or bag in output.parents:p.error('Output must be outside the source recording')
    installation=gnss_installation.for_recording(source['start_ns']) if args.gnss_installation=='auto' else args.gnss_installation;source['gnss_antenna_installation']=installation
    output.parent.mkdir(parents=True,exist_ok=True);info=output.parent/(output.name+'_source.json');info.write_text(json.dumps(source,ensure_ascii=False,indent=2))
    env=dict(os.environ,ROS_DOMAIN_ID=str(args.domain_id),ROS_LOCALHOST_ONLY='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',**{gnss_installation.ENV:installation});os.environ.update({k:env[k] for k in ['ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY']})
    rclpy.init();control=Node('harvest_replay_control_'+uuid.uuid4().hex[:8]);latest={};status_time=[time.monotonic()]
    def status(msg):
        latest.clear();latest.update(json.loads(msg.data));status_time[0]=time.monotonic()
    control.create_subscription(String,'/harvest_navigation/status',status,10)
    clients={'pause':control.create_client(Pause,'/rosbag2_player/pause'),'resume':control.create_client(Resume,'/rosbag2_player/resume'),'finish':control.create_client(Trigger,'/harvest_navigation/finish')}
    def spin_until(predicate,timeout,reason):
        deadline=time.monotonic()+timeout
        while rclpy.ok() and not predicate():
            if time.monotonic()>deadline:raise RuntimeError(reason)
            rclpy.spin_once(control,timeout_sec=.05)
    def call(name,typ):
        future=clients[name].call_async(typ.Request());spin_until(lambda:future.done() or (name in ['pause','resume'] and player is not None and player.poll() is not None),5.,name+' service timed out')
        if not future.done():return None # Player finished between loop poll and control request.
        if future.exception():raise future.exception()
        return future.result()
    child=None;player=None;node_log=None;bag_log=None;cancelled=False;pauses=0;finished=False
    try:
        deadline=time.monotonic()+1.
        while time.monotonic()<deadline:rclpy.spin_once(control,timeout_sec=.1)
        other=[n for n in control.get_node_names() if n!=control.get_name() and not n.startswith('_ros2cli')]
        if other:raise RuntimeError('ROS domain is occupied; select another --domain-id: '+str(other))
        node_log=(output.parent/(output.name+'_node.log')).open('w');bag_log=(output.parent/(output.name+'_bag.log')).open('w')
        cmd=['ros2','run','pkg_harvester_localization','harvest_navigation_node','--method',args.method,'--config',str(config),'--output',str(output),'--source-info',str(info),'--target-rate',str(args.rate)]
        if not args.no_gui:cmd+=['--gui']
        cmd+=['--ros-args','-p','use_sim_time:=true','-p','reliable_inputs:=true'];child=subprocess.Popen(cmd,env=env,stdout=node_log,stderr=subprocess.STDOUT)
        spin_until(lambda:latest.get('ready') or child.poll() is not None,30.,'Mapping node did not become ready; inspect '+str(node_log.name))
        if not latest.get('ready'):raise RuntimeError('Mapping node failed to start; inspect '+str(node_log.name))
        play=['ros2','bag','play',str(bag),'--rate',str(args.rate),'--clock','100','--start-paused','--disable-keyboard-controls','--read-ahead-queue-size','100','--qos-profile-overrides-path',str(share/'config/harvest_replay_qos.yaml'),'--wait-for-all-acked','10000','--topics',*TOPICS]
        player=subprocess.Popen(play,env=env,stdout=bag_log,stderr=subprocess.STDOUT)
        spin_until(lambda:clients['resume'].service_is_ready() or player.poll() is not None,30.,'Bag player services unavailable; inspect '+str(bag_log.name))
        if player.poll() is not None:raise RuntimeError('Bag player exited before replay; inspect '+str(bag_log.name))
        call('resume',Resume);paused=False;started=time.monotonic();last_log=0.
        while player.poll() is None:
            rclpy.spin_once(control,timeout_sec=.1)
            if latest.get('error'):raise RuntimeError(latest['error'])
            if latest.get('finish_requested') or child.poll() is not None:cancelled=True;player.terminate();break
            if time.monotonic()-status_time[0]>15:raise RuntimeError('Mapping status stopped; aborting replay')
            queued=latest.get('queued',0)
            if (queued>=1500 or latest.get('processing_lag_s',0.)>1.) and not paused:call('pause',Pause);paused=True;pauses+=1
            elif queued<300 and latest.get('processing_lag_s',0.)<.3 and paused:call('resume',Resume);paused=False
            if time.monotonic()-last_log>5:
                print(json.dumps({'method':args.method,'target_rate':args.rate,'paused_for_processing':paused,'queued':queued,'accepted_scans':latest.get('counts',{}).get('accepted_scans',0),'source_time_s':latest.get('time_s',0)},ensure_ascii=False),flush=True);last_log=time.monotonic()
        player.wait(timeout=15)
        if not cancelled and player.returncode!=0:raise RuntimeError('Bag replay failed; inspect '+str(bag_log.name))
        if not cancelled:
            spin_until(lambda:all(latest.get('received',{}).get(k,0)==source['counts'][topic] for k,topic in [('imu','/imu/data'),('gnss','/gnss/nav'),('cloud','/iv_points')]) or latest.get('error'),15.,'Published/received sensor counts did not match')
            if latest.get('error'):raise RuntimeError(latest['error'])
            call('finish',Trigger)
        spin_until(lambda:(output/'result.json').exists() or child.poll() is not None,120.,'Mapping did not drain/save; inspect node log')
        result=json.loads((output/'result.json').read_text());finished=True
        (output/'replay.json').write_text(json.dumps({'target_rate':args.rate,'processing_pause_count':pauses,'cancelled':cancelled,'source':source,'raw_topic_replay':True,'source_data_modified':False,'wall_s':time.monotonic()-started},ensure_ascii=False,indent=2))
        print(json.dumps({'output':str(output),'completed':result.get('completed'),'received':result.get('received_counts'),'counts':result.get('counts'),'processing_pauses':pauses},ensure_ascii=False,indent=2),flush=True)
        if not cancelled and not result.get('completed'):raise RuntimeError(result.get('error') or 'Incomplete mapping result')
        if not args.no_gui:
            while child.poll() is None:rclpy.spin_once(control,timeout_sec=.2)
        else:child.wait(timeout=15)
    except KeyboardInterrupt:cancelled=True
    finally:
        if player is not None and player.poll() is None:
            player.terminate()
            try:player.wait(timeout=10)
            except subprocess.TimeoutExpired:player.kill();player.wait()
        if child is not None and child.poll() is None:
            if clients['finish'].service_is_ready():
                try:call('finish',Trigger)
                except Exception:pass
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=10)
        for log in [node_log,bag_log]:
            if log:log.close()
        control.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
