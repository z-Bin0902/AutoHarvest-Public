"""Use the standalone synchronized capture session for autonomous harvest."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from .saved_statistics import SavedStatistics, can_interface_status

SENSOR_TOPICS=('/camera/image_raw','/iv_points','/imu/data','/gnss/nav')
CONTROL_TOPICS=('/walk/recording','/walk/status','/walk/harvested_delta','/c8/can_rx_observed',
                '/c8/can_tx_observed','/c8_track_controller/commands','/semantic_mapping/status',
                '/segformer/status','/segformer/refinement_status','/semantic_navigation/poses',
                '/semantic_mapping/delta','/walk/viz/markers','/walk/viz/trail','/walk/progress_map')


STREAM_TYPES={'/camera/image_raw':'sensor_msgs/msg/Image','/iv_points':'sensor_msgs/msg/PointCloud2',
              '/imu/data':'sensor_msgs/msg/Imu','/gnss/nav':'autohar_data_capture_interfaces/msg/GnssNav',
              '/walk/status':'std_msgs/msg/String','/c8_track_controller/commands':'sensor_msgs/msg/JointState'}
for topic in ('/walk/can_raw','/can_rx','/c8/can_tx_preview','/c8/can_rx_preview'):
    STREAM_TYPES[topic]='pkg_can_transceiver_cpp/msg/CanFrame'

GUARD_COUNTS={'/camera/image_raw':'matched_frames','/iv_points':'lidar_frames_seen_by_guard',
              '/imu/data':'imu_messages_seen_by_guard','/gnss/nav':'gnss_nav_messages_seen_by_guard'}


class TopicSamples:
    """Low-depth serialized samples for topics without an existing capture guard."""
    def __init__(self,node,topics):
        from rclpy.qos import QoSProfile,ReliabilityPolicy
        from rosidl_runtime_py.utilities import get_message
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.counts=dict.fromkeys(topics,0)
        for topic in topics:
            def sample(_data,key=topic):
                self.counts[key]+=1
            node.create_subscription(get_message(STREAM_TYPES[topic]),topic,sample,qos,raw=True)
        self.node=node

    def poll(self):
        import rclpy
        for _ in range(2*len(self.counts)):
            rclpy.spin_once(self.node,timeout_sec=0.)
        return self.counts


class BagProgress:
    """Combine advancing source counters with filesystem writes. Never open an active database."""
    def __init__(self):
        self.previous_file=None
        self.counts={}
        self.updated={}
        self.last_write=None

    def sample(self, directory, required, now, counts, timeout=8.):
        try:
            newest=max(directory.glob('*.db3'),key=lambda p:int(p.stem.rsplit('_',1)[-1]))
            stat=newest.stat()
            # WAL commits may leave the main .db3 unchanged until checkpoint.
            try:
                wal=Path(str(newest)+'-wal').stat()
                wal_signature=(wal.st_size,wal.st_mtime_ns)
            except FileNotFoundError:
                wal_signature=None
            signature=(newest.name,stat.st_size,stat.st_mtime_ns,wal_signature)
            if self.previous_file is not None and signature!=self.previous_file:
                self.last_write=now
            self.previous_file=signature
        except (OSError,ValueError):
            pass
        for name in required:
            count=int(counts.get(name,0))
            if name in self.counts and count>self.counts[name]:self.updated[name]=now
            self.counts[name]=count
        ages={name:round(now-self.updated[name],2) if name in self.updated else None for name in required}
        missing=[name for name,age in ages.items() if age is None or age>timeout]
        age=None if self.last_write is None else round(now-self.last_write,2)
        return dict(ready=not missing and age is not None and age<=timeout,missing=missing,
                    last_data_age_s=ages,source_counts=dict(self.counts),last_write_age_s=age,
                    active_file_bytes=(self.previous_file[1]+(
                        self.previous_file[3][0] if self.previous_file[3] else 0)
                        if self.previous_file else 0))


def guard_counts(session):
    try:
        health=json.loads((session/'health.json').read_text())
        return {topic:health.get(name,0) for topic,name in GUARD_COUNTS.items()}
    except (OSError,ValueError):
        return {}


def active_session(state):
    try:
        pid=int((state/'supervisor.pid').read_text())
        start=(state/'supervisor.starttime').read_text().strip()
        proc_fields=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        if proc_fields[19]!=start or proc_fields[0]=='Z':return None
        return pid
    except (OSError,ValueError,IndexError):
        return None


def start_supervisor(command, env):
    # ROS launch pipes stdin/stdout but retains the caller's controlling terminal.
    # setsid() here would lose both /dev/tty and the terminal-scoped sudo ticket.
    # Shutdown targets this PID via stop_child(), so a separate session is not needed.
    return subprocess.Popen(command, env=env)


def stop_child(child):
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)
        child.wait()  # The capture supervisor owns the hardware-safe drain and strict validation.


def main(args, ws):
    import rclpy
    from std_msgs.msg import String
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-root',default='auto')
    parser.add_argument('--status-topic',default='/walk/recording')
    parser.add_argument('--hardware-ready',action='store_true')
    parser.add_argument('--all-can',action='store_true')
    parser.add_argument('--include-preview',action='store_true')
    opts=parser.parse_args(args)
    from .storage import CAPTURE_ROOT, configure_environment, output_path, require_external
    configure_environment()
    capture_root=output_path(CAPTURE_ROOT if opts.output_root=='auto' else opts.output_root)
    if os.environ.get('ROS_DOMAIN_ID','0')!='0':
        raise RuntimeError('Field capture requires the standalone capture ROS domain 0')
    state=Path('/tmp')/('autohar_sync_capture_'+str(os.getuid()))
    supervisor=None
    existing=active_session(state)
    if existing is None and not opts.hardware_ready:
        raise RuntimeError('Use hardware_ready:=true after the normal field checks, or start walk-sensors first')
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    rclpy.init(args=[])
    node=rclpy.create_node('harvest_capture_status')
    pub=node.create_publisher(String,opts.status_topic,10)
    signal.signal(signal.SIGINT,stop)
    signal.signal(signal.SIGTERM,stop)
    raw,commands,can=BagProgress(),BagProgress(),BagProgress()
    control_topics=('/walk/status','/c8_track_controller/commands')
    stream_samples=TopicSamples(node,(*control_topics,'/can_rx','/walk/can_raw'))
    sidecar=log=session=control_dir=saved_stats=None
    current={}
    admitted=False
    def publish(status):
        pub.publish(String(data=json.dumps(dict(current,state=status,output=str(session or '')))))
    try:
        if existing is None:
            command=['bash',str(ws/'scripts/sync_capture/sync_capture.sh'),'run','harvest_'+str(os.getpid()),
                     '--duration','0','--allow-live-view-load','--yes']
            command+=['--capture-root',str(capture_root)]
            env=dict(os.environ,AUTOHAR_SOFTWARE_AUTO_GAIN='true',AUTOHAR_SOFTWARE_AUTO_EXPOSURE='true')
            env['AUTOHAR_WALK_CAN_TOPIC']='/walk/can_raw'  # Subscribe only; this recorder never configures or transmits CAN.
            supervisor=start_supervisor(command,env)
            existing=supervisor.pid
        while not stopping:
            now=time.monotonic()
            owner=active_session(state)
            if supervisor is not None and supervisor.poll() is not None:
                raise RuntimeError('Synchronized capture exited: '+str(supervisor.returncode))
            if owner!=existing:
                if supervisor is None or session is not None or owner is not None:
                    raise RuntimeError('Synchronized capture owner changed')
                publish('starting');time.sleep(.25);continue
            try:
                phase=(state/'phase').read_text().strip()
                path=Path((state/'session_dir').read_text().strip())
            except OSError:
                publish('starting');time.sleep(.25);continue
            if phase!='running':
                publish('starting' if session is None else 'stopped')
                if session is not None:break
                time.sleep(.25);continue
            if session is None:
                session=require_external(path.resolve(strict=True))
                if opts.output_root!='auto' and session.parent!=Path(opts.output_root).resolve():
                    raise RuntimeError('Active session uses a different recording root: '+str(session))
                # The primary preflight/recorder/trigger must finish before starting this small sidecar.
                tag=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                control_dir=session/('walk_control_'+tag)
                control_dir.mkdir()
                log=(control_dir/'recorder.log').open('w')
                topics=list(CONTROL_TOPICS)
                if opts.include_preview:topics+=['/c8/can_tx_preview','/c8/can_rx_preview']
                sidecar=subprocess.Popen(['ros2','bag','record','--storage','sqlite3','--output',str(control_dir/'rosbag2'),
                                          '--max-bag-size','4294967296','--max-cache-size','8388608',*topics],
                                         stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                saved_stats=SavedStatistics(session)
                print('Synchronized harvest session: '+str(session),flush=True)
            if session!=path.resolve() or sidecar.poll() is not None:
                raise RuntimeError('Capture session changed or control recorder exited')
            samples=stream_samples.poll()
            health=raw.sample(session/'rosbag2',SENSOR_TOPICS,now,guard_counts(session))
            control=commands.sample(control_dir/'rosbag2',control_topics,now,samples)
            can_health=can.sample(session/'can_rosbag',('/can_rx',),now,
                                  {'/can_rx':samples['/can_rx']+samples['/walk/can_raw']})
            can_health.update(can_interface_status(session))
            current=dict(saved=saved_stats.poll(),sensors=health,control=control,can=can_health,free_gib=round(shutil.disk_usage(session).free/2**30,2),
                         final_validation='standalone sync_capture validator',control_output=str(control_dir))
            # CAN is an optional capture stream, as in standalone. C8 health has its own motion interlock.
            complete=health['ready'] and control['ready']
            admitted=admitted or complete
            writing=health['last_write_age_s'] is not None and health['last_write_age_s']<=8.
            if complete:
                publish('recording')
            elif admitted and writing and control['ready']:
                publish('recording_with_gaps')  # Keep collecting, matching the standalone runtime policy.
            else:
                publish('waiting_for_recorded_data')
            time.sleep(.5)
    finally:
        try:
            publish('stopped')
        finally:
            try:
                stop_child(sidecar)
            finally:
                stop_child(supervisor)
                if saved_stats:saved_stats.close()
                if log:log.close()
                if control_dir:
                    (control_dir/'recording.json').write_text(json.dumps(dict(current,primary=str(session),
                        control_exit=sidecar.returncode if sidecar else None,
                        capture_exit=supervisor.returncode if supervisor else None),indent=2))
                node.destroy_node();rclpy.try_shutdown()
    return (supervisor.returncode if supervisor else 0) or (sidecar.returncode if sidecar and sidecar.returncode not in (0,-signal.SIGINT) else 0)
