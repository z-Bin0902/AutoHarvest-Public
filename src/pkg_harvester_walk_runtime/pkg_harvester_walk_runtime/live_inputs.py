"""Start existing measured-vehicle perception/navigation/map consumers, read-only.

Uses the workspace package autohar_semantic_mapping through its deployment root data/semantic_mapping
(code/config from src, native libraries from the colcon build, models/runtime from data_o). Creates a
new per-run configuration; starts neither sensor drivers nor recording nor CAN.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from autohar_data_capture_interfaces.msg import GnssNav
from ament_index_python.packages import get_package_share_directory
from .core import assets
from .field_maps import resume_reference
from .storage import configure_environment, output_path


def main():
    configure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    ws = Path(os.environ.get('AUTOHAR_WS', '/home/router/Data/ws_AutoHar_v2.0'))
    parser.add_argument('--output-root',default='auto')
    # Deployment root of autohar_semantic_mapping (scripts/setup_semantic_mapping_root.sh): source code and
    # config from the workspace, colcon-built native libraries, models/runtime from data_o.
    parser.add_argument('--asset-root',default=os.environ.get('AUTOHAR_SEMANTIC_ROOT', str(ws/'data/semantic_mapping')))
    parser.add_argument('--state-file', default='')
    args,_ = parser.parse_known_args()
    args.output_root = str(output_path(args.output_root,'live'))
    root = Path(args.asset_root)
    os.environ['AUTOHAR_SEMANTIC_ROOT'] = str(root)
    for f in ['code/live_role.py','lib/libmap_native.so','lib/libnavigation_native.so','runtime/bin/python',
              'models/segformer_b0_fp16.engine']:
        if not (root/f).exists():
            raise RuntimeError('Missing validated perception asset: '+str(root/f))
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(root/'code'))
    from resource_guard import check
    check()  # Preserve the existing live consumer's resource/training ownership admission.
    rclpy.init()
    listener = Node('walk_live_admission')
    fixes = []
    def receive(msg):
        stamp = int(msg.header.stamp.sec)*10**9+msg.header.stamp.nanosec
        if (msg.source_time_valid and msg.position_type==4 and msg.heading_flag_raw==4 and
                msg.satellites_used>0 and 0 <= listener.get_clock().now().nanoseconds-stamp < 10**9):
            fixes.append(msg)
    listener.create_subscription(GnssNav,'/gnss/nav',receive,qos_profile_sensor_data)
    deadline = time.monotonic()+300.  # Includes the standalone capture preflight and sensor startup.
    try:
        while not fixes:
            if any(listener.count_publishers(t) for t in ['/semantic_navigation/poses','/segformer/boxed_logits','/semantic_mapping/delta']):
                raise RuntimeError('Existing input consumer detected; use start_inputs:=false')
            if time.monotonic() > deadline:
                raise RuntimeError('No fresh fixed GNSS/heading; existing sensor drivers must be running')
            rclpy.spin_once(listener,timeout_sec=.1)
        first = fixes[-1]
    finally:
        listener.destroy_node()
        rclpy.try_shutdown()
    share = Path(get_package_share_directory('pkg_harvester_walk_runtime'))
    cfg = json.loads((share/'config/sensors.json').read_text())
    _,vehicle = assets()
    tag = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = Path(args.output_root)/tag
    out.mkdir(parents=True,exist_ok=False)
    manifest = out/'source_manifest.jsonl'
    manifest.write_text('')
    start = int(first.header.stamp.sec)*10**9+first.header.stamp.nanosec
    cfg.update(source_mode='live_topics',session='walk_'+tag,start_ns=start,end_ns=2**63-1,
               domain_id=int(os.environ.get('ROS_DOMAIN_ID','0')),
               messages=str(manifest),bag_start_ns=start,max_segmentation_rate_hz=5.,map_rate_hz=5.)
    cfg['runtime'] = str(root/'runtime/bin/python')
    cfg['engine'] = str(root/'models/segformer_b0_fp16.engine')
    origin, frame = resume_reference(args.state_file) or (
        [first.latitude_deg, first.longitude_deg, first.ellipsoid_height_m], 'walk_enu_'+tag)
    cfg['navigation'].update(geodetic_origin=origin, origin_mode='configured', frame_id=frame, vehicle_geometry=vehicle)
    for name in ['imu_to_track_contact_midpoint_m','imu_to_cutter_m','imu_to_left_antenna_m']:
        cfg['navigation'][name] = vehicle[name]
    profile = out/'run.json'
    profile.write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    env = dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
               ROS_LOG_DIR=str(out/'ros_logs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    children,logs = [],[]
    def interrupt(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    try:
        for role in ['nav','map','seg']:
            log = (out/(role+'.log')).open('w')
            logs.append(log)
            children.append(subprocess.Popen([cfg['runtime'],str(root/'code/live_role.py'),
                '--role',role,'--config',str(profile),'--output',str(out)],
                env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        print('Walking input consumers: '+str(out),flush=True)
        while all(p.poll() is None for p in children):
            check()
            time.sleep(.5)
        raise RuntimeError('A perception/navigation consumer exited; see '+str(out))
    except KeyboardInterrupt:
        pass
    finally:
        for p in reversed(children):
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGINT)
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGTERM)
                    p.wait(timeout=5)
        for log in logs:
            log.close()
