"""Consumer-only entry for existing live sensor topics, using the validated cores."""
from bindings import *
from collections import OrderedDict
import argparse
import time
import rclpy
from rclpy.utilities import remove_ros_args

def source_record(kind,msg,now):
    return dict(kind=kind,stamp_ns=stamp(msg),record_ns=now,source='live_ros_subscription',
                frame_id=msg.header.frame_id,bag_message_id=None)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=['seg','nav','map','view'],required=True)
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args(remove_ros_args(sys.argv)[1:]);cfg=read(args.config);out=Path(args.output)
    assert cfg['source_mode']=='live_topics' and cfg['roi_bottom'] in (868,1240)
    if args.role == 'nav' and cfg.get('navigation_backend', 'python') == 'cpp':
        from navigation_cpp import run
        run(cfg, out)
        return
    rclpy.init()
    if args.role=='seg':
        from segmentation_v3 import AdaptedNode
        node=AdaptedNode(out,cfg)
    elif args.role=='view':
        from viewer_node import Viewer
        node=Viewer(out,cfg)
    elif args.role=='nav':
        from navigation_node import NavigationProvider
        class LiveNavigation(NavigationProvider):
            def __init__(self,out,cfg):
                super().__init__(out,cfg)
                # 2026-11-03: under full vehicle load the 500 Hz IMU reached this node ~10 s late and then
                # dropped. A sample older than live_max_imu_age_s is skipped (the core treats it as an IMU gap
                # and, with continuity=gnss_priority, keeps the pose on GNSS) instead of replaying a backlog.
                limit=cfg['navigation'].get('live_max_imu_age_s')
                if limit:
                    limit_ns,push=int(limit*1e9),self.core.push
                    def fresh_push(kind,msg,receipt):
                        if kind=='imu' and self.get_clock().now().nanoseconds-stamp(msg)>limit_ns:
                            self.core.counts['stale_imu_skipped']=self.core.counts.get('stale_imu_skipped',0)+1;return
                        push(kind,msg,receipt)
                    self.core.push=fresh_push
            def receive(self,kind,msg):
                key=(kind,stamp(msg));self.sources[key]=source_record(kind,msg,self.get_clock().now().nanoseconds)
                while len(self.sources)>4096:self.sources.pop(next(iter(self.sources)))
                super().receive(kind,msg)
        node=LiveNavigation(out,cfg)
    else:
        from native_node import LiveMap
        class LiveSemanticMap(LiveMap):
            def receive(self,kind,msg):
                key=(kind,stamp(msg));self.sources[key]=source_record(kind,msg,self.get_clock().now().nanoseconds)
                while len(self.sources)>256:self.sources.pop(next(iter(self.sources)))
                super().receive(kind,msg)
        node=LiveSemanticMap(out,cfg)
    write(out/(args.role+'_ready.json'),dict(ready=True,source_mode='live_topics'))
    # One executor for the whole run: rclpy.spin_once(node) adds and removes the node on every call, which
    # rebuilds the wait set per callback -- too slow for the 500 Hz IMU on the loaded Jetson.
    from rclpy.executors import SingleThreadedExecutor
    executor=SingleThreadedExecutor();executor.add_node(node)
    try:
        while rclpy.ok() and not node.failure:executor.spin_once(timeout_sec=None if args.role=='nav' else .1)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        node.close()
        if args.role=='seg':node.save()
        node.destroy_node();rclpy.try_shutdown()
    if node.failure:raise RuntimeError(node.failure)

if __name__=='__main__':main()
