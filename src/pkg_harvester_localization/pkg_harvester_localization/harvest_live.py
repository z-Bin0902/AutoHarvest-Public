"""Bounded, subscriber-only online GNSS/IMU harvest mapping; no vehicle control."""
from collections import deque
import json
from pathlib import Path
import threading
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2, PointField
from std_msgs.msg import String
from std_srvs.srv import Trigger
from autohar_data_capture_interfaces.msg import GnssNav
from .harvest_map import load_config, HarvestMap, Annotations
from .harvest_geometry import PoseTimeline, PoseSupportError, select_points


def stamp_ns(stamp):
    return stamp.sec*10**9+stamp.nanosec


class HarvestLive(Node):
    def __init__(self):
        super().__init__('harvest_mapping')
        config_path = self.declare_parameter('config', '').value
        output = self.declare_parameter('output', '').value
        if not config_path or not output:
            raise ValueError('config and a new output directory are required')
        self.config_path = config_path
        self.config = load_config(config_path, installation='standard')
        self.output = Path(output).expanduser()
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output/'COLCON_IGNORE').touch()
        annotation = Annotations(self.config)
        # Previous-session confirmation times must never mark a new session harvested.
        annotation.data['harvest_events'] = []
        self.mapper = HarvestMap(self.config, annotation)
        self.lock, self.map_lock = threading.Lock(), threading.Lock()
        self.imu = deque(maxlen=6000); self.nav = deque(maxlen=128); self.pending = deque()
        self.stop = threading.Event(); self.anchor = None; self.last_selected = None
        self.last_processed_stamp = 0
        self.last_processed_wall = None
        self.status = {'accepted': 0, 'dropped_queue': 0, 'pose_rejected': 0, 'invalid_messages': 0, 'last_error': ''}
        self.current_pub = self.create_publisher(PointCloud2, '~/current', qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, '~/status', 10)
        self.state_pub = self.create_publisher(String, '~/work_state', 1)
        self.create_subscription(Imu, '/imu/data', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(GnssNav, '/gnss/nav', self.on_nav, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, '/iv_points', self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(String, '~/harvest_confirmation', self.on_confirmation, 10)
        self.create_service(Trigger, '~/save', self.save)
        self.create_service(Trigger, '~/reload_annotations', self.reload_annotations)
        self.create_timer(1., self.publish)
        self.worker = threading.Thread(target=self.process, daemon=True); self.worker.start()
        self.get_logger().info('Online reference mapping: raw recording remains separate; crop means work area. No Nav2/control output.')

    def on_imu(self, msg):
        t = stamp_ns(msg.header.stamp)
        q = [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w]
        if msg.orientation_covariance[0] == -1 or not np.isfinite(q).all() or np.linalg.norm(q) < .5:
            self.status['invalid_messages'] += 1; return
        with self.lock:
            if not self.imu or t > self.imu[-1][0]: self.imu.append((t, q))

    def on_nav(self, msg):
        names = ['source_time_valid', 'position_type', 'heading_flag_raw', 'satellites_used',
                 'heading_deg', 'latitude_deg', 'longitude_deg', 'ellipsoid_height_m']
        row = {name: getattr(msg, name) for name in names}; row['stamp_ns'] = stamp_ns(msg.header.stamp)
        row['heading_deg'] = (row['heading_deg']-self.config.get('gnss_heading_offset_deg', 0.)) % 360.
        with self.lock:
            if not self.nav or row['stamp_ns'] > self.nav[-1]['stamp_ns']: self.nav.append(row)

    def on_cloud(self, msg):
        t = stamp_ns(msg.header.stamp)
        if self.anchor is None: self.anchor = t
        if self.last_selected is not None and t-self.last_selected < round(self.config['sample_period_s']*1e9): return
        self.last_selected = t
        with self.lock:
            if len(self.pending) >= 4:
                self.pending.popleft(); self.status['dropped_queue'] += 1
            self.pending.append((msg, time.monotonic()))

    def process(self):
        while not self.stop.wait(.02):
            with self.lock:
                if not self.pending: continue
                msg, received = self.pending[0]
                imu, nav = list(self.imu), list(self.nav)
            try:
                points, times, removed = select_points(msg, self.config)
                if len(points):
                    timeline = PoseTimeline([x[0] for x in imu], [x[1] for x in imu], nav, self.config)
                    world, origins = timeline.transform(points, times)
                else: world, origins = np.empty((0, 4)), np.empty((0, 3))
            except PoseSupportError as exc:
                if time.monotonic()-received < 1.5: continue
                self.status['pose_rejected'] += 1; self.status['last_error'] = str(exc)
            except (ValueError, KeyError) as exc:
                self.status['invalid_messages'] += 1; self.status['last_error'] = str(exc)
            else:
                try:
                    with self.map_lock:
                        self.mapper.observe(world, origins, (stamp_ns(msg.header.stamp)-self.anchor)/1e9)
                        self.mapper.stats['self_removed_points'] += removed
                        self.last_processed_stamp = stamp_ns(msg.header.stamp)
                        self.last_processed_wall = time.monotonic()
                    self.status['accepted'] += 1
                except (RuntimeError, ValueError) as exc:
                    self.status['last_error'] = str(exc); self.stop.set()
            with self.lock:
                if self.pending and self.pending[0][0] is msg: self.pending.popleft()

    def on_confirmation(self, msg):
        try:
            event = json.loads(msg.data)
            if event.get('frame_id') != self.config['frame_id'] or self.anchor is None:
                raise ValueError('Confirmation frame must match and mapping must have started')
            if event.get('session_start_ns') != self.anchor:
                raise ValueError('Confirmation belongs to a different session')
            record = {'polygon': event['polygon'], 'from_time_s': float(event['from_time_s']), 'source': 'external_confirmed_harvest'}
            with self.map_lock:
                data = dict(self.mapper.annotations.data)
                data['harvest_events'] = data['harvest_events']+[record]
                self.mapper.annotations = Annotations(self.config, data)
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().error('Harvest confirmation rejected: '+str(exc))

    def publish(self):
        if not self.current_pub.get_subscription_count() and not self.state_pub.get_subscription_count():
            self.status_pub.publish(String(data=json.dumps(dict(self.status, session_start_ns=self.anchor,
                queued=len(self.pending), current_points=len(self.mapper.current), halted=self.stop.is_set()))))
            return
        with self.map_lock:
            age = time.monotonic()-self.last_processed_wall if self.last_processed_wall is not None else 0.
            now = self.mapper.time+age
            a = self.mapper.arrays('current', at_time=now)
            grid = self.mapper.grid(at_time=now) if self.state_pub.get_subscription_count() else None
        ids = np.arange(0, len(a['xyzi']), max(1, int(np.ceil(len(a['xyzi'])/100000))))
        dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('semantic', 'u1'), ('stale', 'u1')])
        data = np.empty(len(ids), dtype=dtype)
        for i, key in enumerate(['x', 'y', 'z', 'intensity']): data[key] = a['xyzi'][ids, i]
        data['semantic'] = a['semantic'][ids]; data['stale'] = a['stale'][ids]
        cloud = PointCloud2(); cloud.header.frame_id = self.config['frame_id']
        cloud.header.stamp.sec = self.last_processed_stamp//10**9; cloud.header.stamp.nanosec = self.last_processed_stamp%10**9
        cloud.height = 1; cloud.width = len(data); cloud.point_step = dtype.itemsize; cloud.row_step = len(data)*dtype.itemsize
        cloud.is_dense = True
        cloud.fields = [PointField(name=name, offset=dtype.fields[name][1], datatype=PointField.FLOAT32 if i < 4 else PointField.UINT8, count=1) for i, name in enumerate(dtype.names)]
        cloud.data = data.tobytes(); self.current_pub.publish(cloud)
        status = dict(self.status, session_start_ns=self.anchor, queued=len(self.pending), current_points=len(a['xyzi']), halted=self.stop.is_set())
        self.status_pub.publish(String(data=json.dumps(status)))
        if grid is None:
            return
        # Sparse work-zone state; deliberately not published as a collision costmap.
        summary = {'frame_id': self.config['frame_id'], 'session_start_ns': self.anchor,
                   'cell_size_m': self.config['map_cell_m'], 'semantics': '0 unknown, 1 road, 2 crop/work area, 3 obstacle',
                   'work_permission_only': True, **{key: value.tolist() for key, value in grid.items()}}
        self.state_pub.publish(String(data=json.dumps(summary)))

    def reload_annotations(self, request, response):
        del request
        try:
            candidate = load_config(self.config_path, installation='standard')
            for key in self.config:
                if key != 'annotations' and candidate.get(key) != self.config[key]:
                    raise ValueError('Only annotations can change on a running map; geometry/self-mask changes need a new map')
            annotation = Annotations(candidate)
            with self.map_lock:
                annotation.data['harvest_events'] = self.mapper.annotations.data['harvest_events']
                self.mapper.annotations = annotation
                self.config['annotations'] = candidate['annotations']
            response.success = True; response.message = 'Land-use annotations reloaded; this-session harvest events preserved'
        except (ValueError, OSError, KeyError) as exc:
            response.success = False; response.message = str(exc)
        return response

    def save(self, request, response):
        del request
        try:
            if not self.mapper.stats['scans']:
                raise ValueError('No accepted scans to save yet')
            with self.map_lock: report = self.mapper.save(self.output)
            report['session_start_ns'] = self.anchor
            (self.output/'result.json').write_text(json.dumps(report, indent=2))
            response.success = True; response.message = str(self.output)
        except Exception as exc:
            response.success = False; response.message = str(exc)
        return response

    def finish(self):
        self.stop.set(); self.worker.join(timeout=5.)
        if self.worker.is_alive():
            raise RuntimeError('Mapping worker did not finish; preserve output and inspect status')
        if self.mapper.stats['scans']:
            response = self.save(None, Trigger.Response())
            if not response.success: raise RuntimeError(response.message)


def main():
    rclpy.init(); node = None
    try:
        node = HarvestLive(); rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.finish(); node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
