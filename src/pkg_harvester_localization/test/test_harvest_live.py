"""Exercise the real ROS adapter with synthetic messages on an isolated domain."""
import json
from pathlib import Path
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2, PointField
from std_srvs.srv import Trigger
from autohar_data_capture_interfaces.msg import GnssNav
from pkg_harvester_localization.harvest_live import HarvestLive


def set_stamp(stamp, value):
    stamp.sec = value//10**9; stamp.nanosec = value%10**9


def test_live_adapter_process_publish_save_shutdown(tmp_path):
    config = Path(__file__).parents[1]/'config/harvest_mapping.yaml'
    output = tmp_path/'map'
    rclpy.init(args=['--ros-args', '-p', 'config:='+str(config), '-p', 'output:='+str(output)])
    node = HarvestLive(); receiver = Node('harvest_test_receiver'); received = []
    receiver.create_subscription(PointCloud2, '/harvest_mapping/current', received.append, qos_profile_sensor_data)
    executor = SingleThreadedExecutor(); executor.add_node(node); executor.add_node(receiver)
    try:
        assert not node.save(None, Trigger.Response()).success
        assert node.reload_annotations(None, Trigger.Response()).success
        start = 100*10**9
        for offset in range(0, 204000000, 2000000):
            msg = Imu(); set_stamp(msg.header.stamp, start+offset+3000000)
            msg.orientation.w = 1.; node.on_imu(msg)
        for offset in [0, 200000000]:
            msg = GnssNav(); set_stamp(msg.header.stamp, start+offset)
            msg.source_time_valid = True; msg.position_type = 4; msg.heading_flag_raw = 4; msg.satellites_used = 20
            msg.heading_deg = 90.; msg.latitude_deg, msg.longitude_deg, msg.ellipsoid_height_m = node.config['geodetic_origin']
            node.on_nav(msg)
        dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('timestamp', '<f8')])
        data = np.array([(1.1, .1, .1, 10., 100.100), (2.1, .1, .1, 20., 100.101)], dtype=dtype)
        cloud = PointCloud2(); cloud.header.frame_id = 'lidar_link'; set_stamp(cloud.header.stamp, start+100000000)
        cloud.height = 1; cloud.width = len(data); cloud.point_step = dtype.itemsize; cloud.row_step = len(data)*dtype.itemsize
        cloud.fields = [PointField(name=name, offset=dtype.fields[name][1], datatype=PointField.FLOAT64 if name == 'timestamp' else PointField.FLOAT32, count=1) for name in dtype.names]
        cloud.data = data.tobytes(); node.on_cloud(cloud)
        deadline = time.monotonic()+6.
        while time.monotonic() < deadline and not any(msg.width for msg in received): executor.spin_once(timeout_sec=.05)
        assert node.status['accepted'] == 1, node.status
        assert any(msg.width == 2 and msg.header.frame_id == 'harvest_enu' for msg in received)
        assert len(node.mapper.current) == 2
    finally:
        node.finish(); executor.shutdown(); node.destroy_node(); receiver.destroy_node(); rclpy.shutdown()
    result = json.loads((output/'result.json').read_text())
    assert result['current_points'] == 2 and result['session_start_ns'] == start+100000000
