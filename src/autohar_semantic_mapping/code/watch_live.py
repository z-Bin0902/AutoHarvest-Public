"""Desktop entry: existing sensor launch, frozen new model, and semantic viewer.

Only child process groups created here are stopped. No recorder or vehicle
controller is launched. Existing complete sensor streams are reused.
"""
from bindings import *
from resource_guard import check
import argparse
import datetime
import signal
import subprocess
import time


def stop(child, timeout=240):
    if child is None or child.poll() is not None:
        return
    os.killpg(child.pid, signal.SIGINT)
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=15)


def inventory():
    import rclpy
    from rclpy.node import Node
    rclpy.init()
    node = Node('semantic_live_desktop_admission')
    try:
        until = time.monotonic() + 3
        while time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=0.1)
        topics = ['/camera/image_raw', '/iv_points', '/imu/data', '/gnss/nav',
                  '/segformer/labels', '/semantic_navigation/poses', '/semantic_mapping/map']
        return {t: node.count_publishers(t) for t in topics}
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description='新 SegFormer 实时分割和累计语义地图；无时长限制。')
    parser.add_argument('--roi-bottom', type=int, choices=[868, 1240], default=1240)
    parser.add_argument('--existing-sensors', action='store_true',
                        help='只订阅已有传感器；不自动启动传感器')
    args = parser.parse_args()
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    if not os.environ.get('DISPLAY'):
        raise RuntimeError('请在 Jetson 图形桌面的终端执行此命令（普通 SSH 终端没有显示窗口）。')
    check()
    counts = inventory()
    if any(counts[t] for t in ['/segformer/labels', '/semantic_navigation/poses', '/semantic_mapping/map']):
        raise RuntimeError('已有分割/语义建图消费者。请在其原终端结束该组后再运行；本程序不会停止它。')
    sensor_counts = [counts[t] for t in ['/camera/image_raw', '/iv_points', '/imu/data', '/gnss/nav']]
    if any(n > 1 for n in sensor_counts):
        raise RuntimeError('同一传感器话题存在多个发布者，未启动重复流程：' + str(counts))
    if any(sensor_counts) and not all(sensor_counts):
        raise RuntimeError('只检测到部分传感器话题，请先检查原采集终端：' + str(counts))
    if args.existing_sensors and not all(sensor_counts):
        raise RuntimeError('未检测到完整传感器流；--existing-sensors 不启动设备。')
    tag = datetime.datetime.now(datetime.timezone.utc).strftime('watch_%Y%m%dT%H%M%SZ')
    out = ROOT / 'results' / tag
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', ROS_LOG_DIR=str(out/'ros_logs'))
    sensors = None
    consumers = None
    try:
        if not all(sensor_counts):
            print('执行原传感器预检，通过后启动相机、雷达、IMU、GNSS；不录包。', flush=True)
            check()
            subprocess.run(['bash', str(WS/'scripts/sync_capture.sh'), 'preflight'],
                           env=env, check=True)
            check()
            sensors = subprocess.Popen(
                ['ros2', 'launch', str(WS/'scripts/live_sensors_no_record.launch.py')],
                env=env, start_new_session=True)
        else:
            print('复用已运行的四路传感器；退出时保留原采集流程。', flush=True)
        consumers = subprocess.Popen(
            ['bash', str(ROOT/'code/start_live.sh'), '--domain', '0',
             '--roi-bottom', str(args.roi_bottom), '--view'],
            env=env, start_new_session=True)
        print('正在启动新 SegFormer 和实时语义地图。Ctrl+C 停止本组并保存地图。', flush=True)
        while consumers.poll() is None:
            check()
            if sensors is not None and sensors.poll() is not None:
                raise RuntimeError('本组传感器进程已退出，正在保存并关闭本组建图。')
            time.sleep(0.5)
        if consumers.returncode:
            raise RuntimeError('实时消费者启动或运行失败，退出码 ' + str(consumers.returncode))
    except KeyboardInterrupt:
        print('停止本组并保存地图，请等待终端返回。', flush=True)
    finally:
        stop(consumers)
        stop(sensors, timeout=45)
        write(out/'shutdown.json', dict(
            reused_existing_sensors=all(sensor_counts),
            own_sensors_exit_code=None if sensors is None else sensors.returncode,
            consumers_exit_code=None if consumers is None else consumers.returncode,
            recorder_started=False, vehicle_controller_started=False))


if __name__ == '__main__':
    main()
