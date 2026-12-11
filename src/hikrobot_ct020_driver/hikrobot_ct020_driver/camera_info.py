# -*- coding: utf-8 -*-
"""相机内参标定的加载/保存（ROS 标准 camera_info YAML）。

ROS 2 Humble 的 camera_info_manager 只有 C++ 实现，rclpy 侧没有绑定，
所以这里自己实现同一套约定，保证与 camera_calibration 工具链互通：
  - camera_info_url 支持 file:// 与 package://，含 ${NAME}/${ROS_HOME} 替换；
  - YAML 结构与 `ros2 run camera_calibration cameracalibrator` 的输出一致，
    因此标定完点 Save/Commit 能经 set_camera_info 服务原样落盘、重启即生效。

标定文件缺失不是错误：首次上电时相机本来就没标过，驱动照常出图，
CameraInfo 只填 width/height（下游 image_proc 拒绝去畸变，属预期行为）。
"""
import os

import yaml
from sensor_msgs.msg import CameraInfo

# 与 camera_info_manager 相同的默认位置（可写，且不会被 colcon 覆盖）
DEFAULT_URL = 'file://${ROS_HOME}/camera_info/${NAME}.yaml'


def _ros_home() -> str:
    return os.environ.get('ROS_HOME') or os.path.join(os.path.expanduser('~'), '.ros')


def resolve_url(url: str, camera_name: str):
    """camera_info_url → 本地文件路径。url 为空返回 None；scheme 不认识抛 ValueError。"""
    if not url:
        return None
    u = url.replace('${NAME}', camera_name).replace('${ROS_HOME}', _ros_home())
    if u.startswith('file://'):
        return u[len('file://'):]
    if u.startswith('package://'):
        pkg, _, rel = u[len('package://'):].partition('/')
        if not pkg or not rel:
            raise ValueError('package:// URL 格式错误：%s' % url)
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory(pkg), rel)
    if '://' not in u:
        return u          # 裸路径，宽容处理
    raise ValueError('不支持的 camera_info_url scheme：%s' % url)


def _matrix(d: dict, key: str, n: int, path: str):
    blk = d.get(key)
    if blk is None:
        raise ValueError('标定文件缺字段 %s：%s' % (key, path))
    data = blk.get('data') if isinstance(blk, dict) else blk
    if not isinstance(data, list) or len(data) != n:
        raise ValueError('%s 应为 %d 个元素，实为 %r（%s）' % (key, n, data, path))
    return [float(x) for x in data]


def load(path: str):
    """读标定 YAML。文件不存在 → None（合法：还没标定）。格式错误 → ValueError。"""
    if not path or not os.path.isfile(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        d = yaml.safe_load(f)
    if not isinstance(d, dict):
        raise ValueError('标定文件不是 YAML 映射：%s' % path)
    dist = d.get('distortion_coefficients')
    dist = dist.get('data') if isinstance(dist, dict) else dist
    return {
        'camera_name': d.get('camera_name', ''),
        'width': int(d.get('image_width', 0)),
        'height': int(d.get('image_height', 0)),
        'distortion_model': d.get('distortion_model') or 'plumb_bob',
        'k': _matrix(d, 'camera_matrix', 9, path),
        'r': _matrix(d, 'rectification_matrix', 9, path),
        'p': _matrix(d, 'projection_matrix', 12, path),
        'd': [float(x) for x in (dist or [])],
    }


def to_msg(calib, width: int, height: int, frame_id: str) -> CameraInfo:
    """构造 CameraInfo 模板。calib 为 None 时只填分辨率（未标定状态）。"""
    info = CameraInfo()
    info.header.frame_id = frame_id
    info.width = width
    info.height = height
    if calib:
        info.distortion_model = calib['distortion_model']
        info.d = calib['d']
        info.k = calib['k']
        info.r = calib['r']
        info.p = calib['p']
    return info


def save(path: str, camera_name: str, msg: CameraInfo) -> None:
    """按 camera_calibration 的 YAML 格式写回（set_camera_info 服务持久化用）。"""
    d = {
        'image_width': int(msg.width),
        'image_height': int(msg.height),
        'camera_name': camera_name,
        'camera_matrix': {'rows': 3, 'cols': 3, 'data': [float(x) for x in msg.k]},
        'distortion_model': msg.distortion_model or 'plumb_bob',
        'distortion_coefficients': {'rows': 1, 'cols': len(msg.d),
                                    'data': [float(x) for x in msg.d]},
        'rectification_matrix': {'rows': 3, 'cols': 3,
                                 'data': [float(x) for x in msg.r]},
        'projection_matrix': {'rows': 3, 'cols': 4, 'data': [float(x) for x in msg.p]},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(d, f, default_flow_style=None, sort_keys=False,
                       allow_unicode=True)
    os.replace(tmp, path)     # 原子替换：写一半掉电也不会留下坏标定文件


def summary(calib) -> str:
    k = calib['k']
    return ('fx=%.2f fy=%.2f cx=%.2f cy=%.2f model=%s ndist=%d %dx%d'
            % (k[0], k[4], k[2], k[5], calib['distortion_model'],
               len(calib['d']), calib['width'], calib['height']))
