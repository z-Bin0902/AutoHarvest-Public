# -*- coding: utf-8 -*-
"""CT020 相机驱动启动。

用法：
  ros2 launch hikrobot_ct020_driver ct020_driver.launch.py
  ros2 launch hikrobot_ct020_driver ct020_driver.launch.py fps:=30
  ros2 launch hikrobot_ct020_driver ct020_driver.launch.py fps:=10 gain:=6.0 exposure_time_us:=4000
  ros2 launch hikrobot_ct020_driver ct020_driver.launch.py params_file:=/path/override.yaml

命令行参数（fps/exposure_time_us/gain/trigger_mode）留空 = 用 yaml 里的值；
填了就覆盖 yaml，方便现场临时改帧率/曝光而不动配置文件。
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context, *args, **kwargs):
    params_file = LaunchConfiguration('params_file').perform(context)
    params = [params_file]

    # 仅当命令行传了非空值才追加为覆盖项（参数列表后者覆盖前者）。
    overrides = {}
    fps = LaunchConfiguration('fps').perform(context).strip()
    if fps:
        overrides['fps'] = float(fps)
    exp = LaunchConfiguration('exposure_time_us').perform(context).strip()
    if exp:
        overrides['exposure_time_us'] = float(exp)
    gain = LaunchConfiguration('gain').perform(context).strip()
    if gain:
        overrides['gain'] = float(gain)
    trig = LaunchConfiguration('trigger_mode').perform(context).strip()
    if trig:
        overrides['trigger_mode'] = trig
    for name in ('software_auto_gain', 'software_auto_exposure'):
        value = LaunchConfiguration(name).perform(context).strip()
        if value:
            if value.lower() not in ('true', 'false'):
                raise ValueError(name + ' must be true or false')
            overrides[name] = value.lower() == 'true'
    if overrides:
        params.append(overrides)

    return [Node(
        package='hikrobot_ct020_driver',
        executable='ct020_driver_node',
        name='ct020_camera_driver',
        output='screen',
        parameters=params,
    )]


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('hikrobot_ct020_driver'),
        'config', 'ct020_params.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params,
                              description='驱动参数 yaml'),
        DeclareLaunchArgument('fps', default_value='',
                              description='覆盖帧率（如 10/15/20/30）；空=用 yaml'),
        DeclareLaunchArgument('exposure_time_us', default_value='',
                              description='覆盖曝光时间 µs；空=用 yaml。须 < 1e6/fps'),
        DeclareLaunchArgument('gain', default_value='',
                              description='覆盖增益；空=用 yaml。高帧率变暗时上调'),
        DeclareLaunchArgument('trigger_mode', default_value='',
                              description='off|line0；空=用 yaml'),
        DeclareLaunchArgument('software_auto_gain', default_value='',
                              description='true|false; software brightness control'),
        DeclareLaunchArgument('software_auto_exposure', default_value='',
                              description='true|false; add 4..15ms auto exposure'),
        OpaqueFunction(function=_setup),
    ])
