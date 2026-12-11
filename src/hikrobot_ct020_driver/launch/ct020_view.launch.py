# -*- coding: utf-8 -*-
"""CT020 标定效果可视化。

对同一路图像做两件事再并排显示，直观判断内参标定好不好：
  /camera/image_raw (Bayer)
      └─[debayer]─> /camera/image_color        彩色，仍含镜头畸变
                        └─[rectify]─> /camera/image_rect_color   去畸变后

标定前：image_rect_color 与 image_color 基本一样（camera_info 全零，不矫正）。
标定后：直线变直、桶形/枕形畸变消失——两窗对比一眼可见效果好坏。
看标定质量的实操：把棋盘格或有直边的物体（门框、地砖缝）放画面边缘，
右窗（去畸变）里那些边应是笔直的；若仍弯，说明标定不准，重标。

前置依赖：
    sudo apt install -y ros-humble-image-proc ros-humble-rqt-image-view

用法：
  ros2 launch hikrobot_ct020_driver ct020_view.launch.py            # 原图|去畸变 并排
  ros2 launch hikrobot_ct020_driver ct020_view.launch.py compare:=false   # 只看去畸变
  ros2 launch hikrobot_ct020_driver ct020_view.launch.py rectify:=false   # 只看彩色原图
需先另开终端运行 ct020_driver.launch.py 出图。
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def _setup(context, *args, **kwargs):
    rectify = LaunchConfiguration('rectify').perform(context).strip().lower() == 'true'
    compare = LaunchConfiguration('compare').perform(context).strip().lower() == 'true'

    # Bayer -> 彩色（去马赛克，不涉及标定）
    comps = [ComposableNode(
        package='image_proc', plugin='image_proc::DebayerNode',
        name='debayer', namespace='camera')]
    # 彩色 + camera_info -> 去畸变彩色（用标定内参 K/D/P；未标定则近似原样输出）
    if rectify:
        comps.append(ComposableNode(
            package='image_proc', plugin='image_proc::RectifyNode',
            name='rectify_color', namespace='camera',
            remappings=[('image', 'image_color'),
                        ('image_rect', 'image_rect_color')]))

    container = ComposableNodeContainer(
        name='ct020_image_proc', namespace='camera',
        package='rclcpp_components', executable='component_container',
        composable_node_descriptions=comps, output='screen')

    # 选择显示哪些窗口
    if rectify:
        topics = ([('view_color', '/camera/image_color'),
                   ('view_rect', '/camera/image_rect_color')]
                  if compare else [('view_rect', '/camera/image_rect_color')])
    else:
        topics = [('view_color', '/camera/image_color')]

    views = [Node(package='rqt_image_view', executable='rqt_image_view',
                  name=name, arguments=[topic], output='screen')
             for name, topic in topics]

    return [container] + views


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('rectify', default_value='true',
                              description='true=做去畸变并可对比；false=只看彩色原图'),
        DeclareLaunchArgument('compare', default_value='true',
                              description='true=原图与去畸变并排；false=只看去畸变'),
        OpaqueFunction(function=_setup),
    ])
