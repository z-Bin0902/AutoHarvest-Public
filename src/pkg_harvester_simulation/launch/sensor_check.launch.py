# Copyright 2026 zbin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Graphical sensor diagnostics.

Launches headless Gazebo + the diagnostic node + three viewer windows:

  - RViz2 (sensor_check.rviz) - 3D: robot model, TF, LaserScan,
                                LiDAR/depth point clouds, RGB image
  - rqt_robot_monitor         - 2D table: per-sensor OK / WARN / ERROR
                                with rate, age, and a content sample.
  - rqt_image_view  (opt)     - shown if enable_camera:=true.

Arguments:
---------
  enable_camera: Turn on the RGB-D sensor (default off).
  duration: Run sensor_check for N sim-seconds, then dump a PASS/FAIL
            summary and exit (0 = run forever, default).
  start_sim: Spin up gz_sim.launch.py as part of this launch. Set false
             when gz_sim is already running in another terminal.


Usage:
  ros2 launch pkg_harvester_simulation sensor_check.launch.py
  ros2 launch pkg_harvester_simulation sensor_check.launch.py enable_camera:=true
  ros2 launch pkg_harvester_simulation sensor_check.launch.py duration:=30
  ros2 launch pkg_harvester_simulation sensor_check.launch.py start_sim:=false

"""
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_sim = FindPackageShare("pkg_harvester_simulation")
    enable_camera = LaunchConfiguration("enable_camera")
    duration = LaunchConfiguration("duration")
    start_sim = LaunchConfiguration("start_sim")
    rviz_config = PathJoinSubstitution([pkg_sim, "rviz", "sensor_check.rviz"])

    # Sim stack: headless gz server + RSP + spawn + bridge.
    # Gated by start_sim so the diagnostic node can be re-launched on its
    # own (without bouncing gz) during iteration.
    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_sim, "launch", "gz_sim.launch.py"])
        ]),
        launch_arguments=[
            ("rviz", "false"),
            ("gz_gui", "false"),
            ("enable_camera", enable_camera),
        ],
        condition=IfCondition(start_sim),
    )

    # Diagnostic publisher: subscribes everything, publishes /diagnostics.
    # `--duration N` is passed through Node(arguments=...) so the node can
    # self-terminate with a PASS/FAIL summary for CI runs.
    sensor_check_node = Node(
        package="pkg_harvester_simulation",
        executable="sensor_check.py",
        name="sensor_check",
        output="screen",
        emulate_tty=True,
        parameters=[{"use_sim_time": True}],
        arguments=["--duration", duration],
    )

    # ---- Visualization ----
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2_sensor_check",
        output="screen",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": True}],
    )

    # rqt_robot_monitor: reads /diagnostics, shows a tree of
    # OK / WARN / ERROR per sensor.
    #
    # `rqt --force-discover` rebuilds the plugin cache every launch.
    # Without it, freshly apt-installed rqt plugins can be invisible
    # ("qt_gui_main() found no plugin matching ..."). The cost is ~3 s
    # added to the startup; the alternative is a confusing silent
    # failure the next time a plugin updates.
    rqt_monitor = ExecuteProcess(
        cmd=["rqt", "--force-discover", "--standalone", "rqt_robot_monitor"],
        output="screen",
    )

    # Optional RGB preview when the camera is enabled.
    rqt_image = ExecuteProcess(
        cmd=["rqt", "--force-discover", "--standalone",
             "rqt_image_view", "--args", "/camera/image"],
        output="screen",
        condition=IfCondition(enable_camera),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "enable_camera", default_value="false",
            description="Enable RGB-D camera sensor + auto-open rqt_image_view",
        ),
        DeclareLaunchArgument(
            "duration", default_value="0",
            description="If >0, sensor_check exits with PASS/FAIL summary "
                        "after this many sim-seconds (0 = run forever)",
        ),
        DeclareLaunchArgument(
            "start_sim", default_value="true",
            description="Start gz_sim.launch.py here. Set false when "
                        "attaching to an already-running gz instance.",
        ),
        sim_launch,
        sensor_check_node,
        rviz_node,
        rqt_monitor,
        rqt_image,
    ])
