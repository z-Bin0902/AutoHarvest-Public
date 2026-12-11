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
Spawn the harvester URDF into a Gazebo Sim world and bring up ros2_control.

Usage:
  ros2 launch pkg_harvester_simulation gz_sim.launch.py
  ros2 launch pkg_harvester_simulation gz_sim.launch.py teleop:=true
  ros2 launch pkg_harvester_simulation gz_sim.launch.py z:=0.5
  ros2 launch pkg_harvester_simulation gz_sim.launch.py world:=/abs/path/to/other.sdf

What it does:
  1. Prepends pkg_harvester_description''s share/ parent to GZ_SIM_RESOURCE_PATH
     so Gazebo can resolve package:// mesh URIs.
  2. Launches `gz sim` headless by default (`-s`); set gz_gui:=true to open
     the Gazebo GUI window. RViz handles visualization.
  3. Runs robot_state_publisher publishing /robot_description from
     harvester_gz.urdf.xacro (body + sensors + gz plugins + ros2_control).
  4. Waits for gz sim, then calls ros_gz_sim/create to spawn from the topic.
  5. After the spawn, loads joint_state_broadcaster (-> /joint_states, reliably)
     then ackermann_steering_controller. A small rear_wheel_states node seats the
     free-rolling rear wheels (not in ros2_control) on /joint_states.
     The controller emits its odom TF on ~/tf_odometry (Humble), so a
     topic_tools relay forwards it onto /tf.
  6. Starts ros_gz_bridge (clock + sensors, see config/bridge.yaml).

Drive it (headless-friendly, constant command):
  ros2 topic pub /ackermann_steering_controller/reference_unstamped \
      geometry_msgs/msg/Twist "{linear: {x: 1.0}, angular: {z: 0.15}}"
  # or interactively (opens an xterm):
  ros2 launch pkg_harvester_simulation gz_sim.launch.py teleop:=true

Set enable_control:=false to fall back to the old no-controller behavior
(gz JointStatePublisher + ground-truth pose); used by the satellite launch.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit, OnProcessStart
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_sim = FindPackageShare("pkg_harvester_simulation")
    pkg_ros_gz_sim = FindPackageShare("ros_gz_sim")

    urdf_xacro = PathJoinSubstitution([pkg_sim, "urdf", "harvester_gz.urdf.xacro"])
    # Stage 5; pass world:=.../empty.sdf for bare ground.
    default_world = PathJoinSubstitution([pkg_sim, "worlds", "field.sdf"])
    bridge_yaml = PathJoinSubstitution([pkg_sim, "config", "bridge.yaml"])
    rviz_config = LaunchConfiguration("rviz_config")

    world = LaunchConfiguration("world")
    entity_name = LaunchConfiguration("entity_name")
    x = LaunchConfiguration("x")
    y = LaunchConfiguration("y")
    z = LaunchConfiguration("z")
    use_rviz = LaunchConfiguration("rviz")
    enable_camera = LaunchConfiguration("enable_camera")
    enable_control = LaunchConfiguration("enable_control")
    gz_gui = LaunchConfiguration("gz_gui")
    teleop = LaunchConfiguration("teleop")
    localization = LaunchConfiguration("localization")
    global_ekf = LaunchConfiguration("global_ekf")
    global_ekf_tf = LaunchConfiguration("global_ekf_tf")
    ext_odom = LaunchConfiguration("ext_odom")

    # ------------------------------------------------------------------
    # Mesh resolution: Gazebo Sim looks up `package://<pkg>/<path>` as
    # `<GZ_SIM_RESOURCE_PATH entry>/<pkg>/<path>`. Point it at the `share/`
    # directory that contains the description package.
    # ------------------------------------------------------------------
    desc_share = get_package_share_directory("pkg_harvester_description")
    resource_dir = os.path.dirname(desc_share)
    # Sim package models/ dir on the resource path so worlds can <include> them
    # via model:// (e.g. the downloaded maize_01/maize_02 plant models).
    sim_models_dir = os.path.join(
        get_package_share_directory("pkg_harvester_simulation"), "models")

    robot_description = {
        "robot_description": ParameterValue(
            Command([
                FindExecutable(name="xacro"), " ", urdf_xacro,
                " enable_camera:=", enable_camera,
                " enable_control:=", enable_control,
            ], on_stderr="warn"),
            value_type=str,
        ),
        "use_sim_time": True,
    }

    # ---- Gazebo Sim include (headless by default; gz_gui:=true for window) ----
    gz_args_value = [
        world, " -r -v 3",
        PythonExpression(["'' if '", gz_gui, "' == 'true' else ' -s'"]),
    ]
    gz_sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_ros_gz_sim, "launch", "gz_sim.launch.py"])
        ]),
        launch_arguments=[("gz_args", gz_args_value)],
    )

    # ---- robot_state_publisher ----
    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[robot_description],
    )

    # ---- Spawn entity (deferred 3s after gz sim starts) ----
    spawn_node = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-topic", "/robot_description",
            "-name", entity_name,
            "-x", x, "-y", y, "-z", z,
        ],
    )
    spawn_after_gz = RegisterEventHandler(
        OnProcessStart(
            target_action=rsp_node,
            on_start=[TimerAction(period=3.0, actions=[spawn_node])],
        )
    )

    # ---- Controllers (only when enable_control) ----
    # controller_manager is hosted by the ign_ros2_control plugin inside gz, so
    # it only exists once the entity is spawned. Chain the spawners off the
    # spawn process exit: entity spawned -> joint_state_broadcaster -> ackermann.
    jsb_spawner = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "60",
        ],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(enable_control),
    )
    ackermann_spawner = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "ackermann_steering_controller",
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "60",
        ],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(enable_control),
    )
    load_jsb = RegisterEventHandler(
        OnProcessExit(target_action=spawn_node, on_exit=[jsb_spawner]),
        condition=IfCondition(enable_control),
    )
    load_ackermann = RegisterEventHandler(
        OnProcessExit(target_action=jsb_spawner, on_exit=[ackermann_spawner]),
        condition=IfCondition(enable_control),
    )
    # ---- Header-lift controller (Stage 6): commands the existing header_lift_joint.
    #      Chained after ackermann so the controller_manager is up. ----
    work_spawner = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "header_lift_position_controller",
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "60",
        ],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(enable_control),
    )
    load_work = RegisterEventHandler(
        OnProcessExit(target_action=ackermann_spawner, on_exit=[work_spawner]),
        condition=IfCondition(enable_control),
    )

    # Seat the free-rolling rear wheels (not in ros2_control) on /joint_states so
    # robot_state_publisher places them (they wont spin -- cosmetic only).
    rear_wheel_states = Node(
        package="pkg_harvester_simulation",
        executable="rear_wheel_states.py",
        name="rear_wheel_states",
        output="screen",
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(enable_control),
    )

    # ---- Relay the controller odom TF (~/tf_odometry in Humble) onto /tf ----
    tf_odom_relay = Node(
        package="topic_tools",
        executable="relay",
        name="ackermann_tf_relay",
        output="screen",
        arguments=["/ackermann_steering_controller/tf_odometry", "/tf"],
        parameters=[{"use_sim_time": True}],
        # Only when NOT using EKF localization (else the local EKF owns odom->base).
        condition=IfCondition(PythonExpression([
            "'", enable_control, "' == 'true' and '", localization, "' == 'false'",
            " and '", ext_odom, "' == 'false'"
        ])),
    )

    # ---- robot_localization (Stage 4): dual EKF + navsat_transform ----
    # Owns odom->base_footprint (local EKF) and map->odom (global EKF) when
    # localization:=true; mutually exclusive with the tf_odom_relay above.
    localization_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_sim, "launch", "localization.launch.py"])
        ]),
        launch_arguments=[("use_sim_time", "true"), ("global_ekf", global_ekf),
                          ("global_ekf_tf", global_ekf_tf)],
        condition=IfCondition(PythonExpression([
            "'", enable_control, "' == 'true' and '", localization, "' == 'true'"
        ])),
    )

    # ---- Optional keyboard teleop (opens an xterm; needs xterm installed) ----
    teleop_node = Node(
        package="teleop_twist_keyboard",
        executable="teleop_twist_keyboard",
        name="teleop_twist_keyboard",
        output="screen",
        prefix="xterm -e",
        remappings=[("/cmd_vel", "/ackermann_steering_controller/reference_unstamped")],
        condition=IfCondition(teleop),
    )

    # ---- RViz2 ----
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(use_rviz),
    )

    # ---- ros_gz_bridge (clock + sensors) ----
    bridge_node = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="gz_bridge",
        output="screen",
        parameters=[{
            "config_file": ParameterValue(bridge_yaml, value_type=str),
            "use_sim_time": True,
        }],
    )

    return LaunchDescription([
        # ---- Launch arguments ----
        DeclareLaunchArgument("world", default_value=default_world,
                              description="Path to the .sdf world file"),
        DeclareLaunchArgument("entity_name", default_value="harvester",
                              description="Name of the spawned model inside Gazebo"),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument(
            "z",
            default_value="0.1",
            description="Initial Z (small lift to avoid wheel/ground clipping at spawn)",
        ),
        DeclareLaunchArgument(
            "software_render",
            default_value="false",
            description="Route GL through Mesa llvmpipe if hardware GL hangs",
        ),
        DeclareLaunchArgument("rviz", default_value="true",
                              description="Launch RViz2 (set false for headless)"),
        DeclareLaunchArgument(
            "rviz_config",
            default_value=PathJoinSubstitution([pkg_sim, "rviz", "sim.rviz"]),
            description="RViz config; pass .../rviz/coverage.rviz for coverage",
        ),
        DeclareLaunchArgument("static_map", default_value="false",
                              description="Publish a static identity map->odom TF (SLAM-free; "
                                          "for Omega coverage on empty.sdf)."),
        DeclareLaunchArgument(
            "enable_camera",
            default_value="false",
            description="Enable RGB-D camera; off by default on Jetson/Tegra GL",
        ),
        DeclareLaunchArgument(
            "enable_control",
            default_value="true",
            description=(
                "Bring up ros2_control and ackermann steering; false uses "
                "the legacy Gazebo joint-state publisher"
            ),
        ),
        DeclareLaunchArgument(
            "teleop",
            default_value="false",
            description="Open xterm keyboard teleop; requires enable_control:=true",
        ),
        DeclareLaunchArgument(
            "gz_gui",
            default_value="false",
            description="Open the Gazebo GUI; RViz remains the default viewer",
        ),
        DeclareLaunchArgument(
            "global_ekf",
            default_value="true",
            description=(
                "Run the dual global GPS EKF without map->odom TF by default, "
                "allowing slam_toolbox to own that transform"
            ),
        ),
        DeclareLaunchArgument(
            "global_ekf_tf",
            default_value="false",
            description="Let the global GPS EKF publish map->odom; do not run SLAM",
        ),
        DeclareLaunchArgument(
            "ext_odom",
            default_value="false",
            description=(
                "An external node owns odom->base_footprint; suppress the wheel "
                "odom TF relay and use localization:=false"
            ),
        ),
        DeclareLaunchArgument(
            "localization",
            default_value="true",
            description=(
                "Run the dual EKF transform chain; false uses the raw controller "
                "odom TF relay and requires enable_control:=true"
            ),
        ),

        # ---- Resource path for package:// mesh URIs ----
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resource_dir),
        AppendEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", resource_dir),
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", sim_models_dir),
        AppendEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", sim_models_dir),

        # ---- Optional full software GL fallback (`software_render:=true`) ----
        SetEnvironmentVariable(
            "LIBGL_ALWAYS_SOFTWARE", "1",
            condition=IfCondition(LaunchConfiguration("software_render")),
        ),
        SetEnvironmentVariable(
            "GALLIUM_DRIVER", "llvmpipe",
            condition=IfCondition(LaunchConfiguration("software_render")),
        ),

        # ---- Stages ----
        gz_sim_launch,
        rsp_node,
        spawn_after_gz,
        load_jsb,
        load_ackermann,
        load_work,
        rear_wheel_states,
        tf_odom_relay,
        localization_include,
        teleop_node,
        bridge_node,
        rviz_node,
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="static_map_to_odom",
            output="screen",
            arguments=["0", "0", "0", "0", "0", "0", "map", "odom"],
            condition=IfCondition(LaunchConfiguration("static_map")),
        ),
    ])
