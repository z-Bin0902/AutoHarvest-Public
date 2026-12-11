"""Validated-session read-only LiDAR replay, semantic inference and RViz."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    capture=Path(get_package_share_directory("autohar_data_capture"))
    own=Path(get_package_share_directory("autohar_randla"))
    args=[DeclareLaunchArgument("session",description="Whole recorded session directory, not one db3"),
          DeclareLaunchArgument("capture_root",default_value="auto"),
          DeclareLaunchArgument("allow_invalid_diagnostic",default_value="false"),
          DeclareLaunchArgument("rate",default_value="1.0"),
          DeclareLaunchArgument("start_offset_s",default_value="0.0"),
          DeclareLaunchArgument("max_rate_hz",default_value="1.0"),
          DeclareLaunchArgument("show_gui",default_value="true")]
    replay=IncludeLaunchDescription(PythonLaunchDescriptionSource(str(capture/"launch/replay.launch.py")),
        launch_arguments={"session":LaunchConfiguration("session"),"capture_root":LaunchConfiguration("capture_root"),
        "allow_invalid_diagnostic":LaunchConfiguration("allow_invalid_diagnostic"),"rate":LaunchConfiguration("rate"),
        "start_offset_s":LaunchConfiguration("start_offset_s"),"view_mode":"lidar","gui":"false","loop":"false"}.items())
    inference=IncludeLaunchDescription(PythonLaunchDescriptionSource(str(own/"launch/randla.launch.py")),
        launch_arguments={"use_sim_time":"true","point_topic":"/iv_points","input_reliability":"reliable",
        "max_rate_hz":LaunchConfiguration("max_rate_hz"),"show_gui":LaunchConfiguration("show_gui")}.items())
    return LaunchDescription(args+[SetEnvironmentVariable("ROS_DOMAIN_ID","88"),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY","1"),SetEnvironmentVariable("RMW_IMPLEMENTATION","rmw_fastrtps_cpp"),
        replay,inference])
