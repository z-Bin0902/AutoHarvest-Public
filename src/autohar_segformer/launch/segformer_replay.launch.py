"""Read-only camera replay, direct Bayer inference and a segmentation viewer."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    capture = Path(get_package_share_directory("autohar_data_capture"))
    own = Path(get_package_share_directory("autohar_segformer"))
    arguments = [
        DeclareLaunchArgument("session", description="Recorded session directory, not an individual db3"),
        DeclareLaunchArgument("capture_root", default_value="auto"),
        DeclareLaunchArgument("allow_invalid_diagnostic", default_value="false"),
        DeclareLaunchArgument("rate", default_value="1.0"),
        DeclareLaunchArgument("start_offset_s", default_value="0.0"),
        DeclareLaunchArgument("max_rate_hz", default_value="1.0"),
        DeclareLaunchArgument("show_gui", default_value="true"),
    ]
    # The existing replay facade owns domain 88 and validates the full session.
    # Include it first: its idle-domain check must finish before our nodes start.
    replay = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(capture / "launch/replay.launch.py")),
        launch_arguments={
            "session": LaunchConfiguration("session"),
            "capture_root": LaunchConfiguration("capture_root"),
            "allow_invalid_diagnostic": LaunchConfiguration("allow_invalid_diagnostic"),
            "rate": LaunchConfiguration("rate"),
            "start_offset_s": LaunchConfiguration("start_offset_s"),
            "view_mode": "camera", "gui": "false", "loop": "false",
        }.items())
    segmentation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(own / "launch/segformer.launch.py")),
        launch_arguments={
            "image_topic": "/camera/image_raw", "image_reliability": "reliable",
            "debayer": "false", "use_sim_time": "true",
            "max_rate_hz": LaunchConfiguration("max_rate_hz"),
            "show_gui": LaunchConfiguration("show_gui"),
        }.items())
    return LaunchDescription(arguments + [
        SetEnvironmentVariable("ROS_DOMAIN_ID", "88"),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
        SetEnvironmentVariable("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp"),
        replay, segmentation,
    ])
