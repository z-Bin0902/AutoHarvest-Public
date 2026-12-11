from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    interface = LaunchConfiguration("interface")
    heartbeat_can_id = LaunchConfiguration("heartbeat_can_id")
    poll_period_ms = LaunchConfiguration("poll_period_ms")
    receive_own_messages = LaunchConfiguration("receive_own_messages")
    enable_error_frames = LaunchConfiguration("enable_error_frames")

    return LaunchDescription(
        [
            DeclareLaunchArgument("interface", default_value="can0"),
            DeclareLaunchArgument("receive_only",
                default_value=EnvironmentVariable("AUTOHAR_CAN_RECEIVE_ONLY", default_value="false")),

            DeclareLaunchArgument(
                "heartbeat_can_id", default_value=str(0x18FF1020),
                description="29-bit heartbeat CAN ID; -1 disables the 1 Hz heartbeat",
            ),
            DeclareLaunchArgument("poll_period_ms", default_value="1"),
            DeclareLaunchArgument("receive_own_messages", default_value="false"),
            DeclareLaunchArgument("enable_error_frames", default_value="true"),
            Node(
                package="pkg_can_transceiver_cpp",
                executable="can_transceiver_node",
                name="can_transceiver",
                output="screen",
                parameters=[
                    {
                        "interface": interface,
                        "receive_only": ParameterValue(LaunchConfiguration("receive_only"), value_type=bool),
                        "heartbeat_can_id": ParameterValue(heartbeat_can_id, value_type=int),
                        "poll_period_ms": ParameterValue(poll_period_ms, value_type=int),
                        "receive_own_messages": ParameterValue(
                            receive_own_messages, value_type=bool
                        ),
                        "enable_error_frames": ParameterValue(
                            enable_error_frames, value_type=bool
                        ),
                    }
                ],
            ),
        ]
    )
