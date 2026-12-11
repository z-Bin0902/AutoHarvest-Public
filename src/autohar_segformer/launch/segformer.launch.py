"""Only segmentation and optional debayering; no drivers, GPIO or bag player."""
import os
from pathlib import Path
import shlex
from ament_index_python.packages import get_package_share_directory, get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, ComposableNodeContainer
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue
from autohar_segformer.deployment import default_paths


def _node(context):
    python = Path(LaunchConfiguration("python_executable").perform(context)).expanduser()
    model = Path(LaunchConfiguration("model_path").perform(context)).expanduser()
    reliability = LaunchConfiguration("image_reliability").perform(context)
    if reliability == "auto":
        debayer_enabled = LaunchConfiguration("debayer").perform(context).lower() in ("true", "1")
        reliability = "best_effort" if debayer_enabled else "reliable"
    if LaunchConfiguration("show_gui").perform(context).lower() in ("true", "1"):
        if not context.environment.get("DISPLAY"):
            raise RuntimeError("show_gui requires a desktop DISPLAY; use show_gui:=false over plain SSH")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise RuntimeError("python_executable is not executable; prepare the SegFormer runtime")
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if not (model / filename).is_file():
            raise RuntimeError("missing local model file: " + str(model / filename))
    return [Node(
        package="autohar_segformer", executable="segformer_node", name="segformer",
        prefix=shlex.quote(str(python)), output="screen",
        additional_env={"PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "2",
                        "OPENBLAS_NUM_THREADS": "2"},
        parameters=[
            LaunchConfiguration("config"),
            {"model_path": str(model),
             "image_topic": LaunchConfiguration("image_topic"),
             "image_reliability": reliability,
             "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
             "max_rate_hz": ParameterValue(LaunchConfiguration("max_rate_hz"), value_type=float)},
        ],
    )]


def _viewer_closed(event, context):
    if getattr(context, "is_shutdown", False):
        return []
    if event.returncode != 0:
        raise RuntimeError("segmentation viewer exited with code %s" % event.returncode)
    return [EmitEvent(event=Shutdown(reason="segmentation viewer closed"))]


def generate_launch_description():
    share = Path(get_package_share_directory("autohar_segformer"))
    prefix = Path(get_package_prefix("autohar_segformer"))
    workspace = prefix.parent.parent if prefix.name == "autohar_segformer" else prefix.parent
    model, python = default_paths(workspace)
    declarations = [
        DeclareLaunchArgument("config", default_value=str(share / "config/segformer.yaml")),
        DeclareLaunchArgument("model_path", default_value=str(model)),
        DeclareLaunchArgument("python_executable", default_value=str(python)),
        DeclareLaunchArgument("image_topic", default_value="/camera/image_color"),
        DeclareLaunchArgument("image_reliability", default_value="auto",
                             description="auto: best_effort for image_proc, reliable otherwise"),
        DeclareLaunchArgument("raw_image_topic", default_value="/camera/image_raw"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("max_rate_hz", default_value="1.0"),
        DeclareLaunchArgument("debayer", default_value="false"),
        DeclareLaunchArgument("show_gui", default_value="false"),
    ]
    debayer = ComposableNodeContainer(
        name="segformer_image_proc", namespace="camera",
        package="rclcpp_components", executable="component_container",
        condition=IfCondition(LaunchConfiguration("debayer")), output="screen",
        composable_node_descriptions=[ComposableNode(
            package="image_proc", plugin="image_proc::DebayerNode",
            name="segformer_debayer", namespace="camera",
            parameters=[{"use_sim_time": ParameterValue(
                LaunchConfiguration("use_sim_time"), value_type=bool)}],
            remappings=[("image_raw", LaunchConfiguration("raw_image_topic")),
                        ("image_color", LaunchConfiguration("image_topic"))],
        )],
    )
    viewer = Node(
        package="rqt_image_view", executable="rqt_image_view", name="segformer_image_view",
        arguments=["/segformer/overlay"], output="screen",
        condition=IfCondition(LaunchConfiguration("show_gui")),
        parameters=[{"use_sim_time": ParameterValue(
            LaunchConfiguration("use_sim_time"), value_type=bool)}])
    viewer_exit = RegisterEventHandler(OnProcessExit(
        target_action=viewer,
        on_exit=_viewer_closed))
    return LaunchDescription(declarations + [OpaqueFunction(function=_node), debayer,
                                              viewer_exit, viewer])
