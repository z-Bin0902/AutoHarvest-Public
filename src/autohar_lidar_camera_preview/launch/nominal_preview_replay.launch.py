# -*- coding: utf-8 -*-
"""Read-only replay with a visibly uncalibrated nominal projection overlay."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from autohar_lidar_camera_preview.mount_geometry import load_mount_geometry, projection_parameters
from autohar_lidar_camera_preview.projection import range_color_bins, range_color_table
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


DEFAULT_SESSION = "20260823T120558Z_field_001"
REPLAY_DOMAIN_ID = "88"
OVERLAY_TOPIC = "/camera/lidar_overlay_nominal"
ADJUSTED_IMAGE_TOPIC = "/camera/image_color_adjusted"


def _parse_bool(value, name):
    normalized = str(value).strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ValueError("%s must be true or false" % name)


def _parse_float(value, name, minimum, maximum):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("%s must be numeric" % name) from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(
            "%s must be in [%s, %s]" % (name, minimum, maximum))
    return parsed


def _required_process_exit(label):
    def callback(event, context):
        if getattr(context, "is_shutdown", False):
            return []
        raise RuntimeError(
            "%s exited unexpectedly with code %s" % (label, event.returncode)
        )

    return callback


def _viewer_exit(event, context):
    if getattr(context, "is_shutdown", False):
        return []
    if event.returncode != 0:
        raise RuntimeError(
            "nominal preview viewer exited with code %s" % event.returncode)
    return [EmitEvent(event=Shutdown(reason="nominal preview viewer closed"))]


def _setup(context, *args, **kwargs):
    del args, kwargs
    acknowledged = _parse_bool(
        LaunchConfiguration("acknowledge_uncalibrated").perform(context),
        "acknowledge_uncalibrated",
    )
    if not acknowledged:
        raise RuntimeError(
            "refusing nominal projection: set "
            "acknowledge_uncalibrated:=true after accepting that the output "
            "is static-scene-only and cannot be used for calibration or "
            "acceptance"
        )
    show_gui = _parse_bool(
        LaunchConfiguration("show_gui").perform(context), "show_gui")
    allow_invalid = _parse_bool(
        LaunchConfiguration("allow_invalid_diagnostic").perform(context),
        "allow_invalid_diagnostic",
    )
    display_gain = _parse_float(
        LaunchConfiguration("display_gain").perform(context),
        "display_gain", 0.05, 4.0,
    )
    color_parameters = {
        name: float(LaunchConfiguration(name).perform(context))
        for name in ("color_min_range_m", "color_max_range_m", "color_range_step_m")
    }
    # Reject invalid or excessively fine scales before starting any process.
    range_color_bins([], color_parameters["color_min_range_m"],
                     color_parameters["color_max_range_m"],
                     color_parameters["color_range_step_m"])
    output_rate = _parse_float(
        LaunchConfiguration("max_output_rate_hz").perform(context),
        "max_output_rate_hz", 0.1, 10.0)
    color_scheme = str(LaunchConfiguration("color_scheme").perform(context))
    range_color_table(color_parameters["color_min_range_m"],
                      color_parameters["color_max_range_m"],
                      color_parameters["color_range_step_m"], color_scheme)
    color_parameters["color_scheme"] = color_scheme
    radius = int(LaunchConfiguration("point_radius_px").perform(context))
    if not 0 <= radius <= 8:
        raise ValueError("point_radius_px must be an integer in [0, 8]")
    viewer_mode = str(
        LaunchConfiguration("viewer_mode").perform(context)).strip().lower()
    if viewer_mode not in ("overlay", "adjusted"):
        raise ValueError("viewer_mode must be overlay or adjusted")
    adjusted_only = viewer_mode == "adjusted"
    if show_gui and not os.environ.get("DISPLAY"):
        raise RuntimeError(
            "show_gui:=true requires DISPLAY; use show_gui:=false headlessly")

    preview_share = Path(
        get_package_share_directory("autohar_lidar_camera_preview"))
    config_path = preview_share / "config" / "nominal_8mm_1624x1240.yaml"
    if not config_path.is_file():
        raise RuntimeError("nominal preview config is missing: %s" % config_path)
    mount = load_mount_geometry(preview_share / "config" / "rigid_mount.yaml")
    replay_share = Path(get_package_share_directory("autohar_data_capture"))
    replay_launch = replay_share / "launch" / "replay.launch.py"
    if not replay_launch.is_file():
        raise RuntimeError("safe replay facade is missing: %s" % replay_launch)

    replay = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(replay_launch.resolve())),
        launch_arguments={
            "session": LaunchConfiguration("session"),
            "capture_root": LaunchConfiguration("capture_root"),
            "rate": LaunchConfiguration("rate"),
            "start_offset_s": LaunchConfiguration("start_offset_s"),
            "loop": LaunchConfiguration("loop"),
            "gui": "false",
            "allow_invalid_diagnostic": (
                "true" if allow_invalid else "false"),
        }.items(),
    )
    image_proc = ComposableNodeContainer(
        name="nominal_preview_image_proc",
        namespace="camera",
        package="rclcpp_components",
        executable="component_container",
        composable_node_descriptions=[ComposableNode(
            package="image_proc",
            plugin="image_proc::DebayerNode",
            name="nominal_preview_debayer",
            namespace="camera",
            parameters=[{"use_sim_time": True}],
        )],
        output="screen",
    )
    preview = Node(
        package="autohar_lidar_camera_preview",
        executable="nominal_overlay_node",
        name="lidar_camera_nominal_preview",
        parameters=[
            str(config_path.resolve()),
            {
                **projection_parameters(mount),
                **color_parameters,
                "point_radius_px": radius,
                "max_output_rate_hz": output_rate,
                "acknowledge_uncalibrated": True,
                "invalid_diagnostic": allow_invalid,
                "display_gain": display_gain,
                "adjusted_image_topic": ADJUSTED_IMAGE_TOPIC,
                "publish_overlay": not adjusted_only,
                "publish_adjusted_image": adjusted_only,
                "use_sim_time": True,
            },
        ],
        output="screen",
    )
    actions = [
        # Include first: the existing facade validates the marker and acquires
        # the replay-domain lock before these new subscribers are launched.
        replay,
        RegisterEventHandler(OnProcessExit(
            target_action=image_proc,
            on_exit=_required_process_exit("nominal preview image_proc"),
        )),
        RegisterEventHandler(OnProcessExit(
            target_action=preview,
            on_exit=_required_process_exit("nominal preview node"),
        )),
        image_proc,
        preview,
    ]
    if show_gui:
        viewer = Node(
            package="rqt_image_view",
            executable="rqt_image_view",
            name="nominal_preview_viewer",
            arguments=[
                ADJUSTED_IMAGE_TOPIC if adjusted_only else OVERLAY_TOPIC],
            parameters=[{"use_sim_time": True}],
            output="screen",
        )
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=viewer,
            on_exit=_viewer_exit,
        )))
        actions.append(TimerAction(period=1.0, actions=[viewer]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "acknowledge_uncalibrated",
            default_value="false",
            description=(
                "Required explicit acknowledgement that this is a nominal, "
                "static-scene-only, non-calibration preview.")),
        DeclareLaunchArgument(
            "session",
            default_value=DEFAULT_SESSION,
            description="Validated session basename accepted by replay facade."),
        DeclareLaunchArgument(
            "capture_root",
            default_value="auto",
            description="Existing replay facade root selection."),
        DeclareLaunchArgument(
            "allow_invalid_diagnostic",
            default_value="false",
            description=(
                "Allow one explicit absolute INVALID session for read-only "
                "projection with a permanent INVALID diagnostic watermark.")),
        DeclareLaunchArgument(
            "rate", default_value="0.5",
            description="Finite positive rosbag playback multiplier, e.g. 0.5, 1.0 or 5.0."),
        DeclareLaunchArgument(
            "display_gain",
            default_value="1.0",
            description=(
                "Preview-only post-debayer image multiplier in [0.05, 4.0]; "
                "below 1.0 darkens without modifying the bag.")),
        DeclareLaunchArgument(
            "max_output_rate_hz", default_value="10.0",
            description="Overlay rate limit in recorded-time Hz; wall rate also depends on playback rate."),
        DeclareLaunchArgument(
            "color_scheme", default_value="gradient_enhanced",
            description="gradient_enhanced is a moderately stronger continuous ramp; gradient is the original ramp; contrast_bands changes hue each meter."),
        DeclareLaunchArgument(
            "color_min_range_m", default_value="1.0",
            description="Near end of the fixed LiDAR range color scale in meters."),
        DeclareLaunchArgument(
            "color_max_range_m", default_value="70.0",
            description="Far end of the fixed color scale; farther points retain the end color."),
        DeclareLaunchArgument(
            "color_range_step_m", default_value="0.2",
            description="Meters per color bin; range span must contain 1 to 1020 whole bins."),
        DeclareLaunchArgument(
            "point_radius_px", default_value="2",
            description="Point radius in [0, 8]; radius 1 draws a 3 by 3 pixel point."),
        DeclareLaunchArgument(
            "viewer_mode",
            default_value="overlay",
            description=(
                "overlay shows the LiDAR projection; adjusted shows only "
                "the gain-adjusted camera image.")),
        DeclareLaunchArgument("start_offset_s", default_value="13.0"),
        DeclareLaunchArgument("loop", default_value="false"),
        DeclareLaunchArgument("show_gui", default_value="true"),
        SetEnvironmentVariable(
            name="RMW_IMPLEMENTATION", value="rmw_fastrtps_cpp"),
        SetEnvironmentVariable(name="ROS_LOCALHOST_ONLY", value="1"),
        SetEnvironmentVariable(name="ROS_DOMAIN_ID", value=REPLAY_DOMAIN_ID),
        OpaqueFunction(function=_setup),
    ])
