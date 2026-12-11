"""Segmentation and optional RViz; does not start a point source."""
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
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _node(context):
    python=Path(LaunchConfiguration("python_executable").perform(context)).expanduser()
    model=Path(LaunchConfiguration("model_path").perform(context)).expanduser()
    if not python.is_file() or not os.access(python,os.X_OK):raise RuntimeError("prepare the RandLA GPU runtime first")
    for name in ["model.pth","config.json","download_manifest.json"]:
        if not (model/name).is_file():raise RuntimeError("missing model asset: "+str(model/name))
    if LaunchConfiguration("show_gui").perform(context).lower() in ("true","1") and not context.environment.get("DISPLAY"):
        raise RuntimeError("show_gui requires a desktop DISPLAY; use show_gui:=false over plain SSH")
    return [Node(package="autohar_randla",executable="randla_node",name="randla",output="screen",
        prefix=shlex.quote(str(python)),additional_env={"PYTHONNOUSERSITE":"1","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2"},
        parameters=[LaunchConfiguration("config"),{
            "model_path":str(model),"geometry_config":LaunchConfiguration("geometry_config"),
            "point_topic":LaunchConfiguration("point_topic"),"input_reliability":LaunchConfiguration("input_reliability"),
            "max_rate_hz":ParameterValue(LaunchConfiguration("max_rate_hz"),value_type=float),
            "use_sim_time":ParameterValue(LaunchConfiguration("use_sim_time"),value_type=bool)}])]


def _closed(event,context):
    if getattr(context,"is_shutdown",False):return []
    if event.returncode!=0:raise RuntimeError("RViz exited with code "+str(event.returncode))
    return [EmitEvent(event=Shutdown(reason="LiDAR segmentation viewer closed"))]


def generate_launch_description():
    share=Path(get_package_share_directory("autohar_randla"));prefix=Path(get_package_prefix("autohar_randla"))
    ws=prefix.parent.parent if prefix.name=="autohar_randla" else prefix.parent
    localization=Path(get_package_share_directory("pkg_harvester_localization"))
    declarations=[
        DeclareLaunchArgument("config",default_value=str(share/"config/randla.yaml")),
        DeclareLaunchArgument("model_path",default_value=os.environ.get("AUTOHAR_RANDLA_MODEL",str(ws/"data_o/models/randla-semantickitti"))),
        DeclareLaunchArgument("python_executable",default_value=os.environ.get("AUTOHAR_RANDLA_PYTHON",str(ws/"data_o/runtime/randla/bin/python"))),
        DeclareLaunchArgument("geometry_config",default_value=str(localization/"config/harvest_navigation.yaml")),
        DeclareLaunchArgument("point_topic",default_value="/iv_points"),
        DeclareLaunchArgument("input_reliability",default_value="reliable"),
        DeclareLaunchArgument("max_rate_hz",default_value="1.0"),
        DeclareLaunchArgument("use_sim_time",default_value="false"),
        DeclareLaunchArgument("show_gui",default_value="false")]
    viewer=Node(package="rviz2",executable="rviz2",name="randla_viewer",output="screen",
        arguments=["-d",str(share/"rviz/randla.rviz")],condition=IfCondition(LaunchConfiguration("show_gui")),
        parameters=[{"use_sim_time":ParameterValue(LaunchConfiguration("use_sim_time"),value_type=bool)}])
    return LaunchDescription(declarations+[OpaqueFunction(function=_node),
        RegisterEventHandler(OnProcessExit(target_action=viewer,on_exit=_closed)),viewer])
