"""One validated-session player plus geometry/image processing and viewer."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,IncludeLaunchDescription,SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    own=Path(get_package_share_directory('autohar_semantic_regions'));capture=Path(get_package_share_directory('autohar_data_capture'))
    args=[DeclareLaunchArgument('session',description='Whole recorded session directory, not one db3')]
    args.extend(DeclareLaunchArgument(k,default_value=v) for k,v in dict(capture_root='auto',allow_invalid_diagnostic='false',
        rate='1.0',start_offset_s='0.0',max_rate_hz='1.0',image_rate_hz='1.0',show_gui='true',view='work_area',fusion_enabled='false',view_frame='mount',work_area_enabled='true',work_area_config=str(own/'config/work_area_rules.yaml')).items())
    # joint + gui=false replays both raw sensors without starting image_proc or another viewer.
    replay=IncludeLaunchDescription(PythonLaunchDescriptionSource(str(capture/'launch/replay.launch.py')),
        launch_arguments={**{k:LaunchConfiguration(k) for k in ['session','capture_root','allow_invalid_diagnostic','rate','start_offset_s']},
                          'view_mode':'joint','gui':'false','loop':'false'}.items())
    regions=IncludeLaunchDescription(PythonLaunchDescriptionSource(str(own/'launch/regions.launch.py')),
        launch_arguments={**{k:LaunchConfiguration(k) for k in ['max_rate_hz','image_rate_hz','show_gui','view','fusion_enabled','view_frame','work_area_enabled','work_area_config']},
                          'start_camera_model':'true','use_sim_time':'true'}.items())
    return LaunchDescription(args+[SetEnvironmentVariable('ROS_DOMAIN_ID','88'),SetEnvironmentVariable('ROS_LOCALHOST_ONLY','1'),
        SetEnvironmentVariable('RMW_IMPLEMENTATION','rmw_fastrtps_cpp'),replay,regions])
