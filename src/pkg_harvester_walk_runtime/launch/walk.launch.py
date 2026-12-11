"""Same walking loop with simulated inputs, live inputs/preview, or physical C8."""
from pathlib import Path
from datetime import datetime, timezone
import os
from uuid import uuid4
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from pkg_harvester_walk_runtime.storage import configure_environment, output_path


def setup(context):
    configure_environment()
    mode = LaunchConfiguration('mode').perform(context)
    simulated = mode=='simulation'
    physical = mode=='physical'
    recording = LaunchConfiguration('record').perform(context)
    recording = mode in ('physical','live_preview') if recording=='auto' else recording=='true'
    c8 = Path(get_package_share_directory('pkg_harvester_c8_control'))
    if mode == 'feedback':
        return [IncludeLaunchDescription(PythonLaunchDescriptionSource(str(c8/'launch/c8_control.launch.py')),
                launch_arguments={'dry_run':'false', 'feedback_only':'true',
                                  'config':LaunchConfiguration('c8_config').perform(context)}.items())]
    whole = LaunchConfiguration('mission').perform(context) == 'whole_field'
    # The simulation plant's field is a crop block on harvested ground with no bank: there the label is the boundary.
    visual = LaunchConfiguration('visual_harvested').perform(context)
    visual = ('label' if simulated else '') if visual == 'auto' else visual
    ws = Path(os.environ.get('AUTOHAR_WS', '/home/router/Data/ws_AutoHar_v2.0'))
    field_map_dir = LaunchConfiguration('field_map_dir').perform(context)
    if field_map_dir == 'auto':
        field_map_dir = str(output_path(kind='field_boundaries')) if physical and whole else ''
    state_file = LaunchConfiguration('state_file').perform(context)
    resume_job = LaunchConfiguration('resume').perform(context) == 'true'
    if resume_job and (state_file in ('', 'auto') or not Path(state_file).is_file()):
        raise ValueError('resume:=true requires state_file:=<existing job checkpoint>')
    if not resume_job and state_file not in ('', 'auto') and Path(state_file).exists():
        raise ValueError('existing job file; use resume:=true to continue or select a fresh file')
    if state_file == 'auto':
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        state_file = str(output_path(kind='field_jobs')/(stamp+'_'+uuid4().hex[:8]+'.npz')) if physical and whole else ''
    if field_map_dir:
        field_map_dir = str(output_path(field_map_dir))
    if state_file:
        state_file = str(output_path(state_file, directory=False))
    actions = [IncludeLaunchDescription(PythonLaunchDescriptionSource(str(c8/'launch/c8_control.launch.py')),
        launch_arguments={'dry_run':'false' if physical else 'true',
                          'config':LaunchConfiguration('c8_config').perform(context)}.items()),
        Node(package='pkg_harvester_walk_runtime',executable='walk_runtime',output='screen',
             parameters=[{'auto_start':simulated,'simulated_inputs':simulated,'use_sim_time':False,
                          'stop_after_first_corner':True,'require_recording':recording,
                          'mission':LaunchConfiguration('mission').perform(context),
                          'state_file':state_file, 'resume_job':resume_job, 'field_map_dir':field_map_dir,
                           'surveyed_boundary':LaunchConfiguration('surveyed_boundary').perform(context),
                           'field_target_lla':ParameterValue(LaunchConfiguration('field_target_lla'), value_type=str),
                          'visual_harvested':visual,
                          'diagnostics_root':LaunchConfiguration('diagnostics_root').perform(context)}])]
    if recording:
        arguments=['--output-root',LaunchConfiguration('record_root').perform(context),'--status-topic','/walk/recording']
        if mode in ('physical','live_preview'):
            arguments.append('--field-capture')
            if LaunchConfiguration('hardware_ready').perform(context)=='true':
                arguments.append('--hardware-ready')
        if physical:
            arguments.append('--all-can')
            actions.append(Node(package='pkg_can_transceiver_cpp',executable='can_transceiver_node',
                name='walk_can_recorder',parameters=[{'interface':LaunchConfiguration('can_interface').perform(context),
                'receive_only':True,'heartbeat_can_id':-1}],remappings=[('can_rx','/walk/can_raw')],output='log'))
        else:
            arguments.append('--include-preview')
        actions.append(Node(package='pkg_harvester_walk_runtime',executable='walk_recording',
            arguments=arguments,output='screen',sigterm_timeout='86400' if not simulated else '40',sigkill_timeout='5'))
    if simulated:
        actions.append(Node(package='pkg_harvester_walk_runtime',executable='walk_plant',output='screen',
                            parameters=[{'model':LaunchConfiguration('plant_model').perform(context),
                                         'mission':LaunchConfiguration('mission').perform(context)}]))
    elif LaunchConfiguration('start_inputs').perform(context)=='true':
        actions.append(Node(package='pkg_harvester_walk_runtime',executable='walk_live_inputs',output='screen',
                            arguments=['--state-file', state_file] if resume_job else []))
    if LaunchConfiguration('rviz').perform(context)=='true':
        # Monitor only (walk_runtime's /walk/viz/*, /tf, maps, segmentation); closing it does not affect the run.
        view = Path(get_package_share_directory('pkg_harvester_walk_runtime'))/'rviz/walk_monitor.rviz'
        actions.append(Node(package='rviz2',executable='rviz2',name='walk_monitor',arguments=['-d',str(view)],
                            output='log'))
    return actions


def generate_launch_description():
    c8 = Path(get_package_share_directory('pkg_harvester_c8_control'))
    return LaunchDescription([
        DeclareLaunchArgument('mode',default_value='simulation',choices=['simulation','live_preview','feedback','physical']),
        DeclareLaunchArgument('mission',default_value='whole_field',choices=['whole_field','first_corner']),
        DeclareLaunchArgument('state_file',default_value='auto'),
        DeclareLaunchArgument('field_map_dir',default_value='auto'),
        DeclareLaunchArgument('surveyed_boundary',default_value=''),
        DeclareLaunchArgument('field_target_lla', default_value=''),
        DeclareLaunchArgument('visual_harvested',default_value='auto',choices=['auto','crop','label']),
        DeclareLaunchArgument('resume',default_value='false',choices=['true','false']),
        DeclareLaunchArgument('record',default_value='auto',choices=['auto','true','false']),
        DeclareLaunchArgument('record_root',default_value='auto'),
        DeclareLaunchArgument('diagnostics_root',default_value='auto'),
        DeclareLaunchArgument('hardware_ready',default_value='false',choices=['true','false']),
        DeclareLaunchArgument('can_interface',default_value='can0'),
        DeclareLaunchArgument('plant_model',default_value='ideal_tracks',choices=['ideal_tracks','c8_directional']),
        DeclareLaunchArgument('start_inputs',default_value='true',choices=['true','false']),
        DeclareLaunchArgument('c8_config',default_value=str(c8/'config/c8.yaml')),
        DeclareLaunchArgument('rviz',default_value='false',choices=['true','false']),
        OpaqueFunction(function=setup)])
