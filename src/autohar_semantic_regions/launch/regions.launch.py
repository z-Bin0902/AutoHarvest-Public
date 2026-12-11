"""CPU region node; optional existing SegFormer and RViz, no data source."""
import os
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,OpaqueFunction,IncludeLaunchDescription,RegisterEventHandler,EmitEvent
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def closed(event,context):
    if getattr(context,'is_shutdown',False):return []
    if event.returncode!=0:raise RuntimeError('region viewer exited abnormally')
    return [EmitEvent(event=Shutdown(reason='region viewer closed'))]



def display_frame_config(mount_path,mode):
    """Display-only TF: raw LiDAR parent, mounting reference child, inverse rotation."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from autohar_lidar_camera_preview.mount_geometry import load_mount_geometry
    if mode not in ('mount','lidar'):raise ValueError('view_frame must be mount or lidar')
    mount=load_mount_geometry(mount_path)
    lidar=mount['lidar_frame_id'];reference=mount['reference_frame_id']
    if mode=='lidar':return lidar,None
    if not reference or reference==lidar:raise ValueError('mount reference must differ from raw lidar frame')
    # Broadcast reference->LiDAR; RViz queries LiDAR->reference exactly once.
    q=Rotation.from_matrix(np.asarray(mount['r_reference_lidar']).reshape(3,3).T).as_quat()
    args=['--x','0','--y','0','--z','0','--frame-id',lidar,'--child-frame-id',reference]
    for flag,value in zip(['--qx','--qy','--qz','--qw'],q):args.extend([flag,str(float(value))])
    return reference,args


def setup(context):
    share=Path(get_package_share_directory('autohar_semantic_regions'))
    mode=LaunchConfiguration('view').perform(context)
    if mode not in ('regions','semantic','work_area','tracked_regions'):raise ValueError('view must be regions, semantic, work_area or tracked_regions')
    if mode=='tracked_regions':
        import yaml
        cfg=yaml.safe_load(Path(LaunchConfiguration('work_area_config').perform(context)).read_text())
        if not cfg.get('hierarchy_enabled',0):raise ValueError('tracked_regions requires the explicit work_area_multiscale_candidate.yaml config; default method is unchanged')
    gui=LaunchConfiguration('show_gui').perform(context).lower()=='true'
    fusion=LaunchConfiguration('fusion_enabled').perform(context).lower()=='true'
    if gui and not context.environment.get('DISPLAY'):raise RuntimeError('show_gui requires desktop DISPLAY; use show_gui:=false over SSH')
    if mode in ('work_area','tracked_regions') and LaunchConfiguration('work_area_enabled').perform(context).lower()!='true':raise ValueError('work_area view requires work_area_enabled')
    if mode=='semantic' and not fusion and gui:raise ValueError('semantic view requires fusion_enabled; use view:=regions')
    node=Node(package='autohar_semantic_regions',executable='regions_node',name='semantic_regions',output='screen',
        additional_env={'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'},parameters=[LaunchConfiguration('config'),{
            'geometry_config':LaunchConfiguration('geometry_config'),'projection_config':LaunchConfiguration('projection_config'),
            'mount_config':LaunchConfiguration('mount_config'),'point_topic':LaunchConfiguration('point_topic'),
            'work_area_config':LaunchConfiguration('work_area_config'),
            'work_area_enabled':ParameterValue(LaunchConfiguration('work_area_enabled'),value_type=bool),
            'input_reliability':LaunchConfiguration('input_reliability'),
            'max_rate_hz':ParameterValue(LaunchConfiguration('max_rate_hz'),value_type=float),
            'fusion_enabled':ParameterValue(LaunchConfiguration('fusion_enabled'),value_type=bool),
            'use_sim_time':ParameterValue(LaunchConfiguration('use_sim_time'),value_type=bool)}])
    actions=[node]
    if fusion and LaunchConfiguration('start_camera_model').perform(context).lower()=='true':
        camera=Path(get_package_share_directory('autohar_segformer'))
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(str(camera/'launch/segformer.launch.py')),
            launch_arguments={'config':str(camera/'config/segformer.yaml'),
                'image_topic':'/camera/image_raw','image_reliability':'reliable','debayer':'false',
                'show_gui':'false','use_sim_time':LaunchConfiguration('use_sim_time'),
                'max_rate_hz':LaunchConfiguration('image_rate_hz')}.items()))
    if gui:
        fixed_frame,tf_args=display_frame_config(LaunchConfiguration('mount_config').perform(context),
                                               LaunchConfiguration('view_frame').perform(context))
        if tf_args is not None:
            actions.append(Node(package='tf2_ros',executable='static_transform_publisher',
                name='semantic_regions_display_tf',output='screen',arguments=tf_args,
                parameters=[{'use_sim_time':ParameterValue(LaunchConfiguration('use_sim_time'),value_type=bool)}]))
        viewer=Node(package='rviz2',executable='rviz2',name='semantic_regions_viewer',output='screen',
            arguments=['-d',str(share/'rviz'/{'semantic':'semantic.rviz','regions':'regions.rviz','work_area':'work_area.rviz','tracked_regions':'tracked_regions.rviz'}[mode]),'-f',fixed_frame],
            parameters=[{'use_sim_time':ParameterValue(LaunchConfiguration('use_sim_time'),value_type=bool)}])
        actions.extend([RegisterEventHandler(OnProcessExit(target_action=viewer,on_exit=closed)),viewer])
    return actions


def generate_launch_description():
    share=Path(get_package_share_directory('autohar_semantic_regions'))
    loc=Path(get_package_share_directory('pkg_harvester_localization'))/'config'
    preview=Path(get_package_share_directory('autohar_lidar_camera_preview'))/'config'
    defaults=dict(config=str(share/'config/regions.yaml'),work_area_config=str(share/'config/work_area_rules.yaml'),work_area_enabled='true',geometry_config=str(loc/'harvest_navigation.yaml'),
        projection_config=str(preview/'nominal_8mm_1624x1240.yaml'),mount_config=str(preview/'rigid_mount.yaml'),
        point_topic='/iv_points',input_reliability='reliable',max_rate_hz='1.0',image_rate_hz='1.0',
        fusion_enabled='false',start_camera_model='true',use_sim_time='false',show_gui='false',view='work_area',view_frame='mount')
    return LaunchDescription([DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()]+[OpaqueFunction(function=setup)])
