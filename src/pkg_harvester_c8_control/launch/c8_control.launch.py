"""Opt-in tracked C8 control. Default preview opens no physical CAN socket."""
import os
import subprocess
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from pkg_harvester_c8_control.description import build_description, KEYBOARD_PREVIEW_DOMAIN


def prepare_can0():
    """Physical output on J501 CAN0: up as classic CAN at 250000 bit/s, the CAN capture setting (left unchanged
    when already so). A launch has no terminal for a sudo password, so this needs it configured or sudo -n."""
    tool = Path(get_package_prefix('pkg_can_transceiver_cpp')) / 'lib/pkg_can_transceiver_cpp/configure_board_can0'
    result = subprocess.run([str(tool), '--non-interactive', '--diagnostics'], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('C8 physical output needs can0 as classic CAN at 250000 bit/s: %s\n'
                           'Configure it once in a terminal: ros2 run pkg_can_transceiver_cpp configure_board_can0 '
                           '(asks for the sudo password), or install the boot unit scripts/system/autohar-can0.service'
                           % (result.stderr.strip() or result.stdout.strip()))


def setup(context):
    config = yaml.safe_load(Path(LaunchConfiguration('config').perform(context)).read_text())
    dry_run = LaunchConfiguration('dry_run').perform(context) == 'true'
    if (not dry_run and LaunchConfiguration('feedback_only').perform(context) != 'true'
            and int(os.environ.get('ROS_DOMAIN_ID', '0')) == int(KEYBOARD_PREVIEW_DOMAIN)):
        raise RuntimeError('Physical C8 control is unavailable in the keyboard preview domain.')
    if not dry_run and config.get('can_interface') == 'can0':
        prepare_can0()
    if LaunchConfiguration('feedback_only').perform(context) == 'true':
        if dry_run:
            raise ValueError('Feedback inspection requires a real CAN interface (dry_run:=false)')
        checker = Path(get_package_prefix('pkg_harvester_c8_control')) / 'lib/pkg_harvester_c8_control/check_c8_feedback'
        # A finite check: propagate missing/stale feedback as a launch failure. No hardware plugin or command source.
        subprocess.run([str(checker), config['can_interface'], str(config.get('feedback_check_seconds', 5.0)),
                        str(config['feedback_timeout'])], check=True)
        return []
    trial = LaunchConfiguration('keyboard_trial').perform(context) == 'true'
    description = build_description(
        get_package_share_directory('pkg_harvester_description'), config, dry_run, keyboard_trial=trial)
    controllers = str(Path(get_package_share_directory('pkg_harvester_c8_control')) /
                      ('config/keyboard_controllers.yaml' if trial else 'config/controllers.yaml'))
    return [
        Node(package='controller_manager', executable='ros2_control_node', output='screen',
             parameters=[controllers, {'robot_description': ParameterValue(description, value_type=str),
                                       'use_sim_time': False}]),
        Node(package='controller_manager', executable='spawner', output='screen',
             arguments=['c8_keyboard_controller' if trial else 'c8_track_controller', '--controller-manager', '/controller_manager',
                        '--controller-manager-timeout', '30', '--param-file', controllers]),
    ]


def generate_launch_description():
    share = get_package_share_directory('pkg_harvester_c8_control')
    return LaunchDescription([
        DeclareLaunchArgument('dry_run', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('keyboard_trial', default_value='false', choices=['true','false']),
        DeclareLaunchArgument('feedback_only', default_value='false', choices=['true','false']),
        DeclareLaunchArgument('config', default_value=str(Path(share) / 'config/c8.yaml')),
        OpaqueFunction(function=setup),
    ])
