"""One command for keyboard driving of the real tracks (special situations); --preview practises without CAN.

  ros2 run pkg_harvester_walk_runtime vehicle_teleop [--config C8_YAML] [--preview] [-- walk_teleop ros args]

1. Physical: J501 can0 as classic CAN at 250000 bit/s, the CAN capture setting (configure_board_can0: asks for the
   sudo password only while the interface is not configured), and a C8 config with calibration_confirmed: true
   (default data/c8/c8_calibrated.yaml in the workspace, or $AUTOHAR_C8_CONFIG).
2. Preview is local-only in ROS domain 193. Starts the requested C8 controller unless a matching one is already
   running (then teleop only attaches to it; walk_runtime hands over through /walk/manual_override).
3. Runs walk_teleop in this terminal (keys as in walk_teleop); on exit stops what this command started.
Logs of the started processes: log/vehicle_teleop/<time>/ in the workspace.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def workspace():
    from ament_index_python.packages import get_package_prefix
    ws = Path(get_package_prefix('pkg_harvester_walk_runtime')).parents[1]
    return ws if (ws / 'src').is_dir() else Path.cwd()


def calibrated(path):
    """(ok, message) for a C8 config that may drive the physical tracks."""
    import yaml
    path = Path(path)
    if not path.is_file():
        return False, ('no C8 config at %s: copy pkg_harvester_c8_control/config/c8.yaml there, enter the measured '
                       'forward/reverse speed maps and reverse_steering_sign, then set calibration_confirmed: true' % path)
    config = yaml.safe_load(path.read_text()) or {}
    if config.get('calibration_confirmed') is not True:
        return False, '%s has calibration_confirmed: %s; physical CAN refuses uncalibrated maps' % (
            path, config.get('calibration_confirmed'))
    if config.get('can_interface') != 'can0':
        return False, '%s: can_interface must be can0 (J501 native CAN0 to C8 CAN2)' % path
    return True, ''


def spawn(command, log):
    # own session: the C8 processes never read this terminal's keys and are stopped explicitly
    return subprocess.Popen(command, stdout=log.open('w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True)


def stop(process):
    for sig, wait in ((signal.SIGINT, 10.), (signal.SIGTERM, 5.), (signal.SIGKILL, 5.)):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            pass


# The keyboard preview uses only localhost in its own ROS domain. Never attach it to the vehicle domain.
from pkg_harvester_c8_control.description import KEYBOARD_PREVIEW_DOMAIN as PREVIEW_DOMAIN


def c8_mode(timeout, started=()):
    """Identify the actual backend from fresh hardware diagnostics and the CAN TX publisher."""
    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    rclpy.init()
    node = rclpy.create_node('vehicle_teleop_probe')
    reported = set()

    def observe(message):
        for status in message.status:
            if status.name != 'c8/control':
                continue
            values = {item.key:item.value for item in status.values}
            if values.get('dry_run') == 'true' and status.hardware_id == 'preview':
                reported.add('field-preview' if values.get('keyboard_trial')=='true' else 'preview')
            elif values.get('dry_run') == 'false' and status.hardware_id == 'can0':
                reported.add('field-keyboard' if values.get('keyboard_trial')=='true' else 'physical')
            else:
                reported.add('unknown')

    node.create_subscription(DiagnosticArray,'/diagnostics',observe,10)
    seen = False
    try:
        end = time.monotonic()+timeout
        while time.monotonic()<end:
            if any(p.poll() is not None for p in started):
                return 'incomplete'
            rclpy.spin_once(node,timeout_sec=.1)
            services = dict(node.get_service_names_and_types())
            field = '/c8/keyboard_enable' in services
            if field and '/c8/enable' in services:
                return 'ambiguous'
            service = field or '/c8/enable' in services
            name = 'c8_keyboard_controller' if field else 'c8_track_controller'
            subs = sum(info.node_name == name for info in
                       node.get_subscriptions_info_by_topic('/'+name+'/commands'))
            preview = node.count_publishers('/c8/can_tx_preview')
            physical = node.count_publishers('/c8/can_tx_observed')
            seen |= bool(service or subs or preview or physical or reported)
            if preview+physical>1 or len(reported)>1 or 'unknown' in reported:
                return 'ambiguous'
            if service and subs==1 and preview+physical==1:
                mode = ('field-preview' if field else 'preview') if preview else ('field-keyboard' if field else 'physical')
                if reported == {mode}:
                    return mode
        return 'incomplete' if seen else None
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main(argv=None):
    ws = workspace()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=os.environ.get('AUTOHAR_C8_CONFIG') or str(ws / 'data/c8/c8_calibrated.yaml'),
                    help='calibrated C8 config for the physical tracks')
    ap.add_argument('--field-keyboard', action='store_true', help='onsite keyboard with the approved CAN0 field profile')
    ap.add_argument('--preview', action='store_true',
                    help='no CAN: C8 preview with simulated C8 feedback, to practise the keys')
    ap.add_argument('teleop_args', nargs=argparse.REMAINDER, help='after --: passed to walk_teleop')
    a = ap.parse_args(argv)
    extra = a.teleop_args[1:] if a.teleop_args[:1] == ['--'] else a.teleop_args
    wanted = 'preview' if a.preview else 'physical'
    if a.field_keyboard:
        if a.preview or extra or not sys.stdin.isatty():
            print('Field keyboard requires an interactive terminal, without extra arguments.', file=sys.stderr)
            return 2
        a.config = str(ws/'data/c8/keyboard_field.yaml')
        import yaml
        path = Path(a.config)
        profile = (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}
        if profile.get('operator_approved_keyboard') is not True:
            print('No approved keyboard field profile.',file=sys.stderr)
            return 2
        wanted = 'field-keyboard'
        extra = ['--ros-args','-p','v_forward:=0.20','-p','v_reverse:=0.15',
                 '-p','field_keyboard:=true', '-p','fixed_field_request:='+
                 str(profile.get('keyboard_fixed_requests') is True).lower()]
    if a.preview:
        os.environ.update(ROS_DOMAIN_ID=PREVIEW_DOMAIN, ROS_LOCALHOST_ONLY='1')
        print('Keyboard preview on localhost, ROS_DOMAIN_ID='+PREVIEW_DOMAIN, flush=True)
    else:
        if os.environ.get('ROS_DOMAIN_ID') == PREVIEW_DOMAIN:
            print('This ROS domain is reserved for the keyboard preview.', file=sys.stderr)
            return 2
        ok, why = calibrated(a.config)
        if not ok and not a.field_keyboard:
            print('Refusing physical CAN: '+why, file=sys.stderr)
            return 2
    started = []
    log = ws / 'log/vehicle_teleop' / time.strftime('%Y%m%dT%H%M%S')
    try:
        existing = c8_mode(2.)
        if a.field_keyboard and existing is not None:
            print('Existing C8 session present; close it before taking field control.', file=sys.stderr)
            return 2
        if existing is not None and existing != wanted:
            print('Refusing %s teleop: detected %s C8 backend.' % (wanted,existing), file=sys.stderr)
            return 2
        if existing == wanted:
            print('Attaching to the verified %s C8 controller.' % wanted)
        else:
            log.mkdir(parents=True, exist_ok=True)
            if a.preview:
                print('Preview: C8 preview hardware (no CAN socket) with simulated C8 feedback.')
                started.append(spawn(['ros2', 'launch', 'pkg_harvester_c8_control', 'c8_control.launch.py',
                                      'dry_run:=true'], log / 'c8.log'))
                started.append(spawn(['ros2', 'run', 'pkg_harvester_walk_runtime', 'walk_plant', '--ros-args',
                                      '-p', 'model:=ideal_tracks', '-p', 'mission:=first_corner'], log / 'plant.log'))
            else:
                if subprocess.call(['ros2', 'run', 'pkg_can_transceiver_cpp', 'configure_board_can0']):
                    print('can0 could not be configured (classic CAN, 250000 bit/s); nothing was started.',
                          file=sys.stderr)
                    return 1
                if a.field_keyboard and subprocess.call(['ros2','run','pkg_harvester_c8_control',
                        'check_c8_feedback','can0','3','.5','--keyboard-admission']):
                    return 2
                print('Physical C8 on can0 with %s' % a.config, flush=True)
                started.append(spawn(['ros2', 'launch', 'pkg_harvester_c8_control', 'c8_control.launch.py',
                                      'dry_run:=false', 'keyboard_trial:='+str(a.field_keyboard).lower(), 'config:=%s' % a.config], log / 'c8.log'))
            print('Waiting for the C8 controller ... (log %s)' % log)
            if c8_mode(40., started) != wanted:
                print('C8 controller did not come up; see %s' % log, file=sys.stderr)
                return 1
            time.sleep(1.)   # spawner activates the controller right after configuring it
        if a.field_keyboard and profile.get('keyboard_fixed_requests') is True:
            # The active C8 plugin has validated that the two fixed endpoints are equal.
            extra.extend(['-p', f"fixed_request_value:={int(profile['forward_requests'][-1])}"])
        teleop = subprocess.Popen(['ros2', 'run', 'pkg_harvester_walk_runtime', 'walk_teleop'] + extra)
        while True:
            try:
                return teleop.wait()
            except KeyboardInterrupt:
                continue   # Ctrl-C reached walk_teleop too: let it stop, disable C8 and release first
    finally:
        for process in reversed(started):
            stop(process)
        if started:
            print('Stopped the C8 controller started by this command.')


if __name__ == '__main__':
    sys.exit(main())
