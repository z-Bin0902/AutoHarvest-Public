"""Exercise the real ROS launch pipe topology in an isolated pseudo-terminal.

No sudo password, sensor process, CAN socket or privileged command is used.
"""
import errno
import json
import os
from pathlib import Path
import pty
import select
import shutil
import signal
import sys
import time

import pytest
from pkg_harvester_walk_runtime.field_capture import start_supervisor, stop_child


def run_in_terminal(command, timeout=15.):
    pid, master = pty.fork()
    if pid == 0:
        os.execvp(command[0], command)
    text = bytearray()
    status = None
    try:
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            if select.select([master], [], [], .05)[0]:
                try:
                    text.extend(os.read(master, 65536))
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
            done, state = os.waitpid(pid, os.WNOHANG)
            if done:
                status = state
                break
        assert status is not None, text.decode(errors='replace')
        return os.waitstatus_to_exitcode(status), text.decode(errors='replace')
    finally:
        if status is None:
            os.killpg(pid, signal.SIGTERM)
            os.waitpid(pid, 0)
        os.close(master)


@pytest.mark.parametrize('detached', [True, False], ids=['old-detached-failure','fixed-inherits-terminal'])
def test_ros_launch_keeps_sudo_terminal_only_without_detaching(tmp_path, detached):
    ros2 = shutil.which('ros2')
    if not ros2:
        pytest.skip('ROS launch environment required')
    probe = tmp_path/'probe.py'
    result = tmp_path/'result.json'
    probe.write_text(
        'import json,os\n'
        'from pathlib import Path\n'
        'data=dict(sid=os.getsid(0),stdin_is_tty=os.isatty(0))\n'
        'try:\n'
        '    fd=os.open("/dev/tty",os.O_RDWR)\n'
        '    data.update(tty=True,device=os.fstat(fd).st_rdev)\n'
        '    os.close(fd)\n'
        'except OSError as exc:\n'
        '    data.update(tty=False,errno=exc.errno)\n'
        'Path('+repr(str(result))+').write_text(json.dumps(data))\n')
    recorder = tmp_path/'recorder.py'
    parent = tmp_path/'parent.json'
    recorder.write_text(
        'import json,os,subprocess,sys\n'
        'from pathlib import Path\n'
        'from pkg_harvester_walk_runtime.field_capture import start_supervisor\n'
        'fd=os.open("/dev/tty",os.O_RDWR)\n'
        'Path('+repr(str(parent))+').write_text(json.dumps(dict(sid=os.getsid(0),device=os.fstat(fd).st_rdev)))\n'
        'os.close(fd)\n'
        'command=[sys.executable,'+repr(str(probe))+']\n'
        + ('child=subprocess.Popen(command,env=os.environ.copy(),start_new_session=True)\n' if detached else
           'child=start_supervisor(command,os.environ.copy())\n')
        + 'sys.exit(child.wait(timeout=5))\n')
    launch = tmp_path/'terminal.launch.py'
    launch.write_text(
        'from launch import LaunchDescription\n'
        'from launch.actions import ExecuteProcess\n'
        'def generate_launch_description():\n'
        '    return LaunchDescription([ExecuteProcess(cmd='+repr([sys.executable,str(recorder)])+
        ',output="screen",emulate_tty=False)])\n')
    code, output = run_in_terminal([ros2, 'launch', str(launch)])
    (tmp_path/'launch_output.log').write_text(output)
    assert code == 0, output
    recorded = json.loads(result.read_text())
    original = json.loads(parent.read_text())
    assert not recorded['stdin_is_tty']  # Same pipe arrangement as walk_recording.
    if detached:
        assert recorded['tty'] is False
        assert recorded['errno'] == errno.ENXIO
        assert recorded['sid'] != original['sid']
    else:
        assert recorded['tty'] is True
        assert recorded['sid'] == original['sid']
        assert recorded['device'] == original['device']


def test_supervisor_still_stops_by_pid_and_drains(tmp_path):
    ready, stopped = tmp_path/'ready', tmp_path/'stopped'
    script = (
        'import signal,time\n'
        'from pathlib import Path\n'
        'done=False\n'
        'def stop(*_):\n'
        '    global done\n'
        '    done=True\n'
        'signal.signal(signal.SIGINT,stop)\n'
        'Path('+repr(str(ready))+').write_text("ready")\n'
        'while not done: time.sleep(.01)\n'
        'Path('+repr(str(stopped))+').write_text("drained")\n')
    child = start_supervisor([sys.executable,'-c',script],os.environ.copy())
    try:
        end=time.monotonic()+5
        while not ready.exists() and time.monotonic()<end:
            assert child.poll() is None
            time.sleep(.01)
        assert ready.exists()
        # A new session is unnecessary: cleanup signals the specific child PID.
        assert os.getsid(child.pid)==os.getsid(0)
        stop_child(child)
        assert child.returncode==0
        assert stopped.read_text()=='drained'
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
