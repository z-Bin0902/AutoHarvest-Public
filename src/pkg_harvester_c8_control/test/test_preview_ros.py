"""Installed Humble integration smoke: real plugins/manager, synthetic C8, no CAN socket."""
import os
import signal
import subprocess
import time

import pytest

rclpy = pytest.importorskip('rclpy')
from pkg_can_transceiver_cpp.msg import CanFrame
from sensor_msgs.msg import JointState
from diagnostic_msgs.msg import DiagnosticArray
from std_srvs.srv import SetBool, Trigger


@pytest.mark.parametrize(('profile_mode', 'forward_request'), [
    ('normal', 200), ('limited_keyboard', 80), ('fixed_keyboard', 200), ('fixed_keyboard', 450),
    ('measured_autonomy', 450),
])
def test_controller_hardware_preview_chain(profile_mode, forward_request, tmp_path):
    trial = profile_mode in ('limited_keyboard', 'fixed_keyboard')
    fixed = profile_mode == 'fixed_keyboard'
    import yaml
    from pathlib import Path
    args=[]
    if trial:
        raw=yaml.safe_load((Path(__file__).resolve().parents[1]/'config/c8.yaml').read_text())
        raw.update(operator_approved_keyboard=True,calibration_confirmed=False,forward_speeds=[0.,.2],
                   forward_requests=[0.,80.],reverse_speeds=[0.,.15],reverse_requests=[0.,60.])
        if fixed:
            raw.update(keyboard_fixed_requests=True, forward_requests=[0., forward_request],
                       reverse_requests=[0., forward_request])
        profile=tmp_path/'field.yaml'
        profile.write_text(yaml.safe_dump(raw))
        args=['keyboard_trial:=true','config:='+str(profile)]
    elif profile_mode == 'measured_autonomy':
        from ament_index_python.packages import get_package_share_directory
        template = Path(get_package_share_directory('pkg_harvester_c8_control'))/'config/c8_autonomy.yaml'
        raw = yaml.safe_load(template.read_text())
        raw['operator_approved_measured_autonomy'] = True  # 450 = 0.5 m/s, capped at 0.6 m/s (540)
        profile = tmp_path/'autonomy.yaml'
        profile.write_text(yaml.safe_dump(raw))
        args = ['config:='+str(profile)]
    # Separate DDS domain, no sensor/navigation startup and dry_run explicitly forced.
    os.environ['ROS_DOMAIN_ID'] = '181' if trial else '182'
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    process = subprocess.Popen(
        ['ros2', 'launch', 'pkg_harvester_c8_control', 'c8_control.launch.py', 'dry_run:=true']+args,
        start_new_session=True)
    rclpy.init()
    node = rclpy.create_node('c8_preview_test')
    feedback = node.create_publisher(CanFrame, '/c8/can_rx_preview', 10)
    commands = node.create_publisher(JointState, '/c8_keyboard_controller/commands' if trial else '/c8_track_controller/commands', 1)
    frames = []
    mode = [1]
    hb = [0]
    reference = [0., 0.]
    publish_command = [True]
    publish_feedback = [True]
    drive_rpm = [0]
    remote_flags = [0]
    command_fresh = [False]
    latest_status = {}
    def diagnostics(msg):
        for status in msg.status:
            if status.name == 'c8/control':
                values = {v.key:v.value for v in status.values}
                command_fresh[0] = values.get('command_fresh') == 'true'
                level = int.from_bytes(status.level, 'little') if isinstance(status.level, bytes) else int(status.level)
                latest_status.update(values, level=level, message=status.message)
    node.create_subscription(DiagnosticArray,'/diagnostics',diagnostics,10)

    def receive(msg):
        frames.append((time.monotonic(), msg))
        if msg.id == 0x18FF0360:
            mode[0] = msg.data[4]
            if mode[0] == 0:
                remote_flags[0] = 0

    subscription = node.create_subscription(CanFrame, '/c8/can_tx_preview', receive, 10)

    def tick():
        hb[0] = (hb[0] + 1) % 256
        stamp = node.get_clock().now().to_msg()
        for identifier, data in [
            (0x18FF0064, [0, 0, 0, 0, 0, 63, 0x40 if mode[0] >= 2 else 0, 0]),
            (0x18FF0164, [0, hb[0], 0, 0, 0, remote_flags[0], 0, 0]),
            (0x18FF0364, [drive_rpm[0] & 255, drive_rpm[0] >> 8, 0, 0, 0, 0, 0, 1]),
        ]:
            msg = CanFrame()
            msg.header.stamp = stamp
            msg.id, msg.is_extended, msg.dlc, msg.data = identifier, True, 8, data
            if publish_feedback[0]:
                feedback.publish(msg)
        if publish_command[0]:
            msg = JointState()
            msg.header.stamp = stamp
            msg.name = ['left_track_joint', 'right_track_joint']
            msg.velocity = list(reference)
            commands.publish(msg)

    timer = node.create_timer(.05, tick)

    def spin(seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            assert process.poll() is None, 'preview launch exited'
            rclpy.spin_once(node, timeout_sec=.02)

    try:
        service = node.create_client(SetBool, '/c8/keyboard_enable' if trial else '/c8/enable')
        assert service.wait_for_service(timeout_sec=20)
        if trial:
            assert '/c8/enable' not in dict(node.get_service_names_and_types())
        elif profile_mode == 'measured_autonomy':
            assert '/c8/keyboard_enable' not in dict(node.get_service_names_and_types())
        deadline = time.monotonic()+20
        while not command_fresh[0] and time.monotonic() < deadline:
            spin(.1)
        assert command_fresh[0], 'controller did not activate and accept a fresh source command'
        spin(.3)
        idle = [msg for t, msg in frames if msg.id == 0x18FF0360]
        assert idle and all(msg.data[4] == 0 for msg in idle)  # chaofei_58: before enable C8 stays on its lever
        request = SetBool.Request()
        request.data = True
        future = service.call_async(request)
        spin(1)
        assert future.done() and future.result().success, future.result()
        reference[:] = [.416, .584]  # v=.5 m/s, omega=.1 rad/s, gauge=1.68.
        start = time.monotonic()
        spin(.8)
        sent = [msg for t, msg in frames if t >= start]
        request_bytes = forward_request.to_bytes(2, 'little')
        assert any(msg.id == 0x18FF0360 and bytes(msg.data[:4]) == request_bytes + bytes(2)
                   and msg.data[4] >= 2 and msg.data[5] == 63 for msg in sent)
        assert any(msg.id == 0x18FF0160 and msg.data[0] == 1 and msg.data[7] == 1 for msg in sent)
        assert all(msg.is_extended and msg.dlc == 8 for msg in sent)
        assert all(msg.data[6] == 0 and msg.data[7] == 0
                   for msg in sent if msg.id == 0x18FF0360)
        if profile_mode == 'measured_autonomy':
            reference[:] = [.9, .9]  # above the C8 limit: the request saturates at 0.6 m/s = 540
            spin(.45)
            recent = [m for t,m in frames if t >= time.monotonic()-.25 and m.id == 0x18FF0360]
            assert recent and all(bytes(m.data[:4]) == (540).to_bytes(2, 'little') + bytes(2) for m in recent)
            reference[:] = [.416, .584]
        if fixed:
            def expect_travel(ref, payload):
                reference[:] = [ref, ref]
                spin(.45)
                recent = [m for t,m in frames if t >= time.monotonic()-.25 and m.id == 0x18FF0360]
                assert recent and all(bytes(m.data[:4]) == payload for m in recent)
                assert all(m.data[4] >= 2 for m in recent)  # armed or held: C8 stays automatic
                assert len({m.data[4] for m in recent}) >= 2  # travel stays constant as the heartbeat changes

            zero = bytes(4)
            expect_travel(.02, request_bytes + bytes(2))
            expect_travel(.2, request_bytes + bytes(2))
            expect_travel(.005, zero)  # inside deadband
            expect_travel(-.02, zero)  # direct reversal disarms, C8 held at zero
            expect_travel(0., zero)
            future = service.call_async(request)
            spin(.5)
            assert future.done() and future.result().success
            expect_travel(-.02, bytes(2) + request_bytes)
            expect_travel(-.15, bytes(2) + request_bytes)
        # Stop refreshing the source; hardware write() and synthetic feedback continue.
        publish_command[0] = False
        spin(.5)
        recent = [msg for t, msg in frames if t >= time.monotonic() - .15]
        walk = [msg for msg in recent if msg.id == 0x18FF0360]
        assert walk and all(list(msg.data[:4]) == [0, 0, 0, 0] and msg.data[4] >= 2 for msg in walk)
        publish_command[0] = True
        spin(.3)
        latest = [msg for t, msg in frames if t >= time.monotonic() - .15 and msg.id == 0x18FF0360]
        assert latest and all(list(msg.data[:4]) == [0, 0, 0, 0] for msg in latest)  # No implicit re-arm.
        # Explicit release must wait for fresh standstill, then emit manual frames
        # without resuming a still-published nonzero command.
        release = node.create_client(Trigger, '/c8/keyboard_release' if trial else '/c8/release')
        assert release.wait_for_service(timeout_sec=3)
        drive_rpm[0] = 5
        spin(.2)
        future = release.call_async(Trigger.Request())
        spin(.2)
        assert future.done() and not future.result().success
        assert mode[0] >= 2
        drive_rpm[0] = 0
        publish_feedback[0] = False
        spin(.6)
        future = release.call_async(Trigger.Request())
        spin(.2)
        assert future.done() and not future.result().success
        assert mode[0] >= 2
        publish_feedback[0] = True
        spin(.3)
        release_started = time.monotonic()
        future = release.call_async(Trigger.Request())
        spin(.4)
        assert future.done() and future.result().success, future.result()
        recent = [m for t,m in frames if t >= release_started]
        released = [m for m in recent if m.id == 0x18FF0360]
        assert released and all(bytes(m.data[:4]) == bytes(4) and m.data[4] == 0 and m.data[5] == 63
                                for m in released)
        steering = [m for m in recent if m.id == 0x18FF0160]
        assert steering and all(bytes(m.data) == bytes(8) for m in steering)
        count = len(frames)
        spin(.3)
        assert len(frames) == count, 'confirmed manual idle must be receive-only'
        publish_feedback[0] = False
        spin(.7)
        assert len(frames) == count, 'a feedback gap must not wake the idle transmitter'
        publish_feedback[0] = True
        spin(.3)
        if profile_mode == 'normal':
            reference[:] = [0., 0.]
            remote_flags[0] = 0x84
            spin(.2)
            latch_start = time.monotonic()
            future = service.call_async(request)
            spin(.4)
            assert future.done() and not future.result().success
            assert future.result().message == 'c8_stop_latch_released_to_manual_enable_again'
            assert any(t >= latch_start and m.id == 0x18FF0360 and m.data[4] == 0
                       for t,m in frames)
            assert remote_flags[0] == 0
            # Exercise the actual hardware plugin's error handler on the existing preview
            # bus. This never opens CAN0 or creates a physical command publisher.
            reference[:] = [0., 0.]
            spin(.3)
            future = service.call_async(request)
            spin(.4)
            assert future.done() and future.result().success
            reference[:] = [.416, .584]
            spin(.3)

            def inject_error(mask, data):
                msg = CanFrame()
                msg.header.stamp = node.get_clock().now().to_msg()
                msg.id, msg.is_error, msg.dlc, msg.data = mask, True, 8, data
                feedback.publish(msg)
                spin(.25)

            # Recorded BIT1 error is observable; TX-passive disarms and still sends
            # only zero-motion hold frames. Queue success does not clear the latch.
            inject_error(0x88, [0, 0, 0x10, 0, 0, 0, 0, 0])
            assert latest_status['can_error_frames'] == '1'
            inject_error(0x04, [0, 0x20, 0, 0, 0, 0, 128, 92])
            assert latest_status['can_fault'] == 'CAN_error_passive'
            assert latest_status['armed'] == 'false' and latest_status['level'] == 2
            recent = [m for t, m in frames if t >= time.monotonic()-.12 and m.id == 0x18FF0360]
            assert recent and all(bytes(m.data[:4]) == bytes(4) and m.data[4] >= 2 for m in recent)
            reference[:] = [0., 0.]
            spin(.25)
            future = service.call_async(request)
            spin(.25)
            assert future.done() and not future.result().success
            assert future.result().message == 'CAN_error_passive'

            inject_error(0x40, [0]*8)
            assert latest_status['can_fault'] == 'CAN_bus_off'
            assert latest_status['can_tx_blocked'] == 'true'
            assert latest_status['can_bus_off_events'] == '1'
            count = len(frames)
            inject_error(0x100, [0]*8)  # restart notification must never resume writes
            inject_error(0x04, [0, 0x40, 0, 0, 0, 0, 0, 0])
            future = service.call_async(request)
            spin(.25)
            assert future.done() and not future.result().success
            assert future.result().message == 'CAN_bus_off'
            future = release.call_async(Trigger.Request())
            spin(.25)
            assert future.done() and not future.result().success
            assert len(frames) == count, 'a bus-off/restart latch must suppress every subsequent TX'
            assert latest_status['tx_pair_enqueued'] == 'false'
            assert latest_status['tx_semantics'] == 'preview_only'
            reset = node.create_client(Trigger, '/c8/reset_can_fault')
            assert reset.wait_for_service(timeout_sec=3)
            # Fresh traffic alone does not transmit or rearm. Reject moving /
            # nonzero / stale inputs even for an explicit reset.
            spin(1.2)
            assert len(frames) == count
            drive_rpm[0] = 5
            spin(.2)
            future = reset.call_async(Trigger.Request())
            spin(.2)
            assert future.done() and not future.result().success
            drive_rpm[0] = 0
            reference[:] = [.416, .584]
            spin(.2)
            future = reset.call_async(Trigger.Request())
            spin(.2)
            assert future.done() and not future.result().success
            reference[:] = [0., 0.]
            publish_feedback[0] = False
            spin(.6)
            future = reset.call_async(Trigger.Request())
            spin(.2)
            assert future.done() and not future.result().success
            publish_feedback[0] = True
            spin(.4)
            reset_started = time.monotonic()
            future = reset.call_async(Trigger.Request())
            spin(.4)
            assert future.done() and future.result().success, future.result()
            assert latest_status['armed'] == 'false'
            recovered = [m for t,m in frames if t >= reset_started and m.id == 0x18FF0360]
            assert recovered and all(bytes(m.data[:4]) == bytes(4) and m.data[4] == 0 for m in recovered)
            reference[:] = [.416, .584]
            count = len(frames)
            spin(.3)
            assert len(frames) == count, 'old/nonzero requests must not resume after reset'
            reference[:] = [0., 0.]
            spin(.3)
            future = service.call_async(request)
            spin(.4)
            assert future.done() and future.result().success, future.result()
            reference[:] = [.416, .584]
            spin(.3)
            assert latest_status['armed'] == 'true'
            assert any(m.id == 0x18FF0360 and bytes(m.data[:4]) != bytes(4)
                       for t,m in frames if t >= time.monotonic()-.15)
        # chaofei_58 reserves 01 and latches a stop on it once automatic: never sent.
        assert all(msg.data[4] != 1 for t, msg in frames if msg.id == 0x18FF0360)
    finally:
        node.destroy_timer(timer)
        node.destroy_subscription(subscription)
        node.destroy_node()
        rclpy.shutdown()
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)
