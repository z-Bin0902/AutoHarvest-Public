import json
import os
from pathlib import Path
import subprocess

import pytest
import yaml


SCRIPT = Path(__file__).with_name('sync_capture.sh')
CAPTURE_ENV = SCRIPT.with_name('capture.env')
ROSBAG_QOS = SCRIPT.with_name('rosbag_qos.yaml')
WORKSPACE = SCRIPT.parents[2]
GUARD_SCRIPT = (
    WORKSPACE / 'src' / 'autohar_capture_guard' /
    'autohar_capture_guard' / 'capture_guard.py')
PTP_SETUP_SCRIPT = WORKSPACE / 'scripts' / 'time_sync' / 'setup_ptp_master.sh'
CAPTURE_LAUNCH = (
    WORKSPACE / 'src' / 'autohar_data_capture' / 'launch' /
    'capture.launch.py')


def _normalize_capture_root(value):
    command = 'source "$1"; normalize_capture_root "$2"'
    return subprocess.run(
        ['/bin/bash', '-c', command, 'capture-root-test',
         str(SCRIPT), str(value)],
        check=False,
        capture_output=True,
        text=True,
    )


def _guard_health_ready(tmp_path, status):
    health_file = tmp_path / 'health.json'
    health_file.write_text(json.dumps(status), encoding='utf-8')
    command = (
        'source "$1"; HEALTH_FILE="$2"; '
        'RUNTIME_COMMAND_TIMEOUT_S=2; guard_health_ready')
    return subprocess.run(
        ['/bin/bash', '-c', command, 'guard-health-test',
         str(SCRIPT), str(health_file)],
        check=False,
        capture_output=True,
        text=True,
    )


def _ptp_packet_roles_healthy(tmp_path, packets):
    capture = tmp_path / 'ptp.log'
    capture.write_text(packets, encoding='utf-8')
    command = 'source "$1"; ptp_packet_roles_healthy "$2" "$3" "$4"'
    return subprocess.run(
        ['/bin/bash', '-c', command, 'ptp-role-test', str(SCRIPT),
         str(capture), '172.168.1.10', '172.168.1.100'],
        check=False,
        capture_output=True,
        text=True,
    )


def _gpsd_owner_scenario(tmp_path, initial_gpsd, initial_owner,
                         recovered_gpsd='', recovered_owner='',
                         restart_rc=0):
    state_file = tmp_path / 'gpsd-restarted'
    restart_log = tmp_path / 'restart.log'
    environment = os.environ.copy()
    environment.update({
        'TEST_STATE_FILE': str(state_file),
        'TEST_RESTART_LOG': str(restart_log),
        'TEST_INITIAL_GPSD': initial_gpsd,
        'TEST_INITIAL_OWNER': initial_owner,
        'TEST_RECOVERED_GPSD': recovered_gpsd,
        'TEST_RECOVERED_OWNER': recovered_owner,
        'TEST_RESTART_RC': str(restart_rc),
    })
    command = r'''
source "$1"
pgrep() {
    if [[ -e "$TEST_STATE_FILE" ]]; then
        printf '%s\n' "$TEST_RECOVERED_GPSD"
    else
        printf '%s\n' "$TEST_INITIAL_GPSD"
    fi
}
sudo() {
    [[ "$1" == -n ]] && shift
    case "$1" in
        fuser)
            [[ "${2:-}" != -- ]] || return 64
            if [[ -e "$TEST_STATE_FILE" ]]; then
                printf '%s\n' "$TEST_RECOVERED_OWNER"
            else
                printf '%s\n' "$TEST_INITIAL_OWNER"
            fi
            ;;
        systemctl)
            printf '%s\n' "$*" >>"$TEST_RESTART_LOG"
            [[ "$TEST_RESTART_RC" == 0 ]] || return "$TEST_RESTART_RC"
            : >"$TEST_STATE_FILE"
            ;;
        *) return 99 ;;
    esac
}
sleep() { :; }
ensure_gpsd_owns_current_device /dev/ttyUSB2
'''
    result = subprocess.run(
        ['/bin/bash', '-c', command, 'gpsd-owner-test', str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    restarts = (restart_log.read_text(encoding='utf-8').splitlines()
                if restart_log.exists() else [])
    return result, restarts


def test_gpsd_current_owner_passes_without_restart(tmp_path):
    result, restarts = _gpsd_owner_scenario(tmp_path, '101', '101')
    assert result.returncode == 0, result.stderr
    assert restarts == []


def test_gpsd_empty_owner_restarts_once_and_recovers(tmp_path):
    result, restarts = _gpsd_owner_scenario(
        tmp_path, '101', '', '202', '202')
    assert result.returncode == 0, result.stderr
    assert restarts == ['systemctl restart gpsd.service']
    assert 'gpsd rebound to current GNSS COM2 target' in result.stdout


def test_gpsd_foreign_owner_fails_without_restart(tmp_path):
    result, restarts = _gpsd_owner_scenario(tmp_path, '101', '999')
    assert result.returncode != 0
    assert restarts == []
    assert 'owned by unexpected PID(s): 999' in result.stderr


def test_gpsd_restart_is_attempted_only_once_if_owner_stays_empty(tmp_path):
    result, restarts = _gpsd_owner_scenario(
        tmp_path, '101', '', '202', '')
    assert result.returncode != 0
    assert restarts == ['systemctl restart gpsd.service']
    assert 'gpsd restart did not bind' in result.stderr


def test_ptp_setup_pins_jetson_as_grandmaster():
    source = PTP_SETUP_SCRIPT.read_text(encoding='utf-8')
    assert 'priority1 10' in source
    assert '[$IFACE]' in source
    assert 'masterOnly 1' in source
    config = source.split(
        'cat << EEOF | sudo tee /etc/linuxptp/ptp4l.conf >/dev/null\n',
        1)[1].split('\nEEOF', 1)[0]
    for line in config.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            assert '#' not in stripped, line


def test_ptp_packet_role_gate_accepts_only_jetson_as_grandmaster(tmp_path):
    jetson_sync = (
        'IP 172.168.1.100.319 > 224.0.1.129.319: PTPv2, '
        'msg type : sync msg\n')
    lidar_delay_req = (
        'IP 172.168.1.10.319 > 224.0.1.129.319: PTPv2, '
        'msg type : delay req msg\n')
    lidar_sync = jetson_sync.replace('172.168.1.100', '172.168.1.10')
    jetson_delay_req = lidar_delay_req.replace(
        '172.168.1.10', '172.168.1.100')

    assert _ptp_packet_roles_healthy(
        tmp_path, jetson_sync + lidar_delay_req).returncode == 0
    assert _ptp_packet_roles_healthy(
        tmp_path, lidar_sync + jetson_delay_req).returncode != 0
    assert _ptp_packet_roles_healthy(
        tmp_path, jetson_sync + lidar_delay_req + lidar_sync).returncode != 0


def _runtime_host_interference(tmp_path, baseline, current, journal='',
                               process_rc=0, journal_rc=0,
                               entrypoint='runtime', repeat=1):
    log_file = tmp_path / 'host_interference.log'
    environment = os.environ.copy()
    environment.update({
        'TEST_HOST_BASELINE': baseline,
        'TEST_HOST_CURRENT': current,
        'TEST_HOST_JOURNAL': journal,
        'TEST_HOST_PROCESS_RC': str(process_rc),
        'TEST_HOST_JOURNAL_RC': str(journal_rc),
        'TEST_HOST_ENTRYPOINT': entrypoint,
        'TEST_HOST_REPEAT': str(repeat),
    })
    command = r'''
source "$1"
HOST_INTERFERENCE_LOG_FILE="$2"
HOST_PROCESS_BASELINE_KEYS="$TEST_HOST_BASELINE"
HOST_JOURNAL_CURSOR=baseline
HOST_INTERFERENCE_MONITOR_READY=1
FAULT_FILE="$3"
list_host_interference_processes() {
    [[ "$TEST_HOST_PROCESS_RC" == 0 ]] || return "$TEST_HOST_PROCESS_RC"
    printf '%s' "$TEST_HOST_CURRENT"
}
read_host_journal_delta() {
    [[ "$TEST_HOST_JOURNAL_RC" == 0 ]] || return "$TEST_HOST_JOURNAL_RC"
    HOST_JOURNAL_DELTA_OUTPUT="$TEST_HOST_JOURNAL"
    HOST_JOURNAL_CURSOR=next
}
if [[ "$TEST_HOST_ENTRYPOINT" == startup ]]; then
    startup_checkpoint
else
    for ((index = 0; index < TEST_HOST_REPEAT; index++)); do
        runtime_host_interference_healthy
    done
fi
'''
    result = subprocess.run(
        ['/bin/bash', '-c', command, 'host-interference-test',
         str(SCRIPT), str(log_file), str(tmp_path / 'guard.fault')],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    evidence = log_file.read_text(encoding='utf-8') if log_file.exists() else ''
    return result, evidence


def test_host_interference_initialization_probe_failure_is_warning_only(
        tmp_path):
    log_file = tmp_path / 'host_interference.log'
    command = r'''
source "$1"
HOST_INTERFERENCE_LOG_FILE="$2"
list_host_interference_processes() { return 1; }
timeout() { shift; "$@"; }
journalctl() { return 1; }
initialize_host_interference_monitor
printf 'monitor_ready=%s\n' "$HOST_INTERFERENCE_MONITOR_READY"
'''
    result = subprocess.run(
        ['/bin/bash', '-c', command, 'host-monitor-init-test',
         str(SCRIPT), str(log_file)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert 'monitor_ready=0' in result.stdout
    evidence = log_file.read_text(encoding='utf-8')
    assert '[WARN] monitor_initialization_warning:' in evidence
    assert '[FAIL]' not in evidence


def _assert_capture_mount(tmp_path, mount_target, capture_device,
                          system_device):
    fake_bin = tmp_path / 'bin'
    fake_bin.mkdir()
    fake_findmnt = fake_bin / 'findmnt'
    fake_findmnt.write_text(
        '#!/bin/sh\n'
        'target_path=\n'
        'output=\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  case "$1" in\n'
        '    -T) shift; target_path=$1 ;;\n'
        '    -o) shift; output=$1 ;;\n'
        '  esac\n'
        '  shift\n'
        'done\n'
        'case "$output" in\n'
        '  TARGET) printf "%s\\n" "$FAKE_MOUNT_TARGET" ;;\n'
        '  MAJ:MIN)\n'
        '    if [ "$target_path" = / ]; then\n'
        '      printf "%s\\n" "$FAKE_SYSTEM_DEVICE"\n'
        '    else\n'
        '      printf "%s\\n" "$FAKE_CAPTURE_DEVICE"\n'
        '    fi ;;\n'
        '  *) exit 2 ;;\n'
        'esac\n')
    fake_findmnt.chmod(0o755)
    environment = os.environ.copy()
    environment.update({
        'PATH': str(fake_bin) + os.pathsep + environment['PATH'],
        'FAKE_MOUNT_TARGET': mount_target,
        'FAKE_CAPTURE_DEVICE': capture_device,
        'FAKE_SYSTEM_DEVICE': system_device,
    })
    command = 'source "$1"; assert_capture_mount /mnt/disk/captures'
    return subprocess.run(
        ['/bin/bash', '-c', command, 'capture-mount-test', str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


def _resolve_capture_root(primary, fallback, override=None,
                          mount_target='/', capture_device='259:1',
                          system_device='259:1'):
    environment = os.environ.copy()
    fake_bin = Path(fallback).parent / 'fake-bin'
    fake_bin.mkdir(exist_ok=True)
    fake_findmnt = fake_bin / 'findmnt'
    fake_findmnt.write_text(
        '#!/bin/sh\n'
        'target_path=\noutput=\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  case "$1" in\n'
        '    -T) shift; target_path=$1 ;;\n'
        '    -o) shift; output=$1 ;;\n'
        '  esac\n'
        '  shift\n'
        'done\n'
        'case "$output" in\n'
        '  TARGET) printf "%s\\n" "$FAKE_MOUNT_TARGET" ;;\n'
        '  MAJ:MIN)\n'
        '    if [ "$target_path" = / ]; then\n'
        '      printf "%s\\n" "$FAKE_SYSTEM_DEVICE"\n'
        '    else\n'
        '      printf "%s\\n" "$FAKE_CAPTURE_DEVICE"\n'
        '    fi ;;\n'
        '  *) exit 2 ;;\n'
        'esac\n')
    fake_findmnt.chmod(0o755)
    environment.update({
        'PATH': str(fake_bin) + os.pathsep + environment['PATH'],
        'FAKE_MOUNT_TARGET': mount_target,
        'FAKE_CAPTURE_DEVICE': capture_device,
        'FAKE_SYSTEM_DEVICE': system_device,
    })
    command = (
        'source "$1"; '
        'CAPTURE_PRIMARY_ROOT="$2"; CAPTURE_FALLBACK_ROOT="$3"; '
        'CAPTURE_ROOT="$CAPTURE_PRIMARY_ROOT"; '
        'resolve_capture_root "$4" "$5"; '
        'printf "ROOT=%s\\nSOURCE=%s\\nREASON=%s\\n" '
        '"$CAPTURE_ROOT" "$CAPTURE_ROOT_SOURCE" '
        '"$CAPTURE_ROOT_FALLBACK_REASON"')
    override_set = '1' if override is not None else '0'
    candidate = str(override if override is not None else primary)
    return subprocess.run(
        ['/bin/bash', '-c', command, 'capture-root-resolve-test',
         str(SCRIPT), str(primary), str(fallback), override_set, candidate],
        check=False, capture_output=True, text=True, env=environment)


def _configure_camera_network(tmp_path, effective_mtu='7966',
                              fail_mtu=False):
    mtu_file = tmp_path / 'mtu'
    mtu_file.write_text('1466\n')
    command_log = tmp_path / 'commands.log'
    environment = os.environ.copy()
    environment.update({
        'FAKE_MTU_FILE': str(mtu_file),
        'FAKE_COMMAND_LOG': str(command_log),
        'FAKE_EFFECTIVE_MTU': str(effective_mtu),
        'FAKE_FAIL_MTU': '1' if fail_mtu else '0',
    })
    command = r'''
source "$1"
CAMERA_INTERFACE=eth1
CAMERA_LINK_MTU=8000
CAMERA_MIN_LINK_MTU=7000
CAMERA_HOST_IPV4=169.254.1.1
CAMERA_HOST_PREFIX=16
CAMERA_NETWORK_CIDR=169.254.0.0/16
camera_link_current_mtu() { cat "$FAKE_MTU_FILE"; }
wait_for_camera_link_lower_up() { return 0; }
sudo() {
    printf '%s\n' "$*" >>"$FAKE_COMMAND_LOG"
    if [[ "$*" == '-n ip link set dev eth1 mtu 8000' ]]; then
        [[ "$FAKE_FAIL_MTU" == 0 ]] || return 1
        printf '%s\n' "$FAKE_EFFECTIVE_MTU" >"$FAKE_MTU_FILE"
    fi
    return 0
}
configure_camera_network
'''
    result = subprocess.run(
        ['/bin/bash', '-c', command, 'camera-network-test', str(SCRIPT)],
        check=False, capture_output=True, text=True, env=environment)
    commands = command_log.read_text().splitlines()
    return result, commands


@pytest.mark.parametrize('value', [
    '', 'relative/path', '/', '/etc/captures',
])
def test_shell_rejects_empty_relative_or_system_capture_root(value):
    result = _normalize_capture_root(value)
    assert result.returncode != 0
    assert 'capture root' in result.stderr.lower()


@pytest.mark.parametrize('value', [
    WORKSPACE / 'src',
    WORKSPACE / 'src' / 'captures',
])
def test_shell_rejects_workspace_code_tree(value):
    result = _normalize_capture_root(value)
    assert result.returncode != 0
    assert 'workspace' in result.stderr.lower()


def test_shell_rejects_symlink_into_workspace_code_tree(tmp_path):
    alias = tmp_path / 'source-alias'
    alias.symlink_to(WORKSPACE / 'src', target_is_directory=True)
    result = _normalize_capture_root(alias / 'captures')
    assert result.returncode != 0
    assert 'workspace' in result.stderr.lower()


def test_shell_rejects_symlink_to_other_directory(tmp_path):
    target = tmp_path / 'target'
    target.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(target, target_is_directory=True)
    result = _normalize_capture_root(alias)
    assert result.returncode != 0
    assert 'symbolic links' in result.stderr.lower()


def test_shell_accepts_workspace_data_and_path_with_spaces(tmp_path):
    spaced_root = tmp_path / 'capture disk'
    spaced_root.mkdir()
    for value in (
            WORKSPACE / 'data' / 'sync_capture',
            spaced_root):
        result = _normalize_capture_root(value)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == str(value.resolve())


def test_shell_rejects_existing_regular_file(tmp_path):
    target = tmp_path / 'not-a-directory'
    target.write_text('not a capture root\n')
    result = _normalize_capture_root(target)
    assert result.returncode != 0
    assert 'already exist as a directory' in result.stderr


def test_shell_rejects_missing_directory(tmp_path):
    result = _normalize_capture_root(tmp_path / 'not-mounted')
    assert result.returncode != 0
    assert 'already exist as a directory' in result.stderr


@pytest.mark.parametrize('mount_target, capture_device', [
    ('/', '259:1'),
    ('/mnt/disk', '259:1'),
])
def test_external_capture_root_rejects_system_disk(
        tmp_path, mount_target, capture_device):
    result = _assert_capture_mount(
        tmp_path, mount_target, capture_device, '259:1')
    assert result.returncode != 0
    assert 'root filesystem' in result.stderr


def test_external_capture_root_accepts_distinct_mounted_device(tmp_path):
    result = _assert_capture_mount(
        tmp_path, '/mnt/disk', '8:17', '259:1')
    assert result.returncode == 0, result.stderr


def test_canonical_config_uses_primary_and_workspace_fallback():
    source = CAPTURE_ENV.read_text()
    assert ('CAPTURE_PRIMARY_ROOT="/media/router/Store/Lidar_Camera_Data"'
            in source)
    assert 'CAPTURE_FALLBACK_ROOT="${AUTOHAR_WS}/data/sync_capture"' in source
    assert 'CAPTURE_ROOT="${CAPTURE_PRIMARY_ROOT}"' in source


def test_canonical_aravis_socket_buffer_contract_is_explicit():
    source = CAPTURE_ENV.read_text()
    assert 'CAMERA_ARAVIS_SOCKET_BUFFER_BYTES="8388608"' in source
    supervisor = SCRIPT.read_text()
    assert 'check_camera_receive_buffer_capacity' in supervisor
    assert 'net.core.rmem_max=${rmem_max} is below' in supervisor
    assert 'socket_buffer_bytes:=${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}' in supervisor


def test_camera_jumbo_packet_and_mac_fifo_contract_is_explicit():
    source = CAPTURE_ENV.read_text()
    assert 'CAMERA_LINK_MTU="8000"' in source
    assert 'CAMERA_MIN_LINK_MTU="7000"' in source
    assert 'CAMERA_PACKET_SIZE="0"' in source
    assert 'CAMERA_MIN_PACKET_SIZE="7000"' in source
    supervisor = SCRIPT.read_text()
    down = supervisor.index('ip link set dev "${CAMERA_INTERFACE}" down')
    mtu = supervisor.index('mtu "${CAMERA_LINK_MTU}"', down)
    up = supervisor.index('ip link set dev "${CAMERA_INTERFACE}" up', mtu)
    assert down < mtu < up
    assert ('number_at_least "${actual_mtu}" '
            '"${CAMERA_MIN_LINK_MTU}"' in supervisor)
    assert 'check_camera_packet_transport_contract' in supervisor
    assert 'runtime_camera_receive_path_healthy' in supervisor
    assert 'mmc_rx_fifo_overflow' in supervisor
    assert 'packet_size:=${CAMERA_PACKET_SIZE}' in supervisor
    assert 'minimum_packet_size:=${CAMERA_MIN_PACKET_SIZE}' in supervisor


def test_nvethernet_mtu_change_stops_link_and_accepts_macsec_effective_mtu(
        tmp_path):
    result, commands = _configure_camera_network(tmp_path)
    assert result.returncode == 0, result.stderr
    assert commands == [
        '-n ip link set dev eth1 down',
        '-n ip link set dev eth1 mtu 8000',
        '-n ip link set dev eth1 up',
        '-n ip addr replace 169.254.1.1/16 dev eth1',
        ('-n ip route replace 169.254.0.0/16 dev eth1 '
         'src 169.254.1.1 metric 20'),
    ]
    assert 'effective_mtu=7966' in result.stdout


def test_nvethernet_effective_mtu_below_packet_minimum_fails_closed(tmp_path):
    result, commands = _configure_camera_network(
        tmp_path, effective_mtu='6999')
    assert result.returncode != 0
    assert 'effective MTU=6999; minimum 7000' in result.stderr
    assert not any('addr replace' in command for command in commands)


def test_nvethernet_mtu_failure_restores_link_before_abort(tmp_path):
    result, commands = _configure_camera_network(tmp_path, fail_mtu=True)
    assert result.returncode != 0
    assert commands == [
        '-n ip link set dev eth1 down',
        '-n ip link set dev eth1 mtu 8000',
        '-n ip link set dev eth1 up',
    ]
    assert 'cannot request eth1 MTU 8000' in result.stderr


def test_canonical_phc_p95_adjustment_preserves_other_hard_limits():
    source = CAPTURE_ENV.read_text()
    assert 'PHC_FAIL_P95_NS="2500000"' in source
    assert 'PHC_FAIL_MAX_NS="5000000"' in source
    assert 'PHC_CONSECUTIVE_LIMIT_NS="2000000"' in source
    assert 'PHC_FAIL_CONSECUTIVE_COUNT="3"' in source


def test_default_missing_primary_uses_workspace_fallback(tmp_path):
    fallback = tmp_path / 'fallback'
    fallback.mkdir()
    result = _resolve_capture_root(tmp_path / 'missing-primary', fallback)
    assert result.returncode == 0, result.stderr
    assert 'ROOT=%s' % fallback.resolve() in result.stdout
    assert 'SOURCE=workspace_fallback' in result.stdout
    assert 'REASON=primary_missing' in result.stdout


def test_default_unmounted_primary_uses_workspace_fallback(tmp_path):
    primary = tmp_path / 'primary'
    fallback = tmp_path / 'fallback'
    primary.mkdir()
    fallback.mkdir()
    result = _resolve_capture_root(primary, fallback)
    assert result.returncode == 0, result.stderr
    assert 'ROOT=%s' % fallback.resolve() in result.stdout
    assert 'REASON=primary_unmounted' in result.stdout


def test_default_distinct_primary_stays_primary(tmp_path):
    primary = tmp_path / 'primary'
    fallback = tmp_path / 'fallback'
    primary.mkdir()
    fallback.mkdir()
    result = _resolve_capture_root(
        primary, fallback, mount_target=str(tmp_path),
        capture_device='8:17', system_device='259:1')
    assert result.returncode == 0, result.stderr
    assert 'ROOT=%s' % primary.resolve() in result.stdout
    assert 'SOURCE=external_primary' in result.stdout
    assert 'REASON=none' in result.stdout


def test_explicit_root_never_falls_back(tmp_path):
    fallback = tmp_path / 'fallback'
    fallback.mkdir()
    result = _resolve_capture_root(
        tmp_path / 'missing-primary', fallback,
        override=tmp_path / 'missing-explicit')
    assert result.returncode != 0
    assert 'already exist as a directory' in result.stderr


def test_supervisor_retains_full_capture_contract():
    source = SCRIPT.read_text()
    assert '--capture-root' in source
    assert 'CAPTURE_ROOT=$(normalize_capture_root' in source
    assert 'preflight "${SESSION_DIR}/preflight.log" "${duration_s}"' in source
    assert 'validate_finished_capture' in source
    assert 'effective_capture_root=${CAPTURE_ROOT}' in source
    assert 'capture_root_source=${CAPTURE_ROOT_SOURCE}' in source
    assert 'capture_root_fallback_reason=${CAPTURE_ROOT_FALLBACK_REASON}' in source
    assert 'capture_filesystem=$(findmnt' in source
    assert '-o TARGET,SOURCE,FSTYPE,MAJ:MIN' in source
    assert 'requested_duration_s=${requested_duration_s}' in source
    assert (
        'capture_root_recheck=$(normalize_capture_root "${CAPTURE_ROOT}")'
        in source)
    assert 'capture root identity changed before session creation' in source
    ready_block = source.split('wait_for_camera_ready() {', 1)[1]
    ready_block = ready_block.split(
        'require_reliable_camera_publishers() {', 1)[0]
    assert ready_block.count('std_msgs/msg/Bool') == 2
    assert 'supervisor_stop_file:=${STOP_FILE}' in source
    assert 'guard_fault_file:=${FAULT_FILE}' in source
    assert "grep -q 'supervisor_stop_file'" in source
    assert "grep -q 'guard_fault_file'" in source
    assert 'config_snapshot/ct020_gpio_trigger_node.py' in source
    assert '--expected-aravis-socket-buffer-bytes' in source
    assert '"${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}"' in source
    assert '--expected-camera-packet-size' in source
    assert '--expected-minimum-camera-packet-size' in source


def test_capture_nodes_use_dedicated_packages():
    source = SCRIPT.read_text(encoding='utf-8')
    for required in (
            'ros2 run autohar_gnss_driver gnss_receiver_node',
            'ros2 run autohar_capture_guard capture_guard',
            'autohar_qos_probe check_topic_qos',
            'src/hikrobot_ct020_trigger/hikrobot_ct020_trigger/'
            'gpio_trigger_node.py'):
        assert required in source
    for stale in (
            'ros2 run autohar_data_capture gnss_receiver_node',
            'src/hikrobot_ct020_driver/hikrobot_ct020_driver/'
            'gpio_trigger_node.py'):
        assert stale not in source


def test_supervisor_persists_per_session_summary_and_network_evidence():
    source = SCRIPT.read_text()
    assert 'SUMMARY_SCRIPT="${SCRIPT_DIR}/summarize_capture.py"' in source
    assert 'logs/run.log' in source
    assert 'write_session_context "${duration_s}"' in source
    assert 'capture_camera_network_snapshot start' in source
    assert 'capture_camera_network_snapshot end' in source
    assert 'logs/camera_network_${label}.env' in source
    assert 'logs/camera_network_${label}.log' in source
    assert 'write_run_summary' in source
    assert 'run_summary.log' in source
    assert 'shutdown_result.env' in source
    assert 'config_snapshot/summarize_capture.py' in source
    assert 'nstat -az UdpInErrors UdpRcvbufErrors' in source
    assert "for key in UdpInErrors UdpRcvbufErrors" in source
    assert 'mmc_rx_fifo_overflow' in source


def test_supervisor_persists_gap_quality_marker():
    source = SCRIPT.read_text()
    assert 'VALIDATION_STATE="INVALID"' in source
    assert 'VALIDATED|VALIDATED_WITH_GAPS' in source
    assert 'quality_state=%s' in source
    assert '${SESSION_DIR}/${VALIDATION_STATE}' in source


def test_guard_health_ready_accepts_current_schema_six(tmp_path):
    status = {
        'schema_version': 6,
        'runtime_fault_policy': 'annotate_and_continue',
        'camera_ready': True,
        'capture_started': False,
        'terminal': False,
        'faults': [],
        'lidar_frames_seen_by_guard': 3,
        'lidar_time_fresh_locked': True,
        'aux_sensors_ready': True,
        'imu_messages_seen_by_guard': 2,
        'gnss_nav_messages_seen_by_guard': 2,
        'gnss_rmc_messages_seen_by_guard': 1,
        'gnss_raw_chunks_seen_by_guard': 1,
        'trigger_diagnostics': {'gpio_state': '0'},
        'camera_diagnostics': {'association_state': 'UNLOCKED'},
    }

    result = _guard_health_ready(tmp_path, status)

    assert result.returncode == 0, result.stderr
    assert 'GUARD_SCHEMA_VERSION = 6' in GUARD_SCRIPT.read_text()


def test_guard_health_ready_rejects_stale_schema_four(tmp_path):
    status = {
        'schema_version': 4,
        'camera_ready': True,
        'capture_started': False,
        'terminal': False,
        'faults': [],
        'lidar_frames_seen_by_guard': 3,
        'lidar_time_fresh_locked': True,
        'trigger_diagnostics': {'gpio_state': '0'},
        'camera_diagnostics': {'association_state': 'UNLOCKED'},
    }

    result = _guard_health_ready(tmp_path, status)

    assert result.returncode != 0


def test_guard_health_ready_rejects_missing_lidar_freshness_lock(tmp_path):
    status = {
        'schema_version': 6,
        'runtime_fault_policy': 'annotate_and_continue',
        'camera_ready': True,
        'capture_started': False,
        'terminal': False,
        'faults': [],
        'lidar_frames_seen_by_guard': 3,
        'lidar_time_fresh_locked': False,
        'aux_sensors_ready': True,
        'imu_messages_seen_by_guard': 2,
        'gnss_nav_messages_seen_by_guard': 2,
        'gnss_rmc_messages_seen_by_guard': 1,
        'gnss_raw_chunks_seen_by_guard': 1,
        'trigger_diagnostics': {'gpio_state': '0'},
        'camera_diagnostics': {'association_state': 'UNLOCKED'},
    }

    result = _guard_health_ready(tmp_path, status)

    assert result.returncode != 0


def test_live_view_is_rejected_by_default_and_requires_explicit_opt_in():
    source = SCRIPT.read_text()
    helper = source.split('find_live_view_processes() {', 1)[1]
    helper = helper.split('check_no_capture_conflicts() {', 1)[0]
    block = source.split('check_no_capture_conflicts() {', 1)[1]
    block = block.split('check_interface() {', 1)[0]
    monitor = source.split('monitor_capture() {', 1)[1]
    monitor = monitor.split('run_capture() {', 1)[0]
    assert 'ALLOW_LIVE_VIEW_LOAD=0' in source
    assert 'ct020_lidar_live_view' in helper
    assert 'live_view_processes=$(find_live_view_processes)' in block
    assert 'if [[ "${ALLOW_LIVE_VIEW_LOAD}" == "1" ]]' in block
    assert 'runtime_live_view_policy_healthy() {' in helper
    assert 'if ! runtime_live_view_policy_healthy; then' in monitor
    assert 'live-view process appeared during viewer-off capture' in monitor
    assert 'runtime_issue_begin unexpected_live_view' in monitor
    assert 'STOP_REASON="live-view process appeared during viewer-off capture"' not in monitor
    assert '--allow-live-view-load)' in source
    assert "printf 'allow_live_view_load=%s\\n'" in source
    assert 'ros2[[:space:]]+bag[[:space:]]+play' in block
    assert 'ct020_lidar_replay' in block


def test_runtime_faults_are_annotated_without_stopping_recorder():
    source = SCRIPT.read_text()
    monitor = source.split('monitor_capture() {', 1)[1]
    monitor = monitor.split('run_capture() {', 1)[0]

    assert 'continue_on_runtime_faults:=true' in source
    assert '--runtime-annotations "${RUNTIME_ANNOTATIONS_FILE}"' in source
    assert 'runtime_annotations.log' in source
    assert 'runtime_issue_begin guard_fault_file' in monitor
    assert 'runtime_issue_begin time_sync' in monitor
    assert 'runtime_issue_begin camera_receive_path' in monitor
    assert 'STOP_REASON="recorder process exited"' in monitor
    assert 'STOP_REASON="low disk space"' in monitor


def test_unassociated_camera_evidence_topics_are_required_and_reliable():
    source = SCRIPT.read_text(encoding='utf-8')
    capture_env = CAPTURE_ENV.read_text(encoding='utf-8')
    qos = ROSBAG_QOS.read_text(encoding='utf-8')
    qos_overrides = yaml.safe_load(qos)
    expected_qos = {
        'history': 'keep_last',
        'depth': 128,
        'reliability': 'reliable',
        'durability': 'volatile',
    }
    static_qos_gate = source.split(
        "expected_yaml = {", 1)[1].split('installed_config_path', 1)[0]

    for topic in ('/camera/unassociated_image_raw',
                  '/camera/unassociated_camera_info'):
        assert topic in source
        assert topic in capture_env
        assert qos_overrides[topic] == expected_qos
        assert topic in static_qos_gate
    assert source.count('/camera/unassociated_image_raw') >= 4
    assert source.count('/camera/unassociated_camera_info') >= 4


def _camera_sync_endpoint_gate(tmp_path, fail_match=''):
    call_log = tmp_path / 'qos_calls.log'
    do3_log = tmp_path / 'do3.log'
    environment = os.environ.copy()
    environment.update({
        'TEST_CALL_LOG': str(call_log),
        'TEST_DO3_LOG': str(do3_log),
        'TEST_FAIL_MATCH': fail_match,
    })
    command = r'''
source "$1"
STARTUP_TIMEOUT_S=1
CAMERA_CAPTURE_QOS_DEPTH=128
timeout() {
    shift
    "$@"
}
ros2() {
    printf '%s\n' "$*" >>"$TEST_CALL_LOG"
    if [[ -n "$TEST_FAIL_MATCH" &&
          "$*" == *"$TEST_FAIL_MATCH"* ]]; then
        return 1
    fi
}
enable_camera_trigger() {
    printf 'DO3\n' >>"$TEST_DO3_LOG"
}
require_camera_sync_endpoints
enable_camera_trigger
'''
    result = subprocess.run(
        ['/bin/bash', '-c', command, 'camera-sync-endpoint-test',
         str(SCRIPT)],
        check=False, capture_output=True, text=True, env=environment)
    calls = (
        call_log.read_text(encoding='utf-8').splitlines()
        if call_log.exists() else [])
    return result, calls, do3_log.exists()


def test_camera_sync_endpoint_gate_checks_all_participants_before_do3(
        tmp_path):
    result, calls, do3_enabled = _camera_sync_endpoint_gate(tmp_path)

    assert result.returncode == 0, result.stderr
    assert do3_enabled
    assert calls == [
        'run autohar_qos_probe check_topic_qos '
        '--topic /camera/trigger_event --endpoint publisher '
        '--node-regex /?ct020_gpio_trigger --min-depth 128 --timeout-s 1',
        'run autohar_qos_probe check_topic_qos '
        '--topic /camera/trigger_event --endpoint subscription '
        '--node-regex /?ct020_camera_driver --min-depth 128 --timeout-s 1',
        'run autohar_qos_probe check_topic_qos '
        '--topic /camera/frame_trigger_association --endpoint publisher '
        '--node-regex /?ct020_camera_driver --min-depth 128 --timeout-s 1',
        'run autohar_qos_probe check_topic_qos '
        '--topic /camera/frame_trigger_association --endpoint subscription '
        '--node-regex /?autohar_sync_capture_guard '
        '--min-depth 128 --timeout-s 1',
        'run autohar_qos_probe check_topic_qos '
        '--topic /camera/frame_trigger_association --endpoint subscription '
        '--node-regex /?rosbag2_recorder(?:_[A-Za-z0-9-]+)? '
        '--min-depth 128 --timeout-s 1',
    ]


def test_camera_sync_endpoint_gate_fails_before_do3(tmp_path):
    result, calls, do3_enabled = _camera_sync_endpoint_gate(
        tmp_path,
        '/camera/frame_trigger_association --endpoint publisher')

    assert result.returncode != 0
    assert len(calls) == 3
    assert not do3_enabled


def test_no_fatal_association_probe_after_trigger_enable():
    source = SCRIPT.read_text(encoding='utf-8')
    assert 'wait_for_first_association() {' not in source
    assert '/camera/frame_trigger_association --once' not in source
    final_gate = source.split('final_enable_gate() {', 1)[1]
    final_gate = final_gate.split('enable_camera_trigger() {', 1)[0]
    assert 'require_camera_sync_endpoints' in final_gate

    run = source.split('run_capture() {', 1)[1]
    run = run.split('shutdown_result_field() {', 1)[0]
    final_gate_pos = run.index('final_enable_gate "${required_topics[@]}"')
    enable_pos = run.index('enable_camera_trigger', final_gate_pos)
    running_pos = run.index("printf 'running", enable_pos)
    monitor_pos = run.index('monitor_capture "${duration_s}"', running_pos)
    assert final_gate_pos < enable_pos < running_pos < monitor_pos
    post_enable = run[enable_pos:running_pos]
    assert 'startup_checkpoint' not in post_enable
    assert 'die ' not in post_enable
    assert 'STOP_REASON=' not in post_enable


@pytest.mark.parametrize(
    ('allow_live_view', 'viewer_process', 'expected_rc'), [
        ('0', '', 0),
        ('0', '123 rviz2 -d ct020_lidar_live_view.rviz', 1),
        ('1', '123 rviz2 -d ct020_lidar_live_view.rviz', 0),
    ])
def test_runtime_live_view_policy_detects_mid_capture_viewer(
        allow_live_view, viewer_process, expected_rc):
    environment = os.environ.copy()
    environment.update({
        'TEST_ALLOW_LIVE_VIEW': allow_live_view,
        'TEST_LIVE_VIEW_PROCESS': viewer_process,
    })
    command = (
        'source "$1"; '
        'ALLOW_LIVE_VIEW_LOAD=$TEST_ALLOW_LIVE_VIEW; '
        'find_live_view_processes() { '
        '  printf "%s" "$TEST_LIVE_VIEW_PROCESS"; '
        '}; '
        'runtime_live_view_policy_healthy'
    )
    result = subprocess.run(
        ['/bin/bash', '-c', command, 'live-view-policy-test', str(SCRIPT)],
        check=False, capture_output=True, text=True, env=environment)

    assert result.returncode == expected_rc


def test_host_interference_monitor_is_wired_into_capture_lifecycle():
    source = SCRIPT.read_text()
    monitor = source.split('monitor_capture() {', 1)[1]
    monitor = monitor.split('run_capture() {', 1)[0]
    run = source.split('run_capture() {', 1)[1]
    startup = source.split('startup_checkpoint() {', 1)[1]
    startup = startup.split('stop_group() {', 1)[0]
    assert 'initialize_host_interference_monitor' in run
    assert 'logs/host_interference.log' in source
    assert 'runtime_host_interference_healthy ||' not in source
    assert 'if ! runtime_host_interference_healthy; then' not in monitor
    assert 'STOP_REASON="host process/audio runtime conflict"' not in monitor
    assert 'runtime_host_interference_healthy' in monitor
    assert 'runtime_host_interference_healthy' in startup
    assert (
        'host_interference_monitor='
        'process_identity_journal_plus_host_load_observation_only' in source)
    assert 'host_interference_fatal_policy=none_observation_only' in source
    assert 'host_interference_event_policy=warning_only' in source
    assert 'host_interference_codec_io_policy=warning_only' in source
    assert 'snapshot_host_load_observation' in source
    assert '/proc/pressure/cpu' in source
    assert '/proc/pressure/io' in source
    assert '/proc/pressure/memory' in source
    assert '/proc/meminfo' in source


def test_host_interference_monitor_allows_unchanged_baseline(tmp_path):
    baseline = '1162|100\n2203|200'
    current = (
        '1162|100|ToDesk_Service\n'
        '2203|200|pulseaudio\n')

    result, evidence = _runtime_host_interference(
        tmp_path, baseline, current, 'benign unrelated journal line')

    assert result.returncode == 0, result.stderr
    assert 'observation_utc=' in evidence
    assert 'host_load cpu_psi=' in evidence
    assert '[WARN]' not in evidence


@pytest.mark.parametrize('current', [
    '1162|101|ToDesk_Service\n',
    '406693|300|pulseaudio\n',
    '406700|400|pipewire-pulse\n',
])
def test_host_interference_monitor_records_new_or_restarted_process(
        tmp_path, current):
    result, evidence = _runtime_host_interference(
        tmp_path, '1162|100\n2203|200', current, repeat=2)

    assert result.returncode == 0, result.stderr
    assert '[WARN] host_process_change:' in evidence
    assert evidence.count('[WARN] host_process_change:') == 1
    assert '[FAIL]' not in evidence
    assert current.strip() in evidence


def test_host_interference_monitor_records_codec_warning_without_stopping(
        tmp_path):
    journal = '\n'.join(
        f'kernel: tlv320aic3x 0-0018: Unable to sync registers -121 #{index}'
        for index in range(8))

    result, evidence = _runtime_host_interference(
        tmp_path, '', '', journal)

    assert result.returncode == 0, result.stderr
    assert '[WARN] audio_codec_warning:' in evidence
    assert '[FAIL]' not in evidence
    assert journal in evidence


@pytest.mark.parametrize('journal', [
    'pulseaudio[1]: Error opening PCM device: Device or resource busy',
    'pulseaudio[1]: This program is not intended to be run as root',
    'pulseaudio[1]: UUID already registered',
])
def test_host_interference_monitor_records_audio_activity_journal(
        tmp_path, journal):
    result, evidence = _runtime_host_interference(
        tmp_path, '', '', journal)

    assert result.returncode == 0, result.stderr
    assert '[WARN] audio_runtime_warning:' in evidence
    assert '[FAIL]' not in evidence
    assert journal in evidence


def test_startup_checkpoint_allows_codec_warning(tmp_path):
    journal = 'kernel: tlv320aic3x 0-0018: Unable to sync registers -121'

    result, evidence = _runtime_host_interference(
        tmp_path, '', '', journal, entrypoint='startup')

    assert result.returncode == 0, result.stderr
    assert '[WARN] audio_codec_warning:' in evidence
    assert '[FAIL]' not in evidence


def test_startup_checkpoint_allows_explicit_audio_activity(tmp_path):
    journal = 'pulseaudio[1]: Error opening PCM device: Device or resource busy'

    result, evidence = _runtime_host_interference(
        tmp_path, '', '', journal, entrypoint='startup')

    assert result.returncode == 0, result.stderr
    assert '[WARN] audio_runtime_warning:' in evidence
    assert '[FAIL]' not in evidence


def test_startup_checkpoint_allows_new_process(tmp_path):
    current = '406700|400|pipewire-pulse\n'

    result, evidence = _runtime_host_interference(
        tmp_path, '', current, entrypoint='startup')

    assert result.returncode == 0, result.stderr
    assert '[WARN] host_process_change:' in evidence
    assert '[FAIL]' not in evidence
    assert current.strip() in evidence


@pytest.mark.parametrize(('process_rc', 'journal_rc'), [(1, 0), (0, 1)])
def test_host_interference_monitor_records_probe_error_without_stopping(
        tmp_path, process_rc, journal_rc):
    result, evidence = _runtime_host_interference(
        tmp_path, '', '', process_rc=process_rc, journal_rc=journal_rc)

    assert result.returncode == 0, result.stderr
    assert '[WARN] monitor_probe_warning:' in evidence
    assert '[FAIL]' not in evidence


def test_runtime_phc_failure_is_visible_in_terminal_and_session_log():
    source = SCRIPT.read_text()
    block = source.split('runtime_time_sync_healthy() {', 1)[1]
    block = block.split('check_camera_and_gpio() {', 1)[0]
    assert 'record_phc_health_report "${phc_report}"' in block
    assert '[FAIL] PHC rolling window: ${phc_report}' in block
    assert '[FAIL] PHC rolling window report unavailable' in block


def test_lidar_startup_probes_pin_type_and_preserve_primary_error():
    source = SCRIPT.read_text()
    block = source.split('wait_for_lidar_message() {', 1)[1]
    block = block.split('wait_for_camera_ready() {', 1)[0]
    assert block.count('sensor_msgs/msg/PointCloud2') == 3
    assert 'logs/lidar_fields_error.log' in block
    assert '2>"${fields_error}"' in block
    assert 'cat "${fields_error}" >&2' in block


def test_session_context_uses_fixed_gnss_device_under_nounset(tmp_path):
    context_dir = tmp_path / 'session'
    context_dir.mkdir()
    environment = os.environ.copy()
    environment.update({
        'TEST_SESSION_DIR': str(context_dir),
        'TEST_CAPTURE_ROOT': str(tmp_path),
    })
    command = (
        'set -u; script=$1; set -- preflight; source "$script"; '
        'SESSION_DIR=$TEST_SESSION_DIR; CAPTURE_ROOT=$TEST_CAPTURE_ROOT; '
        'CAPTURE_ROOT_SOURCE=test; CAPTURE_ROOT_FALLBACK_REASON=none; '
        'write_session_context 0; '
        'grep -Fx "gnss_device=/dev/gnss_com2" '
        '"$SESSION_DIR/session_context.env"'
    )
    result = subprocess.run(
        ['/bin/bash', '-c', command, 'session-context-test', str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode == 0, result.stderr


def test_summary_is_written_for_terminal_and_startup_abort_paths():
    source = SCRIPT.read_text()
    shutdown = source.split('shutdown_capture() {', 1)[1]
    shutdown = shutdown.split('unexpected_exit() {', 1)[0]
    aborted = source.split('unexpected_exit() {', 1)[1]
    aborted = aborted.split('monitor_capture() {', 1)[0]
    assert 'write_run_summary' in shutdown
    assert 'write_run_summary' in aborted
    assert 'ABORTED before trigger activation' in aborted


def test_deferred_validation_is_explicit_and_fail_closed_until_finalize():
    source = SCRIPT.read_text()
    shutdown = source.split('shutdown_capture() {', 1)[1]
    shutdown = shutdown.split('unexpected_exit() {', 1)[0]
    result_writer = source.split('write_shutdown_result() {', 1)[1]
    result_writer = result_writer.split('validate_finished_capture() {', 1)[0]
    assert '--defer-validation' in source
    assert 'VALIDATION_STATE="VALIDATION_PENDING"' in source
    assert "printf 'VALIDATION_PENDING\\n'" in source
    assert 'finalize_capture() {' in source
    assert 'flock -n 9' in source
    assert 'config_snapshot/validate_capture.py' in source
    assert 'VALIDATION_COMPLETED_UTC' in source
    assert 'finalize interrupted; exact VALIDATION_PENDING marker was preserved' in source
    assert shutdown.index('"${session_shutdown_result}.tmp.$$"') < (
        shutdown.index('mv -f -- "${pending_marker_tmp}"'))
    assert '"${RUN_FAILED}" == "0" && "${HARDWARE_SAFE}" == "1"' in shutdown
    assert '"${RESIDUAL_STATE_PRESENT}" == "0"' in result_writer
    assert '"${VALIDATION_STATE}" == "VALIDATED"' in result_writer
    assert '"${VALIDATION_STATE}" == "VALIDATED_WITH_GAPS"' in result_writer
    assert 'last capture is hardware-safe but validation is unfinished' in source
    assert 'for key in VALIDATION_PENDING VALIDATED' in source


def test_capture_launch_passes_deferred_validation_explicitly():
    source = CAPTURE_LAUNCH.read_text()
    assert "DEFAULT_DEFER_VALIDATION = 'false'" in source
    assert "'defer_validation': defer_validation" in source
    assert "LaunchConfiguration('defer_validation')" in source
    assert "'defer_validation'," in source


def test_startup_uses_adaptive_checks_without_redundant_fixed_waits():
    source = SCRIPT.read_text()
    process = source.split('start_process() {', 1)[1]
    process = process.split('run_interruptible_logged() {', 1)[0]
    published = source.split('published_topic_has_type() {', 1)[1]
    published = published.split('wait_for_published_topic() {', 1)[0]
    run = source.split('run_capture() {', 1)[1]
    run = run.split('shutdown_result_field() {', 1)[0]
    manifest = source.split('write_manifest() {', 1)[1]
    manifest = manifest.split('write_session_context() {', 1)[0]

    assert 'sleep 0.2' in process
    assert 'sleep 1' not in process
    assert published.count('ros2 topic info') == 1
    assert 'ros2 topic type' not in published
    assert 'sleep "${RECORDER_SETTLE_S}"' not in run
    assert 'timeout "${RUNTIME_COMMAND_TIMEOUT_S}"' in manifest
    assert 'git_status=unavailable_or_timeout' in manifest


def _run_finalize_fixture(
        tmp_path, outcome, conflicting_markers=(),
        previous_quality='VALIDATION_PENDING'):
    session = tmp_path / '20260903T000000Z_pending'
    snapshot = session / 'config_snapshot'
    bag = session / 'rosbag2'
    state = tmp_path / 'state'
    snapshot.mkdir(parents=True)
    bag.mkdir()
    state.mkdir()
    (session / 'VALIDATION_PENDING').write_text(
        'VALIDATION_PENDING\n', encoding='utf-8')
    previous_valid = (
        1 if previous_quality in ('VALIDATED', 'VALIDATED_WITH_GAPS') else 0)
    (session / 'shutdown_result.env').write_text(
        'schema_version=1\nsupervisor_pid=123\n'
        f'supervisor_starttime=456\nhardware_safe=1\nvalid={previous_valid}\n'
        f'quality_state={previous_quality}\nresidual_groups=0\n'
        f'session_dir={session}\nstop_reason=operator request\n'
        'ended_utc=2026-09-03T00:00:00.000000000Z\n',
        encoding='utf-8')
    (session / 'manifest.txt').write_text(
        'ended_utc=2026-09-03T00:00:00.000000000Z\n',
        encoding='utf-8')
    for path in (
            snapshot / 'capture.env', snapshot / 'validate_capture.py',
            snapshot / 'summarize_capture.py', bag / 'metadata.yaml',
            session / 'health.json'):
        path.write_text('\n', encoding='utf-8')
    for conflicting_marker in conflicting_markers:
        marker_text = (
            'INVALID - inspect validation.json and logs; data preserved\n'
            if conflicting_marker == 'INVALID'
            else conflicting_marker + '\n')
        (session / conflicting_marker).write_text(
            marker_text, encoding='utf-8')

    environment = os.environ.copy()
    environment.update({
        'TEST_SESSION': str(session),
        'TEST_STATE': str(state),
        'TEST_FINALIZE_OUTCOME': outcome,
    })
    command = r'''
source "$1"
STATE_DIR="$TEST_STATE"
LOCK_FILE="$STATE_DIR/run.lock"
SHUTDOWN_RESULT_FILE="$STATE_DIR/shutdown_result.env"
RESIDUAL_GROUPS_FILE="$STATE_DIR/residual_groups"
source_ros() { :; }
assert_fixed_topology() { :; }
write_run_summary() { :; }
validate_finished_capture() {
    if [[ "$TEST_FINALIZE_OUTCOME" == valid ]]; then
        VALIDATION_STATE=VALIDATED
    else
        RUN_FAILED=1
        VALIDATION_STATE=INVALID
    fi
}
finalize_capture "$TEST_SESSION"
'''
    result = subprocess.run(
        ['/bin/bash', '-c', command, 'finalize-test', str(SCRIPT)],
        check=False, capture_output=True, text=True, env=environment)
    return session, result


def test_finalize_promotes_exact_pending_to_validated(tmp_path):
    session, result = _run_finalize_fixture(tmp_path, 'valid')

    assert result.returncode == 0, result.stderr
    assert not (session / 'VALIDATION_PENDING').exists()
    assert (session / 'VALIDATED').read_text(encoding='utf-8') == 'VALIDATED\n'
    shutdown = (session / 'shutdown_result.env').read_text(encoding='utf-8')
    assert 'valid=1\n' in shutdown
    assert 'quality_state=VALIDATED\n' in shutdown
    assert 'ended_utc=2026-09-03T00:00:00.000000000Z\n' in shutdown
    assert 'validation_completed_utc=' in shutdown


def test_finalize_invalid_result_removes_pending_and_preserves_data_state(
        tmp_path):
    session, result = _run_finalize_fixture(tmp_path, 'invalid')

    assert result.returncode == 3
    assert not (session / 'VALIDATION_PENDING').exists()
    assert (session / 'INVALID').read_text(encoding='utf-8') == (
        'INVALID - inspect validation.json and logs; data preserved\n')
    shutdown = (session / 'shutdown_result.env').read_text(encoding='utf-8')
    assert 'valid=0\n' in shutdown
    assert 'quality_state=INVALID\n' in shutdown


def test_finalize_recovers_terminal_plus_pending_crash_window(tmp_path):
    session, result = _run_finalize_fixture(
        tmp_path, 'valid', conflicting_markers=('VALIDATED',))

    assert result.returncode == 0, result.stderr
    assert not (session / 'VALIDATION_PENDING').exists()
    assert (session / 'VALIDATED').is_file()
    assert 'recovering interrupted final-marker publication' in result.stdout


def test_finalize_recovers_terminal_result_plus_pending_crash_window(tmp_path):
    session, result = _run_finalize_fixture(
        tmp_path, 'valid', conflicting_markers=('VALIDATED',),
        previous_quality='VALIDATED')

    assert result.returncode == 0, result.stderr
    assert not (session / 'VALIDATION_PENDING').exists()
    shutdown = (session / 'shutdown_result.env').read_text(encoding='utf-8')
    assert 'valid=1\n' in shutdown
    assert 'quality_state=VALIDATED\n' in shutdown


def test_finalize_rejects_multiple_terminal_markers_and_keeps_pending(
        tmp_path):
    session, result = _run_finalize_fixture(
        tmp_path, 'valid',
        conflicting_markers=('VALIDATED', 'INVALID'))

    assert result.returncode == 2
    assert (session / 'VALIDATION_PENDING').is_file()
    assert 'multiple conflicting terminal markers' in result.stderr
