#!/usr/bin/env bash
# One-command, startup-gated LiDAR + CT020 + HI14 + GNSS raw-data collection.

set -Eeuo pipefail
umask 027

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
AUTOHAR_WS=$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)
CONFIG_FILE=${SYNC_CAPTURE_CONFIG:-"${SCRIPT_DIR}/capture.env"}
EARLY_COMMAND=${1:-help}

case "${EARLY_COMMAND}" in
    preflight|run|start|status)
        if [[ ! -r "${CONFIG_FILE}" ]]; then
            echo "[FAIL] cannot read capture config: ${CONFIG_FILE}" >&2
            exit 2
        fi
        # shellcheck source=capture.env
        source "${CONFIG_FILE}"
        ;;
esac

QOS_FILE="${SCRIPT_DIR}/rosbag_qos.yaml"
QOS_CHECK_SCRIPT="${AUTOHAR_WS}/src/autohar_qos_probe/autohar_qos_probe/check_topic_qos.py"
GUARD_SCRIPT="${AUTOHAR_WS}/src/autohar_capture_guard/autohar_capture_guard/capture_guard.py"
PHC_HEALTH_SCRIPT="${SCRIPT_DIR}/phc_health.py"
VALIDATOR_SCRIPT="${SCRIPT_DIR}/validate_capture.py"
SUMMARY_SCRIPT="${SCRIPT_DIR}/summarize_capture.py"
REQUIRED_BAG_TOPICS="/iv_points /camera/image_raw /camera/camera_info /camera/unassociated_image_raw /camera/unassociated_camera_info /camera/trigger_event /camera/frame_trigger_association /camera/hardware_trigger_ready /imu/data /gnss/rmc /gnss/nav /gnss/nav/raw /diagnostics"
STATE_DIR="/tmp/autohar_sync_capture_$(id -u)"
SUPERVISOR_PID_FILE="${STATE_DIR}/supervisor.pid"
SUPERVISOR_STARTTIME_FILE="${STATE_DIR}/supervisor.starttime"
SESSION_DIR_FILE="${STATE_DIR}/session_dir"
LOCK_FILE="${STATE_DIR}/run.lock"
STOP_FILE="${STATE_DIR}/stopping"
PHASE_FILE="${STATE_DIR}/phase"
SHUTDOWN_RESULT_FILE="${STATE_DIR}/shutdown_result.env"
RESIDUAL_GROUPS_FILE="${STATE_DIR}/residual_groups"

LIDAR_PID=""
CAMERA_PID=""
IMU_PID=""
GNSS_PID=""
GUARD_PID=""
RECORDER_PID=""
CONTROL_PID=""
CONTROL_LABEL="startup control command"
SESSION_DIR=""
BAG_URI=""
HEALTH_FILE=""
FAULT_FILE="${STATE_DIR}/fault"
RUN_FAILED=0
VALIDATION_STATE="INVALID"
DEFER_VALIDATION=0
STOP_REQUESTED=0
STOP_REASON="operator request"
SHUTDOWN_DONE=0
SHUTDOWN_IN_PROGRESS=0
CAPTURE_ACTIVE=0
LAST_PID=""
WRITE_TEST_FILE=""
SUPERVISOR_STARTTIME=""
HARDWARE_SAFE=0
PREFLIGHT_PASSED=0
ARAVIS_ENUM_OUTPUT=""
RESIDUAL_STATE_PRESENT=0
CAPTURE_ROOT_SOURCE="unresolved"
CAPTURE_ROOT_FALLBACK_REASON="none"
RUN_LOG_FILE=""
CAMERA_NETWORK_SNAPSHOT_STARTED=0
CAMERA_RX_FIFO_OVERFLOW_BASELINE=""
CAMERA_RX_FIFO_OVERFLOW_RUNTIME_LAST=""
ALLOW_LIVE_VIEW_LOAD=0
HOST_INTERFERENCE_LOG_FILE=""
HOST_PROCESS_BASELINE_KEYS=""
HOST_JOURNAL_CURSOR=""
HOST_JOURNAL_DELTA_OUTPUT=""
HOST_INTERFERENCE_POLL_PERIOD_S=1
HOST_INTERFERENCE_MONITOR_READY=0
RUNTIME_HEALTH_STALE_S=15
RUNTIME_ANNOTATIONS_FILE=""
CAPTURE_ENDED_UTC=""
VALIDATION_COMPLETED_UTC=""
SHUTDOWN_SUPERVISOR_PID=""
PENDING_FINALIZATION_READY=0
declare -A RUNTIME_ISSUES_ACTIVE=()

append_run_event() {
    local level=$1
    shift
    [[ -n "${RUN_LOG_FILE}" ]] || return 0
    printf '%s [%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)" \
        "${level}" "$*" >>"${RUN_LOG_FILE}" 2>/dev/null || true
}

runtime_issue_begin() {
    local key=$1
    shift
    [[ "${RUNTIME_ISSUES_ACTIVE[${key}]:-0}" == "0" ]] || return 0
    RUNTIME_ISSUES_ACTIVE["${key}"]=1
    warn "runtime anomaly; capture continues: $*"
    [[ -n "${RUNTIME_ANNOTATIONS_FILE}" ]] || return 0
    printf '%s BEGIN key=%s detail=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)" "${key}" "$*" \
        >>"${RUNTIME_ANNOTATIONS_FILE}" 2>/dev/null || true
}

runtime_issue_end() {
    local key=$1
    shift
    [[ "${RUNTIME_ISSUES_ACTIVE[${key}]:-0}" == "1" ]] || return 0
    unset 'RUNTIME_ISSUES_ACTIVE['"${key}"']'
    ok "runtime anomaly recovered: $*"
    [[ -n "${RUNTIME_ANNOTATIONS_FILE}" ]] || return 0
    printf '%s RECOVERED key=%s detail=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)" "${key}" "$*" \
        >>"${RUNTIME_ANNOTATIONS_FILE}" 2>/dev/null || true
}
green() { printf '\033[0;32m%s\033[0m\n' "$*"; append_run_event OK "$*"; }
yellow() { printf '\033[1;33m%s\033[0m\n' "$*"; append_run_event WARN "$*"; }
red() { printf '\033[0;31m%s\033[0m\n' "$*" >&2; append_run_event ERROR "$*"; }
info() { printf '[INFO] %s\n' "$*"; append_run_event INFO "$*"; }
ok() { green "[OK] $*"; }
warn() { yellow "[WARN] $*"; }
die() { red "[FAIL] $*"; exit 2; }

assert_fixed_topology() {
    [[ "${LIDAR_INTERFACE}" == "eth0" ]] ||
        die "fixed topology violation: LiDAR interface must be eth0"
    [[ "${LIDAR_HOST_IPV4}" == "172.168.1.100" ]] ||
        die "fixed topology violation: LiDAR host IP must be 172.168.1.100"
    [[ "${LIDAR_HOST_PREFIX}" == "24" ]] ||
        die "fixed topology violation: LiDAR prefix must be /24"
    [[ "${LIDAR_IP}" == "172.168.1.10" ]] ||
        die "fixed topology violation: LiDAR IP must be 172.168.1.10"
    [[ "${CAMERA_INTERFACE}" == "eth1" ]] ||
        die "fixed topology violation: camera interface must be eth1"
    [[ "${CAMERA_HOST_IPV4}" == "169.254.1.1" ]] ||
        die "fixed topology violation: camera host IP must be 169.254.1.1"
    [[ "${CAMERA_HOST_PREFIX}" == "16" ]] ||
        die "fixed topology violation: camera prefix must be /16"
    [[ "${CAMERA_IP}" == "169.254.19.58" ]] ||
        die "fixed topology violation: camera IP must be 169.254.19.58"
    [[ "${CAMERA_NETWORK_CIDR}" == "169.254.0.0/16" ]] ||
        die "fixed topology violation: camera network must be 169.254.0.0/16"
    [[ "${CAMERA_DEVICE_ID}" == \
        "Hikrobot-MV-CT020G-60GC01-MAX-DA8016226" ]] ||
        die "fixed topology violation: unexpected camera device id"
    [[ "${CAMERA_LINK_MTU}" == "8000" ]] ||
        die "camera link MTU must remain 8000 on the verified nvethernet interface"
    [[ "${CAMERA_MIN_LINK_MTU}" == "7000" ]] ||
        die "camera effective link MTU minimum must remain 7000 bytes"
    [[ "${CAMERA_PACKET_SIZE}" == "0" ]] ||
        die "camera packet size must remain automatic for end-to-end probing"
    [[ "${CAMERA_MIN_PACKET_SIZE}" == "7000" ]] ||
        die "camera minimum packet-size readback must remain 7000 bytes"
    [[ "${GPIO_CHIP}" == "gpiochip1" && "${GPIO_LINE}" == "9" ]] ||
        die "fixed topology violation: trigger must be gpiochip1 line 9"
    [[ "${GPIO_EXPECTED_NAME}" == "PBB.01" ]] ||
        die "fixed topology violation: GPIO line name must be PBB.01"
    [[ "${GPIO_CPU_AFFINITY}" == "7" ]] ||
        die "fixed topology violation: DO3 trigger worker must use CPU7"
    [[ "${IMU_DEVICE}" == "/dev/imu_hi14" && "${IMU_BAUD}" == "921600" ]] ||
        die "fixed topology violation: HI14 must be /dev/imu_hi14@921600"
    [[ "${GNSS_COM2_DEVICE}" == "/dev/gnss_com2" &&
        "${GNSS_COM2_BAUD}" == "115200" ]] ||
        die "fixed topology violation: GNSS COM2 must be /dev/gnss_com2@115200"
    [[ "${GNSS_NAV_DEVICE}" == "/dev/gnss_nav" &&
        "${GNSS_NAV_BAUD}" == "460800" ]] ||
        die "fixed topology violation: GNSS NAV must be /dev/gnss_nav@460800"
    [[ "${CAMERA_CAPTURE_QOS_DEPTH}" == "128" ]] ||
        die "capture QoS depth must remain 128 for 10/15/20/30Hz validation"
    [[ "${CAMERA_ARAVIS_BUFFER_COUNT}" == "16" ]] ||
        die "camera Aravis buffer count must remain 16"
    [[ "${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}" == "8388608" ]] ||
        die "camera Aravis socket buffer request must remain 8388608 bytes"
    [[ "${CAMERA_PUBLISH_QUEUE_DEPTH}" == "16" ]] ||
        die "camera application publish queue depth must remain 16"
    [[ "${CAMERA_PUBLISH_QUEUE_MAX_AGE_S}" == "0.5" ]] ||
        die "camera publication queue maximum age must remain 0.5s"
    [[ "${CAMERA_PUBLISH_DRAIN_TIMEOUT_S}" == "3.0" ]] ||
        die "camera publication drain timeout must remain 3.0s"
    [[ "${CAMERA_RMW_IMPLEMENTATION}" == "rmw_fastrtps_cpp" ]] ||
        die "camera RMW must remain rmw_fastrtps_cpp"
    [[ "${CAMERA_RMW_PUBLICATION_MODE}" == "ASYNCHRONOUS" ]] ||
        die "camera Fast DDS publication mode must remain ASYNCHRONOUS"
    [[ "${CAMERA_RMW_USE_QOS_FROM_XML}" == "0" ]] ||
        die "camera Fast DDS XML QoS override must remain disabled"
    [[ "${ROSBAG_MAX_CACHE_SIZE_BYTES}" == "268435456" ]] ||
        die "rosbag cache must remain 256MiB for 30Hz validation"
    [[ "${CAMERA_DDS_RECORDER_SETTLE_S}" == "5.0" ]] ||
        die "camera DDS/recorder terminal settle must remain 5.0s"
    [[ "${GUARD_CAMERA_TIMEOUT_S}" == "0.5" ]] ||
        die "camera trigger-event guard timeout must remain 0.5s"
    [[ "${GUARD_ASSOCIATION_TIMEOUT_S}" == "3.0" ]] ||
        die "camera association delivery guard timeout must remain 3.0s"
    case "${CAMERA_FREQUENCY_HZ}" in
        10|15|20|30) ;;
        *) die "camera frequency must be one of 10/15/20/30 Hz" ;;
    esac
    [[ "${CAPTURE_PRIMARY_ROOT:-}" == \
        "/media/router/Store/Lidar_Camera_Data" ]] ||
        die "capture primary root must remain the dedicated Store directory"
    [[ "${CAPTURE_FALLBACK_ROOT:-}" == \
        "${AUTOHAR_WS}/data/sync_capture" ]] ||
        die "capture fallback root must remain under workspace data/sync_capture"
}

usage() {
    cat <<'EOF'
Usage:
  bash scripts/sync_capture/sync_capture.sh preflight
  bash scripts/sync_capture/sync_capture.sh run [SESSION] [--duration SEC] [--capture-root ABS_DIR] [--allow-live-view-load] [--defer-validation] [--yes]
  bash scripts/sync_capture/sync_capture.sh status
  bash scripts/sync_capture/sync_capture.sh stop
  bash scripts/sync_capture/sync_capture.sh finalize ABS_SESSION_DIR

Examples:
  bash scripts/sync_capture/sync_capture.sh run field_001
  bash scripts/sync_capture/sync_capture.sh run field_001 --duration 600 --capture-root /media/router/Store/Lidar_Camera_Data --yes

Duration 0 (the default) has no planned deadline. Runtime sensor, trigger,
clock and link faults are annotated while recording continues. Only an operator
stop, requested finite duration, recorder exit, or emergency disk limit ends
acquisition. Sessions are saved below CAPTURE_ROOT as
<UTC>_<SESSION>. The run command stays in the foreground. Ctrl+C and the stop
subcommand both request the same safe-stop sequence. Failed data is not deleted.
Live-view processes are rejected by default. --allow-live-view-load is only for
the intentional subscriber-load test and is recorded in the session evidence.
--defer-validation returns after the complete hardware-safe stop and writes only
VALIDATION_PENDING. Run finalize later, while no capture is active, to perform
the unchanged full SQLite/CDR validation and publish the sole final marker.
EOF
}

print_hardware_contract() {
    cat <<EOF

================ 实机接线与安全前置 ================
供电:
  - Robin W1G 按额定电源上电。
  - CT020 使用已验证 24 V 供电；Line0+ 串 5.6 kOhm；24 V 0 V 接 J25 pin10 GND_DO。
  - HI14 与双天线 GNSS 均已上电；HI14 松散线头保持未接并绝缘。
网线:
  - LiDAR 172.168.1.10 只接 ${LIDAR_INTERFACE}。
  - Camera ${CAMERA_IP} 只接 ${CAMERA_INTERFACE}。
接口:
  - 相机触发只用 J25 pin6 DO_40V_3 = ${GPIO_CHIP} line ${GPIO_LINE} (${GPIO_EXPECTED_NAME})。
  - HI14=${IMU_DEVICE}@${IMU_BAUD}；COM2=${GNSS_COM2_DEVICE}@${GNSS_COM2_BAUD}；NAV=${GNSS_NAV_DEVICE}@${GNSS_NAV_BAUD}。
冲突进程:
  - 启动前不能有 seyond_node、CT020、HI14、GNSS采集节点、gpioset、Aravis GUI 或另一 rosbag recorder。
  - ptp4l/phc2sys 必须各且仅各 1 个实例。
权限:
  - 预检会先执行 sudo -v；之后网络恢复和只读特权探针只使用 sudo -n。
预期:
  - 两条网线均 LOWER_UP；两设备 ping 3/3；三个固定串口存在且身份互异；gpsd独占COM2；Aravis仅枚举 ${CAMERA_DEVICE_ID} 一台；LineStatus=false。
  - Chrony Leap=Normal，PTP 双向报文存在，DO3 空闲且低。
失败分支:
  - 任一检查失败立即中止，不发脉冲、不启动 rosbag、不自动重启或重部署 PTP。
  - sudo 授权或缓存不足会明确中止；先刷新 sudo -v，不要误判为网络/PTP 故障。
禁止:
  - 不启用旧 J30 PPS、J7 PPS、DO4、相机 eth0 或 12 V + 1 kOhm 方案。
====================================================

EOF
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || die "missing command: $1"
}

normalize_capture_root_path() {
    local raw=$1
    local lexical normalized

    [[ -n "${raw}" ]] || die "capture root must not be empty"
    [[ "${raw}" == /* ]] ||
        die "capture root must be an absolute path: ${raw}"
    [[ ! "${raw}" =~ [[:cntrl:]] ]] ||
        die "capture root must not contain control characters"
    require_command realpath
    lexical=$(realpath -ms -- "${raw}") ||
        die "cannot lexically normalize capture root: ${raw}"
    normalized=$(realpath -m -- "${raw}") ||
        die "cannot normalize capture root: ${raw}"
    [[ "${normalized}" == /* ]] ||
        die "normalized capture root is not absolute: ${normalized}"

    case "${normalized}" in
        /|/bin|/bin/*|/boot|/boot/*|/dev|/dev/*|/etc|/etc/*|\
        /lib|/lib/*|/lib64|/lib64/*|/proc|/proc/*|/run|/run/*|\
        /sbin|/sbin/*|/sys|/sys/*|/usr|/usr/*|/var|/var/*)
            die "capture root is a protected system path: ${normalized}"
            ;;
    esac
    if [[ "${normalized}" == "${AUTOHAR_WS}" ]]; then
        die "capture root must not be the workspace root: ${normalized}"
    fi
    if [[ "${normalized}" == "${AUTOHAR_WS}/"* &&
            "${normalized}" != "${AUTOHAR_WS}/data" &&
            "${normalized}" != "${AUTOHAR_WS}/data/"* ]]; then
        die "inside the workspace, capture root must be under ${AUTOHAR_WS}/data"
    fi
    [[ "${lexical}" == "${normalized}" ]] ||
        die "capture root must not traverse symbolic links: ${raw}"
    printf '%s\n' "${normalized}"
}

normalize_capture_root() {
    local normalized
    normalized=$(normalize_capture_root_path "$1")
    [[ -d "${normalized}" ]] ||
        die "capture root must already exist as a directory: ${normalized}"
    assert_capture_mount "${normalized}"
    printf '%s\n' "${normalized}"
}

capture_root_is_external_path() {
    local path=$1
    [[ "${path}" == "/mnt" || "${path}" == /mnt/* ||
        "${path}" == "/media" || "${path}" == /media/* ]]
}

assert_capture_mount() {
    local path=$1
    local mount_target capture_device system_device
    capture_root_is_external_path "${path}" || return 0
    require_command findmnt
    mount_target=$(findmnt -T "${path}" -n -o TARGET) ||
        die "cannot identify mount target for ${path}"
    capture_device=$(findmnt -T "${path}" -n -o MAJ:MIN) ||
        die "cannot identify filesystem device for ${path}"
    system_device=$(findmnt -T / -n -o MAJ:MIN) ||
        die "cannot identify Jetson root filesystem device"
    [[ "${mount_target}" != "/" &&
        "${capture_device}" != "${system_device}" ]] ||
        die "external-looking capture root is on the Jetson root filesystem; mount the data disk first"
}

resolve_default_capture_root() {
    local preferred fallback mount_target capture_device system_device
    preferred=$(normalize_capture_root_path "${CAPTURE_PRIMARY_ROOT}")
    fallback=$(normalize_capture_root_path "${CAPTURE_FALLBACK_ROOT}")

    CAPTURE_ROOT_FALLBACK_REASON="none"
    if [[ ! -e "${preferred}" ]]; then
        CAPTURE_ROOT=$(normalize_capture_root "${fallback}")
        CAPTURE_ROOT_SOURCE="workspace_fallback"
        CAPTURE_ROOT_FALLBACK_REASON="primary_missing"
        warn "preferred capture root is missing; using workspace fallback: ${CAPTURE_ROOT}"
        return
    fi
    [[ -d "${preferred}" ]] ||
        die "preferred capture root exists but is not a directory: ${preferred}"

    require_command findmnt
    mount_target=$(findmnt -T "${preferred}" -n -o TARGET) ||
        die "cannot identify mount target for preferred capture root: ${preferred}"
    capture_device=$(findmnt -T "${preferred}" -n -o MAJ:MIN) ||
        die "cannot identify filesystem device for preferred capture root: ${preferred}"
    system_device=$(findmnt -T / -n -o MAJ:MIN) ||
        die "cannot identify Jetson root filesystem device"
    if [[ "${mount_target}" == "/" ||
            "${capture_device}" == "${system_device}" ]]; then
        CAPTURE_ROOT=$(normalize_capture_root "${fallback}")
        CAPTURE_ROOT_SOURCE="workspace_fallback"
        CAPTURE_ROOT_FALLBACK_REASON="primary_unmounted"
        warn "preferred capture root is not on a distinct mounted disk; using workspace fallback: ${CAPTURE_ROOT}"
        return
    fi

    CAPTURE_ROOT=$(normalize_capture_root "${preferred}")
    CAPTURE_ROOT_SOURCE="external_primary"
}

resolve_capture_root() {
    local override_set=$1
    local candidate=$2
    if [[ "${override_set}" == "1" ]]; then
        CAPTURE_ROOT=$(normalize_capture_root "${candidate}")
        CAPTURE_ROOT_SOURCE="run_cli"
        CAPTURE_ROOT_FALLBACK_REASON="explicit_override"
        return
    fi
    [[ "${override_set}" == "0" ]] ||
        die "internal capture-root override state is invalid"
    resolve_default_capture_root
}

source_ros() {
    [[ -r /opt/ros/humble/setup.bash ]] ||
        die "missing /opt/ros/humble/setup.bash"
    [[ -r "${LIDAR_WORKSPACE}/install/setup.bash" ]] ||
        die "Seyond overlay is not built: ${LIDAR_WORKSPACE}/install/setup.bash"
    [[ -r "${AUTOHAR_WS}/install/setup.bash" ]] ||
        die "AutoHar overlay is not built: ${AUTOHAR_WS}/install/setup.bash"
    set +u
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
    # shellcheck disable=SC1091
    source "${LIDAR_WORKSPACE}/install/setup.bash"
    # shellcheck disable=SC1091
    source "${AUTOHAR_WS}/install/setup.bash"
    set -u
}

absolute_number_within() {
    local value=$1
    local limit=$2
    awk -v value="${value}" -v limit="${limit}" 'BEGIN {
        if (value < 0) value = -value;
        exit(value <= limit ? 0 : 1)
    }'
}

recent_phc_health_report() {
    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        journalctl -b -u phc2sys \
        --since "-${PHC_LOG_WINDOW_S} seconds" --no-pager -o cat |
        timeout "${RUNTIME_COMMAND_TIMEOUT_S}" python3 \
            "${PHC_HEALTH_SCRIPT}" \
            --window-seconds "${PHC_LOG_WINDOW_S}" \
            --min-samples "${PHC_MIN_SAMPLES}" \
            --warn-p95-ns "${PHC_WARN_P95_NS}" \
            --warn-max-ns "${PHC_WARN_MAX_NS}" \
            --fail-p95-ns "${PHC_FAIL_P95_NS}" \
            --fail-max-ns "${PHC_FAIL_MAX_NS}" \
            --consecutive-limit-ns "${PHC_CONSECUTIVE_LIMIT_NS}" \
            --fail-consecutive-count "${PHC_FAIL_CONSECUTIVE_COUNT}"
}

phc_health_status() {
    sed -nE 's/^status=([A-Z]+).*/\1/p' <<<"$1"
}

record_phc_health_report() {
    local report=$1
    local stamp
    [[ -n "${SESSION_DIR}" && -d "${SESSION_DIR}/logs" ]] || return 0
    stamp=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ) || return 1
    printf '%s %s\n' "${stamp}" "${report}" \
        >>"${SESSION_DIR}/logs/phc_health.log"
}

number_at_least() {
    local value=$1
    local minimum=$2
    awk -v value="${value}" -v minimum="${minimum}" \
        'BEGIN {exit(value >= minimum ? 0 : 1)}'
}

estimated_capture_rate_gib_hour() {
    awk -v total10="${ESTIMATED_GIB_PER_HOUR}" \
        -v lidar="${ESTIMATED_LIDAR_GIB_PER_HOUR}" \
        -v camera_hz="${CAMERA_FREQUENCY_HZ}" \
        'BEGIN {printf "%.2f", lidar+(total10-lidar)*camera_hz/10}'
}

minimum_write_mib_s() {
    awk -v total10="${MIN_WRITE_MBPS}" \
        -v fixed="${MIN_WRITE_FIXED_MBPS}" \
        -v camera_hz="${CAMERA_FREQUENCY_HZ}" \
        'BEGIN {printf "%.1f", fixed+(total10-fixed)*camera_hz/10}'
}

process_starttime() {
    local pid=$1
    [[ -r "/proc/${pid}/stat" ]] || return 1
    awk '{print $22}' "/proc/${pid}/stat"
}

supervisor_identity_valid() {
    local pid=$1
    local expected_starttime=$2
    local actual_starttime cmdline
    kill -0 "${pid}" 2>/dev/null || return 1
    actual_starttime=$(process_starttime "${pid}") || return 1
    [[ "${actual_starttime}" == "${expected_starttime}" ]] || return 1
    [[ -r "/proc/${pid}/cmdline" ]] || return 1
    cmdline=$(tr '\0' ' ' <"/proc/${pid}/cmdline")
    [[ "${cmdline}" == *"sync_capture.sh"* ]] || return 1
    [[ "${cmdline}" == *" run"* || "${cmdline}" == *" start"* ]] ||
        return 1
}

probe_group_state() {
    # Return 0=at least one live member, 1=confirmed absent, 2=probe unknown.
    local pgid=$1
    local process_table
    [[ "${pgid}" =~ ^[1-9][0-9]*$ ]] || return 2
    process_table=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        ps -eo pgid=,stat= 2>/dev/null) || return 2
    awk -v wanted="${pgid}" '
        $1 == wanted && $2 !~ /^Z/ {found=1}
        END {exit(found ? 0 : 1)}' <<<"${process_table}"
}

group_alive() {
    # Shutdown callers must treat an inconclusive process-table probe as alive.
    local state
    if probe_group_state "$1"; then
        return 0
    else
        state=$?
    fi
    [[ "${state}" == "1" ]] && return 1
    return 0
}

managed_process_healthy() {
    local leader_pid=$1
    kill -0 "${leader_pid}" 2>/dev/null &&
        probe_group_state "${leader_pid}"
}

leader_reapable() {
    local pid=$1
    local state
    if ! kill -0 "${pid}" 2>/dev/null; then
        return 0
    fi
    state=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        ps -o stat= -p "${pid}" 2>/dev/null |
        awk 'NF {print $1; exit}') || return 1
    [[ "${state}" == Z* ]]
}

stop_direct_process() {
    local pid=$1
    local label=$2
    local index
    [[ "${pid}" =~ ^[1-9][0-9]*$ ]] || return 1
    kill -TERM "${pid}" 2>/dev/null || true
    for ((index=0; index<8; index++)); do
        if leader_reapable "${pid}"; then
            wait "${pid}" 2>/dev/null || true
            return 0
        fi
        sleep 0.25 || true
    done
    red "[FAIL] ${label} PID ${pid} did not exit after bounded SIGTERM wait"
    RUN_FAILED=1
    return 1
}

verify_single_camera_enumeration() {
    local camera_count
    ARAVIS_ENUM_OUTPUT=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        arv-tool-0.8 2>&1) || return 1
    camera_count=$(awk 'NF {count++} END {print count+0}' \
        <<<"${ARAVIS_ENUM_OUTPUT}")
    [[ "${camera_count}" == "1" ]] || return 1
    grep -Fq "${CAMERA_DEVICE_ID}" <<<"${ARAVIS_ENUM_OUTPUT}"
}

cleanup_write_test() {
    if [[ -n "${WRITE_TEST_FILE}" ]]; then
        rm -f -- "${WRITE_TEST_FILE}" 2>/dev/null || true
        WRITE_TEST_FILE=""
    fi
}

early_interrupt() {
    cleanup_write_test
    red "[FAIL] interrupted before capture activation; no trigger was enabled"
    exit 130
}

find_live_view_processes() {
    local live_view_pattern
    live_view_pattern='ct020_lidar_live_view|'
    live_view_pattern+='autohar_data_capture[[:space:]]+live_view.launch.py|'
    live_view_pattern+='hikrobot_ct020_driver[[:space:]]+ct020_lidar_live_view.launch.py'
    pgrep -af "${live_view_pattern}" 2>/dev/null || true
}

runtime_live_view_policy_healthy() {
    local live_view_processes
    [[ "${ALLOW_LIVE_VIEW_LOAD}" == "0" ]] || return 0
    live_view_processes=$(find_live_view_processes)
    [[ -z "${live_view_processes}" ]] && return 0
    printf '%s\n' "${live_view_processes}" >&2
    return 1
}

list_host_interference_processes() {
    local rows pid comm starttime
    rows=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        ps -eo pid=,comm= 2>/dev/null | awk '
        {
            pid=$1; comm=$2; lower=tolower(comm)
            if (lower !~ /^todesk/ && lower != "pulseaudio" &&
                    lower !~ /^pipewire/ && lower != "wireplumber") {
                next
            }
            print pid "|" comm
        }') || return 1
    while IFS='|' read -r pid comm; do
        [[ "${pid}" =~ ^[1-9][0-9]*$ ]] || continue
        starttime=$(process_starttime "${pid}" 2>/dev/null) || continue
        printf '%s|%s|%s\n' "${pid}" "${starttime}" "${comm}"
    done <<<"${rows}"
}

snapshot_host_load_observation() {
    local cpu_pressure io_pressure memory_pressure memory_state
    cpu_pressure=$(awk '
        {gsub(/[[:space:]]+/, ","); printf "%s%s", NR > 1 ? ";" : "", $0}
        END {print ""}' /proc/pressure/cpu 2>/dev/null) ||
        cpu_pressure="unavailable"
    io_pressure=$(awk '
        {gsub(/[[:space:]]+/, ","); printf "%s%s", NR > 1 ? ";" : "", $0}
        END {print ""}' /proc/pressure/io 2>/dev/null) ||
        io_pressure="unavailable"
    memory_pressure=$(awk '
        {gsub(/[[:space:]]+/, ","); printf "%s%s", NR > 1 ? ";" : "", $0}
        END {print ""}' /proc/pressure/memory 2>/dev/null) ||
        memory_pressure="unavailable"
    memory_state=$(awk '
        /^(MemAvailable|Dirty|Writeback):/ {
            printf "%s%s=%s%s", found ? "," : "", $1, $2, $3
            found=1
        }
        END {print ""}' /proc/meminfo 2>/dev/null) ||
        memory_state="unavailable"
    printf 'host_load cpu_psi=%s io_psi=%s memory_psi=%s memory=%s\n' \
        "${cpu_pressure:-unavailable}" "${io_pressure:-unavailable}" \
        "${memory_pressure:-unavailable}" "${memory_state:-unavailable}"
}

host_process_identity_keys() {
    awk -F'|' 'NF >= 3 {print $1 "|" $2}' | sort -u
}

initialize_host_interference_monitor() {
    local processes="" cursor_output="" initialization_warnings=""
    local load_snapshot=""
    local process_probe_ok=0 journal_probe_ok=0
    [[ -n "${HOST_INTERFERENCE_LOG_FILE}" ]] ||
        die "host interference log path is unavailable"
    HOST_INTERFERENCE_MONITOR_READY=0
    HOST_PROCESS_BASELINE_KEYS=""
    HOST_JOURNAL_CURSOR=""
    if processes=$(list_host_interference_processes); then
        process_probe_ok=1
        HOST_PROCESS_BASELINE_KEYS=$(printf '%s\n' "${processes}" |
            host_process_identity_keys)
    else
        initialization_warnings+="cannot snapshot ToDesk/audio process identities"$'\n'
    fi
    if cursor_output=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
            journalctl -n 0 --show-cursor --no-pager 2>&1); then
        HOST_JOURNAL_CURSOR=$(sed -n 's/^-- cursor: //p' \
            <<<"${cursor_output}" | tail -n 1)
        if [[ -n "${HOST_JOURNAL_CURSOR}" ]]; then
            journal_probe_ok=1
        else
            initialization_warnings+="host-interference journal cursor is unavailable"$'\n'
        fi
    else
        initialization_warnings+="cannot establish host-interference journal cursor"$'\n'
    fi
    load_snapshot=$(snapshot_host_load_observation) ||
        load_snapshot='host_load unavailable'
    {
        printf 'baseline_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)"
        printf 'journal_cursor=%s\n' "${HOST_JOURNAL_CURSOR}"
        printf '%s\n' \
            'policy=observation_only;process_audio_and_probe_events_are_warnings'
        if [[ -n "${initialization_warnings}" ]]; then
            printf '%s\n' \
                '[WARN] monitor_initialization_warning: host-interference observation is incomplete'
            printf '%s' "${initialization_warnings}"
        fi
        printf '%s\n' 'baseline_processes_begin'
        printf '%s\n' "${processes}"
        printf '%s\n' 'baseline_processes_end'
        printf '%s\n' "${load_snapshot}"
    } >"${HOST_INTERFERENCE_LOG_FILE}" ||
        die "cannot persist host-interference baseline"
    if [[ "${process_probe_ok}" == "1" && "${journal_probe_ok}" == "1" ]]; then
        HOST_INTERFERENCE_MONITOR_READY=1
        info "host-interference observation baseline captured: ${HOST_INTERFERENCE_LOG_FILE}"
    else
        yellow "[WARN] host-interference observation is incomplete; capture data gates remain authoritative"
    fi
}

read_host_journal_delta() {
    local output next_cursor
    [[ -n "${HOST_JOURNAL_CURSOR}" ]] || return 1
    output=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        journalctl --after-cursor "${HOST_JOURNAL_CURSOR}" \
        --show-cursor --no-pager -o short-iso 2>&1) || return 1
    next_cursor=$(sed -n 's/^-- cursor: //p' <<<"${output}" | tail -n 1)
    [[ -n "${next_cursor}" ]] || return 1
    HOST_JOURNAL_DELTA_OUTPUT=${output}
    HOST_JOURNAL_CURSOR=${next_cursor}
}

runtime_host_interference_healthy() {
    local processes line key new_processes="" codec_warnings=""
    local audio_runtime_warnings=""
    local load_snapshot=""
    local probe_failed=0
    [[ "${HOST_INTERFERENCE_MONITOR_READY}" == "1" ]] || return 0
    if processes=$(list_host_interference_processes); then
        while IFS= read -r line; do
            [[ -n "${line}" ]] || continue
            key=$(cut -d'|' -f1-2 <<<"${line}")
            if ! grep -Fqx -- "${key}" <<<"${HOST_PROCESS_BASELINE_KEYS}"; then
                new_processes+="${line}"$'\n'
            fi
        done <<<"${processes}"
        HOST_PROCESS_BASELINE_KEYS=$(printf '%s\n' "${processes}" |
            host_process_identity_keys)
    else
        probe_failed=1
    fi
    if read_host_journal_delta; then
        codec_warnings=$(grep -Ei \
            'tlv320aic3x.*(-121|Unable to sync registers)' \
            <<<"${HOST_JOURNAL_DELTA_OUTPUT}" || true)
        audio_runtime_warnings=$(grep -Ei \
            'pulseaudio.*(root|Error opening PCM device|Device or resource busy|设备或资源忙|UUID already registered)' \
            <<<"${HOST_JOURNAL_DELTA_OUTPUT}" || true)
    else
        probe_failed=1
    fi
    load_snapshot=$(snapshot_host_load_observation) ||
        load_snapshot='host_load unavailable'
    {
        printf 'observation_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)"
        printf '%s\n' "${load_snapshot}"
        if [[ "${probe_failed}" != "0" ]]; then
            printf '%s\n' '[WARN] monitor_probe_warning: host-interference runtime probe failed'
        fi
        if [[ -n "${new_processes}" ]]; then
            printf '%s\n' '[WARN] host_process_change: new or restarted ToDesk/audio process after capture baseline'
            printf '%s' "${new_processes}"
        fi
        if [[ -n "${codec_warnings}" ]]; then
            printf '%s\n' '[WARN] audio_codec_warning: codec I/O warning observed without a fatal host/audio conflict'
            printf '%s\n' "${codec_warnings}"
        fi
        if [[ -n "${audio_runtime_warnings}" ]]; then
            printf '%s\n' '[WARN] audio_runtime_warning: PulseAudio activity appeared in journal'
            printf '%s\n' "${audio_runtime_warnings}"
        fi
    } >>"${HOST_INTERFERENCE_LOG_FILE}" 2>/dev/null || true
    [[ -z "${codec_warnings}" ]] ||
        yellow "[WARN] audio codec I/O warning observed; recorded without stopping capture"
    [[ "${probe_failed}" == "0" ]] ||
        yellow "[WARN] host-interference runtime probe failed; capture continues under data-path guards"
    [[ -z "${new_processes}" ]] ||
        yellow "[WARN] new or restarted ToDesk/audio process observed; capture continues under data-path guards"
    [[ -z "${audio_runtime_warnings}" ]] ||
        yellow "[WARN] PulseAudio activity observed; capture continues under data-path guards"
    if [[ "${probe_failed}" != "0" ]]; then
        HOST_INTERFERENCE_MONITOR_READY=0
        yellow "[WARN] host-interference observation disabled after probe failure; capture data gates remain authoritative"
    fi
    return 0
}

check_no_capture_conflicts() {
    local conflicts conflict_pattern live_view_processes
    conflict_pattern='seyond_node|ct020_driver_node|ct020_gpio_trigger_node|'
    conflict_pattern+='gpioset|arv-viewer|rosbag2_transport.*record|'
    conflict_pattern+='ros2[[:space:]]+bag[[:space:]]+record|'
    conflict_pattern+='rosbag2_transport.*play|ros2[[:space:]]+bag[[:space:]]+play|'
    conflict_pattern+='autohar_data_capture[[:space:]]+replay.launch.py|'
    conflict_pattern+='ct020_lidar_replay|hi14_imu_driver|'
    conflict_pattern+='gnss_receiver_node|autohar_gnss_receiver'
    conflicts=$(pgrep -af "${conflict_pattern}" 2>/dev/null || true)
    if [[ -n "${conflicts}" ]]; then
        printf '%s\n' "${conflicts}"
        die "capture/GPIO/camera conflict process exists; stop it explicitly and retry"
    fi
    live_view_processes=$(find_live_view_processes)
    if [[ -z "${live_view_processes}" ]]; then
        return 0
    fi
    printf '%s\n' "${live_view_processes}"
    if [[ "${ALLOW_LIVE_VIEW_LOAD}" == "1" ]]; then
        warn "subscriber-only live-view load is explicitly allowed for this session"
        return 0
    fi
    die "live-view process exists; stop it for the viewer-off baseline or use --allow-live-view-load for the intentional load test"
}

gpsd_ownership_matches() {
    local device=$1
    GPSD_OWNER_CHECK_PIDS=$(pgrep -x gpsd 2>/dev/null || true)
    GPSD_OWNER_CHECK_DEVICE_PIDS=$(
        sudo -n fuser "${device}" 2>/dev/null || true)
    [[ "$(wc -w <<<"${GPSD_OWNER_CHECK_PIDS}")" == "1" &&
        "$(wc -w <<<"${GPSD_OWNER_CHECK_DEVICE_PIDS}")" == "1" &&
        "${GPSD_OWNER_CHECK_DEVICE_PIDS//[[:space:]]/}" == \
        "${GPSD_OWNER_CHECK_PIDS//[[:space:]]/}" ]]
}

ensure_gpsd_owns_current_device() {
    local device=$1
    local attempt

    if gpsd_ownership_matches "${device}"; then
        return 0
    fi
    [[ "$(wc -w <<<"${GPSD_OWNER_CHECK_PIDS}")" == "1" ]] ||
        die "gpsd instance count must be exactly 1"
    if [[ -n "${GPSD_OWNER_CHECK_DEVICE_PIDS//[[:space:]]/}" ]]; then
        die "current GNSS COM2 target ${device} is owned by unexpected "\
"PID(s): ${GPSD_OWNER_CHECK_DEVICE_PIDS}"
    fi

    warn "gpsd is not attached to current GNSS COM2 target ${device}; "\
"restarting gpsd once before trigger activation"
    sudo -n systemctl restart gpsd.service ||
        die "failed to restart gpsd.service for current GNSS COM2 target"
    for ((attempt=0; attempt<20; attempt++)); do
        sleep 0.25
        if gpsd_ownership_matches "${device}"; then
            ok "gpsd rebound to current GNSS COM2 target ${device}"
            # Allow the next 1 Hz RMC samples to reach Chrony before its
            # existing strict source/offset gate runs later in preflight.
            sleep 2
            return 0
        fi
    done
    die "gpsd restart did not bind current GNSS COM2 target ${device}; "\
"gpsd PID(s)=${GPSD_OWNER_CHECK_PIDS:-none}, "\
"owner PID(s)=${GPSD_OWNER_CHECK_DEVICE_PIDS:-none}"
}

check_serial_inputs() {
    local device target imu_target com2_target nav_target
    for device in "${IMU_DEVICE}" "${GNSS_COM2_DEVICE}" \
            "${GNSS_NAV_DEVICE}"; do
        [[ -c "${device}" ]] ||
            die "fixed serial device is missing or not a character device: ${device}"
        [[ -r "${device}" && -w "${device}" ]] ||
            die "current user lacks read/write permission for ${device}"
        target=$(readlink -f -- "${device}") ||
            die "cannot resolve fixed serial device: ${device}"
        printf '%s -> %s\n' "${device}" "${target}"
    done
    imu_target=$(readlink -f -- "${IMU_DEVICE}")
    com2_target=$(readlink -f -- "${GNSS_COM2_DEVICE}")
    nav_target=$(readlink -f -- "${GNSS_NAV_DEVICE}")
    [[ "${imu_target}" != "${com2_target}" &&
        "${imu_target}" != "${nav_target}" &&
        "${com2_target}" != "${nav_target}" ]] ||
        die "fixed serial aliases do not resolve to three distinct devices"

    ensure_gpsd_owns_current_device "${com2_target}"
    [[ -z "$(sudo -n fuser "${IMU_DEVICE}" 2>/dev/null || true)" ]] ||
        die "${IMU_DEVICE} is already owned by another process"
    [[ -z "$(sudo -n fuser "${GNSS_NAV_DEVICE}" 2>/dev/null || true)" ]] ||
        die "${GNSS_NAV_DEVICE} is already owned by another process"
    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" python3 -c \
        'import socket; s=socket.create_connection(("127.0.0.1",2947),2); s.close()' ||
        die "gpsd TCP service is unavailable on 127.0.0.1:2947"
    [[ "$(systemctl is-enabled brltty.service 2>/dev/null || true)" == \
        "masked" &&
        "$(systemctl is-enabled brltty-udev.service 2>/dev/null || true)" == \
        "masked" ]] ||
        die "brltty services must remain masked for CH341/CP210x serial stability"
    ok "serial inputs: fixed aliases distinct; gpsd owns COM2; HI14/NAV are free"
}

check_interface() {
    local interface=$1
    local host_cidr=$2
    local sensor_ip=$3
    local expected_source=$4
    local label=$5
    local link address route

    link=$(ip -br link show "${interface}" 2>&1) ||
        die "${label}: interface ${interface} does not exist"
    printf '%s\n' "${link}"
    grep -q 'LOWER_UP' <<<"${link}" ||
        die "${label}: ${interface} is not LOWER_UP; check power and cable"

    address=$(ip -o -4 addr show dev "${interface}" 2>&1 || true)
    printf '%s\n' "${address}"
    awk -v wanted="${host_cidr}" '$4 == wanted {found=1}
        END {exit(found ? 0 : 1)}' <<<"${address}" ||
        die "${label}: ${interface} is missing ${host_cidr}"

    route=$(ip route get "${sensor_ip}" 2>&1) ||
        die "${label}: no route to ${sensor_ip}"
    printf '%s\n' "${route}"
    [[ " ${route} " == *" dev ${interface} "* ]] ||
        die "${label}: route to ${sensor_ip} does not use ${interface}"
    [[ " ${route} " == *" src ${expected_source} "* ]] ||
        die "${label}: route to ${sensor_ip} has wrong source address"

    ping -c 3 -W 1 -I "${interface}" "${sensor_ip}" ||
        die "${label}: ping failed; check supply, cable, address and route"
    ok "${label} network: ${interface} -> ${sensor_ip}"
}

ptp_packet_roles_healthy() {
    local capture="$1" lidar_ip_re host_ip_re
    lidar_ip_re=${2//./\\.}
    host_ip_re=${3//./\\.}

    grep -Eq "IP[[:space:]]+${host_ip_re}\\.319[[:space:]]*>.*msg type : sync msg" \
            "${capture}" &&
        grep -Eq "IP[[:space:]]+${lidar_ip_re}\\.319[[:space:]]*>.*msg type : delay req msg" \
            "${capture}" &&
        ! grep -Eq "IP[[:space:]]+${lidar_ip_re}\\.319[[:space:]]*>.*msg type : sync msg" \
            "${capture}" &&
        ! grep -Eq "IP[[:space:]]+${host_ip_re}\\.319[[:space:]]*>.*msg type : delay req msg" \
            "${capture}"
}

check_time_sync() {
    local n_ptp n_phc tracking sources last_offset phc_report phc_status
    local ptp_capture lidar_ip_re host_ip_re

    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        systemctl is-active --quiet chrony ||
        die "chrony.service is not active or its probe timed out"
    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        systemctl is-active --quiet ptp4l ||
        die "ptp4l.service is not active or its probe timed out"
    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        systemctl is-active --quiet phc2sys ||
        die "phc2sys.service is not active or its probe timed out"

    n_ptp=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        pgrep -c -x ptp4l 2>/dev/null || true)
    n_phc=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        pgrep -c -x phc2sys 2>/dev/null || true)
    n_ptp=${n_ptp:-0}
    n_phc=${n_phc:-0}
    [[ "${n_ptp}" == "1" ]] ||
        die "ptp4l instance count=${n_ptp}; expected exactly 1"
    [[ "${n_phc}" == "1" ]] ||
        die "phc2sys instance count=${n_phc}; expected exactly 1"

    for unit in ptp4l-eth0.service phc2sys-eth0.service linuxptp.service; do
        if timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
                systemctl is-active --quiet "${unit}"; then
            die "conflicting ${unit} is active; run cleanup_conflicts.sh --fix"
        fi
    done

    bash "${AUTOHAR_WS}/scripts/time_sync/cleanup_conflicts.sh"

    tracking=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" chronyc tracking) ||
        die "chronyc tracking failed or timed out"
    sources=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" chronyc sources -v) ||
        die "chronyc sources failed or timed out"
    printf '%s\n' "${sources}"
    printf '%s\n' "${tracking}"
    grep -Eqi '^[[:space:]]*#\*[[:space:]]+NMEA([[:space:]]|$)' \
        <<<"${sources}" ||
        die "Chrony has not selected the NMEA refclock (#* NMEA)"
    grep -Eq 'Leap status[[:space:]]*:[[:space:]]*Normal' <<<"${tracking}" ||
        die "Chrony Leap status is not Normal"
    last_offset=$(awk -F: '/Last offset/ {
        value=$2; gsub(/[[:space:]]*seconds.*/, "", value);
        gsub(/[[:space:]]/, "", value); print value
    }' <<<"${tracking}")
    [[ -n "${last_offset}" ]] || die "cannot parse Chrony Last offset"
    absolute_number_within "${last_offset}" \
        "${CHRONY_FAIL_ABS_LAST_OFFSET_S}" ||
        die "Chrony Last offset ${last_offset}s exceeds hard limit ${CHRONY_FAIL_ABS_LAST_OFFSET_S}s"
    if ! absolute_number_within "${last_offset}" \
            "${CHRONY_WARN_ABS_LAST_OFFSET_S}"; then
        warn "Chrony Last offset ${last_offset}s is above preferred ${CHRONY_WARN_ABS_LAST_OFFSET_S}s but within capture limit"
    fi

    if ! phc_report=$(recent_phc_health_report); then
        [[ -z "${phc_report}" ]] ||
            printf '[PHC] %s\n' "${phc_report}"
        die "recent phc2sys window is unavailable or outside hard limits"
    fi
    printf '[PHC] %s\n' "${phc_report}"
    phc_status=$(phc_health_status "${phc_report}")
    case "${phc_status}" in
        GREEN)
            ok "phc2sys rolling window is GREEN"
            ;;
        DEGRADED)
            warn "phc2sys rolling window is DEGRADED but within capture limits"
            ;;
        *)
            die "cannot classify recent phc2sys window"
            ;;
    esac

    ptp_capture=$(mktemp "/tmp/autohar_ptp_capture.XXXXXX")
    sudo -n timeout 6 tcpdump -l -nn -i "${LIDAR_INTERFACE}" -c 30 \
        'udp port 319 or udp port 320' >"${ptp_capture}" 2>&1 || true
    cat "${ptp_capture}"
    if [[ "${REQUIRE_PTP_PACKET_EVIDENCE}" == "1" ]]; then
        lidar_ip_re=${LIDAR_IP//./\\.}
        host_ip_re=${LIDAR_HOST_IPV4//./\\.}
        grep -Eq "IP[[:space:]]+${lidar_ip_re}\\.(319|320)[[:space:]]*>" \
                "${ptp_capture}" || {
            rm -f -- "${ptp_capture}"
            die "no current PTP packet from LiDAR ${LIDAR_IP}"
        }
        grep -Eq "IP[[:space:]]+${host_ip_re}\\.(319|320)[[:space:]]*>" \
                "${ptp_capture}" || {
            rm -f -- "${ptp_capture}"
            die "no current PTP packet from Jetson ${LIDAR_HOST_IPV4}"
        }
        ptp_packet_roles_healthy "${ptp_capture}" \
                "${LIDAR_IP}" "${LIDAR_HOST_IPV4}" || {
            rm -f -- "${ptp_capture}"
            die "PTP roles reversed or ambiguous: expected Jetson ${LIDAR_HOST_IPV4} Sync and LiDAR ${LIDAR_IP} Delay_Req"
        }
    fi
    rm -f -- "${ptp_capture}"
    ok "Chrony/PTP healthy; services were checked read-only and left running"
}

runtime_time_sync_healthy() {
    local n_ptp n_phc tracking sources last_offset phc_report phc_status
    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        systemctl is-active --quiet chrony || return 1
    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        systemctl is-active --quiet ptp4l || return 1
    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        systemctl is-active --quiet phc2sys || return 1
    n_ptp=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        pgrep -c -x ptp4l 2>/dev/null || true)
    n_phc=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        pgrep -c -x phc2sys 2>/dev/null || true)
    [[ "${n_ptp:-0}" == "1" && "${n_phc:-0}" == "1" ]] || return 1
    tracking=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        chronyc tracking 2>/dev/null) || return 1
    sources=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        chronyc sources -v 2>/dev/null) || return 1
    grep -Eqi '^[[:space:]]*#\*[[:space:]]+NMEA([[:space:]]|$)' \
        <<<"${sources}" || return 1
    grep -Eq 'Leap status[[:space:]]*:[[:space:]]*Normal' \
        <<<"${tracking}" || return 1
    last_offset=$(awk -F: '/Last offset/ {
        value=$2; gsub(/[[:space:]]*seconds.*/, "", value);
        gsub(/[[:space:]]/, "", value); print value
    }' <<<"${tracking}")
    [[ -n "${last_offset}" ]] || return 1
    absolute_number_within "${last_offset}" \
        "${CHRONY_FAIL_ABS_LAST_OFFSET_S}" || return 1
    if ! absolute_number_within "${last_offset}" \
            "${CHRONY_WARN_ABS_LAST_OFFSET_S}"; then
        warn "Chrony Last offset DEGRADED: ${last_offset}s"
    fi
    if ! phc_report=$(recent_phc_health_report 2>/dev/null); then
        if [[ -n "${phc_report}" ]]; then
            record_phc_health_report "${phc_report}" || true
            red "[FAIL] PHC rolling window: ${phc_report}" >&2
        else
            red "[FAIL] PHC rolling window report unavailable" >&2
        fi
        return 1
    fi
    record_phc_health_report "${phc_report}" || return 1
    phc_status=$(phc_health_status "${phc_report}")
    case "${phc_status}" in
        GREEN)
            return 0
            ;;
        DEGRADED)
            warn "PHC rolling window DEGRADED: ${phc_report}"
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

check_camera_and_gpio() {
    local line_info line_status
    line_info=$(gpioinfo "${GPIO_CHIP}" | grep -E \
        "line[[:space:]]+${GPIO_LINE}:") ||
        die "cannot find ${GPIO_CHIP} line ${GPIO_LINE}"
    printf '%s\n' "${line_info}"
    grep -Fq "${GPIO_EXPECTED_NAME}" <<<"${line_info}" ||
        die "GPIO line name mismatch; expected ${GPIO_EXPECTED_NAME}"
    grep -q 'unused' <<<"${line_info}" ||
        die "${GPIO_CHIP} line ${GPIO_LINE} is already consumed"

    taskset -c 7 true >/dev/null 2>&1 ||
        die "CPU7 is offline or unavailable for the GPIO timing thread"

    if ! verify_single_camera_enumeration; then
        printf '%s\n' "${ARAVIS_ENUM_OUTPUT}"
        die "Aravis must enumerate exactly one device and it must be ${CAMERA_DEVICE_ID}"
    fi
    printf '%s\n' "${ARAVIS_ENUM_OUTPUT}"

    line_status=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        arv-tool-0.8 control \
        LineSelector=Line0 LineStatus 2>&1) ||
        die "cannot read camera Line0; check Aravis ownership/network"
    printf '%s\n' "${line_status}"
    grep -Eq 'LineStatus[[:space:]]*=[[:space:]]*false' \
        <<<"${line_status}" ||
        die "camera Line0 is not false at idle; do not start triggering"
    ok "camera identity, Line0 idle state, DO3 mapping and CPU7 are healthy"
}

check_camera_link_speed() {
    local link_state
    link_state=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        ethtool "${CAMERA_INTERFACE}") ||
        die "cannot read ${CAMERA_INTERFACE} link speed/duplex"
    printf '%s\n' "${link_state}"
    grep -Eq 'Speed:[[:space:]]*1000Mb/s' <<<"${link_state}" ||
        die "${CAMERA_INTERFACE} is not negotiated at 1000Mb/s"
    grep -Eq 'Duplex:[[:space:]]*Full' <<<"${link_state}" ||
        die "${CAMERA_INTERFACE} is not full duplex"
    grep -Eq 'Link detected:[[:space:]]*yes' <<<"${link_state}" ||
        die "${CAMERA_INTERFACE} has no detected physical link"
    ok "camera link is 1000Mb/s full duplex"
}

camera_link_max_mtu() {
    ip -d link show dev "${CAMERA_INTERFACE}" 2>/dev/null |
        awk '{
            for (i=1; i<=NF; i++) {
                if ($i == "maxmtu" && $(i+1) ~ /^[0-9]+$/) {
                    print $(i+1); exit
                }
            }
        }'
}

camera_link_current_mtu() {
    cat "/sys/class/net/${CAMERA_INTERFACE}/mtu" 2>/dev/null
}

wait_for_camera_link_lower_up() {
    local attempt link
    for ((attempt=0; attempt<50; attempt++)); do
        link=$(ip -br link show dev "${CAMERA_INTERFACE}" 2>/dev/null || true)
        if grep -q 'LOWER_UP' <<<"${link}"; then
            return 0
        fi
        sleep 0.1
    done
    return 1
}

configure_camera_network() {
    local actual_mtu
    actual_mtu=$(camera_link_current_mtu || true)
    [[ "${actual_mtu}" =~ ^[0-9]+$ ]] ||
        die "cannot read ${CAMERA_INTERFACE} MTU before configuration"

    if ! number_at_least "${actual_mtu}" "${CAMERA_MIN_LINK_MTU}"; then
        info "stopping ${CAMERA_INTERFACE} before nvethernet MTU change"
        sudo -n ip link set dev "${CAMERA_INTERFACE}" down ||
            die "cannot stop ${CAMERA_INTERFACE} before MTU change"
        if ! sudo -n ip link set dev "${CAMERA_INTERFACE}" \
                mtu "${CAMERA_LINK_MTU}"; then
            sudo -n ip link set dev "${CAMERA_INTERFACE}" up ||
                warn "could not restore ${CAMERA_INTERFACE} after MTU failure"
            die "cannot request ${CAMERA_INTERFACE} MTU ${CAMERA_LINK_MTU}"
        fi
    fi

    sudo -n ip link set dev "${CAMERA_INTERFACE}" up ||
        die "cannot bring ${CAMERA_INTERFACE} up after MTU configuration"
    wait_for_camera_link_lower_up ||
        die "${CAMERA_INTERFACE} did not return to LOWER_UP after MTU configuration"

    actual_mtu=$(camera_link_current_mtu || true)
    [[ "${actual_mtu}" =~ ^[0-9]+$ ]] ||
        die "cannot read ${CAMERA_INTERFACE} effective MTU"
    number_at_least "${actual_mtu}" "${CAMERA_MIN_LINK_MTU}" ||
        die "${CAMERA_INTERFACE} effective MTU=${actual_mtu}; minimum ${CAMERA_MIN_LINK_MTU} after requesting ${CAMERA_LINK_MTU}"

    sudo -n ip addr replace \
        "${CAMERA_HOST_IPV4}/${CAMERA_HOST_PREFIX}" \
        dev "${CAMERA_INTERFACE}" ||
        die "cannot apply ${CAMERA_INTERFACE} camera address"
    sudo -n ip route replace "${CAMERA_NETWORK_CIDR}" \
        dev "${CAMERA_INTERFACE}" src "${CAMERA_HOST_IPV4}" metric 20 ||
        die "cannot apply ${CAMERA_INTERFACE} camera route"
    info "camera network restored: requested_mtu=${CAMERA_LINK_MTU} effective_mtu=${actual_mtu} minimum_mtu=${CAMERA_MIN_LINK_MTU}"
}

camera_rx_fifo_overflow_count() {
    local stats
    stats=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        ethtool -S "${CAMERA_INTERFACE}" 2>/dev/null) || return 1
    awk -F: '
        {
            key=$1; value=$2
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", key)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", value)
            if (key == "mmc_rx_fifo_overflow" && value ~ /^[0-9]+$/) {
                print value; exit
            }
        }' <<<"${stats}"
}

check_camera_packet_transport_contract() {
    local actual_mtu maximum_mtu fifo_overflow
    actual_mtu=$(camera_link_current_mtu || true)
    maximum_mtu=$(camera_link_max_mtu)
    fifo_overflow=$(camera_rx_fifo_overflow_count)
    [[ "${actual_mtu}" =~ ^[0-9]+$ && "${maximum_mtu}" =~ ^[0-9]+$ ]] ||
        die "cannot read ${CAMERA_INTERFACE} MTU/maxmtu"
    [[ "${fifo_overflow}" =~ ^[0-9]+$ ]] ||
        die "${CAMERA_INTERFACE} lacks readable mmc_rx_fifo_overflow evidence"
    number_at_least "${actual_mtu}" "${CAMERA_MIN_LINK_MTU}" ||
        die "${CAMERA_INTERFACE} MTU=${actual_mtu}; minimum ${CAMERA_MIN_LINK_MTU}"
    number_at_least "${maximum_mtu}" "${CAMERA_LINK_MTU}" ||
        die "${CAMERA_INTERFACE} maxmtu=${maximum_mtu} is below required ${CAMERA_LINK_MTU}"
    info "camera packet transport: requested_mtu=${CAMERA_LINK_MTU} effective_mtu=${actual_mtu} minimum_mtu=${CAMERA_MIN_LINK_MTU} maxmtu=${maximum_mtu} packet=auto minimum_packet=${CAMERA_MIN_PACKET_SIZE}B mmc_rx_fifo_overflow=${fifo_overflow}"
    ok "camera jumbo-link and MAC receive-counter contract is healthy"
}

runtime_camera_receive_path_healthy() {
    local current
    current=$(camera_rx_fifo_overflow_count) || return 1
    [[ "${current}" =~ ^[0-9]+$ &&
        "${CAMERA_RX_FIFO_OVERFLOW_RUNTIME_LAST}" =~ ^[0-9]+$ ]] || return 1
    if (( current < CAMERA_RX_FIFO_OVERFLOW_RUNTIME_LAST )); then
        CAMERA_RX_FIFO_OVERFLOW_RUNTIME_LAST=${current}
        warn "${CAMERA_INTERFACE} MAC RX FIFO overflow counter reset: current=${current}"
        return 1
    fi
    if (( current > CAMERA_RX_FIFO_OVERFLOW_RUNTIME_LAST )); then
        warn "${CAMERA_INTERFACE} MAC RX FIFO overflow increased: previous=${CAMERA_RX_FIFO_OVERFLOW_RUNTIME_LAST} current=${current}"
        CAMERA_RX_FIFO_OVERFLOW_RUNTIME_LAST=${current}
        return 1
    fi
    return 0
}

check_camera_receive_buffer_capacity() {
    local requested=${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}
    local rmem_max rmem_default
    [[ "${requested}" =~ ^[1-9][0-9]*$ ]] ||
        die "camera Aravis socket buffer request is not a positive integer: ${requested}"
    rmem_max=$(cat /proc/sys/net/core/rmem_max 2>/dev/null || true)
    rmem_default=$(cat /proc/sys/net/core/rmem_default 2>/dev/null || true)
    [[ "${rmem_max}" =~ ^[0-9]+$ && "${rmem_default}" =~ ^[0-9]+$ ]] ||
        die "cannot read net.core.rmem_max/rmem_default"
    info "camera receive buffer: requested=${requested} bytes rmem_max=${rmem_max} bytes rmem_default=${rmem_default} bytes"
    number_at_least "${rmem_max}" "${requested}" ||
        die "net.core.rmem_max=${rmem_max} is below the Aravis request ${requested}; do not trigger until the separately authorized system setting is raised"
    ok "kernel receive-buffer ceiling covers the Aravis request"
}

check_storage() {
    local duration_s=${1:-0}
    local free_kib free_gib hours required_gib begin_ns end_ns mbps
    local estimated_rate required_write_mib_s warn_free_gib
    local available_memory_kib available_memory_mib
    local filesystem_report
    available_memory_kib=$(awk '$1 == "MemAvailable:" {print $2}' \
        /proc/meminfo)
    [[ "${available_memory_kib}" =~ ^[0-9]+$ ]] ||
        die "cannot determine MemAvailable from /proc/meminfo"
    available_memory_mib=$(awk -v kib="${available_memory_kib}" \
        'BEGIN {printf "%.0f", kib/1024}')
    number_at_least "${available_memory_mib}" \
        "${MIN_AVAILABLE_MEMORY_MIB}" ||
        die "only ${available_memory_mib}MiB memory available; ${MIN_AVAILABLE_MEMORY_MIB}MiB required for reliable camera/DDS/rosbag queues"
    info "available memory=${available_memory_mib}MiB; reliable pipeline gate=${MIN_AVAILABLE_MEMORY_MIB}MiB"
    [[ -d "${CAPTURE_ROOT}" ]] ||
        die "capture root disappeared or is not a directory: ${CAPTURE_ROOT}"
    [[ -w "${CAPTURE_ROOT}" ]] ||
        die "capture root is not writable: ${CAPTURE_ROOT}"
    filesystem_report=$(findmnt -T "${CAPTURE_ROOT}" -n \
        -o TARGET,SOURCE,FSTYPE,OPTIONS) ||
        die "cannot identify filesystem for capture root: ${CAPTURE_ROOT}"
    info "capture filesystem: ${filesystem_report}"
    assert_capture_mount "${CAPTURE_ROOT}"
    free_kib=$(df -Pk "${CAPTURE_ROOT}" | awk 'NR==2 {print $4}')
    free_gib=$(awk -v kib="${free_kib}" 'BEGIN {printf "%.2f", kib/1048576}')
    number_at_least "${free_gib}" "${MIN_FREE_GIB}" ||
        die "only ${free_gib}GiB free; minimum is ${MIN_FREE_GIB}GiB"
    estimated_rate=$(estimated_capture_rate_gib_hour)
    if (( duration_s > 0 )); then
        required_gib=$(awk -v seconds="${duration_s}" \
            -v rate="${estimated_rate}" \
            -v reserve="${EMERGENCY_FREE_GIB}" \
            -v margin="${STORAGE_MARGIN_GIB}" \
            'BEGIN {printf "%.2f", seconds*rate/3600+reserve+margin}')
        number_at_least "${free_gib}" "${required_gib}" ||
            die "${duration_s}s capture needs ${required_gib}GiB; only ${free_gib}GiB free"
        info "duration storage gate=${required_gib}GiB for ${duration_s}s"
    fi
    hours=$(awk -v free="${free_gib}" -v rate="${estimated_rate}" \
        'BEGIN {printf "%.2f", free/rate}')
    info "free storage=${free_gib}GiB; ${CAMERA_FREQUENCY_HZ}Hz raw-data budget=${hours}h"
    warn_free_gib=$(awk -v configured="${WARN_FREE_GIB}" \
        -v rate="${estimated_rate}" -v reserve="${EMERGENCY_FREE_GIB}" \
        -v margin="${STORAGE_MARGIN_GIB}" \
        'BEGIN {computed=rate+reserve+margin;
            printf "%.2f", configured > computed ? configured : computed}')
    if ! number_at_least "${free_gib}" "${warn_free_gib}"; then
        warn "free storage is below one-hour planning threshold ${warn_free_gib}GiB"
    fi

    WRITE_TEST_FILE="${CAPTURE_ROOT}/.write_test_$(id -u)_$$"
    begin_ns=$(date +%s%N)
    if ! dd if=/dev/zero of="${WRITE_TEST_FILE}" bs=1M \
            count="${WRITE_TEST_MIB}" \
            conv=fdatasync status=none; then
        cleanup_write_test
        die "storage write test failed"
    fi
    end_ns=$(date +%s%N)
    cleanup_write_test
    mbps=$(awk -v mib="${WRITE_TEST_MIB}" \
        -v elapsed="$((end_ns - begin_ns))" \
        'BEGIN {printf "%.1f", mib*1000000000/elapsed}')
    required_write_mib_s=$(minimum_write_mib_s)
    awk -v value="${mbps}" -v limit="${required_write_mib_s}" \
        'BEGIN {exit(value >= limit ? 0 : 1)}' ||
        die "storage write speed ${mbps}MiB/s is below ${required_write_mib_s}MiB/s"
    ok "storage write test ${mbps}MiB/s >= ${required_write_mib_s}MiB/s"
}

validate_camera_capture_qos_contract() {
    python3 - "${CAMERA_CAPTURE_QOS_DEPTH}" "${QOS_FILE}" \
        "${CAMERA_ARAVIS_BUFFER_COUNT}" \
        "${CAMERA_PUBLISH_QUEUE_DEPTH}" \
        "${CAMERA_PUBLISH_QUEUE_MAX_AGE_S}" \
        "${CAMERA_PUBLISH_DRAIN_TIMEOUT_S}" \
        "${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}" \
        "${CAMERA_PACKET_SIZE}" "${CAMERA_MIN_PACKET_SIZE}" <<'PY'
import sys
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.qos import DurabilityPolicy, HistoryPolicy, ReliabilityPolicy
from hikrobot_ct020_driver import driver_node

expected_depth = int(sys.argv[1])
qos_path = sys.argv[2]
expected_buffers = int(sys.argv[3])
expected_queue_depth = int(sys.argv[4])
expected_queue_age = float(sys.argv[5])
expected_drain_timeout = float(sys.argv[6])
expected_socket_buffer = int(sys.argv[7])
expected_packet_size = int(sys.argv[8])
expected_min_packet_size = int(sys.argv[9])
errors = []

installed_depth = getattr(
    driver_node, 'CAPTURE_IMAGE_QOS_DEPTH', None)
if installed_depth != expected_depth:
    errors.append(
        'installed driver depth is %r, expected %d' %
        (installed_depth, expected_depth))
if getattr(driver_node, 'CAPTURE_PUBLISH_QUEUE_DEPTH', None) != expected_queue_depth:
    errors.append('installed driver application queue constant is stale')
if getattr(driver_node, 'CAPTURE_ARAVIS_BUFFER_COUNT', None) != expected_buffers:
    errors.append('installed driver Aravis buffer constant is stale')
if getattr(driver_node, 'CAPTURE_MIN_PACKET_SIZE', None) != expected_min_packet_size:
    errors.append('installed driver minimum packet-size constant is stale')

factory = getattr(driver_node, 'capture_image_qos', None)
if factory is None:
    errors.append('installed driver lacks capture_image_qos(); rebuild')
else:
    profile = factory()
    expected_profile = (
        profile.history == HistoryPolicy.KEEP_LAST
        and int(profile.depth) == expected_depth
        and profile.reliability == ReliabilityPolicy.RELIABLE
        and profile.durability == DurabilityPolicy.VOLATILE
    )
    if not expected_profile:
        errors.append(
            'installed driver capture QoS is not '
            'RELIABLE/VOLATILE/KEEP_LAST depth %d' % expected_depth)

with open(qos_path, encoding='utf-8') as stream:
    overrides = yaml.safe_load(stream)
if not isinstance(overrides, dict):
    errors.append('rosbag QoS override root is not a mapping')
    overrides = {}

expected_yaml = {
    'history': 'keep_last',
    'depth': expected_depth,
    'reliability': 'reliable',
    'durability': 'volatile',
}
for topic in (
        '/camera/image_raw', '/camera/camera_info',
        '/camera/unassociated_image_raw',
        '/camera/unassociated_camera_info'):
    actual = overrides.get(topic)
    if not isinstance(actual, dict):
        errors.append('%s rosbag QoS override is missing' % topic)
        continue
    normalized = {
        'history': str(actual.get('history', '')).lower(),
        'depth': actual.get('depth'),
        'reliability': str(actual.get('reliability', '')).lower(),
        'durability': str(actual.get('durability', '')).lower(),
    }
    if normalized != expected_yaml:
        errors.append(
            '%s rosbag QoS is %r, expected %r' %
            (topic, normalized, expected_yaml))

installed_config_path = (
    Path(get_package_share_directory('hikrobot_ct020_driver'))
    / 'config' / 'ct020_params.yaml')
with installed_config_path.open(encoding='utf-8') as stream:
    installed_config = yaml.safe_load(stream)
camera_params = (
    installed_config.get('ct020_camera_driver', {})
    .get('ros__parameters', {})
    if isinstance(installed_config, dict) else {})
expected_camera_params = {
    'n_buffers': expected_buffers,
    'publish_queue_depth': expected_queue_depth,
    'publish_queue_max_age_s': expected_queue_age,
    'publish_drain_timeout_s': expected_drain_timeout,
    'socket_buffer_bytes': expected_socket_buffer,
    'packet_size': expected_packet_size,
    'minimum_packet_size': expected_min_packet_size,
    'diag_period_s': 1.0,
}
for key, expected in expected_camera_params.items():
    if camera_params.get(key) != expected:
        errors.append(
            'installed camera config %s=%r, expected %r' %
            (key, camera_params.get(key), expected))

if errors:
    raise SystemExit('; '.join(errors))
print(
    'camera capture QoS static contract OK: installed_module=%s '
    'camera_config=%s rosbag_yaml=%s depth=%d app_queue=%d' %
    (driver_node.__file__, installed_config_path, qos_path, expected_depth,
     expected_queue_depth))
PY
}

preflight() {
    local preflight_log=${1:-"/tmp/autohar_sync_preflight_$(date -u +%Y%m%dT%H%M%SZ).log"}
    local duration_s=${2:-0}
    assert_fixed_topology
    print_hardware_contract
    info "detailed preflight log: ${preflight_log}"
    : >"${preflight_log}"

    {
        info "effective capture root: ${CAPTURE_ROOT}"
        info "capture root source: ${CAPTURE_ROOT_SOURCE}"
        info "capture root fallback reason: ${CAPTURE_ROOT_FALLBACK_REASON}"
    } 2>&1 | tee -a "${preflight_log}"

    for command in ip ping pgrep systemctl chronyc journalctl timeout tcpdump \
            gpioinfo taskset ethtool arv-tool-0.8 python3 awk sed grep df dd mktemp \
            setsid stdbuf tee sudo flock ps tr env realpath findmnt nstat \
            readlink fuser; do
        require_command "${command}"
    done
    source_ros
    require_command ros2
    [[ -r "${QOS_FILE}" ]] || die "missing rosbag QoS file: ${QOS_FILE}"
    [[ -r "${QOS_CHECK_SCRIPT}" ]] ||
        die "missing ROS endpoint QoS checker: ${QOS_CHECK_SCRIPT}"
    [[ -r "${GUARD_SCRIPT}" ]] || die "missing capture guard: ${GUARD_SCRIPT}"
    [[ -r "${PHC_HEALTH_SCRIPT}" ]] ||
        die "missing PHC health classifier: ${PHC_HEALTH_SCRIPT}"

    [[ -r "${VALIDATOR_SCRIPT}" ]] ||
        die "missing capture validator: ${VALIDATOR_SCRIPT}"
    [[ -r "${SUMMARY_SCRIPT}" ]] ||
        die "missing capture run summarizer: ${SUMMARY_SCRIPT}"
    validate_bag_topic_configuration

    sudo -v || die "sudo authentication failed"

    check_no_capture_conflicts 2>&1 | tee -a "${preflight_log}"
    check_serial_inputs 2>&1 | tee -a "${preflight_log}"

    if [[ "${AUTO_CONFIGURE_CAMERA_NETWORK}" == "1" ]]; then
        info "restoring only approved ${CAMERA_INTERFACE} MTU/address/route"
        configure_camera_network
    fi

    {
        check_interface "${LIDAR_INTERFACE}" \
            "${LIDAR_HOST_IPV4}/${LIDAR_HOST_PREFIX}" \
            "${LIDAR_IP}" "${LIDAR_HOST_IPV4}" "LiDAR"
        check_interface "${CAMERA_INTERFACE}" \
            "${CAMERA_HOST_IPV4}/${CAMERA_HOST_PREFIX}" \
            "${CAMERA_IP}" "${CAMERA_HOST_IPV4}" "Camera"
        check_camera_link_speed
        check_camera_packet_transport_contract
        check_camera_receive_buffer_capacity
        check_time_sync
        check_camera_and_gpio
        check_storage "${duration_s}"
    } 2>&1 | tee -a "${preflight_log}"

    ros2 pkg executables seyond |
        grep -Fx 'seyond seyond_node' >/dev/null ||
        die "seyond_node is not visible after sourcing overlays"
    ros2 interface show hikrobot_ct020_interfaces/msg/TriggerEvent \
        >/dev/null || die "TriggerEvent interface is not built"
    ros2 interface show \
        hikrobot_ct020_interfaces/msg/FrameTriggerAssociation \
        >/dev/null || die "FrameTriggerAssociation interface is not built"
    ros2 interface show autohar_data_capture_interfaces/msg/GnssRmc \
        >/dev/null || die "GnssRmc interface is not built"
    ros2 interface show autohar_data_capture_interfaces/msg/GnssNav \
        >/dev/null || die "GnssNav interface is not built"
    ros2 interface show autohar_data_capture_interfaces/msg/GnssRaw \
        >/dev/null || die "GnssRaw interface is not built"
    ros2 pkg executables autohar_gnss_driver |
        grep -Fx 'autohar_gnss_driver gnss_receiver_node' >/dev/null ||
        die "GNSS receiver executable is not installed; rebuild workspace"
    ros2 pkg executables autohar_capture_guard |
        grep -Fx 'autohar_capture_guard capture_guard' >/dev/null ||
        die "capture guard executable is not installed; rebuild workspace"
    ros2 pkg executables autohar_qos_probe |
        grep -Fx 'autohar_qos_probe check_topic_qos' >/dev/null ||
        die "QoS probe executable is not installed; rebuild workspace"
    ros2 pkg executables hikrobot_ct020_trigger |
        grep -Fx 'hikrobot_ct020_trigger ct020_gpio_trigger_node' >/dev/null ||
        die "CT020 GPIO trigger executable is not installed; rebuild workspace"
    ros2 pkg executables hipnuc_hi14_driver |
        grep -Fx 'hipnuc_hi14_driver hi14_driver_node' >/dev/null ||
        die "HI14 driver executable is not installed; rebuild workspace"
    ros2 pkg prefix "${CAMERA_RMW_IMPLEMENTATION}" >/dev/null ||
        die "camera RMW ${CAMERA_RMW_IMPLEMENTATION} is not installed"
    python3 -c 'import rclpy, serial, yaml; import autohar_capture_guard; import autohar_data_capture_interfaces; import autohar_gnss_driver; import autohar_qos_probe; import hikrobot_ct020_interfaces; import hikrobot_ct020_trigger' ||
        die "Python ROS/custom-message/PyYAML imports failed"
    validate_camera_capture_qos_contract ||
        die "camera capture QoS contract is stale or inconsistent; rebuild before capture"
    local launch_args bag_help topic_echo_help
    launch_args=$(ros2 launch hikrobot_ct020_driver \
        ct020_hardware_trigger.launch.py --show-args 2>&1) ||
        die "CT020 hardware-trigger launch is not installed"
    grep -q 'start_enabled' <<<"${launch_args}" ||
        die "installed CT020 launch is stale; rebuild hikrobot packages"
    grep -q 'device_id' <<<"${launch_args}" ||
        die "installed CT020 launch lacks fixed device-id support; rebuild"
    grep -q 'child_exit_shutdown_v1' <<<"${launch_args}" ||
        die "installed CT020 launch lacks child-exit shutdown contract; rebuild"
    grep -q 'cpu_affinity' <<<"${launch_args}" ||
        die "installed CT020 launch lacks CPU-affinity override; rebuild"
    grep -q 'supervisor_stop_file' <<<"${launch_args}" ||
        die "installed CT020 launch lacks local stop-file gating; rebuild"
    grep -q 'guard_fault_file' <<<"${launch_args}" ||
        die "installed CT020 launch lacks local guard-fault gating; rebuild"
    grep -q 'minimum_packet_size' <<<"${launch_args}" ||
        die "installed CT020 launch lacks GVSP packet-size readback contract; rebuild"
    grep -q 'publish_queue_depth' <<<"${launch_args}" ||
        die "installed CT020 launch lacks bounded publish-queue overrides; rebuild"
    bag_help=$(ros2 bag record --help)
    grep -q -- '--qos-profile-overrides-path' <<<"${bag_help}" ||
        die "rosbag2 lacks QoS override support"
    grep -q -- '--max-bag-size' <<<"${bag_help}" ||
        die "rosbag2 lacks bag splitting support"
    grep -q -- '--max-cache-size' <<<"${bag_help}" ||
        die "rosbag2 lacks explicit cache-size support"
    topic_echo_help=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        ros2 topic echo --help 2>&1) ||
        die "ros2 topic echo help failed or timed out"
    grep -q -- '--qos-reliability' <<<"${topic_echo_help}" ||
        die "ros2 topic echo lacks explicit reliability support"
    grep -q -- '--qos-durability' <<<"${topic_echo_help}" ||
        die "ros2 topic echo lacks explicit durability support"

    if [[ "${REQUIRE_CAMERA_INTRINSICS}" == "1" ]]; then
        [[ -s "${CAMERA_INFO_FILE}" ]] ||
            die "camera intrinsics required but missing: ${CAMERA_INFO_FILE}"
    elif [[ ! -s "${CAMERA_INFO_FILE}" ]]; then
        warn "camera intrinsics are pending; raw collection is allowed"
    fi
    warn "LiDAR-camera extrinsics state: ${LIDAR_CAMERA_EXTRINSICS_STATE}"
    ok "preflight passed; no trigger pulse has been emitted"
}

write_manifest() {
    local requested_duration_s=${1:-0}
    local manifest="${SESSION_DIR}/manifest.txt"
    local capture_filesystem
    capture_filesystem=$(findmnt -T "${CAPTURE_ROOT}" -n \
        -o TARGET,SOURCE,FSTYPE,MAJ:MIN) ||
        die "cannot record capture filesystem identity"
    mkdir -p "${SESSION_DIR}/config_snapshot" "${SESSION_DIR}/logs"
    cp -a "${CONFIG_FILE}" "${SESSION_DIR}/config_snapshot/capture.env"
    cp -a "${QOS_FILE}" "${SESSION_DIR}/config_snapshot/rosbag_qos.yaml"
    cp -a "${PHC_HEALTH_SCRIPT}" \
        "${SESSION_DIR}/config_snapshot/phc_health.py"
    cp -a "${QOS_CHECK_SCRIPT}" \
        "${SESSION_DIR}/config_snapshot/check_topic_qos.py"
    cp -a "${GUARD_SCRIPT}" \
        "${SESSION_DIR}/config_snapshot/capture_guard.py"
    cp -a "${VALIDATOR_SCRIPT}" \
        "${SESSION_DIR}/config_snapshot/validate_capture.py"
    cp -a "${SUMMARY_SCRIPT}" \
        "${SESSION_DIR}/config_snapshot/summarize_capture.py"
    cp -a "${BASH_SOURCE[0]}" \
        "${SESSION_DIR}/config_snapshot/sync_capture.sh"
    cp -a "${AUTOHAR_WS}/src/hikrobot_ct020_driver/hikrobot_ct020_driver/driver_node.py" \
        "${SESSION_DIR}/config_snapshot/ct020_driver_node.py"
    cp -a "${AUTOHAR_WS}/src/hikrobot_ct020_trigger/hikrobot_ct020_trigger/gpio_trigger_node.py" \
        "${SESSION_DIR}/config_snapshot/ct020_gpio_trigger_node.py"
    cp -a "${AUTOHAR_WS}/src/hikrobot_ct020_driver/launch/ct020_hardware_trigger.launch.py" \
        "${SESSION_DIR}/config_snapshot/ct020_hardware_trigger.launch.py"
    cp -a "${AUTOHAR_WS}/src/hipnuc_hi14_driver/hipnuc_hi14_driver/driver_node.py" \
        "${SESSION_DIR}/config_snapshot/hi14_driver_node.py"
    cp -a "${AUTOHAR_WS}/src/hipnuc_hi14_driver/config/hi14_params.yaml" \
        "${SESSION_DIR}/config_snapshot/hi14_params.yaml"
    cp -a "${AUTOHAR_WS}/src/autohar_gnss_driver/autohar_gnss_driver/gnss_receiver_node.py" \
        "${SESSION_DIR}/config_snapshot/gnss_receiver_node.py"
    cp -a "${AUTOHAR_WS}/src/autohar_gnss_driver/autohar_gnss_driver/gnss_protocol.py" \
        "${SESSION_DIR}/config_snapshot/gnss_protocol.py"

    cp -a "${AUTOHAR_WS}/src/hikrobot_ct020_driver/config/ct020_params.yaml" \
        "${SESSION_DIR}/config_snapshot/"
    cp -a "${AUTOHAR_WS}/src/hikrobot_ct020_trigger/config/ct020_trigger_params.yaml" \
        "${SESSION_DIR}/config_snapshot/"
    cp -a "${AUTOHAR_WS}/src/pkg_harvester_description/config/extrinsics.yaml" \
        "${SESSION_DIR}/config_snapshot/extrinsics_UNVERIFIED.yaml"
    if [[ -s "${CAMERA_INFO_FILE}" ]]; then
        cp -a "${CAMERA_INFO_FILE}" \
            "${SESSION_DIR}/config_snapshot/ct020_camera_info.yaml"
    fi

    {
        echo "schema_version=1"
        echo "capture_contract_schema=6"
        echo "session_dir=${SESSION_DIR}"
        echo "effective_capture_root=${CAPTURE_ROOT}"
        echo "capture_root_source=${CAPTURE_ROOT_SOURCE}"
        echo "capture_root_fallback_reason=${CAPTURE_ROOT_FALLBACK_REASON}"
        echo "capture_filesystem=${capture_filesystem}"
        echo "requested_duration_s=${requested_duration_s}"
        echo "created_utc=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)"
        echo "hostname=$(hostname)"
        echo "user=$(id -un)"
        echo "ros_domain_id=${ROS_DOMAIN_ID:-0}"
        echo "rmw_implementation=${RMW_IMPLEMENTATION:-default}"
        echo "gnss_time_source=RMC_UTC_and_NAV_device_UTC_without_verified_PPS"
        echo "imu_device=${IMU_DEVICE}"
        echo "imu_baud=${IMU_BAUD}"
        echo "gnss_com2_device=${GNSS_COM2_DEVICE}"
        echo "gnss_com2_baud=${GNSS_COM2_BAUD}"
        echo "gnss_nav_device=${GNSS_NAV_DEVICE}"
        echo "gnss_nav_baud=${GNSS_NAV_BAUD}"
        echo "gnss_nav_crc_policy=not_evaluated_by_operator_requirement"
        echo "gnss_antenna_setup=dual_antenna"
        echo "gnss_heading_flag_semantics=raw_receiver_value_not_antenna_count"
        echo "lidar_frame_stamp=scan_start_PTP_domain"
        echo "lidar_point_timestamp=absolute_per_point_time"
        echo "camera_stamp=post_gpiod_set_high_CLOCK_REALTIME_software_stamp"
        echo "camera_exposure_time_us=${CAMERA_EXPOSURE_TIME_US}"
        echo "camera_trigger_to_exposure_delay=unmeasured"
        echo "lidar_camera_extrinsics=${LIDAR_CAMERA_EXTRINSICS_STATE}"
        echo "camera_intrinsics_file=${CAMERA_INFO_FILE}"
        if [[ -s "${CAMERA_INFO_FILE}" ]]; then
            echo "camera_intrinsics_present=true"
        else
            echo "camera_intrinsics_present=false"
        fi
        echo "camera_frequency_hz=${CAMERA_FREQUENCY_HZ}"
        echo "camera_capture_qos=RELIABLE_VOLATILE_KEEP_LAST_depth_${CAMERA_CAPTURE_QOS_DEPTH}"
        echo "camera_aravis_buffers=${CAMERA_ARAVIS_BUFFER_COUNT}"
        echo "camera_aravis_socket_buffer_bytes=${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}"
        echo "net_core_rmem_max=$(cat /proc/sys/net/core/rmem_max 2>/dev/null || true)"
        echo "net_core_rmem_default=$(cat /proc/sys/net/core/rmem_default 2>/dev/null || true)"
        echo "allow_live_view_load=${ALLOW_LIVE_VIEW_LOAD}"
        echo "camera_publish_queue_depth=${CAMERA_PUBLISH_QUEUE_DEPTH}"
        echo "camera_publish_queue_max_age_s=${CAMERA_PUBLISH_QUEUE_MAX_AGE_S}"
        echo "camera_rmw_implementation=${CAMERA_RMW_IMPLEMENTATION}"
        echo "camera_fastdds_publication_mode=${CAMERA_RMW_PUBLICATION_MODE}"
        echo "camera_fastdds_use_qos_from_xml=${CAMERA_RMW_USE_QOS_FROM_XML}"
        echo "rosbag_max_cache_size_bytes=${ROSBAG_MAX_CACHE_SIZE_BYTES}"
        echo "camera_dds_recorder_settle_s=${CAMERA_DDS_RECORDER_SETTLE_S}"
        echo "estimated_raw_storage_gib_per_hour=$(estimated_capture_rate_gib_hour)"
        echo
        echo "=== git revision/status ==="
        git -C "${AUTOHAR_WS}" rev-parse HEAD 2>&1 || true
        timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
            git -C "${AUTOHAR_WS}" status --short 2>&1 || \
            echo "git_status=unavailable_or_timeout"
        echo
        echo "=== kernel/OS ==="
        uname -a
        cat /etc/os-release
        echo
        echo "=== network ==="
        ip -br link show "${LIDAR_INTERFACE}"
        ip -br addr show "${LIDAR_INTERFACE}"
        ip route get "${LIDAR_IP}"
        ip -br link show "${CAMERA_INTERFACE}"
        ip -br addr show "${CAMERA_INTERFACE}"
        ip route get "${CAMERA_IP}"
        echo
        echo "=== time sync ==="
        chronyc sources -v
        chronyc tracking
        pgrep -a -x ptp4l
        pgrep -a -x phc2sys
        sudo -n journalctl -u phc2sys -n 10 --no-pager
        echo
        echo "=== serial inputs ==="
        ls -l "${IMU_DEVICE}" "${GNSS_COM2_DEVICE}" "${GNSS_NAV_DEVICE}"
        readlink -f "${IMU_DEVICE}"
        readlink -f "${GNSS_COM2_DEVICE}"
        readlink -f "${GNSS_NAV_DEVICE}"
        sudo -n fuser -v "${IMU_DEVICE}" "${GNSS_COM2_DEVICE}" \
            "${GNSS_NAV_DEVICE}" || true
        echo
        echo "=== camera ==="
        timeout 10 arv-tool-0.8
        timeout 10 arv-tool-0.8 control LineSelector=Line0 LineStatus
        gpioinfo "${GPIO_CHIP}" | grep -E \
            "line[[:space:]]+${GPIO_LINE}:"
    } >"${manifest}" 2>&1
}



write_session_context() {
    local context="${SESSION_DIR}/session_context.env"
    local tmp="${context}.tmp.$$"
    {
        printf 'schema_version=1\n'
        printf 'capture_contract_schema=6\n'
        printf 'session_dir=%s\n' "${SESSION_DIR}"
        printf 'effective_capture_root=%s\n' "${CAPTURE_ROOT}"
        printf 'capture_root_source=%s\n' "${CAPTURE_ROOT_SOURCE}"
        printf 'capture_root_fallback_reason=%s\n' \
            "${CAPTURE_ROOT_FALLBACK_REASON}"
        printf 'requested_duration_s=%s\n' "$1"
        printf 'created_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)"
        printf 'hostname=%s\n' "$(hostname)"
        printf 'user=%s\n' "$(id -un)"
        printf 'ros_domain_id=%s\n' "${ROS_DOMAIN_ID:-0}"
        printf 'rmw_implementation=%s\n' \
            "${RMW_IMPLEMENTATION:-default}"
        printf 'lidar_interface=%s\n' "${LIDAR_INTERFACE}"
        printf 'lidar_host_ipv4=%s\n' "${LIDAR_HOST_IPV4}"
        printf 'lidar_ipv4=%s\n' "${LIDAR_IP}"
        printf 'camera_interface=%s\n' "${CAMERA_INTERFACE}"
        printf 'camera_host_ipv4=%s\n' "${CAMERA_HOST_IPV4}"
        printf 'camera_ipv4=%s\n' "${CAMERA_IP}"
        printf 'imu_device=%s\n' "${IMU_DEVICE}"
        printf 'imu_baud=%s\n' "${IMU_BAUD}"
        printf 'gnss_com2_device=%s\n' "${GNSS_COM2_DEVICE}"
        printf 'gnss_device=%s\n' "${GNSS_COM2_DEVICE}"
        printf 'gnss_com2_baud=%s\n' "${GNSS_COM2_BAUD}"
        printf 'gnss_nav_device=%s\n' "${GNSS_NAV_DEVICE}"
        printf 'gnss_nav_baud=%s\n' "${GNSS_NAV_BAUD}"
        printf 'gpio_chip=%s\n' "${GPIO_CHIP}"
        printf 'gpio_line=%s\n' "${GPIO_LINE}"
        printf 'camera_frequency_hz=%s\n' "${CAMERA_FREQUENCY_HZ}"
        printf 'camera_exposure_time_us=%s\n' "${CAMERA_EXPOSURE_TIME_US}"
        printf 'camera_aravis_socket_buffer_bytes=%s\n' \
            "${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}"
        printf 'net_core_rmem_max=%s\n' \
            "$(cat /proc/sys/net/core/rmem_max 2>/dev/null || true)"
        printf 'net_core_rmem_default=%s\n' \
            "$(cat /proc/sys/net/core/rmem_default 2>/dev/null || true)"
        printf 'allow_live_view_load=%s\n' "${ALLOW_LIVE_VIEW_LOAD}"
        printf 'defer_validation=%s\n' "${DEFER_VALIDATION}"
        printf 'host_interference_monitor=process_identity_journal_plus_host_load_observation_only\n'
        printf 'host_interference_fatal_policy=none_observation_only\n'
        printf 'host_interference_event_policy=warning_only\n'
        printf 'host_interference_codec_io_policy=warning_only\n'
        printf 'host_interference_poll_period_s=%s\n' \
            "${HOST_INTERFERENCE_POLL_PERIOD_S}"
        printf 'host_interference_log=logs/host_interference.log\n'
        printf 'camera_rmw_implementation=%s\n' \
            "${CAMERA_RMW_IMPLEMENTATION}"
        printf 'camera_link_mtu=%s\n' "${CAMERA_LINK_MTU}"
        printf 'camera_link_mtu_minimum=%s\n' "${CAMERA_MIN_LINK_MTU}"
        printf 'camera_packet_size_requested=%s\n' "${CAMERA_PACKET_SIZE}"
        printf 'camera_packet_size_minimum=%s\n' "${CAMERA_MIN_PACKET_SIZE}"
        printf 'camera_fastdds_publication_mode=%s\n' \
            "${CAMERA_RMW_PUBLICATION_MODE}"
        printf 'gnss_time_source=RMC_UTC_and_NAV_device_UTC_without_verified_PPS\n'
        printf 'gnss_nav_crc_policy=not_evaluated_by_operator_requirement\n'
        printf 'gnss_antenna_setup=dual_antenna\n'
        printf 'camera_stamp=post_gpiod_set_high_CLOCK_REALTIME_software_stamp\n'
        printf 'camera_trigger_to_exposure_delay=unmeasured\n'
        printf 'lidar_camera_extrinsics=%s\n' \
            "${LIDAR_CAMERA_EXTRINSICS_STATE}"
    } >"${tmp}" && mv -f -- "${tmp}" "${context}"
}

capture_camera_network_snapshot() {
    local label=$1
    local raw="${SESSION_DIR}/logs/camera_network_${label}.log"
    local values="${SESSION_DIR}/logs/camera_network_${label}.env"
    local tmp="${values}.tmp.$$"
    local statistics="/sys/class/net/${CAMERA_INTERFACE}/statistics"
    local key path value nstat_output ethtool_stats_output
    local rmem_max rmem_default link_mtu link_max_mtu fifo_overflow
    local values_written=0
    mkdir -p "${SESSION_DIR}/logs"
    nstat_output=$(nstat -az UdpInErrors UdpRcvbufErrors 2>&1 || true)
    rmem_max=$(cat /proc/sys/net/core/rmem_max 2>/dev/null || true)
    rmem_default=$(cat /proc/sys/net/core/rmem_default 2>/dev/null || true)
    link_mtu=$(cat "/sys/class/net/${CAMERA_INTERFACE}/mtu" 2>/dev/null || true)
    link_max_mtu=$(camera_link_max_mtu)
    ethtool_stats_output=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        ethtool -S "${CAMERA_INTERFACE}" 2>&1 || true)
    fifo_overflow=$(awk -F: '
        {
            key=$1; value=$2
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", key)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", value)
            if (key == "mmc_rx_fifo_overflow" && value ~ /^[0-9]+$/) {
                print value; exit
            }
        }' <<<"${ethtool_stats_output}")
    {
        printf 'captured_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)"
        printf 'interface=%s\n' "${CAMERA_INTERFACE}"
        printf 'aravis_requested_socket_buffer_bytes=%s\n' \
            "${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}"
        printf 'net_core_rmem_max=%s\n' "${rmem_max}"
        printf 'net_core_rmem_default=%s\n' "${rmem_default}"
        printf 'link_mtu=%s\n' "${link_mtu}"
        printf 'link_max_mtu=%s\n' "${link_max_mtu}"
        if [[ "${fifo_overflow}" =~ ^[0-9]+$ ]]; then
            printf 'mmc_rx_fifo_overflow=%s\n' "${fifo_overflow}"
        else
            printf 'mmc_rx_fifo_overflow=unavailable\n'
        fi
        for key in UdpInErrors UdpRcvbufErrors; do
            value=$(awk -v wanted="${key}" \
                '$1 == wanted && $2 ~ /^[0-9]+$/ {print $2; exit}' \
                <<<"${nstat_output}")
            if [[ "${value}" =~ ^[0-9]+$ ]]; then
                printf '%s=%s\n' "${key}" "${value}"
            else
                printf '%s=unavailable\n' "${key}"
            fi
        done
        for path in "${statistics}"/*; do
            [[ -r "${path}" ]] || continue
            key=$(basename -- "${path}")
            value=$(cat "${path}" 2>/dev/null || true)
            [[ "${value}" =~ ^[0-9]+$ ]] || continue
            printf '%s=%s\n' "${key}" "${value}"
        done
    } >"${tmp}" && mv -f -- "${tmp}" "${values}" && values_written=1 || {
        rm -f -- "${tmp}"
        if [[ "${label}" == "start" ]]; then
            red "[FAIL] camera network counter snapshot failed: ${label}"
            RUN_FAILED=1
        else
            runtime_issue_begin camera_receive_path \
                "camera network end snapshot failed"
        fi
    }
    {
        printf 'captured_utc=%s interface=%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)" "${CAMERA_INTERFACE}"
        ip -s -s link show dev "${CAMERA_INTERFACE}" 2>&1 || true
        ip -br addr show dev "${CAMERA_INTERFACE}" 2>&1 || true
        ip route get "${CAMERA_IP}" 2>&1 || true
        ethtool "${CAMERA_INTERFACE}" 2>&1 || true
        ethtool -i "${CAMERA_INTERFACE}" 2>&1 || true
        printf '%s\n' "${ethtool_stats_output}"
        printf '%s\n' "${nstat_output}"
        cat /proc/net/softnet_stat 2>&1 || true
    } >"${raw}"
    if [[ "${values_written}" != "1" ]]; then
        return 1
    fi
    if [[ ! "${fifo_overflow}" =~ ^[0-9]+$ ]]; then
        if [[ "${label}" == "start" ]]; then
            red "[FAIL] camera MAC RX FIFO counter unavailable in ${label} snapshot"
            RUN_FAILED=1
        else
            runtime_issue_begin camera_receive_path \
                "camera MAC RX FIFO counter unavailable in end snapshot"
        fi
        return 1
    fi
    if [[ "${label}" == "start" ]]; then
        CAMERA_RX_FIFO_OVERFLOW_BASELINE=${fifo_overflow}
        CAMERA_RX_FIFO_OVERFLOW_RUNTIME_LAST=${fifo_overflow}
    elif [[ "${CAMERA_RX_FIFO_OVERFLOW_BASELINE}" =~ ^[0-9]+$ ]]; then
        if (( fifo_overflow < CAMERA_RX_FIFO_OVERFLOW_BASELINE )); then
            runtime_issue_begin camera_receive_path \
                "camera MAC RX FIFO counter reset during capture"
        elif (( fifo_overflow > CAMERA_RX_FIFO_OVERFLOW_BASELINE )); then
            runtime_issue_begin camera_receive_path \
                "camera MAC RX FIFO overflow delta=$((fifo_overflow - CAMERA_RX_FIFO_OVERFLOW_BASELINE))"
        fi
    fi
}

write_run_summary() {
    local snapshot="${SESSION_DIR}/shutdown_result.env"
    local summary="${SESSION_DIR}/run_summary.log"
    local tmp="${snapshot}.tmp.$$"
    [[ -n "${SESSION_DIR}" && -d "${SESSION_DIR}" ]] || return 0
    if [[ -s "${SHUTDOWN_RESULT_FILE}" &&
            "${SHUTDOWN_RESULT_FILE}" != "${snapshot}" ]]; then
        cp -a -- "${SHUTDOWN_RESULT_FILE}" "${tmp}" 2>/dev/null && \
            mv -f -- "${tmp}" "${snapshot}" || rm -f -- "${tmp}"
    fi
    if python3 "${SUMMARY_SCRIPT}" --session "${SESSION_DIR}" \
            --output "${summary}" >/dev/null 2>&1; then
        info "run summary: ${summary}"
        return 0
    fi
    {
        printf '# AutoHar capture summary generation failed\n'
        printf 'session_dir=%s\n' "${SESSION_DIR}"
        printf 'stop_reason=%s\n' "${STOP_REASON}"
        printf 'generation_error=summarize_capture.py failed\n'
        for key in VALIDATION_PENDING VALIDATED VALIDATED_WITH_GAPS INVALID ABORTED; do
            [[ ! -e "${SESSION_DIR}/${key}" ]] || printf 'final_state=%s\n' "${key}"
        done
    } >"${summary}" 2>/dev/null || true
    if [[ -s "${summary}" ]]; then
        warn "structured run summary failed; minimal fallback saved: ${summary}"
        return 0
    fi
    red "[FAIL] no run summary could be persisted: ${summary}"
    return 1
}

start_process() {
    local label=$1
    local log_file=$2
    local pid_file=$3
    local pgid sid
    shift 3
    info "starting ${label}; log=${log_file}"
    setsid stdbuf -oL -eL "$@" >"${log_file}" 2>&1 &
    LAST_PID=$!
    printf '%s\n' "${LAST_PID}" >"${pid_file}"
    # Only wait long enough for setsid to establish the leader.  Every caller
    # immediately follows this with its existing adaptive topic/READY/QoS gate.
    sleep 0.2
    managed_process_healthy "${LAST_PID}" || {
        stop_group "${LAST_PID}" "failed ${label} startup" 2 || true
        tail -n 50 "${log_file}" >&2 || true
        die "${label} exited during startup"
    }
    pgid=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        ps -o pgid= -p "${LAST_PID}" 2>/dev/null |
        awk '{print $1}' || true)
    sid=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        ps -o sid= -p "${LAST_PID}" 2>/dev/null |
        awk '{print $1}' || true)
    if [[ "${pgid}" != "${LAST_PID}" || "${sid}" != "${LAST_PID}" ]]; then
        if [[ "${pgid}" == "${LAST_PID}" ]]; then
            stop_group "${LAST_PID}" "mis-grouped ${label}" 2 || true
        else
            stop_direct_process "${LAST_PID}" "mis-grouped ${label}" || true
        fi
        die "${label} did not start in an isolated session/process group"
    fi
}

run_interruptible_logged() {
    local output=$1
    local timeout_s=$2
    local label=$3
    local deadline status=0
    shift 3
    setsid stdbuf -oL -eL "$@" >"${output}" 2>&1 &
    CONTROL_PID=$!
    CONTROL_LABEL=${label}
    deadline=$(( $(date +%s) + timeout_s ))
    while group_alive "${CONTROL_PID}"; do
        if [[ "${STOP_REQUESTED}" != "0" ]]; then
            if stop_group "${CONTROL_PID}" "${CONTROL_LABEL}" 1; then
                CONTROL_PID=""
            fi
            return 130
        fi
        if (( $(date +%s) >= deadline )); then
            if stop_group "${CONTROL_PID}" \
                    "timed-out ${CONTROL_LABEL}" 1; then
                CONTROL_PID=""
            fi
            return 124
        fi
        sleep 0.1 || true
    done
    if ! leader_reapable "${CONTROL_PID}"; then
        red "[FAIL] ${CONTROL_LABEL} exited its group but its leader state is uncertain"
        RUN_FAILED=1
        return 125
    fi
    wait "${CONTROL_PID}" || status=$?
    CONTROL_PID=""
    return "${status}"
}

wait_for_lidar_message() {
    local output="${SESSION_DIR}/logs/lidar_first_header.log"
    local fields_output="${SESSION_DIR}/logs/lidar_fields.log"
    local fields_error="${SESSION_DIR}/logs/lidar_fields_error.log"
    timeout "${STARTUP_TIMEOUT_S}" ros2 topic echo "${LIDAR_TOPIC}" \
        sensor_msgs/msg/PointCloud2 \
        --field header --once >"${output}" 2>&1 || {
        cat "${output}" >&2 || true
        die "no LiDAR PointCloud2 message within ${STARTUP_TIMEOUT_S}s"
    }
    grep -q 'stamp:' "${output}" || die "LiDAR first message has no header stamp"
    local timestamp_filter="len([f for f in m if f.name == 'timestamp']) == 1 and len([f for f in m if f.name == 'timestamp' and f.datatype == 8 and f.count == 1]) == 1"
    timeout "${STARTUP_TIMEOUT_S}" ros2 topic echo "${LIDAR_TOPIC}" \
        sensor_msgs/msg/PointCloud2 --field fields \
        --filter "${timestamp_filter}" --once \
        >"${fields_output}" 2>"${fields_error}" || {
        timeout "${RUNTIME_COMMAND_TIMEOUT_S}" ros2 topic echo \
            "${LIDAR_TOPIC}" sensor_msgs/msg/PointCloud2 \
            --field fields --once \
            >"${fields_output}" 2>&1 || true
        cat "${fields_error}" >&2 || true
        cat "${fields_output}" >&2 || true
        die "no LiDAR message with exactly one FLOAT64[1] timestamp field within ${STARTUP_TIMEOUT_S}s"
    }
    ok "LiDAR topic is live: ${LIDAR_TOPIC}"
}

wait_for_camera_ready() {
    local output="${SESSION_DIR}/logs/camera_ready.log"
    local last_output="${SESSION_DIR}/logs/camera_ready_last.log"
    # The transient-local topic intentionally starts at false while the
    # camera opens and completes its quiet-window check.  Make --once stop
    # only on the first true sample instead of rejecting that startup state.
    timeout "${STARTUP_TIMEOUT_S}" ros2 topic echo \
        /camera/hardware_trigger_ready \
        std_msgs/msg/Bool \
        --qos-reliability reliable \
        --qos-durability transient_local \
        --filter 'm.data == True' \
        --once >"${output}" 2>&1 || {
        timeout "${RUNTIME_COMMAND_TIMEOUT_S}" ros2 topic echo \
            /camera/hardware_trigger_ready \
            std_msgs/msg/Bool \
            --qos-reliability reliable \
            --qos-durability transient_local \
            --once >"${last_output}" 2>&1 || true
        cat "${output}" >&2 || true
        cat "${last_output}" >&2 || true
        die "camera did not publish hardware_trigger_ready=true within ${STARTUP_TIMEOUT_S}s"
    }
    grep -Eq 'data:[[:space:]]*true' "${output}" || {
        cat "${output}" >&2
        die "camera ready value is not true"
    }
    ok "camera is armed and quiet; DO3 remains disabled/low"
}

require_reliable_camera_publishers() {
    local topic
    for topic in /camera/image_raw /camera/camera_info \
            /camera/unassociated_image_raw \
            /camera/unassociated_camera_info; do
        timeout "$(( STARTUP_TIMEOUT_S + 2 ))" ros2 run \
            autohar_qos_probe check_topic_qos \
            --topic "${topic}" \
            --endpoint publisher \
            --node-regex '/?ct020_camera_driver' \
            --min-depth "${CAMERA_CAPTURE_QOS_DEPTH}" \
            --timeout-s "${STARTUP_TIMEOUT_S}" ||
            die "camera publisher QoS is stale/incompatible on ${topic}; rebuild hikrobot_ct020_driver"
    done
    ok "camera synchronized/evidence publishers offer RELIABLE depth ${CAMERA_CAPTURE_QOS_DEPTH}"
}

require_reliable_recorder_camera_subscriptions() {
    local topic
    for topic in /camera/image_raw /camera/camera_info \
            /camera/unassociated_image_raw \
            /camera/unassociated_camera_info; do
        timeout "$(( STARTUP_TIMEOUT_S + 2 ))" ros2 run \
            autohar_qos_probe check_topic_qos \
            --topic "${topic}" \
            --endpoint subscription \
            --node-regex '/?rosbag2_recorder(?:_[A-Za-z0-9-]+)?' \
            --min-depth "${CAMERA_CAPTURE_QOS_DEPTH}" \
            --timeout-s "${STARTUP_TIMEOUT_S}" ||
            die "rosbag recorder did not request RELIABLE depth ${CAMERA_CAPTURE_QOS_DEPTH} on ${topic}"
    done
    ok "rosbag synchronized/evidence subscriptions request RELIABLE depth ${CAMERA_CAPTURE_QOS_DEPTH}"
}

require_reliable_camera_sync_endpoint() {
    local topic=$1
    local endpoint=$2
    local node_regex=$3
    local label=$4
    timeout "$(( STARTUP_TIMEOUT_S + 2 ))" ros2 run \
        autohar_qos_probe check_topic_qos \
        --topic "${topic}" \
        --endpoint "${endpoint}" \
        --node-regex "${node_regex}" \
        --min-depth "${CAMERA_CAPTURE_QOS_DEPTH}" \
        --timeout-s "${STARTUP_TIMEOUT_S}" ||
        die "${label} QoS endpoint is missing, duplicated or incompatible on ${topic}"
}

require_camera_sync_endpoints() {
    require_reliable_camera_sync_endpoint \
        /camera/trigger_event publisher '/?ct020_gpio_trigger' \
        'camera trigger publisher'
    require_reliable_camera_sync_endpoint \
        /camera/trigger_event subscription '/?ct020_camera_driver' \
        'camera trigger-event subscriber'
    require_reliable_camera_sync_endpoint \
        /camera/frame_trigger_association publisher '/?ct020_camera_driver' \
        'camera association publisher'
    require_reliable_camera_sync_endpoint \
        /camera/frame_trigger_association subscription \
        '/?autohar_sync_capture_guard' 'capture-guard association subscriber'
    require_reliable_camera_sync_endpoint \
        /camera/frame_trigger_association subscription \
        '/?rosbag2_recorder(?:_[A-Za-z0-9-]+)?' \
        'rosbag association subscriber'
    ok "camera trigger/association endpoints request RELIABLE depth ${CAMERA_CAPTURE_QOS_DEPTH}"
}

wait_for_trigger_service() {
    local deadline=$(( $(date +%s) + STARTUP_TIMEOUT_S ))
    while (( $(date +%s) < deadline )); do
        if timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
                ros2 service type /camera/trigger/set_enabled 2>/dev/null |
                grep -q 'std_srvs/srv/SetBool'; then
            return 0
        fi
        sleep 0.25 || true
    done
    die "camera trigger enable service did not appear"
}

expected_topic_type() {
    case "$1" in
        /iv_points) echo 'sensor_msgs/msg/PointCloud2' ;;
        /camera/image_raw) echo 'sensor_msgs/msg/Image' ;;
        /camera/camera_info) echo 'sensor_msgs/msg/CameraInfo' ;;
        /camera/unassociated_image_raw) echo 'sensor_msgs/msg/Image' ;;
        /camera/unassociated_camera_info) echo 'sensor_msgs/msg/CameraInfo' ;;
        /camera/trigger_event)
            echo 'hikrobot_ct020_interfaces/msg/TriggerEvent' ;;
        /camera/frame_trigger_association)
            echo 'hikrobot_ct020_interfaces/msg/FrameTriggerAssociation' ;;
        /camera/hardware_trigger_ready) echo 'std_msgs/msg/Bool' ;;
        /imu/data) echo 'sensor_msgs/msg/Imu' ;;
        /gnss/rmc)
            echo 'autohar_data_capture_interfaces/msg/GnssRmc' ;;
        /gnss/nav)
            echo 'autohar_data_capture_interfaces/msg/GnssNav' ;;
        /gnss/nav/raw)
            echo 'autohar_data_capture_interfaces/msg/GnssRaw' ;;
        /diagnostics) echo 'diagnostic_msgs/msg/DiagnosticArray' ;;
        /rosout) echo 'rcl_interfaces/msg/Log' ;;
        /parameter_events) echo 'rcl_interfaces/msg/ParameterEvent' ;;
        /tf|/tf_static) echo 'tf2_msgs/msg/TFMessage' ;;
        *) return 1 ;;
    esac
}

topic_is_required() {
    case "$1" in
        /iv_points|/camera/image_raw|/camera/camera_info)
            return 0 ;;
        /camera/unassociated_image_raw|/camera/unassociated_camera_info)
            return 0 ;;
        /camera/trigger_event|/camera/frame_trigger_association)
            return 0 ;;
        /camera/hardware_trigger_ready|/imu/data|/gnss/rmc|/gnss/nav)
            return 0 ;;
        /gnss/nav/raw|/diagnostics)
            return 0 ;;
        *) return 1 ;;
    esac
}

validate_bag_topic_configuration() {
    local -a configured required
    local topic
    local -A seen=()
    read -r -a configured <<<"${BAG_TOPICS}"
    read -r -a required <<<"${REQUIRED_BAG_TOPICS}"
    for topic in "${configured[@]}"; do
        [[ -z "${seen[${topic}]+present}" ]] ||
            die "BAG_TOPICS contains duplicate topic: ${topic}"
        seen["${topic}"]=1
        expected_topic_type "${topic}" >/dev/null ||
            die "BAG_TOPICS contains unsupported topic: ${topic}"
    done
    for topic in "${required[@]}"; do
        [[ -n "${seen[${topic}]+present}" ]] ||
            die "BAG_TOPICS is missing required topic: ${topic}"
    done
}

published_topic_has_type() {
    local topic=$1
    local expected=$2
    local actual topic_info
    topic_info=$(timeout 3 ros2 topic info "${topic}" 2>/dev/null) ||
        return 1
    actual=$(sed -nE 's/^Type:[[:space:]]*//p' <<<"${topic_info}" |
        head -n 1)
    [[ "${actual}" == "${expected}" ]] || return 1
    grep -Eq 'Publisher count:[[:space:]]*[1-9][0-9]*' \
        <<<"${topic_info}"
}

wait_for_published_topic() {
    local topic=$1
    local expected=$2
    local deadline=$(( $(date +%s) + STARTUP_TIMEOUT_S ))
    while (( $(date +%s) < deadline )); do
        published_topic_has_type "${topic}" "${expected}" && return 0
        startup_checkpoint
        sleep 0.25 || true
    done
    die "required publisher/type missing: ${topic} (${expected})"
}

recorder_subscriptions_ready() {
    local -a required_topics=("$@")
    local node_list node node_info topic expected
    node_list=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        ros2 node list 2>/dev/null) || return 1
    node=$(grep -E '^/rosbag2_recorder([_[:alnum:]-]*)?$' \
        <<<"${node_list}" | head -n 1 || true)
    [[ -n "${node}" ]] || return 1
    node_info=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        ros2 node info "${node}" 2>/dev/null) || return 1
    for topic in "${required_topics[@]}"; do
        expected=$(expected_topic_type "${topic}") || return 1
        grep -Fq "${topic}: ${expected}" <<<"${node_info}" || return 1
    done
}

wait_for_recorder_subscriptions() {
    local -a required_topics=("$@")
    local deadline=$(( $(date +%s) + STARTUP_TIMEOUT_S ))
    while (( $(date +%s) < deadline )); do
        if recorder_subscriptions_ready "${required_topics[@]}"; then
            ok "rosbag recorder subscribed to every required topic"
            return 0
        fi
        startup_checkpoint
        sleep 0.25 || true
    done
    die "rosbag recorder did not expose every required subscription"
}

guard_health_ready() {
    [[ -s "${HEALTH_FILE}" ]] || return 1
    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        python3 - "${HEALTH_FILE}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding='utf-8') as stream:
    status = json.load(stream)
healthy = (
    status.get('schema_version') == 6
    and status.get('runtime_fault_policy') == 'annotate_and_continue'
    and status.get('camera_ready') is True
    and status.get('capture_started') is False
    and status.get('terminal') is False
    and status.get('faults') == []
    and status.get('lidar_time_fresh_locked') is True
    and int(status.get('lidar_frames_seen_by_guard', 0)) >= 3
    and status.get('aux_sensors_ready') is True
    and int(status.get('imu_messages_seen_by_guard', 0)) >= 2
    and int(status.get('gnss_nav_messages_seen_by_guard', 0)) >= 2
    and int(status.get('gnss_rmc_messages_seen_by_guard', 0)) >= 1
    and int(status.get('gnss_raw_chunks_seen_by_guard', 0)) >= 1
    and bool(status.get('trigger_diagnostics'))
    and bool(status.get('camera_diagnostics'))
)
raise SystemExit(0 if healthy else 1)
PY
}

wait_for_guard_health_ready() {
    local deadline=$(( $(date +%s) + STARTUP_TIMEOUT_S ))
    while (( $(date +%s) < deadline )); do
        guard_health_ready && return 0
        startup_checkpoint
        sleep 0.25 || true
    done
    die "capture guard did not reach ready/no-fault pre-trigger state"
}

final_enable_gate() {
    local -a required_topics=("$@")
    local entry pid label
    wait_for_guard_health_ready
    startup_checkpoint
    runtime_time_sync_healthy ||
        die "final gate: Chrony/PTP health failed"
    runtime_camera_receive_path_healthy ||
        die "final gate: camera MAC RX FIFO counter changed or became unreadable"
    runtime_host_interference_healthy
    recorder_subscriptions_ready "${required_topics[@]}" ||
        die "final gate: recorder lost one or more required subscriptions"
    [[ ! -s "${FAULT_FILE}" ]] ||
        die "final gate: capture guard fault exists"
    for entry in \
            "${LIDAR_PID}:LiDAR" \
            "${CAMERA_PID}:camera/DO3" \
            "${IMU_PID}:HI14" \
            "${GNSS_PID}:GNSS" \
            "${GUARD_PID}:guard" \
            "${RECORDER_PID}:recorder"; do
        pid=${entry%%:*}
        label=${entry#*:}
        managed_process_healthy "${pid}" ||
            die "final gate: ${label} leader/process group is unhealthy"
    done
    guard_health_ready ||
        die "final gate: guard is not ready or has a fault"
    require_camera_sync_endpoints
    startup_checkpoint
    [[ ! -s "${FAULT_FILE}" ]] ||
        die "final gate: capture guard fault appeared"
    startup_checkpoint
    ok "final enable gate passed: groups/guard/PTP/recorder are healthy"
}

enable_camera_trigger() {
    local output="${SESSION_DIR}/logs/trigger_enable.log"
    run_interruptible_logged "${output}" 10 "trigger-enable service" \
        ros2 service call /camera/trigger/set_enabled \
        std_srvs/srv/SetBool '{data: true}' || {
        cat "${output}" >&2 || true
        die "trigger enable service call failed"
    }
    cat "${output}"
    grep -Eqi 'success[=:][[:space:]]*(true|True)' "${output}" ||
        die "trigger enable response was not successful"
    ok "DO3 ${CAMERA_FREQUENCY_HZ}Hz trigger enabled after rosbag recorder startup"
}

request_stop() {
    STOP_REQUESTED=1
    STOP_REASON=${1:-"operator request"}
}

startup_checkpoint() {
    if [[ "${STOP_REQUESTED}" != "0" ]]; then
        RUN_FAILED=1
        die "stop requested during startup: ${STOP_REASON}"
    fi
    if [[ -s "${FAULT_FILE}" ]]; then
        cat "${FAULT_FILE}" >&2 || true
        RUN_FAILED=1
        die "capture guard faulted during startup"
    fi
    if [[ -n "${HOST_INTERFERENCE_LOG_FILE}" ]]; then
        runtime_host_interference_healthy
    fi
}

stop_group() {
    local pid=$1
    local label=$2
    local grace_s=$3
    local index state
    [[ -n "${pid}" ]] || return 0
    if probe_group_state "${pid}"; then
        state=0
    else
        state=$?
    fi
    if [[ "${state}" == "1" ]]; then
        if leader_reapable "${pid}"; then
            wait "${pid}" 2>/dev/null || true
            return 0
        fi
        red "[FAIL] ${label} group is absent but leader ${pid} is not safely reapable"
        RUN_FAILED=1
        return 1
    fi
    if [[ "${state}" == "2" ]]; then
        red "[FAIL] cannot determine ${label} process-group state; no signal was sent"
        RUN_FAILED=1
        return 1
    fi
    info "stopping ${label} with SIGINT"
    kill -INT -- "-${pid}" 2>/dev/null || true
    for ((index=0; index<grace_s*4; index++)); do
        if probe_group_state "${pid}"; then
            state=0
        else
            state=$?
        fi
        [[ "${state}" == "0" ]] || break
        sleep 0.25 || true
    done
    if [[ "${state}" == "2" ]]; then
        red "[FAIL] lost process-group visibility while stopping ${label}"
        RUN_FAILED=1
        return 1
    fi
    if [[ "${state}" == "0" ]]; then
        warn "${label} did not exit after SIGINT; sending SIGTERM"
        kill -TERM -- "-${pid}" 2>/dev/null || true
        for ((index=0; index<8; index++)); do
            if probe_group_state "${pid}"; then
                state=0
            else
                state=$?
            fi
            [[ "${state}" == "0" ]] || break
            sleep 0.25 || true
        done
    fi
    if [[ "${state}" == "2" ]]; then
        red "[FAIL] lost process-group visibility after SIGTERM for ${label}"
        RUN_FAILED=1
        return 1
    fi
    if [[ "${state}" == "0" ]]; then
        red "[FAIL] ${label} process group ${pid} is still alive; no SIGKILL was used"
        RUN_FAILED=1
        return 1
    fi
    if ! leader_reapable "${pid}"; then
        red "[FAIL] ${label} group exited but leader ${pid} is not safely reapable"
        RUN_FAILED=1
        return 1
    fi
    wait "${pid}" 2>/dev/null || true
    return 0
}

disable_camera_trigger() {
    local output="${SESSION_DIR}/logs/trigger_disable.log"
    if [[ -n "${CAMERA_PID}" ]] && group_alive "${CAMERA_PID}"; then
        if timeout 10 ros2 service call /camera/trigger/set_enabled \
                std_srvs/srv/SetBool '{data: false}' >"${output}" 2>&1; then
            cat "${output}"
            if grep -Eqi 'success[=:][[:space:]]*(true|True)' "${output}" \
                    && grep -Fqi 'DO3 low confirmed' "${output}"; then
                ok "trigger disabled; DO3 low confirmed"
                return 0
            fi
        fi
        cat "${output}" >&2 2>/dev/null || true
        red "[FAIL] could not confirm trigger disable/DO3 low"
        RUN_FAILED=1
        return 1
    fi
    warn "camera process group is not alive; trigger service is unavailable"
    RUN_FAILED=1
    return 1
}

camera_publish_pipeline_drained() {
    [[ -s "${HEALTH_FILE}" ]] || return 1
    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        python3 - "${HEALTH_FILE}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding='utf-8') as stream:
    health = json.load(stream)
diag = health.get('camera_diagnostics') or {}
try:
    prepared = int(diag['prepared_frames'])
    enqueued = int(diag['enqueued_frames'])
    published = int(diag['published_pairs'])
    queue_depth = int(diag['publish_queue_depth'])
    reserved = int(diag['publish_queue_reserved'])
    zero_faults = all(int(diag[key]) == 0 for key in (
        'publish_queue_overflows',
        'publish_failures',
        'publish_discarded',
        'post_association_enqueue_failures',
    ))
except (KeyError, TypeError, ValueError):
    raise SystemExit(1)
drained = (
    prepared == enqueued == published
    and queue_depth == 0
    and reserved == 0
    and diag.get('publish_inflight') == 'false'
    and diag.get('publisher_worker_alive') == 'true'
    and diag['publish_pipeline_fatal'] == ''
    and zero_faults
)
raise SystemExit(0 if drained else 1)
PY
}

wait_for_camera_publish_drain() {
    local deadline=$(( $(date +%s) + STOP_DRAIN_S ))
    while (( $(date +%s) < deadline )); do
        if camera_publish_pipeline_drained; then
            ok "camera Image/CameraInfo publication queue is drained"
            return 0
        fi
        sleep 0.25 || true
    done
    red "[FAIL] camera publication queue did not drain cleanly within ${STOP_DRAIN_S}s"
    RUN_FAILED=1
    return 1
}

terminal_hardware_checks() {
    local n_ptp n_phc line_info line_status entry pid label
    HARDWARE_SAFE=1
    n_ptp=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        pgrep -c -x ptp4l 2>/dev/null || true)
    n_phc=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        pgrep -c -x phc2sys 2>/dev/null || true)
    n_ptp=${n_ptp:-0}
    n_phc=${n_phc:-0}
    if [[ "${n_ptp}" != "1" || "${n_phc}" != "1" ]]; then
        red "[FAIL] terminal PTP counts ptp4l=${n_ptp} phc2sys=${n_phc}"
        RUN_FAILED=1
    else
        ok "PTP services were left running: ptp4l=1 phc2sys=1"
    fi
    if ! runtime_time_sync_healthy; then
        red "[FAIL] terminal Chrony/recent phc2sys health check failed"
        RUN_FAILED=1
    else
        ok "terminal Chrony/phc2sys samples are current and within limits"
    fi

    for entry in \
            "${LIDAR_PID}:LiDAR" \
            "${CAMERA_PID}:camera/DO3" \
            "${IMU_PID}:HI14" \
            "${GNSS_PID}:GNSS" \
            "${GUARD_PID}:guard" \
            "${RECORDER_PID}:recorder" \
            "${CONTROL_PID}:control"; do
        pid=${entry%%:*}
        label=${entry#*:}
        if [[ -n "${pid}" ]] && group_alive "${pid}"; then
            red "[FAIL] terminal ${label} process group ${pid} remains alive"
            RUN_FAILED=1
            case "${label}" in
                camera/DO3|control) HARDWARE_SAFE=0 ;;
            esac
        fi
    done

    line_info=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        gpioinfo "${GPIO_CHIP}" | grep -E \
        "line[[:space:]]+${GPIO_LINE}:" || true)
    printf '%s\n' "${line_info}"
    if ! grep -q 'unused' <<<"${line_info}"; then
        red "[FAIL] DO3 GPIO line still has a consumer"
        RUN_FAILED=1
        HARDWARE_SAFE=0
    fi

    sleep "${CAMERA_HEARTBEAT_RECOVERY_S}"
    if ! verify_single_camera_enumeration; then
        printf '%s\n' "${ARAVIS_ENUM_OUTPUT}"
        red "[FAIL] terminal Aravis inventory is not exactly the expected camera"
        RUN_FAILED=1
        HARDWARE_SAFE=0
        line_status=""
    else
        printf '%s\n' "${ARAVIS_ENUM_OUTPUT}"
        line_status=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
            arv-tool-0.8 control LineSelector=Line0 LineStatus 2>&1 || true)
        printf '%s\n' "${line_status}"
    fi
    if [[ -z "${line_status}" ]] ||
            ! grep -Eq 'LineStatus[[:space:]]*=[[:space:]]*false' \
                <<<"${line_status}"; then
        red "[FAIL] camera LineStatus=false was not confirmed"
        red "       stop motion; inspect J25 pin6/pin10 and power before any retry"
        RUN_FAILED=1
        HARDWARE_SAFE=0
    else
        ok "camera LineStatus=false and DO3 line released"
    fi
}

collect_residual_groups() {
    local tmp="${RESIDUAL_GROUPS_FILE}.tmp.$$"
    local entry name pid state state_text pid_file
    local -A seen=()
    RESIDUAL_STATE_PRESENT=0
    if ! : >"${tmp}"; then
        RUN_FAILED=1
        RESIDUAL_STATE_PRESENT=1
        printf 'state_probe=unavailable state=unknown\n' \
            >"${RESIDUAL_GROUPS_FILE}" 2>/dev/null || true
        return 1
    fi
    for entry in \
            "lidar:${LIDAR_PID}" \
            "camera:${CAMERA_PID}" \
            "imu:${IMU_PID}" \
            "gnss:${GNSS_PID}" \
            "guard:${GUARD_PID}" \
            "recorder:${RECORDER_PID}" \
            "control:${CONTROL_PID}"; do
        name=${entry%%:*}
        pid=${entry#*:}
        [[ -n "${pid}" ]] || continue
        seen["${pid}"]=1
        if probe_group_state "${pid}"; then
            state=0
        else
            state=$?
        fi
        if [[ "${state}" == "1" ]] && leader_reapable "${pid}"; then
            wait "${pid}" 2>/dev/null || true
            continue
        fi
        state_text=unknown
        [[ "${state}" != "0" ]] || state_text=alive
        printf '%s=%s state=%s\n' "${name}" "${pid}" "${state_text}" \
            >>"${tmp}"
        [[ "${name}" != "camera" && "${name}" != "control" ]] ||
            HARDWARE_SAFE=0
    done
    for name in lidar camera imu gnss guard recorder; do
        pid_file="${STATE_DIR}/${name}.pid"
        [[ -s "${pid_file}" ]] || continue
        pid=$(cat "${pid_file}" 2>/dev/null || true)
        [[ "${pid}" =~ ^[1-9][0-9]*$ ]] || continue
        [[ -z "${seen[${pid}]+present}" ]] || continue
        if probe_group_state "${pid}"; then
            state=0
        else
            state=$?
        fi
        if [[ "${state}" == "1" ]]; then
            continue
        fi
        state_text=unknown
        [[ "${state}" != "0" ]] || state_text=alive
        printf '%s=%s state=%s\n' "${name}" "${pid}" "${state_text}" \
            >>"${tmp}"
        [[ "${name}" != "camera" ]] || HARDWARE_SAFE=0
    done
    if [[ -s "${tmp}" ]]; then
        RUN_FAILED=1
        RESIDUAL_STATE_PRESENT=1
        if ! mv -f -- "${tmp}" "${RESIDUAL_GROUPS_FILE}"; then
            printf 'state_probe=persistence_failed state=unknown\n' \
                >"${RESIDUAL_GROUPS_FILE}" 2>/dev/null || true
        fi
        return 1
    fi
    rm -f -- "${tmp}" "${RESIDUAL_GROUPS_FILE}"
    return 0
}

write_shutdown_result() {
    local tmp="${SHUTDOWN_RESULT_FILE}.tmp.$$"
    local valid=0 residual=0 ended_utc supervisor_pid
    if [[ "${RUN_FAILED}" == "0" && "${HARDWARE_SAFE}" == "1" &&
            "${RESIDUAL_STATE_PRESENT}" == "0" &&
            ! -s "${RESIDUAL_GROUPS_FILE}" &&
            ( "${VALIDATION_STATE}" == "VALIDATED" ||
              "${VALIDATION_STATE}" == "VALIDATED_WITH_GAPS" ) ]]; then
        valid=1
    fi
    if [[ "${RESIDUAL_STATE_PRESENT}" == "1" ||
            -s "${RESIDUAL_GROUPS_FILE}" ]]; then
        residual=1
    fi
    ended_utc=${CAPTURE_ENDED_UTC:-$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)}
    supervisor_pid=${SHUTDOWN_SUPERVISOR_PID:-$$}
    if ! {
        printf 'schema_version=1\n'
        printf 'supervisor_pid=%s\n' "${supervisor_pid}"
        printf 'supervisor_starttime=%s\n' "${SUPERVISOR_STARTTIME}"
        printf 'hardware_safe=%s\n' "${HARDWARE_SAFE}"
        printf 'valid=%s\n' "${valid}"
        printf 'quality_state=%s\n' "${VALIDATION_STATE}"
        printf 'residual_groups=%s\n' "${residual}"
        printf 'session_dir=%s\n' "${SESSION_DIR}"
        printf 'stop_reason=%s\n' "${STOP_REASON}"
        printf 'ended_utc=%s\n' "${ended_utc}"
        if [[ -n "${VALIDATION_COMPLETED_UTC}" ]]; then
            printf 'validation_completed_utc=%s\n' \
                "${VALIDATION_COMPLETED_UTC}"
        fi
    } >"${tmp}"; then
        rm -f -- "${tmp}"
        return 1
    fi
    mv -f -- "${tmp}" "${SHUTDOWN_RESULT_FILE}"
}

validate_finished_capture() {
    local metadata="${BAG_URI}/metadata.yaml"
    local report="${SESSION_DIR}/validation.json"
    if [[ ! -s "${metadata}" ]]; then
        red "[FAIL] rosbag metadata is missing: ${metadata}"
        RUN_FAILED=1
        return
    fi
    ros2 bag info "${BAG_URI}" >"${SESSION_DIR}/rosbag_info.txt" 2>&1 || {
        red "[FAIL] ros2 bag info failed"
        RUN_FAILED=1
    }
    if ! python3 "${VALIDATOR_SCRIPT}" --metadata "${metadata}" \
            --health "${HEALTH_FILE}" --bag-uri "${BAG_URI}" \
            --phc-health "${SESSION_DIR}/logs/phc_health.log" \
            --runtime-annotations "${RUNTIME_ANNOTATIONS_FILE}" \
            --report "${report}" \
            --lidar-rate-min-hz "${LIDAR_RATE_MIN_HZ}" \
            --lidar-rate-max-hz "${LIDAR_RATE_MAX_HZ}" \
            --lidar-max-gap-s "${LIDAR_MAX_GAP_S}" \
            --min-capture-duration-s "${MIN_CAPTURE_DURATION_S}" \
            --camera-rate-hz "${CAMERA_FREQUENCY_HZ}" \
            >"${SESSION_DIR}/validation.log" 2>&1; then
        cat "${SESSION_DIR}/validation.log" >&2 || true
        RUN_FAILED=1
    else
        cat "${SESSION_DIR}/validation.log"
        VALIDATION_STATE=$(python3 -c \
            'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["quality_state"])' \
            "${report}") || {
            red "[FAIL] cannot read quality_state from validation report"
            RUN_FAILED=1
            VALIDATION_STATE="INVALID"
        }
        case "${VALIDATION_STATE}" in
            VALIDATED|VALIDATED_WITH_GAPS) ;;
            *)
                red "[FAIL] validator returned unexpected quality_state=${VALIDATION_STATE}"
                RUN_FAILED=1
                VALIDATION_STATE="INVALID"
                ;;
        esac
    fi
}

cleanup_state_files() {
    rm -f -- "${STATE_DIR}/lidar.pid" "${STATE_DIR}/camera.pid" \
        "${STATE_DIR}/imu.pid" "${STATE_DIR}/gnss.pid" \
        "${STATE_DIR}/guard.pid" "${STATE_DIR}/recorder.pid" \
        "${SUPERVISOR_PID_FILE}" "${SUPERVISOR_STARTTIME_FILE}" \
        "${SESSION_DIR_FILE}" "${FAULT_FILE}" "${STOP_FILE}" \
        "${PHASE_FILE}" "${RESIDUAL_GROUPS_FILE}"
}

shutdown_capture() {
    local residual_clean=0 session_shutdown_result pending_marker_tmp
    pending_marker_tmp="${SESSION_DIR}/.VALIDATION_PENDING.tmp.$$"
    [[ "${SHUTDOWN_DONE}" == "0" ]] || return 0
    [[ "${SHUTDOWN_IN_PROGRESS}" == "0" ]] || return 0
    SHUTDOWN_IN_PROGRESS=1
    trap '' INT TERM HUP
    set +e
    info "safe stop requested: ${STOP_REASON}"
    mkdir -p "${STATE_DIR}"
    printf 'stopping\n' >"${PHASE_FILE}" || true
    : >"${STOP_FILE}"
    if [[ -n "${CONTROL_PID}" ]]; then
        if stop_group "${CONTROL_PID}" "${CONTROL_LABEL}" 2; then
            CONTROL_PID=""
        fi
    fi

    if disable_camera_trigger; then
        info "waiting 1s for the final physical frame/association"
        sleep 1 || true
        info "waiting up to ${STOP_DRAIN_S}s for Image/CameraInfo application queue drain"
        wait_for_camera_publish_drain || true
        # In Fast DDS asynchronous mode publish() returning, and therefore an
        # empty application queue, does not prove the writer history has been
        # delivered to rosbag. Keep both camera and recorder alive for a fixed
        # interval beyond the 128-frame/30Hz history horizon before SIGINT.
        info "waiting ${CAMERA_DDS_RECORDER_SETTLE_S}s for DDS writer/recorder delivery"
        sleep "${CAMERA_DDS_RECORDER_SETTLE_S}" || true
    else
        red "[FAIL] disabling DO3 was not confirmed; stopping camera/trigger group immediately"
        stop_group "${CAMERA_PID}" "camera/DO3 launch" 3
        sleep 1 || true
    fi

    stop_group "${RECORDER_PID}" "rosbag recorder" 20
    stop_group "${GUARD_PID}" "capture guard" 5
    stop_group "${GNSS_PID}" "GNSS receiver" 5
    stop_group "${IMU_PID}" "HI14 IMU" 5
    stop_group "${CAMERA_PID}" "camera/DO3 launch" 10
    stop_group "${LIDAR_PID}" "Seyond LiDAR" 10
    if [[ "${CAMERA_NETWORK_SNAPSHOT_STARTED}" == "1" ]]; then
        capture_camera_network_snapshot end
    fi
    terminal_hardware_checks
    if collect_residual_groups; then
        residual_clean=1
        CAPTURE_ENDED_UTC=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)
        if [[ "${DEFER_VALIDATION}" == "1" ]]; then
            if [[ "${HARDWARE_SAFE}" == "1" &&
                    "${RUN_FAILED}" == "0" ]]; then
                VALIDATION_STATE="VALIDATION_PENDING"
                info "hardware-safe stop complete; strict SQLite/CDR validation deferred"
            else
                VALIDATION_STATE="INVALID"
                RUN_FAILED=1
                warn "deferred validation refused because capture/runtime safety checks failed"
            fi
        else
            validate_finished_capture
            VALIDATION_COMPLETED_UTC=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)
        fi
    else
        CAPTURE_ENDED_UTC=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)
        red "[FAIL] terminal validation skipped while a managed process group may still be active"
        RUN_FAILED=1
    fi

    printf 'ended_utc=%s\nstop_reason=%s\n' \
        "${CAPTURE_ENDED_UTC}" "${STOP_REASON}" \
        >>"${SESSION_DIR}/manifest.txt" || RUN_FAILED=1
    if [[ -n "${VALIDATION_COMPLETED_UTC}" ]]; then
        printf 'validation_completed_utc=%s\n' \
            "${VALIDATION_COMPLETED_UTC}" \
            >>"${SESSION_DIR}/manifest.txt" || RUN_FAILED=1
    fi
    printf '%s\n' "${SESSION_DIR}" >"${STATE_DIR}/last_session" ||
        RUN_FAILED=1
    if [[ "${RESIDUAL_STATE_PRESENT}" == "1" ||
            -s "${RESIDUAL_GROUPS_FILE}" ]]; then
        printf 'shutdown_failed\n' >"${PHASE_FILE}" || true
        red "[FAIL] residual process groups remain; recovery state was preserved:"
        cat "${RESIDUAL_GROUPS_FILE}" >&2 || true
    fi
    if [[ "${VALIDATION_STATE}" == "VALIDATION_PENDING" &&
            "${RUN_FAILED}" == "0" && "${HARDWARE_SAFE}" == "1" &&
            "${residual_clean}" == "1" ]]; then
        rm -f -- "${SESSION_DIR}/VALIDATED" \
            "${SESSION_DIR}/VALIDATED_WITH_GAPS" \
            "${SESSION_DIR}/INVALID" "${SESSION_DIR}/ABORTED"
        printf 'VALIDATION_PENDING\n' \
            >"${pending_marker_tmp}" || RUN_FAILED=1
    elif [[ "${RUN_FAILED}" == "0" ]]; then
        printf '%s\n' "${VALIDATION_STATE}" \
            >"${SESSION_DIR}/${VALIDATION_STATE}" || RUN_FAILED=1
    fi
    if [[ "${VALIDATION_STATE}" == "VALIDATION_PENDING" &&
            ( "${RUN_FAILED}" != "0" || -L "${pending_marker_tmp}" ||
              "$(cat "${pending_marker_tmp}" 2>/dev/null || true)" != \
                "VALIDATION_PENDING" ) ]]; then
        RUN_FAILED=1
        VALIDATION_STATE="INVALID"
        rm -f -- "${pending_marker_tmp}" "${SESSION_DIR}/VALIDATION_PENDING"
        printf 'INVALID - inspect validation.json and logs; data preserved\n' \
            >"${SESSION_DIR}/INVALID" || true
    fi
    if [[ "${VALIDATION_STATE}" != "VALIDATION_PENDING" &&
            "${RUN_FAILED}" != "0" ]]; then
        rm -f -- "${SESSION_DIR}/VALIDATED" \
            "${SESSION_DIR}/VALIDATED_WITH_GAPS"
        printf 'INVALID - inspect validation.json and logs; data preserved\n' \
            >"${SESSION_DIR}/INVALID" || true
    fi
    if ! write_shutdown_result; then
        red "[FAIL] could not persist the first shutdown result"
        RUN_FAILED=1
        if [[ "${VALIDATION_STATE}" == "VALIDATION_PENDING" ]]; then
            rm -f -- "${pending_marker_tmp}"
            rm -f -- "${SESSION_DIR}/VALIDATION_PENDING"
        fi
        VALIDATION_STATE="INVALID"
        rm -f -- "${SESSION_DIR}/VALIDATED" \
            "${SESSION_DIR}/VALIDATED_WITH_GAPS"
        printf 'INVALID - shutdown result persistence failed; data preserved\n' \
            >"${SESSION_DIR}/INVALID" || true
        write_shutdown_result ||
            red "[FAIL] shutdown result is unavailable; inspect state manually"
    fi
    session_shutdown_result="${SESSION_DIR}/shutdown_result.env"
    if [[ "${VALIDATION_STATE}" == "VALIDATION_PENDING" ]]; then
        if ! cp -a -- "${SHUTDOWN_RESULT_FILE}" \
                "${session_shutdown_result}.tmp.$$" ||
                ! mv -f -- "${session_shutdown_result}.tmp.$$" \
                "${session_shutdown_result}"; then
            red "[FAIL] could not persist pending shutdown result in session"
            RUN_FAILED=1
            VALIDATION_STATE="INVALID"
            rm -f -- "${pending_marker_tmp}"
            rm -f -- "${SESSION_DIR}/VALIDATION_PENDING" \
                "${session_shutdown_result}.tmp.$$"
            printf 'INVALID - shutdown result persistence failed; data preserved\n' \
                >"${SESSION_DIR}/INVALID" || true
            write_shutdown_result || true
        fi
    fi
    if [[ "${VALIDATION_STATE}" == "VALIDATION_PENDING" &&
            "${RUN_FAILED}" == "0" && "${HARDWARE_SAFE}" == "1" &&
            "${residual_clean}" == "1" ]]; then
        if ! mv -f -- "${pending_marker_tmp}" "${SESSION_DIR}/VALIDATION_PENDING"; then
            red "[FAIL] could not atomically publish VALIDATION_PENDING"
            RUN_FAILED=1
            VALIDATION_STATE="INVALID"
            rm -f -- "${pending_marker_tmp}" "${SESSION_DIR}/VALIDATION_PENDING"
            printf 'INVALID - pending marker persistence failed; data preserved\n' >"${SESSION_DIR}/INVALID" || true
            write_shutdown_result || true
        fi
    fi
    if [[ "${VALIDATION_STATE}" == "VALIDATION_PENDING" &&
            "${RUN_FAILED}" == "0" && "${HARDWARE_SAFE}" == "1" &&
            "${residual_clean}" == "1" &&
            ! -L "${SESSION_DIR}/VALIDATION_PENDING" &&
            "$(cat "${SESSION_DIR}/VALIDATION_PENDING" 2>/dev/null || true)" == \
                "VALIDATION_PENDING" &&
            "$(env_file_field "${session_shutdown_result}" quality_state \
                2>/dev/null || true)" == "VALIDATION_PENDING" ]]; then
        PENDING_FINALIZATION_READY=1
        ok "capture hardware-safe; strict validation is pending: ${SESSION_DIR}"
        info "finalize with: bash scripts/sync_capture/sync_capture.sh finalize ${SESSION_DIR}"
    elif [[ "${RUN_FAILED}" == "0" ]]; then
        ok "capture ${VALIDATION_STATE}: ${SESSION_DIR}"
    else
        red "[FAIL] capture marked INVALID; data was preserved: ${SESSION_DIR}"
    fi
    write_run_summary
    if [[ "${RESIDUAL_STATE_PRESENT}" == "1" ||
            -s "${RESIDUAL_GROUPS_FILE}" ]]; then
        warn "state retained in ${STATE_DIR}; do not start a new run until residual groups are resolved"
    else
        cleanup_state_files
    fi
    CAPTURE_ACTIVE=0
    SHUTDOWN_DONE=1
    SHUTDOWN_IN_PROGRESS=0
    set -e
}

unexpected_exit() {
    local status=$1
    cleanup_write_test
    if [[ "${CAPTURE_ACTIVE}" == "1" && "${SHUTDOWN_DONE}" == "0" \
            && "${SHUTDOWN_IN_PROGRESS}" == "0" ]]; then
        RUN_FAILED=1
        STOP_REASON="supervisor exit status ${status}"
        shutdown_capture || true
    elif [[ "${CAPTURE_ACTIVE}" == "0" && "${SHUTDOWN_DONE}" == "0" ]]; then
        set +e
        RUN_FAILED=1
        STOP_REASON="startup exit status ${status}"
        HARDWARE_SAFE=${PREFLIGHT_PASSED}
        if [[ -n "${SESSION_DIR}" && -d "${SESSION_DIR}" ]]; then
            if [[ "${CAMERA_NETWORK_SNAPSHOT_STARTED}" == "1" ]]; then
                capture_camera_network_snapshot end
            fi
            printf 'ABORTED before trigger activation; inspect preflight/startup logs\n' \
                >"${SESSION_DIR}/ABORTED" 2>/dev/null || true
            printf '%s\n' "${SESSION_DIR}" >"${STATE_DIR}/last_session" || true
        fi
        rm -f -- "${RESIDUAL_GROUPS_FILE}"
        write_shutdown_result ||
            red "[FAIL] could not persist startup-abort result"
        write_run_summary
        cleanup_state_files
    fi
}

monitor_capture() {
    local duration_s=$1
    local capture_start_epoch last_print_epoch last_host_poll_epoch
    local now_epoch free_kib free_gib health_mtime
    capture_start_epoch=$(date +%s)
    last_print_epoch=${capture_start_epoch}
    last_host_poll_epoch=${capture_start_epoch}
    while [[ "${STOP_REQUESTED}" == "0" ]]; do
        for entry in \
                "${LIDAR_PID}:lidar_process:LiDAR" \
                "${CAMERA_PID}:camera_process:camera/DO3" \
                "${IMU_PID}:imu_process:HI14" \
                "${GNSS_PID}:gnss_process:GNSS" \
                "${GUARD_PID}:guard_process:guard"; do
            local pid key label
            IFS=: read -r pid key label <<<"${entry}"
            if managed_process_healthy "${pid}"; then
                runtime_issue_end "${key}" "${label} process is healthy"
            else
                runtime_issue_begin "${key}" \
                    "${label} process exited; remaining topics still record"
            fi
        done
        if ! managed_process_healthy "${RECORDER_PID}"; then
            red "[FAIL] rosbag recorder exited; no further data can be stored"
            RUN_FAILED=1
            STOP_REASON="recorder process exited"
            STOP_REQUESTED=1
        fi
        if [[ -s "${FAULT_FILE}" ]]; then
            runtime_issue_begin guard_fault_file \
                "guard fault file is non-empty; details retained in health/logs"
        else
            runtime_issue_end guard_fault_file "guard fault file cleared"
        fi
        if ! runtime_live_view_policy_healthy; then
            runtime_issue_begin unexpected_live_view \
                "live-view process appeared during viewer-off capture"
        else
            runtime_issue_end unexpected_live_view \
                "viewer-off process policy restored"
        fi

        now_epoch=$(date +%s)
        if [[ "${STOP_REQUESTED}" == "0" ]] &&
                (( now_epoch - last_host_poll_epoch >=
                    HOST_INTERFERENCE_POLL_PERIOD_S )); then
            last_host_poll_epoch=${now_epoch}
            runtime_host_interference_healthy
        fi
        if (( duration_s > 0 && now_epoch - capture_start_epoch >= duration_s )); then
            STOP_REASON="requested duration ${duration_s}s completed"
            STOP_REQUESTED=1
        fi
        if (( now_epoch - last_print_epoch >= HEALTH_PRINT_PERIOD_S )); then
            last_print_epoch=${now_epoch}
            health_mtime=$(stat -c %Y "${HEALTH_FILE}" 2>/dev/null || true)
            if [[ -s "${HEALTH_FILE}" &&
                    "${health_mtime}" =~ ^[0-9]+$ ]] &&
                    (( now_epoch - health_mtime
                        <= RUNTIME_HEALTH_STALE_S )) && \
                    timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
                        python3 - "${HEALTH_FILE}" <<'PY'
import json
import sys
with open(sys.argv[1], encoding='utf-8') as stream:
    status = json.load(stream)
print('[HEALTH] lidar=%s %.2fHz trigger=%s %.2fHz matched=%s faults=%s' % (
    status.get('lidar_frames_seen_by_guard', 0),
    status.get('lidar_rate_hz', 0.0),
    status.get('trigger_events', 0),
    status.get('trigger_rate_hz', 0.0),
    status.get('matched_frames', 0),
    len(status.get('faults', []))))
PY
            then
                runtime_issue_end guard_health_unreadable \
                    "guard health JSON is readable"
            else
                runtime_issue_begin guard_health_unreadable \
                    "guard health JSON is absent, stale, or unreadable"
            fi
            free_gib=""
            if ! free_kib=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
                    df -Pk "${CAPTURE_ROOT}" |
                    awk 'NR==2 {print $4}') ||
                    [[ ! "${free_kib}" =~ ^[0-9]+$ ]]; then
                runtime_issue_begin disk_probe \
                    "runtime disk-space probe failed or timed out"
            else
                runtime_issue_end disk_probe "runtime disk-space probe recovered"
                free_gib=$(awk -v kib="${free_kib}" \
                    'BEGIN {printf "%.2f", kib/1048576}')
            fi
            if [[ -n "${free_gib:-}" ]] &&
                    ! number_at_least "${free_gib}" "${EMERGENCY_FREE_GIB}"; then
                red "[FAIL] emergency disk threshold reached: ${free_gib}GiB"
                RUN_FAILED=1
                STOP_REASON="low disk space"
                STOP_REQUESTED=1
            fi
            if ! runtime_time_sync_healthy; then
                runtime_issue_begin time_sync \
                    "Chrony/PTP sample became stale or exceeded limits"
            else
                runtime_issue_end time_sync "Chrony/PTP health recovered"
            fi
            if ! runtime_camera_receive_path_healthy; then
                runtime_issue_begin camera_receive_path \
                    "camera MAC RX FIFO overflow or counter probe failure"
            else
                runtime_issue_end camera_receive_path \
                    "camera MAC receive path recovered"
            fi
        fi
        sleep 0.25 || true
    done
}

confirm_hardware() {
    local assume_yes=$1
    print_hardware_contract
    if [[ "${assume_yes}" == "1" ]]; then
        return
    fi
    printf '确认以上供电、网线和接线均正确后输入 YES: '
    local response
    read -r response
    [[ "${response}" == "YES" ]] || die "hardware confirmation declined"
}

run_capture() {
    local session_label="capture"
    local duration_s=0
    local assume_yes=0
    local label_set=0
    local capture_root_candidate="${CAPTURE_ROOT}"
    local capture_root_override_set=0
    local capture_root_recheck
    while (($#)); do
        case "$1" in
            --duration)
                shift
                (($#)) || die "--duration requires seconds"
                duration_s=$1
                ;;
            --capture-root)
                shift
                (($#)) || die "--capture-root requires an absolute directory"
                [[ "${capture_root_override_set}" == "0" ]] ||
                    die "--capture-root may be specified only once"
                capture_root_candidate=$1
                capture_root_override_set=1
                ;;
            --yes)
                assume_yes=1
                ;;
            --allow-live-view-load)
                ALLOW_LIVE_VIEW_LOAD=1
                ;;
            --defer-validation)
                DEFER_VALIDATION=1
                ;;
            -h|--help)
                usage
                return
                ;;
            --*)
                die "unknown run option: $1"
                ;;
            *)
                [[ "${label_set}" == "0" ]] ||
                    die "only one session label is allowed"
                session_label=$1
                label_set=1
                ;;
        esac
        shift
    done
    [[ "${session_label}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$ ]] ||
        die "session label must use A-Z/a-z/0-9/._- and be <=64 chars"
    [[ "${duration_s}" =~ ^[0-9]+$ ]] ||
        die "duration must be a non-negative integer"
    ((${#duration_s} <= 7)) || die "duration is unreasonably large"
    duration_s=$((10#${duration_s}))
    if (( duration_s > 0 && duration_s < MIN_CAPTURE_DURATION_S )); then
        die "duration must be 0 (manual stop) or at least ${MIN_CAPTURE_DURATION_S}s"
    fi
    resolve_capture_root "${capture_root_override_set}" \
        "${capture_root_candidate}"

    mkdir -p "${STATE_DIR}"
    exec 9>"${LOCK_FILE}"
    flock -n 9 || die "another sync_capture run owns ${LOCK_FILE}"
    if [[ -s "${RESIDUAL_GROUPS_FILE}" ||
            "$(cat "${PHASE_FILE}" 2>/dev/null || true)" == "shutdown_failed" ]]; then
        cat "${RESIDUAL_GROUPS_FILE}" >&2 || true
        die "residual process groups require manual recovery before a new run"
    fi
    rm -f -- "${STOP_FILE}" "${FAULT_FILE}" "${SHUTDOWN_RESULT_FILE}" \
        "${RESIDUAL_GROUPS_FILE}" "${STATE_DIR}/lidar.pid" \
        "${STATE_DIR}/camera.pid" "${STATE_DIR}/imu.pid" \
        "${STATE_DIR}/gnss.pid" "${STATE_DIR}/guard.pid" \
        "${STATE_DIR}/recorder.pid"
    printf '%s\n' "$$" >"${SUPERVISOR_PID_FILE}"
    SUPERVISOR_STARTTIME=$(process_starttime "$$") ||
        die "cannot read capture supervisor start time"
    printf '%s\n' "${SUPERVISOR_STARTTIME}" \
        >"${SUPERVISOR_STARTTIME_FILE}"
    printf 'startup\n' >"${PHASE_FILE}"
    trap 'request_stop "SIGINT/operator stop"' INT
    trap 'request_stop "SIGTERM"' TERM
    trap 'request_stop "terminal hangup"' HUP
    trap 'unexpected_exit $?' EXIT

    confirm_hardware "${assume_yes}"
    startup_checkpoint
    capture_root_recheck=$(normalize_capture_root "${CAPTURE_ROOT}")
    [[ "${capture_root_recheck}" == "${CAPTURE_ROOT}" ]] ||
        die "capture root identity changed before session creation: ${CAPTURE_ROOT} -> ${capture_root_recheck}"
    SESSION_DIR="${CAPTURE_ROOT}/$(date -u +%Y%m%dT%H%M%SZ)_${session_label}"
    mkdir "${SESSION_DIR}" || die "session directory already exists: ${SESSION_DIR}"
    mkdir -p "${SESSION_DIR}/logs"
    RUN_LOG_FILE="${SESSION_DIR}/logs/run.log"
    RUNTIME_ANNOTATIONS_FILE="${SESSION_DIR}/runtime_annotations.log"
    HOST_INTERFERENCE_LOG_FILE="${SESSION_DIR}/logs/host_interference.log"
    : >"${RUN_LOG_FILE}"
    : >"${RUNTIME_ANNOTATIONS_FILE}"
    info "session created: ${SESSION_DIR}"
    write_session_context "${duration_s}"
    initialize_host_interference_monitor
    printf '%s\n' "${SESSION_DIR}" >"${SESSION_DIR_FILE}"
    preflight "${SESSION_DIR}/preflight.log" "${duration_s}"
    PREFLIGHT_PASSED=1
    startup_checkpoint
    source_ros
    write_manifest "${duration_s}"
    printf '%s\n' \
        'runtime_fault_policy=annotate_and_continue' \
        'runtime_annotations=runtime_annotations.log' \
        >>"${SESSION_DIR}/manifest.txt"
    printf 'defer_validation=%s\n' "${DEFER_VALIDATION}" \
        >>"${SESSION_DIR}/manifest.txt"
    capture_camera_network_snapshot start
    CAMERA_NETWORK_SNAPSHOT_STARTED=1

    HEALTH_FILE="${SESSION_DIR}/health.json"
    BAG_URI="${SESSION_DIR}/rosbag2"
    CAPTURE_ACTIVE=1
    printf 'starting_drivers\n' >"${PHASE_FILE}"

    start_process "Seyond LiDAR" "${SESSION_DIR}/logs/lidar.log" \
        "${STATE_DIR}/lidar.pid" \
        ros2 run seyond seyond_node --ros-args \
        -p "lidar_ip:=${LIDAR_IP}" \
        -p "port:=${LIDAR_PORT}" \
        -p "udp_port:=${LIDAR_UDP_PORT}" \
        -p "frame_topic:=${LIDAR_TOPIC}" \
        -p "frame_id:=${LIDAR_FRAME_ID}" \
        -p packet_mode:=false \
        -p continue_live:=false \
        -p coordinate_mode:=3 \
        -p transform_enable:=false
    LIDAR_PID=${LAST_PID}
    startup_checkpoint
    wait_for_lidar_message
    startup_checkpoint

    start_process "HI14 IMU" "${SESSION_DIR}/logs/imu.log" \
        "${STATE_DIR}/imu.pid" \
        ros2 launch hipnuc_hi14_driver hi14_driver.launch.py
    IMU_PID=${LAST_PID}
    startup_checkpoint
    wait_for_published_topic "${IMU_TOPIC}" 'sensor_msgs/msg/Imu'
    startup_checkpoint

    start_process "dual-antenna GNSS" \
        "${SESSION_DIR}/logs/gnss.log" "${STATE_DIR}/gnss.pid" \
        ros2 run autohar_gnss_driver gnss_receiver_node --ros-args \
        -p "nav_device:=${GNSS_NAV_DEVICE}" \
        -p "nav_baud:=${GNSS_NAV_BAUD}" \
        -p "rmc_source:=${GNSS_COM2_DEVICE}" \
        -p "rmc_baud:=${GNSS_COM2_BAUD}"
    GNSS_PID=${LAST_PID}
    startup_checkpoint
    wait_for_published_topic "${GNSS_NAV_TOPIC}" \
        'autohar_data_capture_interfaces/msg/GnssNav'
    wait_for_published_topic "${GNSS_RMC_TOPIC}" \
        'autohar_data_capture_interfaces/msg/GnssRmc'
    startup_checkpoint

    start_process "CT020 camera + gated DO3" \
        "${SESSION_DIR}/logs/camera.log" "${STATE_DIR}/camera.pid" \
        env \
        "RMW_IMPLEMENTATION=${CAMERA_RMW_IMPLEMENTATION}" \
        "RMW_FASTRTPS_PUBLICATION_MODE=${CAMERA_RMW_PUBLICATION_MODE}" \
        "RMW_FASTRTPS_USE_QOS_FROM_XML=${CAMERA_RMW_USE_QOS_FROM_XML}" \
        ros2 launch hikrobot_ct020_driver \
        ct020_hardware_trigger.launch.py \
        "device_id:=${CAMERA_DEVICE_ID}" \
        "camera_frame_id:=${CAMERA_FRAME_ID}" \
        start_enabled:=false \
        "frequency_hz:=${CAMERA_FREQUENCY_HZ}" \
        "pulse_width_us:=${CAMERA_PULSE_WIDTH_US}" \
        "max_lateness_us:=${CAMERA_MAX_LATENESS_US}" \
        "cpu_affinity:=${GPIO_CPU_AFFINITY}" \
        "supervisor_stop_file:=${STOP_FILE}" \
        "guard_fault_file:=${FAULT_FILE}" \
        continue_on_runtime_faults:=true \
        "n_buffers:=${CAMERA_ARAVIS_BUFFER_COUNT}" \
        "socket_buffer_bytes:=${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}" \
        "packet_size:=${CAMERA_PACKET_SIZE}" \
        "minimum_packet_size:=${CAMERA_MIN_PACKET_SIZE}" \
        "publish_queue_depth:=${CAMERA_PUBLISH_QUEUE_DEPTH}" \
        "publish_queue_max_age_s:=${CAMERA_PUBLISH_QUEUE_MAX_AGE_S}" \
        "publish_drain_timeout_s:=${CAMERA_PUBLISH_DRAIN_TIMEOUT_S}" \
        "exposure_time_us:=${CAMERA_EXPOSURE_TIME_US}" \
        "gain:=${CAMERA_GAIN}"
    CAMERA_PID=${LAST_PID}
    startup_checkpoint
    wait_for_camera_ready
    startup_checkpoint
    require_reliable_camera_publishers
    startup_checkpoint
    wait_for_trigger_service
    startup_checkpoint

    start_process "capture health guard" \
        "${SESSION_DIR}/logs/guard.log" "${STATE_DIR}/guard.pid" \
        ros2 run autohar_capture_guard capture_guard \
        --status-file "${HEALTH_FILE}" \
        --fault-file "${FAULT_FILE}" \
        --stop-file "${STOP_FILE}" \
        --lidar-topic "${LIDAR_TOPIC}" \
        --lidar-timeout-s "${GUARD_LIDAR_TIMEOUT_S}" \
        --camera-timeout-s "${GUARD_CAMERA_TIMEOUT_S}" \
        --association-timeout-s "${GUARD_ASSOCIATION_TIMEOUT_S}" \
        --diagnostic-timeout-s "${GUARD_DIAGNOSTIC_TIMEOUT_S}" \
        --imu-timeout-s "${GUARD_IMU_TIMEOUT_S}" \
        --gnss-nav-timeout-s "${GUARD_GNSS_NAV_TIMEOUT_S}" \
        --gnss-rmc-timeout-s "${GUARD_GNSS_RMC_TIMEOUT_S}" \
        --imu-rate-min-hz "${IMU_RATE_MIN_HZ}" \
        --imu-rate-max-hz "${IMU_RATE_MAX_HZ}" \
        --imu-max-gap-s "${IMU_MAX_GAP_S}" \
        --gnss-nav-rate-min-hz "${GNSS_NAV_RATE_MIN_HZ}" \
        --gnss-nav-rate-max-hz "${GNSS_NAV_RATE_MAX_HZ}" \
        --gnss-rmc-rate-min-hz "${GNSS_RMC_RATE_MIN_HZ}" \
        --gnss-rmc-rate-max-hz "${GNSS_RMC_RATE_MAX_HZ}" \
        --rate-min-hz "${LIDAR_RATE_MIN_HZ}" \
        --rate-max-hz "${LIDAR_RATE_MAX_HZ}" \
        --expected-camera-rate-hz "${CAMERA_FREQUENCY_HZ}" \
        --rate-window "${GUARD_RATE_WINDOW}" \
        --max-sensor-age-s "${GUARD_MAX_SENSOR_AGE_S}" \
        --max-lateness-us "${CAMERA_MAX_LATENESS_US}" \
        --gpio-chip "${GPIO_CHIP}" \
        --gpio-line "${GPIO_LINE}" \
        --expected-cpu-affinity "${GPIO_CPU_AFFINITY}" \
        --expected-publish-queue-depth "${CAMERA_PUBLISH_QUEUE_DEPTH}" \
        --expected-aravis-socket-buffer-bytes \
        "${CAMERA_ARAVIS_SOCKET_BUFFER_BYTES}" \
        --expected-camera-packet-size "${CAMERA_PACKET_SIZE}" \
        --expected-minimum-camera-packet-size "${CAMERA_MIN_PACKET_SIZE}" \
        --expected-camera-rmw "${CAMERA_RMW_IMPLEMENTATION}" \
        --expected-camera-publication-mode \
        "${CAMERA_RMW_PUBLICATION_MODE}" \
        --expected-fastdds-use-qos-from-xml \
        "${CAMERA_RMW_USE_QOS_FROM_XML}"
    GUARD_PID=${LAST_PID}
    startup_checkpoint

    local -a configured_topics bag_topics required_topics
    local topic topic_type
    read -r -a configured_topics <<<"${BAG_TOPICS}"
    bag_topics=()
    required_topics=()
    for topic in "${configured_topics[@]}"; do
        topic_type=$(expected_topic_type "${topic}") ||
            die "BAG_TOPICS contains an unsupported topic: ${topic}"
        if topic_is_required "${topic}"; then
            wait_for_published_topic "${topic}" "${topic_type}"
            bag_topics+=("${topic}")
            required_topics+=("${topic}")
            printf 'record_topic=%s type=%s\n' "${topic}" "${topic_type}" \
                >>"${SESSION_DIR}/manifest.txt"
            continue
        fi
        if published_topic_has_type "${topic}" "${topic_type}"; then
            bag_topics+=("${topic}")
            printf 'record_topic=%s type=%s\n' "${topic}" "${topic_type}" \
                >>"${SESSION_DIR}/manifest.txt"
        else
            warn "optional publisher/type unavailable; skipped: ${topic}"
            printf 'skipped_optional_topic=%s reason=no_matching_publisher\n' \
                "${topic}" >>"${SESSION_DIR}/manifest.txt"
        fi
        startup_checkpoint
    done
    startup_checkpoint
    start_process "rosbag2 recorder" \
        "${SESSION_DIR}/logs/rosbag.log" "${STATE_DIR}/recorder.pid" \
        ros2 bag record --storage sqlite3 \
        --output "${BAG_URI}" \
        --max-bag-size "${MAX_BAG_SIZE_BYTES}" \
        --max-cache-size "${ROSBAG_MAX_CACHE_SIZE_BYTES}" \
        --qos-profile-overrides-path "${QOS_FILE}" \
        "${bag_topics[@]}"
    RECORDER_PID=${LAST_PID}
    managed_process_healthy "${RECORDER_PID}" ||
        die "rosbag recorder leader/process group exited"
    startup_checkpoint
    wait_for_recorder_subscriptions "${required_topics[@]}"
    startup_checkpoint
    require_reliable_recorder_camera_subscriptions
    startup_checkpoint

    final_enable_gate "${required_topics[@]}"
    enable_camera_trigger
    # A successful trigger-enable response is the runtime boundary.  From
    # this point onward association quality is recorded by the driver/guard
    # and judged by the validator; it must not stop the raw rosbag.
    printf 'running\n' >"${PHASE_FILE}"
    printf 'capture_started_utc=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)" >>"${SESSION_DIR}/manifest.txt"
    ok "synchronized collection is running; Ctrl+C performs safe stop"
    monitor_capture "${duration_s}"
    shutdown_capture

    trap - INT TERM HUP EXIT
    if [[ "${RUN_FAILED}" == "0" ||
            "${PENDING_FINALIZATION_READY}" == "1" ]]; then
        return 0
    fi
    return 3
}

shutdown_result_field() {
    local key=$1
    [[ -s "${SHUTDOWN_RESULT_FILE}" ]] || return 1
    awk -F= -v wanted="${key}" '
        $1 == wanted {
            sub(/^[^=]*=/, "", $0)
            print
            found=1
            exit
        }
        END {if (!found) exit 1}
    ' "${SHUTDOWN_RESULT_FILE}"
}

env_file_field() {
    local file=$1
    local key=$2
    [[ -s "${file}" ]] || return 1
    awk -F= -v wanted="${key}" '
        $1 == wanted {
            sub(/^[^=]*=/, "", $0)
            print
            found=1
            exit
        }
        END {if (!found) exit 1}
    ' "${file}"
}

finalize_capture() {
    local requested_session=$1
    local canonical_session pending_marker previous_result
    local schema previous_valid previous_quality previous_hardware_safe
    local previous_session previous_session_canonical
    local previous_residual state_result state_result_session
    local final_marker_tmp prepared_result provisional_marker=""
    local terminal_count=0 finalize_status=0
    local FINALIZE_INTERRUPTED=0

    [[ "${requested_session}" == /* ]] ||
        die "finalize requires an absolute session directory"
    canonical_session=$(realpath -e -- "${requested_session}") ||
        die "cannot resolve finalize session: ${requested_session}"
    [[ -d "${canonical_session}" ]] ||
        die "finalize session is not a directory: ${canonical_session}"
    SESSION_DIR=${canonical_session}
    pending_marker="${SESSION_DIR}/VALIDATION_PENDING"
    previous_result="${SESSION_DIR}/shutdown_result.env"

    mkdir -p "${STATE_DIR}"
    exec 9>"${LOCK_FILE}"
    flock -n 9 ||
        die "capture or another finalizer owns ${LOCK_FILE}; retry only when it exits"

    [[ ! -L "${pending_marker}" && -f "${pending_marker}" ]] ||
        die "session lacks a regular VALIDATION_PENDING marker"
    [[ "$(cat -- "${pending_marker}")" == "VALIDATION_PENDING" ]] ||
        die "VALIDATION_PENDING marker content is invalid"
    local marker marker_text
    for marker in ABORTED; do
        [[ ! -e "${SESSION_DIR}/${marker}" &&
            ! -L "${SESSION_DIR}/${marker}" ]] ||
            die "finalize refuses conflicting terminal marker: ${marker}"
    done
    for marker in VALIDATED VALIDATED_WITH_GAPS INVALID; do
        if [[ -e "${SESSION_DIR}/${marker}" ||
                -L "${SESSION_DIR}/${marker}" ]]; then
            [[ ! -L "${SESSION_DIR}/${marker}" &&
                -f "${SESSION_DIR}/${marker}" ]] ||
                die "finalize refuses non-regular terminal marker: ${marker}"
            terminal_count=$((terminal_count + 1))
            provisional_marker=${marker}
        fi
    done
    (( terminal_count <= 1 )) ||
        die "finalize refuses multiple conflicting terminal markers"
    if [[ -n "${provisional_marker}" ]]; then
        marker_text=$(cat -- "${SESSION_DIR}/${provisional_marker}")
        case "${provisional_marker}" in
            VALIDATED|VALIDATED_WITH_GAPS)
                [[ "${marker_text}" == "${provisional_marker}" ]] ||
                    die "provisional terminal marker content is invalid"
                ;;
            INVALID)
                [[ "${marker_text}" == "INVALID - inspect validation.json and logs; data preserved" ]] ||
                    die "provisional INVALID marker content is invalid"
                ;;
        esac
        warn "recovering interrupted final-marker publication; strict validation will run again"
    fi

    schema=$(env_file_field "${previous_result}" schema_version) ||
        die "pending session has no readable shutdown_result.env"
    previous_valid=$(env_file_field "${previous_result}" valid) ||
        die "pending shutdown result lacks valid"
    previous_quality=$(env_file_field "${previous_result}" quality_state) ||
        die "pending shutdown result lacks quality_state"
    previous_hardware_safe=$(env_file_field \
        "${previous_result}" hardware_safe) ||
        die "pending shutdown result lacks hardware_safe"
    previous_residual=$(env_file_field \
        "${previous_result}" residual_groups) ||
        die "pending shutdown result lacks residual_groups"
    previous_session=$(env_file_field "${previous_result}" session_dir) ||
        die "pending shutdown result lacks session_dir"
    previous_session_canonical=$(realpath -e -- "${previous_session}") ||
        die "pending shutdown result session_dir cannot be resolved"
    [[ "${previous_session_canonical}" == "${SESSION_DIR}" ]] ||
        die "pending shutdown result belongs to another session"
    [[ "${schema}" == "1" && "${previous_hardware_safe}" == "1" &&
        "${previous_residual}" == "0" ]] ||
        die "pending shutdown result is not hardware-safe"
    if [[ "${previous_valid}" == "0" &&
            "${previous_quality}" == "VALIDATION_PENDING" ]]; then
        :
    elif [[ -n "${provisional_marker}" &&
            "${previous_quality}" == "${provisional_marker}" &&
            ( ( "${previous_valid}" == "1" &&
                ( "${previous_quality}" == "VALIDATED" ||
                  "${previous_quality}" == "VALIDATED_WITH_GAPS" ) ) ||
              ( "${previous_valid}" == "0" &&
                "${previous_quality}" == "INVALID" ) ) ]]; then
        warn "recovering interrupted finalized shutdown-result publication"
    else
        die "pending shutdown result has an incompatible validation state"
    fi

    CONFIG_FILE="${SESSION_DIR}/config_snapshot/capture.env"
    VALIDATOR_SCRIPT="${SESSION_DIR}/config_snapshot/validate_capture.py"
    SUMMARY_SCRIPT="${SESSION_DIR}/config_snapshot/summarize_capture.py"
    for marker in "${CONFIG_FILE}" "${VALIDATOR_SCRIPT}" "${SUMMARY_SCRIPT}" \
            "${SESSION_DIR}/rosbag2/metadata.yaml" \
            "${SESSION_DIR}/health.json"; do
        [[ ! -L "${marker}" && -f "${marker}" ]] ||
            die "pending session evidence is missing or not regular: ${marker}"
    done

    set +u
    # shellcheck disable=SC1090
    source "${CONFIG_FILE}"
    set -u
    assert_fixed_topology
    [[ ! -s "${RESIDUAL_GROUPS_FILE}" ]] ||
        die "finalize refuses unresolved global residual process evidence"
    source_ros

    BAG_URI="${SESSION_DIR}/rosbag2"
    HEALTH_FILE="${SESSION_DIR}/health.json"
    RUNTIME_ANNOTATIONS_FILE="${SESSION_DIR}/runtime_annotations.log"
    STOP_REASON=$(env_file_field "${previous_result}" stop_reason) ||
        STOP_REASON="unknown"
    CAPTURE_ENDED_UTC=$(env_file_field "${previous_result}" ended_utc) ||
        die "pending shutdown result lacks ended_utc"
    SHUTDOWN_SUPERVISOR_PID=$(env_file_field \
        "${previous_result}" supervisor_pid) ||
        die "pending shutdown result lacks supervisor_pid"
    SUPERVISOR_STARTTIME=$(env_file_field \
        "${previous_result}" supervisor_starttime) ||
        die "pending shutdown result lacks supervisor_starttime"
    HARDWARE_SAFE=1
    RESIDUAL_STATE_PRESENT=0
    RUN_FAILED=0
    VALIDATION_STATE="INVALID"
    VALIDATION_COMPLETED_UTC=""

    trap 'FINALIZE_INTERRUPTED=1' INT TERM HUP
    info "strict offline validation started: ${SESSION_DIR}"
    validate_finished_capture
    if [[ "${FINALIZE_INTERRUPTED}" != "0" ]]; then
        warn "finalize interrupted; exact VALIDATION_PENDING marker was preserved"
        trap - INT TERM HUP
        return 130
    fi
    trap '' INT TERM HUP
    [[ ! -L "${pending_marker}" && -f "${pending_marker}" &&
        "$(cat -- "${pending_marker}")" == "VALIDATION_PENDING" ]] ||
        die "VALIDATION_PENDING changed during validation; session remains fail-closed"
    for marker in VALIDATED VALIDATED_WITH_GAPS INVALID ABORTED; do
        if [[ ( -e "${SESSION_DIR}/${marker}" ||
                -L "${SESSION_DIR}/${marker}" ) &&
                "${marker}" != "${provisional_marker}" ]]; then
            die "terminal marker set changed during validation; session remains fail-closed"
        fi
    done
    if [[ -n "${provisional_marker}" ]]; then
        [[ ! -L "${SESSION_DIR}/${provisional_marker}" &&
            -f "${SESSION_DIR}/${provisional_marker}" &&
            "$(cat -- "${SESSION_DIR}/${provisional_marker}")" == "${marker_text}" ]] ||
            die "provisional terminal marker changed during validation"
    fi

    if [[ "${RUN_FAILED}" != "0" ]]; then
        VALIDATION_STATE="INVALID"
        finalize_status=3
    fi
    VALIDATION_COMPLETED_UTC=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)
    printf 'validation_completed_utc=%s\n' \
        "${VALIDATION_COMPLETED_UTC}" >>"${SESSION_DIR}/manifest.txt" || {
        RUN_FAILED=1
        VALIDATION_STATE="INVALID"
        finalize_status=3
    }

    state_result="${STATE_DIR}/shutdown_result.env"
    prepared_result="${SESSION_DIR}/.shutdown_result.final.tmp.$$"
    SHUTDOWN_RESULT_FILE="${prepared_result}"
    write_shutdown_result || {
        rm -f -- "${prepared_result}"
        trap - INT TERM HUP
        die "could not persist finalized shutdown result; pending marker preserved"
    }

    final_marker_tmp="${SESSION_DIR}/.final_marker.tmp.$$"
    if [[ "${VALIDATION_STATE}" == "INVALID" ]]; then
        printf 'INVALID - inspect validation.json and logs; data preserved\n' \
            >"${final_marker_tmp}" || {
            trap - INT TERM HUP
            die "cannot prepare INVALID marker; pending marker preserved"
        }
    else
        printf '%s\n' "${VALIDATION_STATE}" >"${final_marker_tmp}" || {
            trap - INT TERM HUP
            die "cannot prepare validation marker; pending marker preserved"
        }
    fi
    # Keep exact pending until both terminal evidence files are atomically
    # published. Any crash before its removal remains fail-closed and retryable.
    if [[ -n "${provisional_marker}" &&
            "${provisional_marker}" != "${VALIDATION_STATE}" ]]; then
        rm -f -- "${SESSION_DIR}/${provisional_marker}" || {
            rm -f -- "${final_marker_tmp}" "${prepared_result}"
            trap - INT TERM HUP
            die "cannot clear provisional terminal marker; pending marker preserved"
        }
    fi
    mv -f -- "${final_marker_tmp}" "${SESSION_DIR}/${VALIDATION_STATE}" || {
        rm -f -- "${prepared_result}"
        trap - INT TERM HUP
        die "cannot publish terminal marker; pending marker preserved"
    }
    mv -f -- "${prepared_result}" "${previous_result}" || {
        trap - INT TERM HUP
        die "cannot publish finalized shutdown result; marker conflict remains fail-closed"
    }
    SHUTDOWN_RESULT_FILE="${previous_result}"
    rm -f -- "${pending_marker}" || {
        trap - INT TERM HUP
        die "cannot publish terminal marker; session remains fail-closed"
    }

    write_run_summary || finalize_status=3
    state_result_session=$(env_file_field \
        "${state_result}" session_dir 2>/dev/null || true)
    if [[ "${state_result_session}" == "${SESSION_DIR}" ]]; then
        cp -a -- "${SHUTDOWN_RESULT_FILE}" "${state_result}.tmp.$$" &&
            mv -f -- "${state_result}.tmp.$$" "${state_result}" ||
            warn "global last-shutdown snapshot could not be refreshed"
    fi
    trap - INT TERM HUP

    if [[ "${finalize_status}" == "0" ]]; then
        ok "capture ${VALIDATION_STATE}: ${SESSION_DIR}"
    else
        red "[FAIL] capture finalized INVALID; data was preserved: ${SESSION_DIR}"
    fi
    return "${finalize_status}"
}

report_shutdown_result() {
    local expected_starttime=$1
    local schema result_starttime hardware_safe valid residual session quality
    schema=$(shutdown_result_field schema_version) || {
        red "[FAIL] shutdown result is missing or malformed"
        return 2
    }
    result_starttime=$(shutdown_result_field supervisor_starttime) || return 2
    hardware_safe=$(shutdown_result_field hardware_safe) || return 2
    valid=$(shutdown_result_field valid) || return 2
    residual=$(shutdown_result_field residual_groups) || return 2
    quality=$(shutdown_result_field quality_state) || return 2
    session=$(shutdown_result_field session_dir 2>/dev/null || true)
    [[ "${schema}" == "1" ]] || {
        red "[FAIL] unsupported shutdown result schema: ${schema}"
        return 2
    }
    [[ "${result_starttime}" == "${expected_starttime}" ]] || {
        red "[FAIL] shutdown result does not belong to the requested supervisor"
        return 2
    }
    [[ "${hardware_safe}" =~ ^[01]$ && "${valid}" =~ ^[01]$ &&
        "${residual}" =~ ^[01]$ ]] || {
        red "[FAIL] shutdown result has invalid boolean fields"
        return 2
    }
    info "shutdown result: hardware_safe=${hardware_safe} valid=${valid} quality_state=${quality} residual_groups=${residual} session=${session}"
    if [[ -s "${RESIDUAL_GROUPS_FILE}" ]]; then
        cat "${RESIDUAL_GROUPS_FILE}" >&2 || true
    fi
    if [[ "${hardware_safe}" != "1" ]]; then
        red "[FAIL] stop completed without proof that DO3/camera input is safe"
        return 4
    fi
    if [[ "${quality}" == "VALIDATION_PENDING" && "${valid}" == "0" &&
            "${residual}" == "0" ]]; then
        ok "safe stop completed; strict validation is pending"
        info "finalize with: bash scripts/sync_capture/sync_capture.sh finalize ${session}"
        return 0
    fi
    if [[ "${valid}" != "1" ]]; then
        red "[FAIL] hardware is safe, but the captured data is INVALID/ABORTED"
        return 3
    fi
    ok "safe stop completed and capture is ${quality}"
    return 0
}

status_capture() {
    local result=0
    local active=0
    local gpio_expected_used=0
    local line_info
    mkdir -p "${STATE_DIR}"
    if [[ -s "${SUPERVISOR_PID_FILE}" \
            && -s "${SUPERVISOR_STARTTIME_FILE}" ]]; then
        local pid expected_starttime session phase
        pid=$(cat "${SUPERVISOR_PID_FILE}")
        expected_starttime=$(cat "${SUPERVISOR_STARTTIME_FILE}")
        session=$(cat "${SESSION_DIR_FILE}" 2>/dev/null || true)
        phase=$(cat "${PHASE_FILE}" 2>/dev/null || echo unknown)
        if supervisor_identity_valid "${pid}" "${expected_starttime}"; then
            ok "capture supervisor running PID=${pid}"
            active=1
        else
            red "[FAIL] stale or mismatched supervisor identity PID=${pid}"
            result=1
        fi
        info "session=${session} phase=${phase}"
        for name in lidar camera imu gnss guard recorder; do
            if [[ -s "${STATE_DIR}/${name}.pid" ]]; then
                local child
                child=$(cat "${STATE_DIR}/${name}.pid")
                if managed_process_healthy "${child}"; then
                    printf '[OK] %-8s PID/PGID=%s alive\n' \
                        "${name}" "${child}"
                    [[ "${name}" != "camera" ]] || gpio_expected_used=1
                else
                    printf '[FAIL] %-8s PGID=%s dead\n' "${name}" "${child}"
                    result=1
                fi
            elif [[ "${phase}" == "running" || "${phase}" == "stopping" ]]; then
                printf '[FAIL] %-8s has no PGID state\n' "${name}"
                result=1
            fi
        done
        if [[ -s "${session}/health.json" ]]; then
            timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
                python3 -m json.tool "${session}/health.json" || result=1
        fi
        if [[ -s "${FAULT_FILE}" ]]; then
            cat "${FAULT_FILE}" >&2
            result=1
        fi
        local storage_path=${session:-${CAPTURE_ROOT}}
        timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
            df -h "${storage_path}" || result=1
    elif [[ -e "${SUPERVISOR_PID_FILE}" \
            || -e "${SUPERVISOR_STARTTIME_FILE}" ]]; then
        red "[FAIL] incomplete stale supervisor identity state"
        result=1
    elif [[ -s "${STATE_DIR}/last_session" ]]; then
        info "no active capture; last session=$(cat "${STATE_DIR}/last_session")"
    else
        info "no active or previous capture state"
    fi
    if [[ -s "${SHUTDOWN_RESULT_FILE}" ]]; then
        local result_starttime hardware_safe valid residual quality session
        result_starttime=$(shutdown_result_field supervisor_starttime || true)
        hardware_safe=$(shutdown_result_field hardware_safe || true)
        valid=$(shutdown_result_field valid || true)
        residual=$(shutdown_result_field residual_groups || true)
        quality=$(shutdown_result_field quality_state || true)
        session=$(shutdown_result_field session_dir || true)
        info "last shutdown: hardware_safe=${hardware_safe:-unknown} valid=${valid:-unknown} quality_state=${quality:-unknown} residual_groups=${residual:-unknown}"
        if [[ "${hardware_safe}" == "1" && "${residual}" == "0" &&
                "${valid}" == "0" &&
                "${quality}" == "VALIDATION_PENDING" ]]; then
            warn "last capture is hardware-safe but validation is unfinished"
            info "finalize with: bash scripts/sync_capture/sync_capture.sh finalize ${session}"
        fi
        if [[ "${hardware_safe}" == "1" && "${residual}" == "0" &&
                ( ( "${valid}" == "1" &&
                    ( "${quality}" == "VALIDATED" ||
                      "${quality}" == "VALIDATED_WITH_GAPS" ) ) ||
                  ( "${valid}" == "0" &&
                    "${quality}" == "VALIDATION_PENDING" ) ) ]]; then
            :
        else
            result=1
        fi
    fi
    if [[ -s "${RESIDUAL_GROUPS_FILE}" ]]; then
        red "[FAIL] unresolved residual process groups:"
        cat "${RESIDUAL_GROUPS_FILE}" >&2 || true
        result=1
    fi
    local n_ptp n_phc
    n_ptp=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        pgrep -c -x ptp4l 2>/dev/null || true)
    n_phc=$(timeout "${PROCESS_PROBE_TIMEOUT_S}" \
        pgrep -c -x phc2sys 2>/dev/null || true)
    printf 'ptp4l=%s phc2sys=%s\n' "${n_ptp:-0}" "${n_phc:-0}"
    [[ "${n_ptp:-0}" == "1" && "${n_phc:-0}" == "1" ]] || result=1
    if [[ "${active}" == "1" ]] && ! runtime_time_sync_healthy; then
        red "[FAIL] active capture time-sync health is stale/out of limits"
        result=1
    fi
    line_info=$(timeout "${RUNTIME_COMMAND_TIMEOUT_S}" \
        gpioinfo "${GPIO_CHIP}" | grep -E \
        "line[[:space:]]+${GPIO_LINE}:" || true)
    printf '%s\n' "${line_info}"
    if [[ "${gpio_expected_used}" == "1" ]]; then
        grep -Fq 'ct020_gpio_trigger' <<<"${line_info}" || result=1
    else
        grep -q 'unused' <<<"${line_info}" || result=1
    fi
    return "${result}"
}

stop_capture() {
    [[ -s "${SUPERVISOR_PID_FILE}" \
        && -s "${SUPERVISOR_STARTTIME_FILE}" ]] ||
        die "no complete active capture supervisor identity"
    local pid expected_starttime index status
    pid=$(cat "${SUPERVISOR_PID_FILE}")
    expected_starttime=$(cat "${SUPERVISOR_STARTTIME_FILE}")
    supervisor_identity_valid "${pid}" "${expected_starttime}" ||
        die "supervisor identity is stale/mismatched; no signal was sent"
    info "requesting safe stop from supervisor PID=${pid}"
    kill -INT "${pid}" 2>/dev/null || true
    for ((index=0; index<1200; index++)); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            if report_shutdown_result "${expected_starttime}"; then
                return 0
            else
                status=$?
                return "${status}"
            fi
        fi
        if [[ "$(process_starttime "${pid}" 2>/dev/null || true)" != \
                "${expected_starttime}" ]]; then
            if report_shutdown_result "${expected_starttime}"; then
                return 0
            else
                status=$?
                return "${status}"
            fi
        fi
        sleep 0.25
    done
    die "supervisor did not exit within 300s; no destructive signal was sent"
}

main() {
    local command=${1:-help}
    [[ $# -eq 0 ]] || shift
    trap early_interrupt INT TERM HUP
    case "${command}" in
        preflight)
            assert_fixed_topology
            [[ $# -eq 0 ]] || die "preflight takes no arguments"
            resolve_capture_root 0 "${CAPTURE_ROOT}"
            preflight
            ;;
        run|start)
            assert_fixed_topology
            run_capture "$@"
            ;;
        status)
            assert_fixed_topology
            [[ $# -eq 0 ]] || die "status takes no arguments"
            status_capture
            ;;
        stop)
            [[ $# -eq 0 ]] || die "stop takes no arguments"
            stop_capture
            ;;
        finalize)
            [[ $# -eq 1 ]] || die "finalize requires one absolute session directory"
            finalize_capture "$1"
            ;;
        help|-h|--help)
            usage
            ;;
        *)
            usage >&2
            die "unknown command: ${command}"
            ;;
    esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
