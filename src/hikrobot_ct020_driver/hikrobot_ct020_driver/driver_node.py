# -*- coding: utf-8 -*-
"""Hikrobot MV-CT020G-60GC01-MAX GigE 相机驱动（基于开源 libaravis，零厂商 SDK）。

free-run 采集发布 /camera/image_raw（Bayer 原始图）与 /camera/camera_info，
并支持 camera_info_url 加载及 set_camera_info 标定落盘。

trigger_mode:=line0 时配置 Line0 硬触发。当前实机线路为 J25 pin6
DO_40V_3（gpiochip1 line 9）驱动相机 Line0。驱动订阅正式触发节点发布的
TriggerEvent，以 CLOCK_MONOTONIC 接收延迟窗口和相机 FrameID 关联帧；匹配成功时
header.stamp 改写为 gpiod 写高成功返回后采样的 CLOCK_REALTIME 软件时间，原始
buffer 完成队列 pop 处理时相邻采样的 realtime/monotonic 时钟对保留在
FrameTriggerAssociation。该时间不是硬件捕获的电气边沿，
也不是曝光开始或曝光中心；未匹配或歧义帧不会伪装成已同步帧。

依赖（apt，全开源）：
    sudo apt install gir1.2-aravis-0.8 python3-gi aravis-tools
"""
import array
from collections import deque
from dataclasses import dataclass
import json
import os
import threading
import time

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from hikrobot_ct020_interfaces.msg import (
    FrameTriggerAssociation,
    TriggerEvent,
)
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import CameraInfo, Image
from sensor_msgs.srv import SetCameraInfo
from std_msgs.msg import Bool

from . import camera_info as ci
from .auto_gain import AutoGainConfig, AutoGainController


CAPTURE_IMAGE_QOS_DEPTH = 128
CAPTURE_PUBLISH_QUEUE_DEPTH = 16
CAPTURE_ARAVIS_BUFFER_COUNT = 16
CAPTURE_SOCKET_BUFFER_BYTES = 8 * 1024 * 1024
CAPTURE_MIN_PACKET_SIZE = 7000


def _format_stream_statistics(values):
    """Label Aravis stream counters according to the returned API shape.

    Python GI dispatches ``get_statistics`` on an ``ArvGvStream`` to
    ``arv_gv_stream_get_statistics``.  That method returns the two packet
    counters ``(resent, missing)``.  The generic ``ArvStream`` method instead
    returns three buffer counters ``(completed, failures, underruns)``.
    """
    vals = tuple(values)
    if len(vals) == 2:
        return ' | stream resent=%d missing=%d' % (vals[0], vals[1])
    if len(vals) >= 3:
        return (' | stream completed=%d failures=%d underruns=%d'
                % (vals[0], vals[1], vals[2]))
    return ' | stream statistics=%r' % (vals,)


def _validate_packet_size_contract(requested, minimum, actual, trigger_mode):
    """Validate the configured GVSP packet size before hardware readiness."""
    requested = int(requested)
    minimum = int(minimum)
    actual = int(actual)
    if requested < 0:
        raise ValueError('packet_size must be >= 0 (0 means auto probe)')
    if not 1500 <= minimum <= 8000:
        raise ValueError('minimum_packet_size must be in [1500, 8000]')
    if actual <= 0:
        raise RuntimeError('camera returned invalid GVSP packet size %d' % actual)
    if trigger_mode == 'line0':
        if actual < minimum:
            raise RuntimeError(
                'GVSP packet-size readback %d is below required minimum %d'
                % (actual, minimum))
        if requested > 0 and actual != requested:
            raise RuntimeError(
                'GVSP packet-size readback mismatch: requested=%d actual=%d'
                % (requested, actual))
    return actual


def capture_image_qos():
    """Return the formal raw Image/CameraInfo capture QoS contract."""
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=CAPTURE_IMAGE_QOS_DEPTH,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )


try:
    import gi
    gi.require_version('Aravis', '0.8')
    from gi.repository import Aravis
except (ImportError, ValueError) as e:
    raise ImportError(
        "需要 Aravis 绑定：sudo apt install gir1.2-aravis-0.8 python3-gi aravis-tools") from e

# GigE PFNC 像素格式 → (ROS encoding, 每像素字节数)
# 字节数用于算 msg.step —— 写死 1/3 会让 16bit 格式静默出错图。
ENCODINGS = {
    'BayerGB8': ('bayer_gbrg8', 1),
    'BayerRG8': ('bayer_rggb8', 1),
    'BayerGR8': ('bayer_grbg8', 1),
    'BayerBG8': ('bayer_bggr8', 1),
    'Mono8': ('mono8', 1),
    'Mono16': ('mono16', 2),
    'RGB8': ('rgb8', 3),
    'BGR8': ('bgr8', 3),
}


def _build_status_names():
    """Aravis.BufferStatus 枚举值 → 可读名。跨版本防御性构建（某些值可能不存在）。
    坏帧按类型细分能区分：missing_packets(丢包) / size_mismatch(格式/尺寸不符) /
    timeout(组包超时)——三者对策完全不同。"""
    names = {}
    for attr in ('SUCCESS', 'CLEARED', 'TIMEOUT', 'MISSING_PACKETS',
                 'WRONG_PACKET_ID', 'SIZE_MISMATCH', 'FILLING', 'ABORTED',
                 'PAYLOAD_NOT_SUPPORTED', 'ERROR'):
        v = getattr(Aravis.BufferStatus, attr, None)
        if v is not None:
            names[int(v)] = attr.lower()
    return names


STATUS_NAMES = _build_status_names()


def _stamp_to_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _sample_clock_pair():
    """Return an adjacent CLOCK_REALTIME/CLOCK_MONOTONIC sample pair.

    The monotonic value is the midpoint of the two reads bracketing realtime,
    so both fields describe the same buffer-pop handling instant.  Aravis'
    system timestamp is deliberately not mixed into this pair: for GigE it is
    sampled at packet-leader reception, not at completed-buffer pop.
    """
    mono_before = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    realtime_ns = time.clock_gettime_ns(time.CLOCK_REALTIME)
    mono_after = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    return realtime_ns, (mono_before + mono_after) // 2


@dataclass(frozen=True)
class _LeaderTimestampProbe:
    """Validated Aravis host leader timestamp mapped to monotonic time."""

    valid: bool
    system_timestamp_ns: int
    monotonic_ns: int
    leader_to_pop_ns: int
    reason: str


def _validate_leader_timestamp(system_timestamp_ns, receive_rt_ns,
                               receive_mono_ns, max_age_ns):
    """Map a plausible Aravis system timestamp into the monotonic domain.

    Aravis documents the GigE system timestamp as a host timestamp sampled
    when the frame leader packet is received.  It is useful for diagnosing a
    completed-buffer backlog.  It is neither a camera exposure timestamp nor
    an electrical-edge timestamp; it can only be used as a host receive-time
    association clock after clock-domain continuity is also verified.
    """
    value = int(system_timestamp_ns)
    receive_rt_ns = int(receive_rt_ns)
    receive_mono_ns = int(receive_mono_ns)
    max_age_ns = int(max_age_ns)
    if value <= 0:
        return _LeaderTimestampProbe(
            False, value, 0, 0, 'zero/non-positive Aravis timestamp')
    if receive_rt_ns <= 0 or receive_mono_ns <= 0 or max_age_ns <= 0:
        return _LeaderTimestampProbe(
            False, value, 0, 0, 'invalid clock-pair/probe bound')
    leader_to_pop_ns = receive_rt_ns - value
    if leader_to_pop_ns < 0:
        return _LeaderTimestampProbe(
            False, value, 0, leader_to_pop_ns,
            'Aravis timestamp is later than completed-buffer pop')
    if leader_to_pop_ns > max_age_ns:
        return _LeaderTimestampProbe(
            False, value, 0, leader_to_pop_ns,
            'Aravis timestamp exceeds diagnostic age bound')
    monotonic_ns = receive_mono_ns - leader_to_pop_ns
    if monotonic_ns <= 0 or monotonic_ns > receive_mono_ns:
        return _LeaderTimestampProbe(
            False, value, 0, leader_to_pop_ns,
            'mapped Aravis monotonic timestamp is invalid')
    return _LeaderTimestampProbe(
        True, value, monotonic_ns, leader_to_pop_ns,
        'valid leader timestamp mapping')


def _validate_leader_timestamp_continuity(
        probe, previous_system_timestamp_ns, previous_monotonic_ns,
        max_clock_offset_change_ns):
    """Reject realtime steps or inconsistent leader-clock mappings.

    Aravis' GigE leader timestamp is in CLOCK_REALTIME.  Comparing its delta
    with the mapped CLOCK_MONOTONIC delta prevents a realtime step between
    samples (or between leader receipt and completed-buffer pop) from silently
    changing frame/trigger identity.
    """
    if not probe.valid:
        return probe
    previous_system_timestamp_ns = int(previous_system_timestamp_ns)
    previous_monotonic_ns = int(previous_monotonic_ns)
    tolerance_ns = int(max_clock_offset_change_ns)
    if tolerance_ns <= 0:
        return _LeaderTimestampProbe(
            False, probe.system_timestamp_ns, probe.monotonic_ns,
            probe.leader_to_pop_ns, 'invalid leader continuity bound')
    if previous_system_timestamp_ns <= 0 and previous_monotonic_ns <= 0:
        return _LeaderTimestampProbe(
            True, probe.system_timestamp_ns, probe.monotonic_ns,
            probe.leader_to_pop_ns, 'valid first leader timestamp mapping')
    if previous_system_timestamp_ns <= 0 or previous_monotonic_ns <= 0:
        return _LeaderTimestampProbe(
            False, probe.system_timestamp_ns, probe.monotonic_ns,
            probe.leader_to_pop_ns,
            'incomplete previous leader continuity state')
    system_delta_ns = (
        probe.system_timestamp_ns - previous_system_timestamp_ns)
    monotonic_delta_ns = probe.monotonic_ns - previous_monotonic_ns
    if system_delta_ns <= 0 or monotonic_delta_ns <= 0:
        return _LeaderTimestampProbe(
            False, probe.system_timestamp_ns, probe.monotonic_ns,
            probe.leader_to_pop_ns,
            'leader timestamp is not strictly increasing')
    offset_change_ns = abs(system_delta_ns - monotonic_delta_ns)
    if offset_change_ns > tolerance_ns:
        return _LeaderTimestampProbe(
            False, probe.system_timestamp_ns, probe.monotonic_ns,
            probe.leader_to_pop_ns,
            'leader clock-domain continuity changed by %dns (limit=%dns)'
            % (offset_change_ns, tolerance_ns))
    return _LeaderTimestampProbe(
        True, probe.system_timestamp_ns, probe.monotonic_ns,
        probe.leader_to_pop_ns, 'valid leader timestamp continuity')


@dataclass(frozen=True)
class _PendingTrigger:
    event: TriggerEvent
    acquisition_epoch: int
    callback_monotonic_ns: int
    source_valid: bool = True
    time_valid: bool = True
    release_succeeded: bool = True


@dataclass(frozen=True)
class _PendingPublication:
    """A deep-copied Image/CameraInfo pair owned by the publisher worker."""

    image: Image
    camera_info: CameraInfo
    unassociated: bool
    acquisition_epoch: int
    trigger_sequence: int
    enqueued_monotonic_ns: int


class Ct020DriverNode(Node):

    _EXPECTED_GPIO_CHIPS = ('gpiochip1', '/dev/gpiochip1')
    _EXPECTED_GPIO_LINE = 9
    _EXPECTED_IDLE_VALUE = 0
    _EXPECTED_ACTIVE_VALUE = 1

    def __init__(self):
        super().__init__('ct020_camera_driver')
        p = self.declare_parameter
        self.device_id = p('device_id', '').value          # 空 = 取发现的第一台
        self.pixel_format = p('pixel_format', 'BayerGB8').value
        self.fps = float(p('fps', 10.0).value)
        self.packet_size = int(p('packet_size', 1500).value)
        self.minimum_packet_size = int(
            p('minimum_packet_size', CAPTURE_MIN_PACKET_SIZE).value)
        self.packet_delay_ns = int(p('packet_delay_ns', 20000).value)  # SCPD 防丢包
        self.frame_id = p('frame_id', 'camera_optical_frame').value
        self.image_topic = p('image_topic', '/camera/image_raw').value
        self.unassociated_image_topic = p(
            'unassociated_image_topic',
            '/camera/unassociated_image_raw').value
        self.unassociated_info_topic = p(
            'unassociated_camera_info_topic',
            '/camera/unassociated_camera_info').value
        self.trigger_mode = p('trigger_mode', 'off').value  # off | line0
        self.line_debounce_us = float(p('line_debounce_us', 50.0).value)
        self.trigger_event_topic = p(
            'trigger_event_topic', '/camera/trigger_event').value
        self.association_topic = p(
            'association_topic', '/camera/frame_trigger_association').value
        self.trigger_ready_topic = p(
            'trigger_ready_topic', '/camera/hardware_trigger_ready').value
        self.rewrite_stamp_from_trigger = bool(
            p('rewrite_stamp_from_trigger', True).value)
        self.association_timeout_s = float(
            p('association_timeout_s', 0.5).value)
        self.association_max_latency_s = float(
            p('association_max_latency_s', 0.5).value)
        self.association_ambiguity_s = float(
            p('association_ambiguity_s', 0.005).value)
        self.association_event_wait_s = float(
            p('association_event_wait_s', 0.02).value)
        self.association_timeout_check_period_s = float(
            p('association_timeout_check_period_s', 0.05).value)
        self.trigger_stream_timeout_s = float(
            p('trigger_stream_timeout_s', 1.0).value)
        self.recoverable_gap_max_consecutive = int(
            p('recoverable_gap_max_consecutive', 2).value)
        self.recoverable_gap_max_per_window = int(
            p('recoverable_gap_max_per_window', 2).value)
        self.recoverable_gap_window_s = float(
            p('recoverable_gap_window_s', 60.0).value)
        self.recoverable_gap_ratio_denominator = int(
            p('recoverable_gap_ratio_denominator', 2000).value)
        self.resync_required_matches = int(
            p('resync_required_matches', 3).value)
        self.continue_on_runtime_faults = bool(
            p('continue_on_runtime_faults', False).value)
        self.trigger_startup_quiet_s = float(
            p('trigger_startup_quiet_s', 0.15).value)
        self.trigger_startup_quarantine_limit = int(
            p('trigger_startup_quarantine_limit', 8).value)
        # 曝光/增益：off|once|continuous。自动曝光在弱光下会把曝光拉到数百 ms，
        # 直接把帧率钉死（实测室内 free-run 仅 ~2.4fps）；标定也要求固定曝光。
        self.exposure_auto = p('exposure_auto', 'off').value
        self.exposure_time_us = float(p('exposure_time_us', 4000.0).value)
        self.gain_auto = p('gain_auto', 'off').value
        self.gain = float(p('gain', 6.0).value)
        # Settings select the controller at startup; hardware readbacks live in
        # /diagnostics. ROS parameter writes must not pretend to reconfigure it.
        def ag_param(name, default):
            return p(name, default, descriptor=ParameterDescriptor(
                read_only=True)).value
        self.software_auto_gain = bool(ag_param('software_auto_gain', False))
        self.software_auto_exposure = bool(ag_param('software_auto_exposure', False))
        self._auto_gain_config = AutoGainConfig(
            target=float(ag_param('auto_gain_target', 100.0)),
            deadband=float(ag_param('auto_gain_deadband', 10.0)),
            roi=tuple(ag_param('auto_gain_roi', [0.05, 0.10, 0.95, 0.90])),
            gain_min=float(ag_param('auto_gain_min', 0.0)),
            gain_max=float(ag_param('auto_gain_max', 30.0)),
            step_up=float(ag_param('auto_gain_step_up', 1.0)),
            step_down=float(ag_param('auto_gain_step_down', 2.0)),
            interval_s=float(ag_param('auto_gain_interval_s', 0.5)),
            highlight_limit=float(ag_param('auto_gain_highlight_limit', 235.0)),
            max_saturation=float(ag_param('auto_gain_max_saturation', 0.005)),
            max_call_ms=float(ag_param('auto_gain_max_call_ms', 20.0)),
            fixed_exposure_us=4000.0,
            auto_exposure=self.software_auto_exposure,
            exposure_min_us=float(ag_param('auto_exposure_min_us', 4000.0)),
            exposure_max_us=float(ag_param('auto_exposure_max_us', 15000.0)),
            exposure_step_up_us=float(ag_param('auto_exposure_step_up_us', 2000.0)),
            exposure_step_down_us=float(ag_param('auto_exposure_step_down_us', 3000.0)))
        self._auto_gain_control = None
        self._auto_gain_log_key = None
        if self.software_auto_exposure and not self.software_auto_gain:
            raise ValueError('software_auto_exposure requires software_auto_gain=true')
        if self.software_auto_exposure:
            c = self._auto_gain_config
            if not (4000.0 <= c.exposure_min_us <= c.exposure_max_us <= 15000.0):
                raise ValueError('software auto exposure limits must be within 4000..15000 us')
            if not c.exposure_min_us <= self.exposure_time_us <= c.exposure_max_us:
                raise ValueError('initial exposure must be within the software auto range')
        if self.software_auto_gain:
            if self.exposure_auto != 'off' or self.gain_auto != 'off':
                raise ValueError('software_auto_gain requires exposure_auto '
                                 'and gain_auto both off')
            if (not self.software_auto_exposure
                    and abs(self.exposure_time_us - 4000.0) > 0.01):
                raise ValueError('software_auto_gain requires fixed 4000 us exposure')
            if not (self.pixel_format.startswith('Bayer')
                    and self.pixel_format.endswith('8')):
                raise ValueError('software_auto_gain requires an 8-bit Bayer format')
        self.n_buffers = int(
            p('n_buffers', CAPTURE_ARAVIS_BUFFER_COUNT).value)
        self.publish_queue_depth = int(
            p('publish_queue_depth', CAPTURE_PUBLISH_QUEUE_DEPTH).value)
        self.publish_queue_max_age_s = float(
            p('publish_queue_max_age_s', 0.5).value)
        self.publish_drain_timeout_s = float(
            p('publish_drain_timeout_s', 3.0).value)
        self.diag_period = float(p('diag_period_s', 5.0).value)
        self.reconnect_period = float(p('reconnect_period_s', 4.0).value)
        self.camera_name = p('camera_name', 'ct020').value
        camera_info_url = p('camera_info_url', ci.DEFAULT_URL).value
        # GigE 抗丢包（2MP@10fps≈160Mbps，突发到达易溢出默认 socket 缓冲）
        self.packet_resend = bool(p('packet_resend', True).value)
        self.packet_timeout_us = int(p('packet_timeout_us', 40000).value)
        self.frame_retention_us = int(p('frame_retention_us', 200000).value)
        self.socket_buffer_bytes = int(
            p('socket_buffer_bytes', CAPTURE_SOCKET_BUFFER_BYTES).value)

        if self.trigger_mode not in ('off', 'line0'):
            raise ValueError('trigger_mode must be off or line0')
        if self.packet_size < 0:
            raise ValueError('packet_size must be >= 0 (0 means auto probe)')
        if not 1500 <= self.minimum_packet_size <= 8000:
            raise ValueError('minimum_packet_size must be in [1500, 8000]')
        if self.association_timeout_s <= 0:
            raise ValueError('association_timeout_s must be > 0')
        if self.association_max_latency_s <= 0:
            raise ValueError('association_max_latency_s must be > 0')
        if self.association_timeout_s < self.association_max_latency_s:
            raise ValueError(
                'association_timeout_s must be >= association_max_latency_s')
        if self.association_ambiguity_s < 0:
            raise ValueError('association_ambiguity_s must be >= 0')
        if not 0 <= self.association_event_wait_s <= 0.1:
            raise ValueError('association_event_wait_s must be in [0, 0.1]')
        if not 0 < self.association_timeout_check_period_s <= 0.5:
            raise ValueError(
                'association_timeout_check_period_s must be in (0, 0.5]')
        if self.trigger_stream_timeout_s < 1.0:
            raise ValueError('trigger_stream_timeout_s must be >= 1.0')
        if not 1 <= self.recoverable_gap_max_consecutive <= 2:
            raise ValueError(
                'recoverable_gap_max_consecutive must be in [1, 2]')
        if not 1 <= self.recoverable_gap_max_per_window <= 2:
            raise ValueError(
                'recoverable_gap_max_per_window must be in [1, 2]')
        if not 1.0 <= self.recoverable_gap_window_s <= 60.0:
            raise ValueError('recoverable_gap_window_s must be in [1, 60]')
        if self.recoverable_gap_ratio_denominator < 2000:
            raise ValueError(
                'recoverable_gap_ratio_denominator must be >= 2000')
        if not 2 <= self.resync_required_matches <= 10:
            raise ValueError('resync_required_matches must be in [2, 10]')
        if not 0.1 <= self.trigger_startup_quiet_s <= 1.0:
            raise ValueError('trigger_startup_quiet_s must be in [0.1, 1.0]')
        if self.trigger_startup_quarantine_limit < 1:
            raise ValueError('trigger_startup_quarantine_limit must be >= 1')
        if not 1_048_576 <= self.socket_buffer_bytes <= 64 * 1024 * 1024:
            raise ValueError(
                'socket_buffer_bytes must be in [1048576, 67108864]')
        if self.n_buffers <= 0:
            raise ValueError('n_buffers must be > 0')
        if not 1 <= self.publish_queue_depth <= 64:
            raise ValueError('publish_queue_depth must be in [1, 64]')
        if self.publish_queue_depth < self.n_buffers:
            raise ValueError(
                'publish_queue_depth must be >= n_buffers')
        if not 0.1 <= self.publish_queue_max_age_s <= 0.5:
            raise ValueError('publish_queue_max_age_s must be in [0.1, 0.5]')
        if not 0.5 <= self.publish_drain_timeout_s <= 5.0:
            raise ValueError('publish_drain_timeout_s must be in [0.5, 5.0]')
        if self.trigger_mode == 'line0':
            if self.exposure_auto != 'off':
                raise ValueError(
                    'line0 trigger requires exposure_auto=off')
            if self.fps <= 0:
                raise ValueError('line0 trigger requires fps > 0')
            trigger_period_us = 1_000_000.0 / self.fps
            maximum_exposure_us = (self._auto_gain_config.exposure_max_us
                                   if self.software_auto_exposure
                                   else self.exposure_time_us)
            if not 0 < maximum_exposure_us < trigger_period_us:
                raise ValueError(
                    'line0 maximum exposure must be > 0 and less than the '
                    'trigger period %.3fus' % trigger_period_us)

        if self.pixel_format not in ENCODINGS:
            raise ValueError('不支持的 pixel_format=%s（可选：%s）'
                             % (self.pixel_format, '/'.join(ENCODINGS)))
        self.encoding, self._bpp = ENCODINGS[self.pixel_format]

        # 标定：加载失败不致命——首次上电本来就没标过，先出图再标。
        self._calib_path = ci.resolve_url(camera_info_url, self.camera_name)
        self._calib = None
        self._calib_warned = False
        try:
            self._calib = ci.load(self._calib_path)
        except (ValueError, OSError) as e:
            self.get_logger().error('标定文件无效，按未标定运行：%s' % e)
        if self._calib:
            self.get_logger().info('已加载内参 %s：%s'
                                   % (self._calib_path, ci.summary(self._calib)))
        else:
            self.get_logger().warn(
                '未标定（%s 不存在）——/camera/camera_info 只含分辨率，image_proc '
                '无法去畸变。标定见 docs/tools/camera_calibration/BOARD_SPEC.md'
                % self._calib_path)

        # camera_info 话题与 set_camera_info 服务按 ROS 约定挂在图像话题的命名空间下，
        # 这样 cameracalibrator 的 camera:=/camera 约定才能找到
        # /camera/set_camera_info 服务并把结果存回来。
        ns = self.image_topic.rsplit('/', 1)[0] if '/' in self.image_topic else ''
        self.info_topic = (ns + '/camera_info') if ns else 'camera_info'
        srv_name = (ns + '/set_camera_info') if ns else 'set_camera_info'
        if len({self.image_topic, self.info_topic,
                self.unassociated_image_topic,
                self.unassociated_info_topic}) != 4:
            raise ValueError(
                'synchronized and unassociated camera topics must be distinct')

        self._assoc_lock = threading.Lock()
        self._assoc_cv = threading.Condition(self._assoc_lock)
        self._pending_triggers = deque()
        self._trigger_ready = False
        self._trigger_session_id = ''
        self._last_trigger_sequence = 0
        self._acquisition_epoch = 0
        self._last_camera_frame_id = None
        self._association_state = FrameTriggerAssociation.STATE_UNLOCKED
        self._association_state_reason = 'initializing'
        self._frame_decision_watermark_ns = 0
        self._discard_next_frame_for_resync = False
        self._awaiting_triggered_buffer = False
        self._awaiting_trigger_edge_mono_ns = 0
        self._association_fault_latched = False
        self._association_fault_reason = ''
        self._last_continuation_fault_log_ns = 0
        self._association_fault_evidence = ''
        self._latency_ema_ns = None
        self._latency_window = deque(maxlen=1024)
        self._trigger_callback_delay_window = deque(maxlen=1024)
        self._n_trigger_events = 0
        self._n_trigger_sequence_gaps = 0
        self._n_matched_frames = 0
        self._n_unmatched_frames = 0
        self._n_dropped_triggers = 0
        self._n_ambiguous = 0
        self._n_bad_associations = 0
        self._n_frame_id_gaps = 0
        self._n_desyncs = 0
        self._n_resyncs = 0
        self._n_recoverable_camera_gaps = 0
        self._max_consecutive_recoverable_camera_gaps = 0
        self._recoverable_gap_times_ns = deque()
        self._resync_match_streak = 0
        self._n_late_trigger_events = 0
        self._n_source_rejects = 0
        self._n_session_conflicts = 0
        self._n_realtime_invalid = 0
        self._n_release_failures = 0
        self._n_stream_timeout_reconnects = 0
        self._n_startup_quarantined_buffers = 0
        self._pending_highwater = 0
        self._n_leader_timestamp_valid = 0
        self._n_leader_timestamp_invalid = 0
        self._leader_to_pop_window = deque(maxlen=1024)
        self._leader_timestamp_last_reason = 'no buffer observed'
        self._last_leader_system_timestamp_ns = 0
        self._last_leader_monotonic_ns = 0
        self._n_leader_association_decisions = 0
        self._n_pop_association_decisions = 0
        self._last_association_decision_source = 'none'

        event_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=128,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        ready_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        # Formal synchronized capture requires every raw image and matching
        # CameraInfo sample.  A RELIABLE publisher remains compatible with
        # BEST_EFFORT viewers, while the deeper history absorbs bounded
        # recorder/DDS scheduling stalls instead of silently dropping frames.
        image_qos = capture_image_qos()
        self.pub_img = self.create_publisher(Image, self.image_topic,
                                             image_qos)
        self.pub_info = self.create_publisher(CameraInfo, self.info_topic,
                                              image_qos)
        self.pub_unassociated_img = self.create_publisher(
            Image, self.unassociated_image_topic, image_qos)
        self.pub_unassociated_info = self.create_publisher(
            CameraInfo, self.unassociated_info_topic, image_qos)
        self.pub_assoc = self.create_publisher(
            FrameTriggerAssociation, self.association_topic, event_qos)
        self.pub_trigger_ready = self.create_publisher(
            Bool, self.trigger_ready_topic, ready_qos)
        self.pub_diag = self.create_publisher(DiagnosticArray, '/diagnostics', 10)
        self.sub_trigger = self.create_subscription(
            TriggerEvent, self.trigger_event_topic,
            self._on_trigger_event, event_qos)
        self.srv_set_info = self.create_service(SetCameraInfo, srv_name,
                                                self._on_set_camera_info)
        self._stats_lock = threading.Lock()
        self._n_pub = 0
        self._n_unassociated_pub = 0
        self._n_prepared = 0
        self._n_enqueued = 0
        self._n_bad = 0
        self._bad_status = {}          # int(status) -> 累计计数，诊断坏帧类型
        self._publish_queue_highwater = 0
        self._publish_queue_overflows = 0
        self._publish_failures = 0
        self._publish_discarded = 0
        self._post_association_enqueue_failures = 0
        # 耗时探针分别量化 Aravis pop、消息准备/深拷贝和 DDS publish。
        self._t_pop_sum = 0.0
        self._t_prepare_sum = 0.0
        self._t_pub_sum = 0.0
        self._t_prepare_max = 0.0
        self._t_pub_max = 0.0
        self._n_pop = 0
        self._n_prepare_timed = 0
        self._n_pub_timed = 0
        self._publish_duration_window = deque(maxlen=1024)
        self._last_buffer_pop_mono_ns = None
        self._pop_interarrival_max_ns = 0
        self._diag_last_n = 0
        self._diag_last_prepared = 0
        self._diag_last_bad = 0
        self._diag_last_association_faults = 0
        self._diag_last_t = time.monotonic()
        self._stream = None
        self._cam_desc = '(未连接)'
        self._actual_packet_size = 0
        self._aravis_socket_buffer_mode = 'unconfigured'
        self._aravis_socket_buffer_size = 0
        self._size_warned = False
        self._stats_warned = False
        self._fatal_lock = threading.Lock()
        self._fatal_reason = ''
        self._publish_cv = threading.Condition()
        self._publish_queue = deque()
        self._publish_reserved = 0
        self._publish_inflight = False
        self._publish_inflight_enqueue_ns = 0
        self._publish_accepting = True
        self._publisher_stop = False
        self._publisher_worker_exited = False
        self._destroy_lock = threading.Lock()
        self._destroy_started = False
        self._stop = threading.Event()

        self.create_timer(self.diag_period, self._on_diag)
        self.create_timer(
            self.association_timeout_check_period_s,
            self._on_association_timeout)
        self.create_timer(0.05, self._on_publish_pipeline_watchdog)
        self.pub_trigger_ready.publish(Bool(data=False))

        self._publisher_thread = threading.Thread(
            target=self._publisher_loop, daemon=True,
            name='ct020_image_publisher')
        self._publisher_thread.start()
        self._thread = threading.Thread(target=self._acq_loop, daemon=True)
        self._thread.start()
        self.get_logger().info(
            'CT020 driver: fmt=%s fps=%.1f trigger=%s pkt=%d/SCPD %dns '
            'exp=%s/%.0fus gain=%s/%.1f buffers=%d sockbuf=%dB pubq=%d/%dms '
            'rmw=%s fastdds_pub=%s calib=%s'
            % (self.pixel_format, self.fps, self.trigger_mode,
               self.packet_size, self.packet_delay_ns,
               self.exposure_auto, self.exposure_time_us,
               self.gain_auto, self.gain, self.n_buffers,
               self.socket_buffer_bytes,
               self.publish_queue_depth,
               round(self.publish_queue_max_age_s * 1000.0),
               os.environ.get('RMW_IMPLEMENTATION', '(default)'),
               os.environ.get('RMW_FASTRTPS_PUBLICATION_MODE', '(default)'),
               'yes' if self._calib else 'no'))

    # ---------------------------------------------------------------- camera
    def _auto_enum(self, s):
        return {'off': Aravis.Auto.OFF, 'once': Aravis.Auto.ONCE,
                'continuous': Aravis.Auto.CONTINUOUS}.get(s, Aravis.Auto.OFF)

    def _context_ok(self):
        """Small seam for shutdown logic and hardware-free unit tests."""
        return self.context.ok()

    # ------------------------------------------------ trigger association
    def _set_trigger_ready(self, ready):
        with self._assoc_cv:
            if ready and self._association_fault_latched:
                raise RuntimeError(
                    'association fault is latched for this capture process: '
                    + self._association_fault_reason)
            self._trigger_ready = bool(ready)
            self._assoc_cv.notify_all()
        # SIGINT may invalidate the ROS context before the acquisition thread
        # finishes.  Internal state must still move safe/false, but publishing
        # into an invalid context must not abort teardown.
        if not self._context_ok():
            return
        try:
            self.pub_trigger_ready.publish(Bool(data=bool(ready)))
        except Exception:
            if self._context_ok():
                raise

    def _latch_association_fault(self, reason):
        """Latch fail-closed mode or annotate and enter RESYNC mode."""
        reason = str(reason) or 'unspecified fail-closed association fault'
        if getattr(self, 'continue_on_runtime_faults', False):
            with self._assoc_lock:
                reason_changed = reason != self._association_fault_reason
                self._association_fault_reason = reason
                self._resync_match_streak = 0
                self._latency_ema_ns = None
                self._latency_window.clear()
                self._set_association_state_locked(
                    FrameTriggerAssociation.STATE_RESYNC, reason)
            now_ns = time.monotonic_ns()
            last_log_ns = getattr(
                self, '_last_continuation_fault_log_ns', 0)
            if (reason_changed
                    and (last_log_ns == 0
                         or now_ns - last_log_ns >= 5_000_000_000)):
                self._last_continuation_fault_log_ns = now_ns
                self.get_logger().error(
                    'association anomaly annotated; continuing in RESYNC: %s'
                    % reason)
            return False
        with self._assoc_lock:
            if self._association_fault_latched:
                return False
            self._association_fault_latched = True
            self._association_fault_reason = reason
            self._set_association_state_locked(
                FrameTriggerAssociation.STATE_DESYNC, reason)
        try:
            self._set_trigger_ready(False)
        except Exception as exc:
            self._record_publish_fatal(
                'failed to withdraw trigger readiness after association '
                'fault: %s' % exc)
            raise
        self.get_logger().error(
            'association fault latched; hardware_trigger_ready=false for '
            'this capture process: %s' % reason)
        return True

    def _record_first_association_fault_evidence(self, evidence):
        """Persist the first precise identity failure without replacing it."""
        evidence = str(evidence) or 'unavailable'
        with self._assoc_lock:
            if self._association_fault_evidence:
                return False
            self._association_fault_evidence = evidence
        self.get_logger().error(
            'first association fault evidence: %s' % evidence)
        return True

    def _association_fault_evidence_for_buffer(
            self, frame_id, buffer_status, receive_rt_ns, receive_mono_ns,
            decision_mono_ns, decision_source, leader_probe, reason):
        stream_stats = 'unavailable'
        stream = getattr(self, '_stream', None)
        if stream is not None:
            try:
                stream_stats = _format_stream_statistics(
                    stream.get_statistics()).strip() or 'available-empty'
            except Exception as exc:
                stream_stats = 'unavailable:%s' % exc
        if leader_probe is None:
            leader_fields = 'leader_probe=unavailable'
        else:
            leader_fields = (
                'leader_valid=%s leader_system_ns=%d leader_mono_ns=%d '
                'leader_to_pop_ns=%d leader_reason=%r'
                % (str(bool(leader_probe.valid)).lower(),
                   int(leader_probe.system_timestamp_ns),
                   int(leader_probe.monotonic_ns),
                   int(leader_probe.leader_to_pop_ns), leader_probe.reason))
        return (
            'frame_id=%d buffer_status=%d pop_realtime_ns=%d pop_mono_ns=%d '
            'decision_source=%s decision_mono_ns=%d %s match=%r stream=%s'
            % (int(frame_id), int(buffer_status), int(receive_rt_ns),
               int(receive_mono_ns), decision_source, int(decision_mono_ns),
               leader_fields, reason, stream_stats))

    def _fatal_reason_snapshot(self):
        with self._fatal_lock:
            return self._fatal_reason

    def _record_publish_fatal(self, reason):
        reason = str(reason)
        with self._fatal_lock:
            if self._fatal_reason:
                return
            self._fatal_reason = reason
        with self._publish_cv:
            self._publish_accepting = False
            self._publish_cv.notify_all()
        with self._assoc_lock:
            self._set_association_state_locked(
                FrameTriggerAssociation.STATE_DESYNC,
                'fatal image publication pipeline: %s' % reason)
        self._stop.set()
        try:
            self._set_trigger_ready(False)
        except Exception as exc:
            self.get_logger().error(
                'failed to publish trigger-ready=false after fatal pipeline '
                'fault: %s' % exc)
        self.get_logger().error('fatal image publication pipeline: %s' % reason)

    def _reserve_publication_slot(self):
        """Reserve queue capacity without ever blocking the Aravis producer."""
        overflow = False
        with self._publish_cv:
            occupied = (
                len(self._publish_queue) + self._publish_reserved
                + (1 if self._publish_inflight else 0))
            if (not self._publish_accepting
                    or occupied >= self.publish_queue_depth):
                overflow = True
            else:
                self._publish_reserved += 1
                occupied += 1
                with self._stats_lock:
                    # Capacity covers queued + reserved + inflight work, so
                    # highwater must report the same occupancy semantics.
                    self._publish_queue_highwater = max(
                        self._publish_queue_highwater, occupied)
        if overflow:
            with self._stats_lock:
                self._publish_queue_overflows += 1
            self._record_publish_fatal(
                'bounded Image/CameraInfo queue is full or closed '
                '(capacity=%d)' % self.publish_queue_depth)
            return False
        return True

    def _release_publication_slot(self):
        with self._publish_cv:
            if self._publish_reserved <= 0:
                raise RuntimeError('publication reservation underflow')
            self._publish_reserved -= 1
            self._publish_cv.notify_all()

    def _commit_publication(self, item):
        committed = False
        with self._publish_cv:
            if self._publish_reserved <= 0:
                raise RuntimeError('publication commit without reservation')
            self._publish_reserved -= 1
            if self._publish_accepting:
                # Publish the accounting state before exposing the item to the
                # worker.  Otherwise a fast worker can increment _n_pub while
                # diagnostics still see the old _n_enqueued and create a
                # permanent false published>enqueued fault.
                occupied = (
                    len(self._publish_queue) + 1 + self._publish_reserved
                    + (1 if self._publish_inflight else 0))
                with self._stats_lock:
                    self._n_enqueued += 1
                    self._publish_queue_highwater = max(
                        self._publish_queue_highwater, occupied)
                self._publish_queue.append(item)
                committed = True
                self._publish_cv.notify_all()
            else:
                self._publish_cv.notify_all()
        if not committed:
            with self._stats_lock:
                self._publish_discarded += 1
            return False
        return True

    def _publication_pipeline_snapshot(self):
        now_ns = time.monotonic_ns()
        with self._publish_cv:
            queue_depth = len(self._publish_queue)
            reserved = self._publish_reserved
            inflight = self._publish_inflight
            candidates = []
            if self._publish_queue:
                candidates.append(
                    self._publish_queue[0].enqueued_monotonic_ns)
            if inflight and self._publish_inflight_enqueue_ns:
                candidates.append(self._publish_inflight_enqueue_ns)
            oldest_age_ns = (
                max(0, now_ns - min(candidates)) if candidates else 0)
        return queue_depth, reserved, inflight, oldest_age_ns

    def _wait_publication_drain(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        with self._publish_cv:
            while (self._publish_queue or self._publish_reserved
                   or self._publish_inflight):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._publish_cv.wait(timeout=remaining)
        return True

    def _discard_queued_publications(self):
        with self._publish_cv:
            discarded = len(self._publish_queue)
            self._publish_queue.clear()
            self._publish_cv.notify_all()
        if discarded:
            with self._stats_lock:
                self._publish_discarded += discarded
        return discarded

    def _publish_item(self, item):
        started = time.monotonic()
        if item.unassociated:
            self.pub_unassociated_img.publish(item.image)
            self.pub_unassociated_info.publish(item.camera_info)
        else:
            self.pub_img.publish(item.image)
            self.pub_info.publish(item.camera_info)
        elapsed = time.monotonic() - started
        with self._stats_lock:
            self._n_pub += 1
            if item.unassociated:
                self._n_unassociated_pub += 1
            self._t_pub_sum += elapsed
            self._t_pub_max = max(self._t_pub_max, elapsed)
            self._n_pub_timed += 1
            self._publish_duration_window.append(elapsed)

    def _publisher_loop(self):
        try:
            while True:
                with self._publish_cv:
                    while (not self._publish_queue
                           and not self._publisher_stop):
                        self._publish_cv.wait(timeout=0.1)
                    if self._publisher_stop and not self._publish_queue:
                        return
                    item = self._publish_queue.popleft()
                    self._publish_inflight = True
                    self._publish_inflight_enqueue_ns = (
                        item.enqueued_monotonic_ns)
                failed = None
                submitted_pair = False
                try:
                    if not self._context_ok():
                        failed = RuntimeError('ROS context is not valid')
                    else:
                        max_age_ns = int(
                            self.publish_queue_max_age_s * 1_000_000_000)
                        age_before_ns = max(
                            0, time.monotonic_ns()
                            - item.enqueued_monotonic_ns)
                        if age_before_ns > max_age_ns:
                            failed = RuntimeError(
                                'publication age %.3fms already exceeds '
                                '%.3fms before DDS publish'
                                % (age_before_ns / 1e6, max_age_ns / 1e6))
                        else:
                            self._publish_item(item)
                            submitted_pair = True
                            age_after_ns = max(
                                0, time.monotonic_ns()
                                - item.enqueued_monotonic_ns)
                            if age_after_ns > max_age_ns:
                                # The pair was accepted by the RMW calls, so
                                # _n_pub remains an accurate submission count;
                                # only rosbag evidence proves final delivery.
                                # The session is still invalid because the
                                # bounded latency contract was violated.
                                failed = RuntimeError(
                                    'publication age %.3fms exceeds %.3fms '
                                    'after DDS publish'
                                    % (age_after_ns / 1e6,
                                       max_age_ns / 1e6))
                except Exception as exc:
                    failed = exc
                finally:
                    with self._publish_cv:
                        self._publish_inflight = False
                        self._publish_inflight_enqueue_ns = 0
                        self._publish_cv.notify_all()
                if failed is not None:
                    if self._context_ok() and not self._publisher_stop:
                        with self._stats_lock:
                            self._publish_failures += 1
                            if not submitted_pair:
                                self._publish_discarded += 1
                        self._record_publish_fatal(
                            'Image/CameraInfo publish failed: %s' % failed)
                    else:
                        with self._stats_lock:
                            self._publish_discarded += 1
                    return
        except Exception as exc:
            with self._stats_lock:
                self._publish_failures += 1
            self._record_publish_fatal(
                'publisher worker exited unexpectedly: %s' % exc)
        finally:
            with self._publish_cv:
                self._publisher_worker_exited = True
                self._publish_cv.notify_all()

    def _on_publish_pipeline_watchdog(self):
        queue_depth, reserved, inflight, oldest_age_ns = (
            self._publication_pipeline_snapshot())
        if (not self._publisher_thread.is_alive()
                and not self._publisher_stop
                and not self._destroy_started):
            self._record_publish_fatal(
                'publisher worker is not alive')
        with self._assoc_lock:
            association_fault_latched = self._association_fault_latched
        if (not self._thread.is_alive()
                and not self._stop.is_set()
                and not self._destroy_started
                and not association_fault_latched):
            self._record_publish_fatal(
                'camera acquisition worker is not alive')
        max_age_ns = int(self.publish_queue_max_age_s * 1_000_000_000)
        if oldest_age_ns > max_age_ns:
            self._record_publish_fatal(
                'oldest Image/CameraInfo publication age %.3fms exceeds '
                '%.3fms (queue=%d reserved=%d inflight=%s)' %
                (oldest_age_ns / 1e6, max_age_ns / 1e6,
                 queue_depth, reserved, inflight))
        fatal = self._fatal_reason_snapshot()
        if fatal:
            raise RuntimeError('fatal image publication pipeline: %s' % fatal)

    def _set_association_state_locked(self, state, reason):
        if (state == FrameTriggerAssociation.STATE_DESYNC
                and self._association_state
                != FrameTriggerAssociation.STATE_DESYNC):
            self._n_desyncs += 1
        if (state == FrameTriggerAssociation.STATE_RESYNC
                and self._association_state
                != FrameTriggerAssociation.STATE_RESYNC):
            self._n_resyncs += 1
        self._association_state = int(state)
        self._association_state_reason = str(reason)

    def _recoverable_gap_budget_locked(self, count, decision_mono_ns):
        """Accept every authenticated gap and retain counters for annotation."""
        count = int(count)
        if count <= 0:
            return 'recoverable gap count must be positive'
        window_ns = int(self.recoverable_gap_window_s * 1_000_000_000)
        cutoff_ns = int(decision_mono_ns) - window_ns
        while (self._recoverable_gap_times_ns
               and self._recoverable_gap_times_ns[0] < cutoff_ns):
            self._recoverable_gap_times_ns.popleft()
        return ''

    def _record_recoverable_gap_locked(self, records, decision_mono_ns,
                                       reason):
        count = len(records)
        self._n_dropped_triggers += count
        self._n_recoverable_camera_gaps += count
        self._max_consecutive_recoverable_camera_gaps = max(
            self._max_consecutive_recoverable_camera_gaps, count)
        for _ in records:
            self._recoverable_gap_times_ns.append(int(decision_mono_ns))
        self._resync_match_streak = 0
        self._set_association_state_locked(
            FrameTriggerAssociation.STATE_RESYNC, reason)

    def _advance_resync_locked(self, decision_source):
        if self._association_state != FrameTriggerAssociation.STATE_RESYNC:
            return
        self._resync_match_streak += 1
        if self._resync_match_streak >= self.resync_required_matches:
            self._set_association_state_locked(
                FrameTriggerAssociation.STATE_LOCKED,
                'relocked after %d consecutive unique %s matches' %
                (self._resync_match_streak, decision_source))
        else:
            self._association_state_reason = (
                'resynchronizing: %d/%d consecutive unique matches' %
                (self._resync_match_streak, self.resync_required_matches))

    def _drain_pending_locked(self):
        stale = list(self._pending_triggers)
        self._pending_triggers.clear()
        self._n_dropped_triggers += len(stale)
        return stale

    def _drain_pending_through_locked(self, cutoff_mono_ns):
        # Preserve events proven to be later than the frame decision instant.
        stale = []
        while self._pending_triggers:
            record = self._pending_triggers[0]
            if int(record.event.edge_monotonic_ns) > cutoff_mono_ns:
                break
            stale.append(self._pending_triggers.popleft())
        self._n_dropped_triggers += len(stale)
        return stale

    def _begin_acquisition(self):
        if not self._wait_publication_drain(self.publish_drain_timeout_s):
            self._record_publish_fatal(
                'previous acquisition publication queue did not drain '
                'within %.3fs' % self.publish_drain_timeout_s)
            raise RuntimeError(self._fatal_reason_snapshot())
        fatal = self._fatal_reason_snapshot()
        if fatal:
            raise RuntimeError(fatal)
        with self._stats_lock:
            # A new epoch (or a long disabled interval before it) must not be
            # reported as a camera frame interarrival gap.
            self._last_buffer_pop_mono_ns = None
            self._pop_interarrival_max_ns = 0
        begin_mono_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        with self._assoc_cv:
            if self._association_fault_latched:
                raise RuntimeError(
                    'association fault remains latched: '
                    + self._association_fault_reason)
            stale = self._drain_pending_locked()
            self._acquisition_epoch += 1
            self._trigger_session_id = ''
            self._last_trigger_sequence = 0
            self._last_camera_frame_id = None
            self._latency_ema_ns = None
            self._latency_window.clear()
            self._trigger_callback_delay_window.clear()
            self._frame_decision_watermark_ns = begin_mono_ns
            self._discard_next_frame_for_resync = False
            self._awaiting_triggered_buffer = False
            self._awaiting_trigger_edge_mono_ns = 0
            self._last_leader_system_timestamp_ns = 0
            self._last_leader_monotonic_ns = 0
            self._recoverable_gap_times_ns.clear()
            self._resync_match_streak = 0
            self._set_association_state_locked(
                FrameTriggerAssociation.STATE_UNLOCKED,
                'new acquisition epoch')
        self._publish_expired(
            stale, 'new acquisition epoch',
            FrameTriggerAssociation.STATUS_AMBIGUOUS)
        try:
            self._set_trigger_ready(self.trigger_mode == 'line0')
        except Exception as exc:
            self._record_publish_fatal(
                'failed to publish camera trigger readiness: %s' % exc)
            raise

    def _end_acquisition(self, reason):
        try:
            self._set_trigger_ready(False)
        except Exception as exc:
            # Teardown must continue even when DDS is already unhealthy.  The
            # internal readiness flag was set false before publish was tried.
            self._record_publish_fatal(
                'failed to withdraw camera trigger readiness: %s' % exc)
        with self._assoc_lock:
            stale = self._drain_pending_locked()
            self._latency_ema_ns = None
            self._latency_window.clear()
            self._awaiting_triggered_buffer = False
            if self._association_fault_latched:
                self._set_association_state_locked(
                    FrameTriggerAssociation.STATE_DESYNC,
                    self._association_fault_reason)
            else:
                self._set_association_state_locked(
                    FrameTriggerAssociation.STATE_UNLOCKED, reason)
        try:
            self._publish_expired(
                stale, reason, FrameTriggerAssociation.STATUS_AMBIGUOUS)
        except Exception as exc:
            self._record_publish_fatal(
                'failed to publish terminal association evidence: %s' % exc)

    def _valid_trigger_source(self, event):
        return (
            event.gpio_chip in self._EXPECTED_GPIO_CHIPS
            and int(event.gpio_line) == self._EXPECTED_GPIO_LINE
            and int(event.idle_value) == self._EXPECTED_IDLE_VALUE
            and int(event.active_value) == self._EXPECTED_ACTIVE_VALUE)

    def _on_trigger_event(self, event):
        if self.trigger_mode != 'line0':
            return
        now_mono_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        expired = []
        isolated = []
        immediate = []
        latch_reason = ''
        with self._assoc_lock:
            record = _PendingTrigger(
                event=event,
                acquisition_epoch=self._acquisition_epoch,
                callback_monotonic_ns=now_mono_ns,
                source_valid=self._valid_trigger_source(event),
                time_valid=(
                    not bool(event.realtime_step_detected)
                    and _stamp_to_ns(event.header.stamp) > 0),
                release_succeeded=bool(event.release_succeeded))
            callback_delay_ns = now_mono_ns - int(event.edge_monotonic_ns)
            if callback_delay_ns >= 0:
                self._trigger_callback_delay_window.append(callback_delay_ns)
            if not self._trigger_ready:
                self._n_dropped_triggers += 1
                immediate.append((
                    record, FrameTriggerAssociation.STATUS_AMBIGUOUS,
                    'camera not ready; trigger rejected'))
            elif not record.source_valid:
                self._n_source_rejects += 1
                self._n_dropped_triggers += 1
                isolated.extend(self._drain_pending_locked())
                self._set_association_state_locked(
                    FrameTriggerAssociation.STATE_DESYNC,
                    'unapproved trigger source')
                immediate.append((
                    record, FrameTriggerAssociation.STATUS_SOURCE_REJECTED,
                    'source must be gpiochip1 line9, idle=0 active=1'))
                latch_reason = 'unapproved trigger source'
            elif not event.session_id:
                self._n_session_conflicts += 1
                self._n_dropped_triggers += 1
                isolated.extend(self._drain_pending_locked())
                self._set_association_state_locked(
                    FrameTriggerAssociation.STATE_DESYNC,
                    'empty trigger session id')
                immediate.append((
                    record, FrameTriggerAssociation.STATUS_SESSION_CONFLICT,
                    'empty trigger session id is not accepted'))
                latch_reason = 'empty trigger session id'
            elif int(event.edge_monotonic_ns) <= int(
                    self._frame_decision_watermark_ns):
                self._n_late_trigger_events += 1
                self._n_dropped_triggers += 1
                immediate.append((
                    record, FrameTriggerAssociation.STATUS_LATE_TRIGGER,
                    'event arrived after a frame decision and edge is not '
                    'newer than the decision watermark'))
                latch_reason = 'late trigger event after frame decision'
            else:
                if not self._trigger_session_id:
                    self._trigger_session_id = event.session_id
                    self._last_trigger_sequence = 0
                    self._latency_ema_ns = None
                    self._latency_window.clear()
                    self._trigger_callback_delay_window.clear()
                    self._set_association_state_locked(
                        FrameTriggerAssociation.STATE_UNLOCKED,
                        'first trigger session in acquisition epoch')
                elif event.session_id != self._trigger_session_id:
                    self._n_session_conflicts += 1
                    self._n_dropped_triggers += 1
                    isolated.extend(self._drain_pending_locked())
                    self._set_association_state_locked(
                        FrameTriggerAssociation.STATE_DESYNC,
                        'conflicting trigger session')
                    immediate.append((
                        record, FrameTriggerAssociation.STATUS_SESSION_CONFLICT,
                        'another trigger session is already active'))
                    latch_reason = 'conflicting trigger session'
                if immediate:
                    self._assoc_cv.notify_all()
                elif event.sequence <= self._last_trigger_sequence:
                    self._n_ambiguous += 1
                    self._n_dropped_triggers += 1
                    isolated.extend(self._drain_pending_locked())
                    self._discard_next_frame_for_resync = True
                    self._set_association_state_locked(
                        FrameTriggerAssociation.STATE_DESYNC,
                        'duplicate/out-of-order trigger event')
                    immediate.append((
                        record, FrameTriggerAssociation.STATUS_AMBIGUOUS,
                        'duplicate/out-of-order trigger event'))
                    latch_reason = 'duplicate/out-of-order trigger event'
                else:
                    sequence_gap = (
                        self._last_trigger_sequence
                        and event.sequence > self._last_trigger_sequence + 1)
                    if sequence_gap:
                        self._n_trigger_sequence_gaps += (
                            event.sequence - self._last_trigger_sequence - 1)
                        isolated.extend(self._drain_pending_locked())
                        self._n_dropped_triggers += 1
                        self._discard_next_frame_for_resync = True
                        self._set_association_state_locked(
                            FrameTriggerAssociation.STATE_DESYNC,
                            'trigger sequence gap')
                    self._last_trigger_sequence = event.sequence
                    self._n_trigger_events += 1
                    if sequence_gap:
                        immediate.append((
                            record, FrameTriggerAssociation.STATUS_AMBIGUOUS,
                            'trigger sequence gap; current event isolated'))
                        latch_reason = 'trigger sequence gap'
                    else:
                        expired.extend(
                            self._expire_triggers_locked(now_mono_ns))
                        if expired:
                            self._discard_next_frame_for_resync = True
                            self._latency_ema_ns = None
                            self._latency_window.clear()
                            self._set_association_state_locked(
                                FrameTriggerAssociation.STATE_DESYNC,
                                'trigger expired before a later event arrived')
                            latch_reason = (
                                'trigger expired before a later event arrived')
                        if not record.time_valid:
                            self._n_realtime_invalid += 1
                        if not record.release_succeeded:
                            self._n_release_failures += 1
                            latch_reason = 'GPIO release failed'
                        self._pending_triggers.append(record)
                        self._awaiting_triggered_buffer = True
                        self._awaiting_trigger_edge_mono_ns = int(
                            event.edge_monotonic_ns)
                        self._pending_highwater = max(
                            self._pending_highwater,
                            len(self._pending_triggers))
                        while len(self._pending_triggers) > 256:
                            isolated.append(self._pending_triggers.popleft())
                            self._n_dropped_triggers += 1
                    self._assoc_cv.notify_all()
        if latch_reason:
            self._latch_association_fault(latch_reason)
        self._publish_expired(expired, 'trigger association timeout')
        self._publish_expired(
            isolated, 'trigger isolated while association desynchronized',
            FrameTriggerAssociation.STATUS_AMBIGUOUS)
        for item, status, detail in immediate:
            self._publish_event_without_frame(item, status, detail)

    def _expire_triggers_locked(self, now_mono_ns):
        expired = []
        timeout_ns = int(self.association_timeout_s * 1_000_000_000)
        while self._pending_triggers:
            record = self._pending_triggers[0]
            if (now_mono_ns - int(record.event.edge_monotonic_ns)
                    <= timeout_ns):
                break
            expired.append(self._pending_triggers.popleft())
        self._n_dropped_triggers += len(expired)
        return expired

    def _on_association_timeout(self):
        now_mono_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        with self._assoc_lock:
            expired = self._expire_triggers_locked(now_mono_ns)
            if expired:
                self._discard_next_frame_for_resync = True
                self._latency_ema_ns = None
                self._latency_window.clear()
                self._set_association_state_locked(
                    FrameTriggerAssociation.STATE_DESYNC,
                    'trigger association timeout')
        self._publish_expired(expired, 'trigger association timeout')

    def _publish_expired(self, records, detail,
                         status=FrameTriggerAssociation.STATUS_TRIGGER_TIMEOUT,
                         latch_fault=True):
        for record in records:
            self._publish_event_without_frame(
                record, status, detail, latch_fault=latch_fault)

    def _publish_association_or_fatal(self, msg):
        """Publish one association or convert DDS failure into node fatal."""
        if not self._context_ok():
            return False
        try:
            self.pub_assoc.publish(msg)
        except Exception as exc:
            if self._context_ok():
                self._record_publish_fatal(
                    'FrameTriggerAssociation publish failed: %s' % exc)
            raise
        return True

    def _publish_event_without_frame(
            self, record, status, detail, latch_fault=True):
        if latch_fault:
            self._latch_association_fault(detail)
        if not self._context_ok():
            return
        now_rt_ns, now_mono_ns = _sample_clock_pair()
        with self._assoc_lock:
            association_state = self._association_state
        msg = self._make_association(
            status, record, 0, now_rt_ns, now_mono_ns, 0, detail, False,
            association_state, False, False, now_mono_ns)
        self._publish_association_or_fatal(msg)

    def _match_trigger(
            self, decision_mono_ns,
            decision_source='completed_buffer_pop_fallback'):
        expired = []
        recoverable_missing = []
        isolated = []
        record = None
        status_hint = None
        reason = 'no pending trigger'
        with self._assoc_lock:
            expired.extend(self._expire_triggers_locked(decision_mono_ns))
            if expired:
                isolated.extend(self._drain_pending_locked())
                self._latency_ema_ns = None
                self._latency_window.clear()
                self._set_association_state_locked(
                    FrameTriggerAssociation.STATE_DESYNC,
                    'expired trigger encountered while deciding frame')
                return (None, expired, recoverable_missing, isolated,
                        FrameTriggerAssociation.STATUS_AMBIGUOUS,
                        'expired trigger before current frame; no match; '
                        'decision_source=%s decision_mono_ns=%d'
                        % (decision_source, decision_mono_ns))
            max_latency_ns = int(
                self.association_max_latency_s * 1_000_000_000)
            candidates = []
            for index, item in enumerate(self._pending_triggers):
                latency_ns = (
                    decision_mono_ns - int(item.event.edge_monotonic_ns))
                if 0 <= latency_ns <= max_latency_ns:
                    candidates.append((index, latency_ns, item))
            candidate_detail = ','.join(
                'idx=%d seq=%d edge_ns=%d latency_ns=%d'
                % (index, int(getattr(item.event, 'sequence', 0)),
                   int(item.event.edge_monotonic_ns), latency_ns)
                for index, latency_ns, item in candidates)
            decision_detail = (
                'decision_source=%s decision_mono_ns=%d latency_ema_ns=%s '
                'candidates=[%s]'
                % (decision_source, decision_mono_ns,
                   ('none' if self._latency_ema_ns is None else
                    '%.0f' % self._latency_ema_ns), candidate_detail))
            if candidates:
                if (self._association_state not in (
                        FrameTriggerAssociation.STATE_LOCKED,
                        FrameTriggerAssociation.STATE_RESYNC)
                        or self._latency_ema_ns is None):
                    past_trigger_count = sum(
                        1 for item in self._pending_triggers
                        if int(item.event.edge_monotonic_ns)
                        <= decision_mono_ns)
                    if len(candidates) == 1 and past_trigger_count == 1:
                        selected_index, _, _ = candidates[0]
                        self._set_association_state_locked(
                            FrameTriggerAssociation.STATE_LOCKED,
                            'locked from one unambiguous trigger candidate')
                    else:
                        isolated.extend(self._drain_pending_locked())
                        self._set_association_state_locked(
                            FrameTriggerAssociation.STATE_DESYNC,
                            'multiple/past candidates while unlocked')
                        status_hint = FrameTriggerAssociation.STATUS_AMBIGUOUS
                        reason = ('multiple/past candidates while unlocked; '
                                  'no match; %s' % decision_detail)
                        selected_index = None
                else:
                    scored = sorted(
                        (abs(latency - self._latency_ema_ns), index, latency)
                        for index, latency, unused_item in candidates)
                    _, selected_index, _ = scored[0]
                    if len(scored) > 1:
                        ambiguity_ns = int(
                            self.association_ambiguity_s * 1_000_000_000)
                        if scored[1][0] - scored[0][0] <= ambiguity_ns:
                            isolated.extend(self._drain_pending_locked())
                            self._set_association_state_locked(
                                FrameTriggerAssociation.STATE_DESYNC,
                                'multiple timing candidates are ambiguous')
                            status_hint = FrameTriggerAssociation.STATUS_AMBIGUOUS
                            reason = ('multiple trigger candidates have similar '
                                      'latency; no match; %s; scores=%s'
                                      % (decision_detail, scored))
                            selected_index = None
                if selected_index is not None and selected_index > 0:
                    skipped = selected_index
                    selected = self._pending_triggers[selected_index]
                    skipped_records = list(self._pending_triggers)[:skipped]
                    sequence_chain = skipped_records + [selected]
                    chain_valid = (
                        all(item.source_valid and item.time_valid
                            and item.release_succeeded
                            for item in sequence_chain)
                        and all(int(current.event.sequence)
                                == int(previous.event.sequence) + 1
                                for previous, current in zip(
                                    sequence_chain, sequence_chain[1:])))
                    budget_error = self._recoverable_gap_budget_locked(
                        skipped, decision_mono_ns)
                    recoverable = (
                        decision_source == 'aravis_gv_leader'
                        and chain_valid and not budget_error)
                    if recoverable:
                        recoverable_missing = [
                            self._pending_triggers.popleft()
                            for _ in range(skipped)]
                        reason = (
                            'authenticated camera response gap: uniquely selected '
                            'seq=%d after %d missing older trigger(s); %s'
                            % (int(selected.event.sequence), skipped,
                               decision_detail))
                        self._record_recoverable_gap_locked(
                            recoverable_missing, decision_mono_ns, reason)
                        selected_index = 0
                    else:
                        isolated.extend(self._drain_pending_locked())
                        self._latency_ema_ns = None
                        self._latency_window.clear()
                        self._set_association_state_locked(
                            FrameTriggerAssociation.STATE_DESYNC,
                            'locked timing decision would skip older triggers')
                        status_hint = FrameTriggerAssociation.STATUS_AMBIGUOUS
                        reason = (
                            'timing match would skip %d older trigger(s); '
                            'no match; recovery_rejected=%s; %s' %
                            (skipped,
                             budget_error or
                             ('requires validated leader and healthy '
                              'consecutive triggers'),
                             decision_detail))
                        selected_index = None
                if selected_index is not None:
                    record = self._pending_triggers.popleft()
                    if not recoverable_missing:
                        reason = (
                            'timing match in locked association state; %s'
                            % decision_detail)
            elif self._pending_triggers:
                first = self._pending_triggers[0]
                if int(first.event.edge_monotonic_ns) > decision_mono_ns:
                    reason = ('frame decision precedes pending trigger; %s'
                              % decision_detail)
                else:
                    reason = ('no trigger inside latency window; %s'
                              % decision_detail)
            else:
                reason = 'no pending trigger; %s' % decision_detail
        return (record, expired, recoverable_missing, isolated,
                status_hint, reason)

    def _precheck_frame_locked(self, frame_id, good_frame):
        frame_id_valid = frame_id > 0
        frame_id_contiguous = frame_id_valid
        status = None
        reasons = []

        if not frame_id_valid:
            frame_id_contiguous = False
            status = FrameTriggerAssociation.STATUS_FRAME_ID_INVALID
            reasons.append('GigE FrameID is zero/invalid')
            self._last_camera_frame_id = None
        elif self._last_camera_frame_id is not None:
            expected = self._last_camera_frame_id + 1
            if frame_id != expected:
                frame_id_contiguous = False
                status = FrameTriggerAssociation.STATUS_FRAME_ID_DISCONTINUITY
                reasons.append(
                    'FrameID discontinuity: expected %d got %d'
                    % (expected, frame_id))
                self._n_frame_id_gaps += (
                    frame_id - expected if frame_id > expected else 1)
            self._last_camera_frame_id = frame_id
        else:
            self._last_camera_frame_id = frame_id

        if not good_frame:
            self._n_bad_associations += 1
            status = FrameTriggerAssociation.STATUS_BAD_BUFFER
            reasons.append('Aravis buffer is not a complete usable frame')
        if self._discard_next_frame_for_resync:
            self._discard_next_frame_for_resync = False
            if status is None:
                status = FrameTriggerAssociation.STATUS_AMBIGUOUS
            reasons.append('frame discarded at resynchronization barrier')

        isolated = []
        if status is not None:
            isolated = self._drain_pending_locked()
            self._latency_ema_ns = None
            self._latency_window.clear()
            self._set_association_state_locked(
                FrameTriggerAssociation.STATE_DESYNC, '; '.join(reasons))
        return (status, '; '.join(reasons), isolated,
                frame_id_valid, frame_id_contiguous)

    def _make_association(self, status, record, frame_id, receive_rt_ns,
                          receive_mono_ns, buffer_status, detail,
                          header_rewritten, association_state,
                          frame_id_valid, frame_id_contiguous,
                          decision_mono_ns):
        msg = FrameTriggerAssociation()
        msg.status = int(status)
        msg.matched = bool(record is not None and status in (
            FrameTriggerAssociation.STATUS_MATCHED,
            FrameTriggerAssociation.STATUS_TRIGGER_TIME_INVALID,
            FrameTriggerAssociation.STATUS_RELEASE_FAILED))
        msg.header_rewritten = bool(header_rewritten)
        msg.association_state = int(association_state)
        msg.source_valid = bool(record.source_valid) if record else False
        msg.trigger_time_valid = bool(record.time_valid) if record else False
        msg.trigger_release_succeeded = (
            bool(record.release_succeeded) if record else False)
        msg.frame_id_valid = bool(frame_id_valid)
        msg.frame_id_contiguous = bool(frame_id_contiguous)
        msg.header.frame_id = self.frame_id
        msg.camera_frame_id = int(frame_id)
        msg.acquisition_epoch = int(
            record.acquisition_epoch if record is not None
            else self._acquisition_epoch)
        msg.receive_stamp.sec = int(receive_rt_ns // 1_000_000_000)
        msg.receive_stamp.nanosec = int(receive_rt_ns % 1_000_000_000)
        msg.receive_monotonic_ns = int(receive_mono_ns)
        msg.decision_monotonic_ns = int(decision_mono_ns)
        msg.aravis_buffer_status = int(buffer_status)
        msg.detail = (
            detail + '; receive=adjacent CLOCK_REALTIME/CLOCK_MONOTONIC '
            'sample at completed-buffer pop')
        if record is not None:
            event = record.event
            msg.trigger_session_id = event.session_id
            msg.trigger_sequence = int(event.sequence)
            msg.trigger_stamp = event.header.stamp
            msg.trigger_monotonic_ns = int(event.edge_monotonic_ns)
            msg.receive_latency_ns = (
                int(receive_mono_ns) - int(event.edge_monotonic_ns))
        if msg.matched and record is not None:
            # Association header always identifies the matched trigger.  This
            # is independent of whether the standard Image header is rewritten.
            msg.header.stamp = record.event.header.stamp
        else:
            msg.header.stamp = msg.receive_stamp
        return msg

    def _associate_buffer(
            self, buf, receive_rt_ns, receive_mono_ns, buffer_status,
            good_frame, decision_mono_ns=None,
            decision_source='completed_buffer_pop_fallback',
            leader_probe=None):
        if decision_mono_ns is None:
            decision_mono_ns = receive_mono_ns
        decision_mono_ns = int(decision_mono_ns)
        decision_source = str(decision_source)
        try:
            frame_id = int(buf.get_frame_id())
        except Exception:
            frame_id = 0
        with self._assoc_lock:
            if decision_source == 'aravis_gv_leader':
                self._n_leader_association_decisions += 1
            else:
                self._n_pop_association_decisions += 1
            self._last_association_decision_source = decision_source
            (precheck_status, precheck_reason, precheck_isolated,
             frame_id_valid, frame_id_contiguous) = (
                self._precheck_frame_locked(frame_id, good_frame))
            if precheck_status is not None:
                if good_frame:
                    self._n_unmatched_frames += 1
                association_state = self._association_state
                self._frame_decision_watermark_ns = max(
                    self._frame_decision_watermark_ns, decision_mono_ns)
                association_recorded_mono_ns = time.clock_gettime_ns(
                    time.CLOCK_MONOTONIC)
        if precheck_status is not None:
            self._latch_association_fault(precheck_reason)
            evidence = self._association_fault_evidence_for_buffer(
                frame_id, buffer_status, receive_rt_ns, receive_mono_ns,
                decision_mono_ns, decision_source, leader_probe,
                precheck_reason)
            self._record_first_association_fault_evidence(evidence)
            self._publish_expired(
                precheck_isolated,
                'trigger isolated by frame fail-closed precheck',
                FrameTriggerAssociation.STATUS_AMBIGUOUS,
                latch_fault=False)
            association = self._make_association(
                precheck_status, None, frame_id, receive_rt_ns,
                receive_mono_ns, buffer_status, precheck_reason, False,
                association_state, frame_id_valid, frame_id_contiguous,
                association_recorded_mono_ns)
            self._publish_association_or_fatal(association)
            return None

        (record, expired, recoverable_missing, isolated,
         status_hint, reason) = self._match_trigger(
             decision_mono_ns, decision_source)
        if record is None and status_hint is None and self.association_event_wait_s > 0:
            wait_deadline_ns = (
                time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                + int(self.association_event_wait_s * 1_000_000_000))
            with self._assoc_cv:
                while not self._pending_triggers and self._trigger_ready:
                    remaining_ns = (
                        wait_deadline_ns
                        - time.clock_gettime_ns(time.CLOCK_MONOTONIC))
                    if remaining_ns <= 0:
                        break
                    self._assoc_cv.wait(timeout=remaining_ns / 1_000_000_000)
            (record2, expired2, recoverable_missing2, isolated2,
             status_hint2, reason2) = self._match_trigger(
                 decision_mono_ns, decision_source)
            expired.extend(expired2)
            recoverable_missing.extend(recoverable_missing2)
            isolated.extend(isolated2)
            if record2 is not None or status_hint2 is not None:
                record, status_hint, reason = record2, status_hint2, reason2

        rewrite = False
        trailing_isolated = []
        if record is None:
            with self._assoc_lock:
                self._n_unmatched_frames += 1
                if status_hint == FrameTriggerAssociation.STATUS_AMBIGUOUS:
                    self._n_ambiguous += 1
                status = status_hint or (
                    FrameTriggerAssociation.STATUS_RECEIVE_BEFORE_TRIGGER
                    if 'precedes' in reason
                    else FrameTriggerAssociation.STATUS_FRAME_WITHOUT_TRIGGER)
                trailing_isolated.extend(
                    self._drain_pending_through_locked(decision_mono_ns))
                self._latency_ema_ns = None
                self._latency_window.clear()
                self._set_association_state_locked(
                    FrameTriggerAssociation.STATE_DESYNC,
                    'frame could not be associated fail-closed')
        else:
            event = record.event
            latency_ns = decision_mono_ns - int(event.edge_monotonic_ns)
            with self._assoc_lock:
                self._n_matched_frames += 1
                self._latency_window.append(latency_ns)
                if self._latency_ema_ns is None:
                    self._latency_ema_ns = float(latency_ns)
                else:
                    self._latency_ema_ns = (
                        0.9 * self._latency_ema_ns + 0.1 * latency_ns)
                if not record.release_succeeded:
                    status = FrameTriggerAssociation.STATUS_RELEASE_FAILED
                    reason = ('rising edge matched, but GPIO release failed; '
                              'Image stamp not rewritten and trigger disarmed')
                    trailing_isolated = self._drain_pending_locked()
                    self._set_association_state_locked(
                        FrameTriggerAssociation.STATE_DESYNC,
                        'GPIO release failed after matched edge')
                elif not record.time_valid:
                    status = (
                        FrameTriggerAssociation.STATUS_TRIGGER_TIME_INVALID)
                    reason = ('monotonic association matched, but realtime '
                              'step was detected; Image stamp not rewritten')
                else:
                    status = FrameTriggerAssociation.STATUS_MATCHED
                    rewrite = self.rewrite_stamp_from_trigger
                    self._advance_resync_locked(decision_source)
                    reason = (
                        'matched by %s monotonic receive time; state=%d'
                        % (decision_source, self._association_state))

        with self._assoc_lock:
            self._frame_decision_watermark_ns = max(
                self._frame_decision_watermark_ns, decision_mono_ns)
            association_state = self._association_state
            association_recorded_mono_ns = time.clock_gettime_ns(
                time.CLOCK_MONOTONIC)
        if status != FrameTriggerAssociation.STATUS_MATCHED:
            self._latch_association_fault(reason)
            evidence = self._association_fault_evidence_for_buffer(
                frame_id, buffer_status, receive_rt_ns, receive_mono_ns,
                decision_mono_ns, decision_source, leader_probe, reason)
            self._record_first_association_fault_evidence(evidence)
        self._publish_expired(
            expired, 'trigger exceeded association timeout before frame',
            latch_fault=False)
        self._publish_expired(
            recoverable_missing,
            'authenticated missing camera response; trigger excluded from clean '
            'synchronized groups',
            FrameTriggerAssociation.STATUS_TRIGGER_TIMEOUT,
            latch_fault=False)
        self._publish_expired(
            isolated, 'trigger isolated by ambiguous timing candidates',
            FrameTriggerAssociation.STATUS_AMBIGUOUS, latch_fault=False)
        self._publish_expired(
            trailing_isolated,
            'trigger isolated after fail-closed frame decision',
            FrameTriggerAssociation.STATUS_AMBIGUOUS, latch_fault=False)

        association = self._make_association(
            status, record, frame_id, receive_rt_ns, receive_mono_ns,
            buffer_status, reason, rewrite, association_state,
            frame_id_valid, frame_id_contiguous,
            association_recorded_mono_ns)
        self._publish_association_or_fatal(association)
        return (record.event
                if status == FrameTriggerAssociation.STATUS_MATCHED else None)

    def _tune_stream(self, stream):
        """GigE 流抗丢包调优（aravis 标准做法）。每项独立 try——某相机/版本不支持
        某个属性时只跳过该项、其余照常。返回已生效项的描述串，进诊断日志。"""
        opts = []
        try:
            stream.set_property(
                'socket-buffer', Aravis.GvStreamSocketBuffer.FIXED)
            stream.set_property('socket-buffer-size', self.socket_buffer_bytes)
            actual_mode = stream.get_property('socket-buffer')
            actual_size = int(stream.get_property('socket-buffer-size'))
            if (int(actual_mode) != int(Aravis.GvStreamSocketBuffer.FIXED)
                    or actual_size != self.socket_buffer_bytes):
                raise RuntimeError(
                    'Aravis socket buffer readback mismatch: mode=%r '
                    'size=%d requested=%d'
                    % (actual_mode, actual_size, self.socket_buffer_bytes))
            self._aravis_socket_buffer_mode = 'fixed'
            self._aravis_socket_buffer_size = actual_size
            opts.append('sockbuf=fixed/%dB' % actual_size)
        except Exception as e:
            self._aravis_socket_buffer_mode = 'failed'
            self._aravis_socket_buffer_size = 0
            if self.trigger_mode == 'line0':
                raise RuntimeError(
                    'critical Aravis socket-buffer configuration failed: %s'
                    % e) from e
            self.get_logger().warn('socket-buffer 设置/回读跳过：%s' % e)
        if self.packet_resend:
            try:
                stream.set_property('packet-resend',
                                    Aravis.GvStreamPacketResend.ALWAYS)
                opts.append('resend=on')
            except Exception as e:
                self.get_logger().warn('packet-resend 设置跳过：%s' % e)
        for prop, val in (('packet-timeout', self.packet_timeout_us),
                          ('frame-retention', self.frame_retention_us)):
            try:
                stream.set_property(prop, val)
                opts.append('%s=%dus' % (prop, val))
            except Exception as e:
                self.get_logger().warn('%s 设置跳过：%s' % (prop, e))
        return ' '.join(opts) if opts else '(无)'

    def _open_camera(self):
        Aravis.update_device_list()
        cam = Aravis.Camera.new(self.device_id if self.device_id else None)
        self._cam_desc = '%s (%s)' % (cam.get_model_name(), cam.get_device_id())
        cam.set_pixel_format_from_string(self.pixel_format)
        # packet_size>0 用固定值；0 自动探测链路可用的最大包。当前Jetson eth1
        # 实测maxmtu=8000；正式supervisor先应用并核对MTU，再由这里回读实际包长。
        if self.packet_size and self.packet_size > 0:
            cam.gv_set_packet_size(self.packet_size)
        else:
            try:
                cam.gv_auto_packet_size()
            except Exception as e:
                if self.trigger_mode == 'line0':
                    raise RuntimeError(
                        'critical GVSP packet-size auto probe failed: %s'
                        % e) from e
                self.get_logger().warn('自动探测包大小失败，回退 1500：%s' % e)
                cam.gv_set_packet_size(1500)
        self._actual_packet_size = _validate_packet_size_contract(
            self.packet_size, self.minimum_packet_size,
            cam.gv_get_packet_size(), self.trigger_mode)
        cam.gv_set_packet_delay(self.packet_delay_ns)
        # 曝光/增益要在设帧率之前定——帧率上限受曝光时间约束。硬触发时
        # 曝光是 ready 的安全前提，不能在设置失败后继续沿用未知相机状态。
        try:
            ea = self._auto_enum(self.exposure_auto)
            cam.set_exposure_time_auto(ea)
            if ea == Aravis.Auto.OFF:
                cam.set_exposure_time(self.exposure_time_us)
        except Exception as e:
            if self.trigger_mode == 'line0':
                raise RuntimeError(
                    'critical exposure configuration failed: %s' % e) from e
            self.get_logger().warn('曝光配置失败（保持相机当前值）：%s' % e)
        try:
            ga = self._auto_enum(self.gain_auto)
            cam.set_gain_auto(ga)
            if ga == Aravis.Auto.OFF:
                cam.set_gain(self.gain)
        except Exception as e:
            self.get_logger().warn('增益配置失败（保持相机当前值）：%s' % e)
        if self.trigger_mode == 'line0':
            cam.set_trigger('Line0')      # TriggerMode=On, FrameStart, 源=Line0
            dev = cam.get_device()
            try:
                dev.set_string_feature_value('TriggerActivation', 'RisingEdge')
            except Exception as e:
                raise RuntimeError(
                    'critical TriggerActivation=RisingEdge failed: %s'
                    % e) from e
            try:
                # LineDebouncerTime 是 LineSelector 依赖特性：必须先选中 Line0，
                # 否则去抖时间会写到当前选中的那条线（默认往往是输出线）上。
                dev.set_string_feature_value('LineSelector', 'Line0')
                # 实机 GenICam 节点是 Integer，不是 Float。
                dev.set_integer_feature_value(
                    'LineDebouncerTime', int(round(self.line_debounce_us)))
            except Exception as e:
                self.get_logger().warn('Line0 去抖设置失败（基本触发仍有效）：%s' % e)
        else:
            cam.clear_triggers()          # free-run
            cam.set_frame_rate(self.fps)
        return cam

    def _quarantine_trigger_startup(self, stream):
        if self.trigger_mode != 'line0':
            return
        timeout_us = int(self.trigger_startup_quiet_s * 1_000_000)
        quarantined = 0
        while not self._stop.is_set():
            buf = stream.timeout_pop_buffer(timeout_us)
            if buf is None:
                break
            quarantined += 1
            stream.push_buffer(buf)
            with self._assoc_lock:
                self._n_startup_quarantined_buffers += 1
            if quarantined > self.trigger_startup_quarantine_limit:
                raise RuntimeError(
                    'Line0 produced %d buffers before any approved DO3 edge; '
                    'TriggerMode/source or wiring is unsafe' % quarantined)
        if quarantined:
            self.get_logger().warn(
                'READY 前隔离 %d 个启动 buffer；已取得 %.0fms 静默窗口'
                % (quarantined, self.trigger_startup_quiet_s * 1000.0))

    def _acq_loop(self):
        while not self._stop.is_set() and rclpy.ok():
            try:
                self._set_trigger_ready(False)
            except Exception as exc:
                self._record_publish_fatal(
                    'failed to publish camera not-ready before open: %s' % exc)
                return
            try:
                cam = self._open_camera()
            except Exception as e:
                self.get_logger().warn(
                    '打开相机失败（%s），%.1fs 后重试——检查 eth1 链路/相机 IP/供电'
                    % (e, self.reconnect_period), throttle_duration_sec=10.0)
                if self._stop.wait(self.reconnect_period):
                    return
                continue
            self.get_logger().info('相机已连接：%s' % self._cam_desc)
            try:
                self._initialize_auto_gain(cam)
                stream = cam.create_stream(None, None)
                tuned = self._tune_stream(stream)
                payload = cam.get_payload()
                for _ in range(self.n_buffers):
                    stream.push_buffer(Aravis.Buffer.new_allocate(payload))
                self._stream = stream
                cam.start_acquisition()
                self._quarantine_trigger_startup(stream)
                self._begin_acquisition()
                self.get_logger().info(
                    '开始采集（payload=%dB, buffers=%d, pktsize=%dB→包/帧≈%d）| 流调优：%s'
                    % (payload, self.n_buffers, self._actual_packet_size,
                       payload // max(self._actual_packet_size, 1) + 1, tuned))
                self._pump(stream, cam)
            except Exception as e:
                fatal = self._fatal_reason_snapshot()
                if fatal or self._stop.is_set() or not self._context_ok():
                    self.get_logger().error(
                        '采集发布链路停止：%s' % (fatal or e))
                else:
                    self.get_logger().error('采集异常：%s，尝试重连' % e)
            finally:
                self._end_acquisition('camera acquisition stopped')
                self._stream = None
                try:
                    cam.stop_acquisition()
                except Exception:
                    pass
                cam = None       # 释放引用 → GigE 控制通道租约随之释放
            with self._assoc_lock:
                association_fault_latched = self._association_fault_latched
                association_fault_reason = self._association_fault_reason
            if association_fault_latched:
                self.get_logger().error(
                    'association fault remains latched; camera acquisition '
                    'worker will not reconnect in this process: %s'
                    % association_fault_reason)
                return
            # 重连间隔需大于 GigEVision 控制通道心跳超时（~3s），否则相机仍持有
            # 上一次的控制权租约，重连会连续撞 "device busy"。
            if self._stop.wait(self.reconnect_period):
                return

    def _initialize_auto_gain(self, cam):
        if not getattr(self, 'software_auto_gain', False):
            return
        controller = AutoGainController(self._auto_gain_config)
        controller.attach(cam)
        self._auto_gain_control = controller
        self._auto_gain_log_key = None
        self.get_logger().info('[auto gain] ' + json.dumps(controller.snapshot()))

    def _apply_auto_gain(self, cam, msg, frame_monotonic_ns):
        controller = getattr(self, '_auto_gain_control', None)
        if controller is None or cam is None or self._stop.is_set():
            return
        with self._assoc_lock:
            if self._association_fault_latched:
                return
            if self.trigger_mode == 'line0' and (
                    not self._trigger_ready or self._association_state !=
                    FrameTriggerAssociation.STATE_LOCKED):
                return
        # Buffer already recycled, image data deep-copied, no association lock
        # held during SDK calls. Joint mode may write exposure; timestamps stay intact.
        event = controller.update(
            cam, msg, frame_monotonic_s=frame_monotonic_ns / 1e9)
        if event is None:
            return
        log_key = (event.get('write_count'), event.get('healthy'),
                   event.get('slow_control_count'))
        if log_key != self._auto_gain_log_key:
            self._auto_gain_log_key = log_key
            message = '[auto gain] ' + json.dumps(event)
            if event.get('healthy', False) and event.get('state') != 'throttled':
                self.get_logger().info(message)
            else:
                self.get_logger().warn(message)

    def _pump(self, stream, cam=None):
        while not self._stop.is_set() and rclpy.ok():
            # A negative association withdraws READY from the ROS callback or
            # this acquisition thread.  Stop before popping another completed
            # buffer; the buffer that exposed the fault was already returned
            # to Aravis by the previous iteration's finally block.
            with self._assoc_lock:
                if self._association_fault_latched:
                    return
            t0 = time.monotonic()
            buf = stream.timeout_pop_buffer(1_000_000)   # 1s（µs 单位）
            pop_elapsed = time.monotonic() - t0
            with self._stats_lock:
                self._t_pop_sum += pop_elapsed
                self._n_pop += 1
            if buf is None:
                if self.trigger_mode == 'off':
                    self.get_logger().warn('1s 无帧——free-run 下异常，检查带宽/丢包',
                                           throttle_duration_sec=10.0)
                else:
                    now_mono_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                    with self._assoc_lock:
                        trigger_timed_out = (
                            self._awaiting_triggered_buffer
                            and now_mono_ns
                            - self._awaiting_trigger_edge_mono_ns
                            >= int(self.trigger_stream_timeout_s * 1e9))
                        if trigger_timed_out:
                            self._n_stream_timeout_reconnects += 1
                            self._set_association_state_locked(
                                FrameTriggerAssociation.STATE_DESYNC,
                                'successful trigger but no stream buffer '
                                'within %.3fs' % self.trigger_stream_timeout_s)
                    if trigger_timed_out:
                        self._latch_association_fault(
                            'successful trigger but no stream buffer within '
                            '%.3fs' % self.trigger_stream_timeout_s)
                        raise RuntimeError(
                            'successful trigger pending but stream produced no '
                            'buffer for %.3fs' % self.trigger_stream_timeout_s)
                continue
            receive_rt_ns, receive_mono_ns = _sample_clock_pair()
            try:
                system_timestamp_ns = int(buf.get_system_timestamp())
            except Exception:
                system_timestamp_ns = 0
            probe = _validate_leader_timestamp(
                system_timestamp_ns, receive_rt_ns, receive_mono_ns,
                int(self.association_timeout_s * 1_000_000_000))
            with self._assoc_lock:
                probe = _validate_leader_timestamp_continuity(
                    probe, self._last_leader_system_timestamp_ns,
                    self._last_leader_monotonic_ns,
                    max(1_000_000, int(
                        self.association_ambiguity_s * 1_000_000_000)))
                if probe.valid:
                    self._last_leader_system_timestamp_ns = (
                        probe.system_timestamp_ns)
                    self._last_leader_monotonic_ns = probe.monotonic_ns
                    self._n_leader_timestamp_valid += 1
                    self._leader_to_pop_window.append(
                        probe.leader_to_pop_ns)
                else:
                    self._n_leader_timestamp_invalid += 1
                self._leader_timestamp_last_reason = probe.reason
            if probe.valid:
                association_mono_ns = probe.monotonic_ns
                association_source = 'aravis_gv_leader'
            else:
                association_mono_ns = receive_mono_ns
                association_source = 'completed_buffer_pop_fallback'
            with self._stats_lock:
                if self._last_buffer_pop_mono_ns is not None:
                    self._pop_interarrival_max_ns = max(
                        self._pop_interarrival_max_ns,
                        receive_mono_ns - self._last_buffer_pop_mono_ns)
                self._last_buffer_pop_mono_ns = receive_mono_ns
            with self._assoc_lock:
                self._awaiting_triggered_buffer = False
            control_image = None
            try:
                st = buf.get_status()
                if st != Aravis.BufferStatus.SUCCESS:
                    k = int(st)
                    with self._stats_lock:
                        self._n_bad += 1
                        self._bad_status[k] = self._bad_status.get(k, 0) + 1
                    if self.trigger_mode == 'line0':
                        self._associate_buffer(
                            buf, receive_rt_ns, receive_mono_ns, k, False,
                            association_mono_ns, association_source, probe)
                    continue
                t1 = time.monotonic()
                control_image = self._publish(
                    buf, receive_rt_ns, receive_mono_ns,
                    association_mono_ns, association_source, probe)
                prepare_elapsed = time.monotonic() - t1
                with self._stats_lock:
                    self._t_prepare_sum += prepare_elapsed
                    self._t_prepare_max = max(
                        self._t_prepare_max, prepare_elapsed)
                    self._n_prepare_timed += 1
            except Exception:
                if self._stop.is_set() or not rclpy.ok():
                    return       # 关停竞态：发布器已销毁，静默退出
                raise
            finally:
                stream.push_buffer(buf)
            if control_image is not None:
                self._apply_auto_gain(cam, control_image, association_mono_ns)

    # ---------------------------------------------------------------- publish
    def _publish(
            self, buf, receive_rt_ns, receive_mono_ns,
            association_mono_ns=None,
            association_source='completed_buffer_pop_fallback',
            leader_probe=None):
        """Deep-copy one frame and enqueue it without blocking Aravis pop.

        Association evidence stays on the acquisition thread.  The 2 MB raw
        Image and CameraInfo are owned by a separate bounded publisher worker,
        so RELIABLE DDS backpressure cannot stop buffer recycling or cause the
        next completed frame to be associated from a stale pop instant.
        """
        # receive_* remains the adjacent clock pair sampled at completed-buffer
        # pop.  A separately validated GigE leader receive time may decide
        # identity, but it never changes Image header semantics or claims an
        # exposure/electrical-edge timestamp.
        if association_mono_ns is None:
            association_mono_ns = receive_mono_ns
        w = buf.get_image_width()
        h = buf.get_image_height()
        data = buf.get_data()
        step = w * self._bpp
        if len(data) != step * h:
            mismatch = getattr(
                Aravis.BufferStatus, 'SIZE_MISMATCH',
                Aravis.BufferStatus.SUCCESS)
            with self._stats_lock:
                self._n_bad += 1
                mismatch_key = int(mismatch)
                self._bad_status[mismatch_key] = (
                    self._bad_status.get(mismatch_key, 0) + 1)
            if self.trigger_mode == 'line0':
                self._associate_buffer(
                    buf, receive_rt_ns, receive_mono_ns,
                    int(mismatch), False, association_mono_ns,
                    association_source, leader_probe)
            if not self._size_warned:
                self._size_warned = True
                self.get_logger().error(
                    '帧数据长度 %d != %dx%dx%dB——pixel_format 与实际不符，丢弃该帧'
                    % (len(data), w, h, self._bpp))
            return

        if not self._reserve_publication_slot():
            raise RuntimeError(self._fatal_reason_snapshot())

        reservation_active = True
        association_published = False
        try:
            msg = Image()
            msg.header.stamp.sec = receive_rt_ns // 1_000_000_000
            msg.header.stamp.nanosec = receive_rt_ns % 1_000_000_000
            msg.header.frame_id = self.frame_id
            msg.height = h
            msg.width = w
            msg.encoding = self.encoding
            msg.is_bigendian = 0
            msg.step = step
            # The queue must own a deep copy before Aravis gets this buffer
            # back. array.array('B') also keeps the rclpy fast assignment path.
            msg.data = array.array('B', data)

            calib = self._calib      # 服务线程可原子替换该引用
            if (calib and not self._calib_warned
                    and (calib['width'] != w or calib['height'] != h)):
                self._calib_warned = True
                self.get_logger().error(
                    '标定分辨率 %dx%d 与出图 %dx%d 不符——内参无效，请按当前分辨率重标'
                    % (calib['width'], calib['height'], w, h))
            info = ci.to_msg(calib, w, h, self.frame_id)

            event = None
            if self.trigger_mode == 'line0':
                event = self._associate_buffer(
                    buf, receive_rt_ns, receive_mono_ns,
                    int(Aravis.BufferStatus.SUCCESS), True,
                    association_mono_ns, association_source, leader_probe)
                association_published = True
            if event is not None and self.rewrite_stamp_from_trigger:
                stamp_ns = _stamp_to_ns(event.header.stamp)
                msg.header.stamp.sec = stamp_ns // 1_000_000_000
                msg.header.stamp.nanosec = stamp_ns % 1_000_000_000
            info.header = msg.header

            with self._assoc_lock:
                acquisition_epoch = self._acquisition_epoch
            item = _PendingPublication(
                image=msg,
                camera_info=info,
                # In hardware-trigger mode, only a positively matched frame is
                # allowed onto the synchronized/calibration topics. Negative
                # frame evidence remains recordable without inventing a trigger
                # timestamp.
                unassociated=(self.trigger_mode == 'line0' and event is None),
                acquisition_epoch=acquisition_epoch,
                trigger_sequence=(int(event.sequence) if event else 0),
                enqueued_monotonic_ns=time.monotonic_ns(),
            )
            with self._stats_lock:
                self._n_prepared += 1
            committed = self._commit_publication(item)
            reservation_active = False
            if not committed:
                self._record_publish_fatal(
                    'publication queue closed after frame association')
                raise RuntimeError(self._fatal_reason_snapshot())
            return None if item.unassociated else msg
        except Exception as exc:
            if reservation_active:
                self._release_publication_slot()
            if association_published:
                with self._stats_lock:
                    self._post_association_enqueue_failures += 1
                self._record_publish_fatal(
                    'frame preparation/enqueue failed after association: %s'
                    % exc)
            raise

    # --------------------------------------------------------------- calib
    def _on_set_camera_info(self, req, resp):
        """cameracalibrator 点 Save/Commit 时调用：落盘并热生效。"""
        info = req.camera_info
        if self._calib_path is None:
            resp.success = False
            resp.status_message = 'camera_info_url 为空，无处保存'
            return resp
        try:
            ci.save(self._calib_path, self.camera_name, info)
            self._calib = ci.load(self._calib_path)
        except (ValueError, OSError) as e:
            resp.success = False
            resp.status_message = '保存失败：%s' % e
            self.get_logger().error(resp.status_message)
            return resp
        self._calib_warned = False
        resp.success = True
        resp.status_message = '已保存 %s' % self._calib_path
        self.get_logger().info('内参已更新并落盘 %s：%s'
                               % (self._calib_path, ci.summary(self._calib)))
        return resp

    # ------------------------------------------------------------------ diag
    def _on_diag(self):
        with self._assoc_lock:
            ready = self._trigger_ready
            pending = len(self._pending_triggers)
            trigger_events = self._n_trigger_events
            trigger_gaps = self._n_trigger_sequence_gaps
            matched = self._n_matched_frames
            unmatched = self._n_unmatched_frames
            dropped = self._n_dropped_triggers
            ambiguous = self._n_ambiguous
            bad_assoc = self._n_bad_associations
            frame_gaps = self._n_frame_id_gaps
            pending_highwater = self._pending_highwater
            latency_values = list(self._latency_window)
            callback_delay_values = list(
                self._trigger_callback_delay_window)
            acquisition_epoch = self._acquisition_epoch
            trigger_session = self._trigger_session_id
            association_state = self._association_state
            association_state_reason = self._association_state_reason
            decision_watermark = self._frame_decision_watermark_ns
            late_events = self._n_late_trigger_events
            source_rejects = self._n_source_rejects
            session_conflicts = self._n_session_conflicts
            realtime_invalid = self._n_realtime_invalid
            release_failures = self._n_release_failures
            desyncs = self._n_desyncs
            resyncs = self._n_resyncs
            recoverable_camera_gaps = self._n_recoverable_camera_gaps
            max_consecutive_recoverable_camera_gaps = (
                self._max_consecutive_recoverable_camera_gaps)
            resync_match_streak = self._resync_match_streak
            stream_timeout_reconnects = self._n_stream_timeout_reconnects
            startup_quarantined = self._n_startup_quarantined_buffers
            awaiting_buffer = self._awaiting_triggered_buffer
            association_fault_latched = self._association_fault_latched
            association_fault_reason = self._association_fault_reason
            association_fault_evidence = self._association_fault_evidence
            leader_valid = self._n_leader_timestamp_valid
            leader_invalid = self._n_leader_timestamp_invalid
            leader_to_pop_values = list(self._leader_to_pop_window)
            leader_last_reason = self._leader_timestamp_last_reason
            leader_association_decisions = (
                self._n_leader_association_decisions)
            pop_association_decisions = self._n_pop_association_decisions
            association_decision_source = (
                self._last_association_decision_source)

        with self._stats_lock:
            n_pub = self._n_pub
            n_unassociated_pub = self._n_unassociated_pub
            n_prepared = self._n_prepared
            n_enqueued = self._n_enqueued
            n_bad = self._n_bad
            bad_status = dict(self._bad_status)
            queue_highwater = self._publish_queue_highwater
            queue_overflows = self._publish_queue_overflows
            publish_failures = self._publish_failures
            publish_discarded = self._publish_discarded
            post_assoc_enqueue_failures = (
                self._post_association_enqueue_failures)
            t_pop_sum = self._t_pop_sum
            t_prepare_sum = self._t_prepare_sum
            t_pub_sum = self._t_pub_sum
            t_prepare_max = self._t_prepare_max
            t_pub_max = self._t_pub_max
            n_pop = self._n_pop
            n_prepare_timed = self._n_prepare_timed
            n_pub_timed = self._n_pub_timed
            publish_durations = list(self._publish_duration_window)
            pop_interarrival_max_ns = self._pop_interarrival_max_ns
            self._t_pop_sum = 0.0
            self._t_prepare_sum = 0.0
            self._t_pub_sum = 0.0
            self._t_prepare_max = 0.0
            self._t_pub_max = 0.0
            self._n_pop = 0
            self._n_prepare_timed = 0
            self._n_pub_timed = 0
            self._publish_duration_window.clear()
            self._pop_interarrival_max_ns = 0
        (publish_queue_depth, publish_reserved, publish_inflight,
         publish_oldest_age_ns) = self._publication_pipeline_snapshot()
        publisher_worker_alive = self._publisher_thread.is_alive()
        fatal_reason = self._fatal_reason_snapshot()
        now = time.monotonic()
        dt = now - self._diag_last_t
        fps = (n_pub - self._diag_last_n) / dt if dt > 0 else 0.0
        source_fps = (
            (n_prepared - self._diag_last_prepared) / dt if dt > 0 else 0.0)
        self._diag_last_t = now
        self._diag_last_n = n_pub
        self._diag_last_prepared = n_prepared
        stats = ''
        stream = self._stream
        if stream is not None:
            try:
                vals = stream.get_statistics()
                stats = _format_stream_statistics(vals)
            except Exception as e:
                if not self._stats_warned:      # 只提醒一次，避免刷屏
                    self._stats_warned = True
                    self.get_logger().warn('stream.get_statistics 不可用：%s' % e)
        badbrk = ''
        if bad_status:
            badbrk = ' [%s]' % ' '.join(
                '%s=%d' % (STATUS_NAMES.get(k, 'st%d' % k), v)
                for k, v in sorted(bad_status.items()))
        pop_ms = 1000.0 * t_pop_sum / n_pop if n_pop else 0.0
        prepare_ms = (1000.0 * t_prepare_sum / n_prepare_timed
                      if n_prepare_timed else 0.0)
        prepare_max_ms = 1000.0 * t_prepare_max
        pub_ms = (1000.0 * t_pub_sum / n_pub_timed
                  if n_pub_timed else 0.0)
        pub_max_ms = 1000.0 * t_pub_max
        publish_sorted = sorted(publish_durations)
        pub_p95_ms = (
            1000.0 * publish_sorted[
                int(0.95 * (len(publish_sorted) - 1))]
            if publish_sorted else 0.0)
        latency_mean_ms = (
            sum(latency_values) / len(latency_values) / 1e6
            if latency_values else 0.0)
        latency_max_ms = (
            max(latency_values) / 1e6 if latency_values else 0.0)
        callback_delay_sorted = sorted(callback_delay_values)
        callback_delay_mean_ms = (
            sum(callback_delay_values) / len(callback_delay_values) / 1e6
            if callback_delay_values else 0.0)
        callback_delay_p95_ms = (
            callback_delay_sorted[int(0.95 * (len(callback_delay_sorted) - 1))]
            / 1e6 if callback_delay_sorted else 0.0)
        callback_delay_max_ms = (
            max(callback_delay_values) / 1e6
            if callback_delay_values else 0.0)
        leader_to_pop_mean_ms = (
            sum(leader_to_pop_values) / len(leader_to_pop_values) / 1e6
            if leader_to_pop_values else 0.0)
        leader_to_pop_max_ms = (
            max(leader_to_pop_values) / 1e6
            if leader_to_pop_values else 0.0)
        state_name = {
            FrameTriggerAssociation.STATE_UNLOCKED: 'UNLOCKED',
            FrameTriggerAssociation.STATE_LOCKED: 'LOCKED',
            FrameTriggerAssociation.STATE_DESYNC: 'DESYNC',
            FrameTriggerAssociation.STATE_RESYNC: 'RESYNC',
        }.get(association_state, 'UNKNOWN')
        line = ('[cam diag] source/pub_fps=%.2f/%.2f prepared/pub=%d/%d '
                'bad=%d%s | pop_mean/gap_max=%.0f/%.0fms '
                'prepare_mean/max=%.1f/%.1fms pub_mean/p95/max=%.1f/%.1f/%.1fms '
                'queue=%d+%d%s/%d high=%d | '
                'assoc_state=%s | '
                'assoc trig/match/pending/drop/gap/unmatched/ambig=%d/%d/%d/%d/%d/%d/%d '
                'lat=%.2f/%.2fms event_cb=%.2f/%.2f/%.2fms startup_q=%d | '
                'calib=%s%s | %s'
                % (source_fps, fps, n_prepared, n_pub, n_bad, badbrk,
                   pop_ms, pop_interarrival_max_ns / 1e6,
                   prepare_ms, prepare_max_ms, pub_ms, pub_p95_ms,
                   pub_max_ms, publish_queue_depth, publish_reserved,
                   '+inflight' if publish_inflight else '',
                   self.publish_queue_depth, queue_highwater, state_name,
                   trigger_events, matched, pending, dropped,
                   recoverable_camera_gaps, unmatched, ambiguous,
                   latency_mean_ms, latency_max_ms,
                   callback_delay_mean_ms, callback_delay_p95_ms,
                   callback_delay_max_ms, startup_quarantined,
                   'yes' if self._calib else 'no', stats, self._cam_desc))
        self.get_logger().info(line)

        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        st = DiagnosticStatus(name='ct020_camera_driver', hardware_id=self._cam_desc)
        fatal_dropped = max(0, dropped - recoverable_camera_gaps)
        association_faults = (
            trigger_gaps + unmatched + fatal_dropped + ambiguous
            + bad_assoc + frame_gaps + late_events + source_rejects
            + session_conflicts + realtime_invalid + release_failures
            + stream_timeout_reconnects)
        association_fault_delta = max(
            0, association_faults - self._diag_last_association_faults)
        bad_delta = max(0, n_bad - self._diag_last_bad)
        self._diag_last_association_faults = association_faults
        self._diag_last_bad = n_bad
        if (association_state == FrameTriggerAssociation.STATE_DESYNC
                or bad_delta or association_fault_delta or fatal_reason
                or queue_overflows or publish_failures or publish_discarded
                or post_assoc_enqueue_failures
                or not publisher_worker_alive):
            st.level = DiagnosticStatus.ERROR
        elif association_state == FrameTriggerAssociation.STATE_RESYNC:
            st.level = DiagnosticStatus.WARN
        elif self.trigger_mode == 'line0' and ready:
            # Armed hardware-trigger mode is healthy while idle; fps=0 is
            # expected until a pulse is emitted.
            st.level = DiagnosticStatus.OK
        elif fps > 0:
            st.level = DiagnosticStatus.OK
        else:
            st.level = DiagnosticStatus.WARN
        st.message = line
        values = {
            'bad_buffers': str(n_bad),
            'bad_buffers_window': str(bad_delta),
            'calibrated': 'true' if self._calib else 'false',
            'trigger_ready': str(ready).lower(),
            'association_fault_latched': str(
                association_fault_latched).lower(),
            'association_fault_reason': association_fault_reason,
            'runtime_fault_policy': (
                'annotate_and_continue'
                if self.continue_on_runtime_faults else 'fail_closed'),
            'association_state': state_name,
            'association_state_reason': association_state_reason,
            'trigger_session_id': trigger_session,
            'acquisition_epoch': str(acquisition_epoch),
            'trigger_events': str(trigger_events),
            'trigger_sequence_gaps': str(trigger_gaps),
            'matched_frames': str(matched),
            'pending_triggers': str(pending),
            'pending_highwater': str(pending_highwater),
            'dropped_triggers': str(dropped),
            'recoverable_camera_gaps': str(recoverable_camera_gaps),
            'recoverable_gap_max_consecutive_observed': str(
                max_consecutive_recoverable_camera_gaps),
            'recoverable_gap_max_consecutive_limit': str(
                self.recoverable_gap_max_consecutive),
            'recoverable_gap_max_per_window': str(
                self.recoverable_gap_max_per_window),
            'recoverable_gap_window_s': str(
                self.recoverable_gap_window_s),
            'recoverable_gap_ratio_denominator': str(
                self.recoverable_gap_ratio_denominator),
            'resync_required_matches': str(self.resync_required_matches),
            'resync_match_streak': str(resync_match_streak),
            'unmatched_frames': str(unmatched),
            'ambiguous_associations': str(ambiguous),
            'bad_buffer_associations': str(bad_assoc),
            'camera_frame_id_gaps': str(frame_gaps),
            'desync_transitions': str(desyncs),
            'resync_transitions': str(resyncs),
            'late_trigger_events': str(late_events),
            'source_rejects': str(source_rejects),
            'session_conflicts': str(session_conflicts),
            'realtime_invalid_events': str(realtime_invalid),
            'release_failures': str(release_failures),
            'stream_timeout_reconnects': str(stream_timeout_reconnects),
            'startup_quarantined_buffers': str(startup_quarantined),
            'awaiting_triggered_buffer': str(awaiting_buffer).lower(),
            'frame_decision_watermark_ns': str(decision_watermark),
            'association_faults_window': str(association_fault_delta),
            'prepared_frames': str(n_prepared),
            'enqueued_frames': str(n_enqueued),
            'published_pairs': str(n_pub),
            'published_unassociated_pairs': str(n_unassociated_pub),
            'publish_queue_capacity': str(self.publish_queue_depth),
            'publish_queue_depth': str(publish_queue_depth),
            'publish_queue_reserved': str(publish_reserved),
            'publish_inflight': str(publish_inflight).lower(),
            'publish_queue_highwater': str(queue_highwater),
            'publish_queue_overflows': str(queue_overflows),
            'publish_failures': str(publish_failures),
            'publish_discarded': str(publish_discarded),
            'post_association_enqueue_failures': str(
                post_assoc_enqueue_failures),
            'publisher_worker_alive': str(publisher_worker_alive).lower(),
            'publish_pipeline_fatal': fatal_reason,
            'publish_queue_oldest_age_ms': '%.3f' % (
                publish_oldest_age_ns / 1e6),
            'buffer_pop_interarrival_max_ms': '%.3f' % (
                pop_interarrival_max_ns / 1e6),
            'aravis_socket_buffer_mode': self._aravis_socket_buffer_mode,
            'aravis_socket_buffer_requested_bytes': str(
                self.socket_buffer_bytes),
            'aravis_socket_buffer_configured_bytes': str(
                self._aravis_socket_buffer_size),
            'gv_packet_size_requested_bytes': str(self.packet_size),
            'gv_packet_size_minimum_bytes': str(self.minimum_packet_size),
            'gv_packet_size_configured_bytes': str(self._actual_packet_size),
            'aravis_system_timestamp_role': (
                'primary_association_clock_when_continuity_valid'),
            'aravis_system_timestamp_valid': str(leader_valid),
            'aravis_system_timestamp_invalid': str(leader_invalid),
            'aravis_system_timestamp_last_reason': leader_last_reason,
            'aravis_leader_to_pop_mean_ms': '%.3f' % leader_to_pop_mean_ms,
            'aravis_leader_to_pop_max_ms': '%.3f' % leader_to_pop_max_ms,
            'association_decision_source': association_decision_source,
            'leader_association_decisions': str(
                leader_association_decisions),
            'pop_fallback_association_decisions': str(
                pop_association_decisions),
            'association_fault_evidence': association_fault_evidence,
            'prepare_mean_ms': '%.3f' % prepare_ms,
            'prepare_max_ms': '%.3f' % prepare_max_ms,
            'publish_mean_ms': '%.3f' % pub_ms,
            'publish_p95_ms': '%.3f' % pub_p95_ms,
            'publish_max_ms': '%.3f' % pub_max_ms,
            'rmw_implementation_env': os.environ.get(
                'RMW_IMPLEMENTATION', ''),
            'fastdds_publication_mode': os.environ.get(
                'RMW_FASTRTPS_PUBLICATION_MODE', ''),
            'fastdds_use_qos_from_xml': os.environ.get(
                'RMW_FASTRTPS_USE_QOS_FROM_XML', ''),
            'receive_latency_mean_ms': '%.3f' % latency_mean_ms,
            'receive_latency_max_ms': '%.3f' % latency_max_ms,
            'association_decision_latency_mean_ms': '%.3f' % (
                latency_mean_ms),
            'association_decision_latency_max_ms': '%.3f' % (
                latency_max_ms),
            'trigger_callback_delay_mean_ms': '%.3f' % (
                callback_delay_mean_ms),
            'trigger_callback_delay_p95_ms': '%.3f' % (
                callback_delay_p95_ms),
            'trigger_callback_delay_max_ms': '%.3f' % (
                callback_delay_max_ms),
            'image_stamp_source': (
                'trigger_edge_software_when_matched_else_buffer_pop'
                if self.trigger_mode == 'line0'
                and self.rewrite_stamp_from_trigger
                else 'buffer_pop_clock_pair'),
        }
        controller = getattr(self, '_auto_gain_control', None)
        values['software_auto_gain'] = str(
            getattr(self, 'software_auto_gain', False)).lower()
        values['software_auto_exposure'] = str(
            getattr(self, 'software_auto_exposure', False)).lower()
        if controller is not None:
            gain_status = controller.snapshot()
            values.update({
                'auto_gain_' + key: str(value)
                for key, value in gain_status.items()})
            if not gain_status['healthy']:
                st.level = max(st.level, DiagnosticStatus.WARN)
                st.message += ' | auto gain frozen: ' + gain_status['reason']
            elif gain_status['state'] == 'throttled':
                st.level = max(st.level, DiagnosticStatus.WARN)
                st.message += ' | auto gain backing off: ' + gain_status['reason']
        st.values = [
            KeyValue(key=key, value=value) for key, value in values.items()]
        arr.status.append(st)
        self.pub_diag.publish(arr)

    def destroy_node(self):
        with self._destroy_lock:
            if self._destroy_started:
                return
            self._destroy_started = True
        try:
            self._set_trigger_ready(False)
        except Exception as exc:
            # _destroy_started is already latched, so never let a readiness
            # publish error skip stop/join and leave a hardware-facing thread
            # alive.  Record the fault, then continue the safety sequence.
            self._record_publish_fatal(
                'failed to withdraw trigger readiness during shutdown: %s'
                % exc)
        self._stop.set()
        with self._assoc_cv:
            self._assoc_cv.notify_all()
        self._thread.join(timeout=max(3.0, self.trigger_stream_timeout_s + 2.0))
        if self._thread.is_alive():
            raise RuntimeError(
                'camera acquisition worker did not stop; refusing to destroy '
                'publishers still in use')

        with self._publish_cv:
            self._publish_accepting = False
            self._publish_cv.notify_all()
        if self._context_ok():
            if not self._wait_publication_drain(self.publish_drain_timeout_s):
                self._record_publish_fatal(
                    'Image/CameraInfo queue did not drain during shutdown '
                    'within %.3fs' % self.publish_drain_timeout_s)
                self._discard_queued_publications()
        else:
            self._discard_queued_publications()

        with self._publish_cv:
            self._publisher_stop = True
            self._publish_cv.notify_all()
        self._publisher_thread.join(timeout=self.publish_drain_timeout_s)
        if self._publisher_thread.is_alive():
            raise RuntimeError(
                'image publisher worker did not stop; refusing to destroy '
                'publishers still in use')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Ct020DriverNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if node is not None:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
