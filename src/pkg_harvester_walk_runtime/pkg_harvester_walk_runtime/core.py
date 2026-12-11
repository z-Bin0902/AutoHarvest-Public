"""Vehicle-side runtime pieces: measured assets and the C8 drive gate.

The planning/control loop itself (WalkingCore) lives in autohar_planning_core, so the vehicle runs exactly
the algorithm used by the kinematic and recorded-data simulations.
"""
import json
import math
from pathlib import Path
from autohar_planning_core import load_config
from autohar_planning_core.walking import WalkingCore  # noqa: F401  (re-exported for the runtime/simulations)


def assets():
    from ament_index_python.packages import get_package_share_directory
    desc = Path(get_package_share_directory('pkg_harvester_description'))
    return load_config(), json.loads((desc / 'config/tracked_measured.json').read_text())


class DriveGate:
    """Motion admission and planned reversal; faults require a new operator start.

    Initial start and intentional reversal may request C8 enable. A brief input
    outage holds zero while retaining existing permission; C8 loss, manual stop
    and hard faults still require an operator start.
    """
    def __init__(self, stop_confirm=.6):
        self.state = 'IDLE'
        self.reason = 'operator_start_required'
        self.direction = 0
        self.since = None
        self.stop_confirm = stop_confirm
        self.hold_started = None
        self.recovered_since = None
        self.deadline = None
        self.enable_sent = False

    def start(self, now):
        self.state, self.reason = 'STOPPING', 'initial_zero_handshake'
        self.direction = 0
        self.since = None
        self.deadline = now+10.
        self.enable_sent = False

    def halt(self, reason):
        self.state, self.reason = 'FAULT', reason
        self.enable_sent = False

    def response(self, success, now, reason=''):
        if self.state != 'ARMING':
            return
        if not success:
            self.halt('c8_enable_rejected:'+reason)
        else:
            self.state, self.reason = 'ACK', 'waiting_for_c8_automatic'
            self.deadline = now+1.5

    def step(self, now, left, right, actual_v, actual_w, ready, c8_fresh, armed, automatic, c8_stopped=False, recording_confirmed=True):
        """Return permitted tracks and optional 'enable'/'disable' service request."""
        if self.state in ('IDLE', 'FAULT', 'COMPLETE'):
            return 0., 0., None
        if self.state in ('RUNNING','HOLD') and not c8_fresh:
            self.halt('c8_feedback_unavailable')
            return 0., 0., 'disable'
        if self.state in ('RUNNING','HOLD') and (not armed or not automatic):
            self.halt('c8_permission_lost')
            return 0., 0., 'disable'
        if self.state == 'RUNNING' and not ready:
            self.state, self.reason = 'HOLD', 'waiting_for_localization_or_map'
            self.hold_started, self.recovered_since = now, None
            return 0., 0., None
        if self.state == 'HOLD':
            if now-self.hold_started > 10.:
                self.halt('input_recovery_timeout')
                return 0., 0., 'disable'
            if not ready or not c8_stopped or not all(math.isfinite(x) for x in (actual_v,actual_w)) or abs(actual_v)>.02 or abs(actual_w)>.02:
                self.reason = 'waiting_for_c8_standstill' if not c8_stopped else 'waiting_for_fresh_local_map_path_and_stationary_pose'
                self.recovered_since = None
            elif self.recovered_since is None:
                self.recovered_since = now
            elif now-self.recovered_since >= 1.:
                self.state, self.reason = 'RUNNING', 'inputs_recovered_after_stationary_hold'
            return 0., 0., None
        if not ready or not c8_fresh:
            # Startup may wait at zero for consumers and C8 feedback, bounded by deadline.
            if self.state != 'STOPPING' or self.direction != 0 or now > self.deadline:
                self.halt('input_or_c8_feedback_unavailable')
                return 0., 0., 'disable'
            self.since = None
            return 0., 0., None
        if not all(math.isfinite(x) for x in (left, right, actual_v, actual_w)):
            self.halt('nonfinite_command_or_feedback')
            return 0., 0., 'disable'
        target = 1 if left+right > .02 else -1 if left+right < -.02 else 0
        if self.state == 'RUNNING':
            if not armed or not automatic:
                self.halt('c8_permission_lost')
                return 0., 0., 'disable'
            if target and self.direction and target != self.direction:
                self.state, self.reason = 'STOPPING', 'planned_direction_change'
                self.since, self.deadline = None, now+10.
                self.enable_sent = False
                return 0., 0., 'disable'
            if target:
                self.direction = target
            return left, right, None
        if now > self.deadline:
            self.halt('stop_or_handshake_timeout')
            return 0., 0., 'disable'
        if self.state == 'STOPPING':
            if not c8_stopped or abs(actual_v) > .02 or abs(actual_w) > .02:
                self.since = None
            elif self.since is None:
                self.since = now
            elif now-self.since >= self.stop_confirm:
                self.state, self.reason = 'ARMING', 'requesting_c8_enable'
                self.deadline = now+2.
                return 0., 0., 'enable'
        elif self.state == 'ACK' and armed and automatic:
            if not recording_confirmed:
                self.reason = 'waiting_for_recorded_c8_handshake'
                return 0., 0., None
            self.state, self.reason = 'RUNNING', 'walking'
            self.direction = 0
        return 0., 0., None
