"""Single-owner command contract. All timestamps here use receiver monotonic time.

No CAN identifiers or byte encodings are defined. Stop outputs are requests,
never assertions that a vehicle has stopped. Fault stop bypasses normal ramps.
"""
from dataclasses import dataclass
import math
from .vehicle import Vehicle


@dataclass(frozen=True)
class Command:
    owner: str
    session: str
    sequence: int
    stamp: float
    speed: float
    curvature: float
    header: float


@dataclass(frozen=True)
class Feedback:
    stamp: float
    speed: float
    yaw_rate: float
    header: float
    healthy: bool = True


@dataclass(frozen=True)
class Output:
    speed: float
    yaw_rate: float
    header: float
    state: str
    reason: str
    stopped_confirmed: bool


class Arbiter:
    def __init__(self, vehicle=None, max_speed=1.0, acceleration=0.5,
                 steer_rate=0.3, timeout=0.3, stop_dwell=0.3):
        self.vehicle = vehicle or Vehicle()
        self.max_speed, self.acceleration = max_speed, acceleration
        self.steer_rate, self.timeout, self.stop_dwell = steer_rate, timeout, stop_dwell
        self.owner = None
        self.command = None
        self.last_sequence = -1
        self.fault = None
        self.armed = False
        self.speed, self.curvature = 0.0, 0.0
        self.last_time = None
        self.stopped_since = None
        self.direction = 0

    def claim(self, owner, session):
        if not owner or not session or self.owner is not None:
            return False
        self.owner = (owner, session)
        return True

    def submit(self, cmd, now):
        if self.owner != (cmd.owner, cmd.session):
            return False  # cannot preempt the current owner
        if (not all(math.isfinite(v) for v in (cmd.stamp, now, cmd.speed, cmd.curvature, cmd.header)) or
                not 0 <= now-cmd.stamp <= self.timeout or
                not self.vehicle.header_down <= cmd.header <= self.vehicle.header_up):
            self.fault = "INVALID_COMMAND"
            self.armed = False
            return False
        if cmd.sequence <= self.last_sequence:
            return False  # a replay cannot refresh command freshness
        self.last_sequence = cmd.sequence
        self.command = cmd
        return True

    def _feedback_ok(self, fb, now):
        return (fb is not None and fb.healthy and
                all(math.isfinite(v) for v in (fb.stamp, fb.speed, fb.yaw_rate, fb.header, now)) and
                0 <= now-fb.stamp <= self.timeout and
                -0.02 <= fb.header <= self.vehicle.header_up+0.02)

    def arm(self, fb, now):
        if (self.owner is None or self.fault or not self._feedback_ok(fb, now) or
                abs(fb.speed) > 0.02 or abs(fb.yaw_rate) > 0.02):
            return False
        # Commands arriving before explicit arming are never replayed.
        self.command = None
        self.armed = True
        self.last_time = now
        return True

    def reset(self, fb, now, estop_clear):
        if not estop_clear or not self._feedback_ok(fb, now) or abs(fb.speed) > 0.02 or abs(fb.yaw_rate) > 0.02:
            return False
        self.fault = None
        self.command = None
        self.armed = False
        return True

    def step(self, fb, now, enabled=True, pause=False, estop=False):
        dt = 0.0 if self.last_time is None else now-self.last_time
        self.last_time = now
        if not math.isfinite(dt) or dt < 0 or dt > 0.5:
            self.fault = "CLOCK_OR_TICK_GAP"
        if estop:
            self.fault = "ESTOP_LATCHED"
        valid = self._feedback_ok(fb, now)
        if not valid:
            self.stopped_since = None
            if self.armed:
                self.fault = "FEEDBACK_LOST"
        elif abs(fb.speed) <= 0.02 and abs(fb.yaw_rate) <= 0.02 and abs(self.speed) <= 0.02:
            if self.stopped_since is None:
                self.stopped_since = now
        else:
            self.stopped_since = None
        stopped = self.stopped_since is not None and now-self.stopped_since >= self.stop_dwell
        if self.fault:
            self.armed = False
        cmd = self.command
        fresh = cmd is not None and 0 <= now-cmd.stamp <= self.timeout
        if not fresh and self.armed and enabled and not pause and cmd is not None:
            self.fault, self.armed = "COMMAND_TIMEOUT", False
        header = cmd.header if fresh and not self.fault else (fb.header if valid else self.vehicle.header_up)
        if self.fault or not self.armed or not enabled or pause or not fresh:
            self.speed = 0.0
            # The Twist controller recentres steering at zero speed; account for it.
            self.curvature = 0.0
            reason = self.fault or ("PAUSE" if pause else "DISARMED" if not self.armed else "HOLD")
            return Output(0.0, 0.0, header, "FAULT" if self.fault else "HOLD", reason, stopped)
        target = max(-self.max_speed, min(self.max_speed, cmd.speed))
        direction = 1 if target > 0 else -1 if target < 0 else 0
        if direction and self.direction and direction != self.direction and not stopped:
            self.speed, self.curvature = 0.0, 0.0
            return Output(0.0, 0.0, header, "STOP_FOR_REVERSAL", "WAIT_MEASURED_STOP", stopped)
        if direction:
            self.direction = direction
        max_k = 1/self.vehicle.min_radius
        target_k = max(-max_k, min(max_k, cmd.curvature))
        # Limit each actual right/left joint target, not just a bicycle angle.
        old_angles = self.vehicle.joint_angles(self.curvature)
        new_angles = self.vehicle.joint_angles(target_k)
        span = max(abs(a-b) for a,b in zip(old_angles, new_angles))
        if span > self.steer_rate*dt and span > 0:
            lo, hi = 0.0, 1.0
            for _ in range(30):
                fraction = (lo+hi)/2
                k = self.curvature+fraction*(target_k-self.curvature)
                change = max(abs(a-b) for a,b in zip(old_angles, self.vehicle.joint_angles(k)))
                if change <= self.steer_rate*dt: lo = fraction
                else: hi = fraction
            target_k = self.curvature+lo*(target_k-self.curvature)
        self.curvature = target_k
        delta = self.acceleration*dt
        self.speed += max(-delta, min(delta, target-self.speed))
        if abs(self.speed) < 1e-10:
            self.curvature = 0.0
        return Output(self.speed, self.speed*self.curvature, header, "DRIVE", "LIMITED", stopped)
