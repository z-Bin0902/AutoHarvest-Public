"""Transport-independent progress, action lifecycle and header feedback checks."""
import bisect
import math
import uuid


def angle_error(a, b):
    return math.atan2(math.sin(a-b), math.cos(a-b))


class Progress:
    """Project only onto the current segment within a per-update reach budget.

    No automatic global nearest-point recovery. A cusp is a segment boundary;
    only the mission can advance it after terminal action and stopped feedback.
    """
    def __init__(self, poses, max_speed=1.5, corridor=1.0, heading_limit=0.7):
        if len(poses) < 2 or any(not math.isfinite(v) for p in poses for v in p):
            raise ValueError("INVALID_SEGMENT")
        self.poses = list(poses)
        self.arc = [0.0]
        for a, b in zip(poses, poses[1:]):
            self.arc.append(self.arc[-1] + math.hypot(b[0]-a[0], b[1]-a[1]))
        if self.arc[-1] <= 1e-9:
            raise ValueError("ZERO_LENGTH_SEGMENT")
        self.s = 0.0
        self.max_speed, self.corridor, self.heading_limit = max_speed, corridor, heading_limit

    def pose_at(self, s):
        i = min(len(self.poses)-2, max(0, bisect.bisect_right(self.arc, s)-1))
        a, b = self.poses[i:i+2]
        length = self.arc[i+1]-self.arc[i]
        t = 0.0 if length == 0 else (s-self.arc[i])/length
        return (a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), a[2]+t*angle_error(b[2], a[2]))

    def update(self, pose, dt):
        if not 0 < dt <= 0.5 or any(not math.isfinite(v) for v in pose):
            raise ValueError("LOCALIZATION_TIME_OR_VALUE")
        # A bounded numerical allowance, not the old 5 m instantaneous jump.
        end = min(self.arc[-1], self.s+self.max_speed*dt+0.10)
        best = None
        i = min(len(self.poses)-2, max(0, bisect.bisect_right(self.arc, self.s)-1))
        while i < len(self.poses)-1 and self.arc[i] <= end:
            a, b = self.poses[i:i+2]
            length = self.arc[i+1]-self.arc[i]
            if length > 1e-9:
                t = ((pose[0]-a[0])*(b[0]-a[0])+(pose[1]-a[1])*(b[1]-a[1]))/(length*length)
                s = min(end, self.arc[i+1], max(self.s, self.arc[i], self.arc[i]+t*length))
                q = self.pose_at(s)
                d = math.hypot(pose[0]-q[0], pose[1]-q[1])
                if abs(angle_error(pose[2], q[2])) <= self.heading_limit:
                    item = (d, s)
                    if best is None or item < best:
                        best = item
            i += 1
        if best is None or best[0] > self.corridor:
            raise ValueError("LOCALIZATION_OFF_SEGMENT")
        self.s = max(self.s, best[1])
        return self.s

    def window(self, length=12.0):
        end = min(self.arc[-1], self.s+length)
        pts = [self.pose_at(self.s)]
        pts.extend(p for p, s in zip(self.poses, self.arc) if self.s < s < end)
        if end > self.s:
            pts.append(self.pose_at(end))
        return pts

    def at_end(self, pose, tolerance=0.25):
        q = self.poses[-1]
        return (self.arc[-1]-self.s <= tolerance and
                math.hypot(pose[0]-q[0], pose[1]-q[1]) <= tolerance and
                abs(angle_error(pose[2], q[2])) <= 0.25)


class ActionSession:
    """One in-flight goal, including send/accept and cancellation races.

    A cancel ACK is not terminal. Timeouts latch FAILED and prohibit retries
    while execution is unknown. Tokens include a new process-session nonce.
    """
    def __init__(self, timeout=3.0, max_failures=3):
        self.session = uuid.uuid4().hex
        self.sequence = 0
        self.phase = "IDLE"
        self.token = None
        self.deadline = None
        self.timeout, self.max_failures = timeout, max_failures
        self.failures = 0
        self.cancel_reason = None
        self.cancel_ack = False
        self.outcome = None
        self.fault = None

    def begin(self, now):
        if self.phase != "IDLE":
            raise RuntimeError("GOAL_STILL_IN_FLIGHT")
        self.sequence += 1
        self.token = (self.session, self.sequence)
        self.phase = "SENDING"
        self.deadline = now+self.timeout
        self.cancel_reason = None
        self.cancel_ack = False
        self.outcome = None
        return self.token

    def accepted(self, token, accepted, now):
        if token != self.token or self.phase == "FAILED":
            return "CANCEL" if accepted else "IGNORE"
        if not accepted:
            self.result(token, "REJECTED")
            return "NONE"
        if self.phase == "CANCELING":
            return "CANCEL"
        if self.phase != "SENDING":
            return "IGNORE"
        self.phase = "ACTIVE"
        self.deadline = None
        return "NONE"

    def cancel(self, now, reason):
        if self.phase in ("SENDING", "ACTIVE"):
            self.phase = "CANCELING"
            self.cancel_reason = reason
            self.deadline = now+self.timeout
            return True
        return False

    def acknowledged(self, token, accepted):
        if token == self.token and self.phase == "CANCELING":
            self.cancel_ack = bool(accepted)
            if not accepted:
                self.fault = "CANCEL_REJECTED"
                self.phase = "FAILED"

    def result(self, token, status):
        if token != self.token or self.phase not in ("SENDING", "ACTIVE", "CANCELING"):
            return False
        interrupted = self.phase == "CANCELING"
        self.outcome = "INTERRUPTED" if interrupted else status
        self.phase = "IDLE"
        self.deadline = None
        if not interrupted and status != "SUCCEEDED":
            self.failures += 1
            if self.failures >= self.max_failures:
                self.phase, self.fault = "FAILED", "RETRY_EXHAUSTED"
        return True

    def check_timeout(self, now):
        if self.deadline is not None and now > self.deadline:
            self.fault = "ACTION_"+self.phase+"_TIMEOUT"
            self.phase = "FAILED"
        return self.fault


class HeaderFeedback:
    def __init__(self, tolerance=0.02, dwell=0.3, timeout=0.5):
        self.tolerance, self.dwell, self.timeout = tolerance, dwell, timeout
        self.target = None
        self.since = None

    def ready(self, target, position, stamp, now):
        if target != self.target:
            self.target, self.since = target, None
        if (not all(math.isfinite(v) for v in (position, stamp, now)) or
                not 0 <= now-stamp <= self.timeout or abs(position-target) > self.tolerance):
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now-self.since >= self.dwell
