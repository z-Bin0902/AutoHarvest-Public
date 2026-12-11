"""Persistent mission state shared by a py_trees leaf and a ROS action adapter."""
from dataclasses import dataclass
import math
from .execution import ActionSession, HeaderFeedback, Progress
from .vehicle import Vehicle


@dataclass(frozen=True)
class Observation:
    now: float
    pose: tuple
    pose_received: float
    header: float
    header_received: float
    stopped: bool
    feedback_healthy: bool = True
    pause: bool = False
    estop: bool = False


class Mission:
    def __init__(self, segments, window=12.0, refresh=6.0):
        if not segments: raise ValueError("EMPTY_MISSION")
        self.segments = segments
        self.index = 0
        self.progress = Progress(segments[0]['poses'])
        self.action = ActionSession()
        self.header_feedback = HeaderFeedback()
        self.window, self.refresh = window, refresh
        self.phase = 'PREPARE'
        self.header_target = Vehicle().header_up
        self.header_started = None
        self.last_tick = None
        self.sent_s = 0.0
        self.window_end = 0.0
        self.last_progress_time = None
        self.fault = None
        self.output = {}

    def fail(self, reason):
        if not self.fault: self.fault = reason

    def _header_phase(self, now, target, phase):
        self.header_target = target
        self.header_started = now
        self.header_feedback = HeaderFeedback()
        self.phase = phase

    def tick(self, obs):
        now = obs.now
        dt = .2 if self.last_tick is None else now-self.last_tick
        self.last_tick = now
        out = dict(state=self.phase, segment=self.index, progress_m=self.progress.s,
                   header=self.header_target, enabled=False, send=None, cancel=False, fault=self.fault)
        self.output = out
        if obs.estop: self.fail('ESTOP_REQUIRES_NEW_MISSION')
        if self.action.check_timeout(now): self.fail(self.action.fault)
        if not obs.feedback_healthy: self.fail('EXECUTION_FEEDBACK_LOST')
        if not 0 <= now-obs.pose_received <= .5: self.fail('LOCALIZATION_STALE')
        if self.fault or obs.pause:
            out['cancel'] = self.action.cancel(now,self.fault or 'pause')
            out['state'] = 'FAILED' if self.fault else 'PAUSED'
            out['fault'] = self.fault
            # Preserve index and progress; re-confirm header and stop on resume.
            self.header_feedback = HeaderFeedback()
            self.header_started = None
            self.last_progress_time = now
            return out
        if self.phase == 'DONE':
            out['state'] = 'DONE'
            return out
        if self.action.phase == 'CANCELING':
            out['state'] = 'CANCELING'
            return out
        if self.action.outcome == 'INTERRUPTED':
            if not obs.stopped:
                out['state'] = 'WAIT_STOP'
                return out
            self.action.outcome = None
            self.header_feedback = HeaderFeedback()
            self.header_started = now
        ready = self.header_feedback.ready(self.header_target,obs.header,obs.header_received,now)
        if self.header_started is None: self.header_started = now
        if not ready:
            if now-self.header_started > 8:
                self.fail('HEADER_NOT_REACHED')
                out['cancel'] = self.action.cancel(now,self.fault)
                out.update(state='FAILED',fault=self.fault)
            elif self.action.phase in ('ACTIVE','SENDING'):
                out['cancel'] = self.action.cancel(now,'header_feedback')
                out['state'] = 'HEADER_HOLD'
            else: out['state'] = 'HEADER_WAIT'
            return out
        if self.phase == 'PREPARE':
            if not obs.stopped: return out
            self._header_phase(now,0.0 if self.segments[0]['kind']=='swath' else .524,'WORK')
            out.update(header=self.header_target,state='HEADER_WAIT')
            return out
        if self.phase == 'FINISH':
            if obs.stopped:
                self.phase = 'DONE';out['state'] = 'DONE'
            return out
        if self.action.phase == 'SENDING':
            out['state'] = 'WAIT_ACCEPT'
            return out
        try:
            previous = self.progress.s
            self.progress.update(obs.pose, dt)
        except ValueError as exc:
            self.fail(str(exc));out['cancel'] = self.action.cancel(now,self.fault)
            out.update(state='FAILED',fault=self.fault)
            return out
        if self.last_progress_time is None or self.progress.s-previous > .02:
            self.last_progress_time = now
        out['progress_m'] = self.progress.s
        if self.action.outcome == 'SUCCEEDED':
            if abs(self.progress.s-self.window_end) > .3:
                self.fail('ACTION_SUCCESS_WITHOUT_ENDPOINT')
                out.update(state='FAILED',fault=self.fault)
                return out
            if not obs.stopped:
                out['state'] = 'WAIT_STOP'
                return out
            self.action.outcome = None
            if self.window_end >= self.progress.arc[-1]-.01:
                if not self.progress.at_end(obs.pose):
                    self.fail('SEGMENT_ENDPOINT_POSE');out.update(state='FAILED',fault=self.fault);return out
                self.index += 1
                self.action.failures = 0
                if self.index == len(self.segments):
                    self._header_phase(now,.524,'FINISH')
                else:
                    seg = self.segments[self.index]
                    self.progress = Progress(seg['poses'])
                    self._header_phase(now,0.0 if seg['kind']=='swath' else .524,'WORK')
                self.last_progress_time = now
                out.update(header=self.header_target,state=self.phase,segment=self.index)
                return out
        if self.action.phase == 'ACTIVE':
            if now-self.last_progress_time > 20:
                self.fail('NO_PROGRESS');out['cancel'] = self.action.cancel(now,self.fault)
                out.update(state='FAILED',fault=self.fault)
            elif self.progress.s-self.sent_s >= self.refresh and self.window_end < self.progress.arc[-1]-.01:
                out['cancel'] = self.action.cancel(now,'refresh')
                out['state'] = 'CANCELING'
            else: out.update(enabled=True,state='DRIVING')
            return out
        if self.action.phase == 'IDLE' and obs.stopped:
            token = self.action.begin(now)
            self.sent_s = self.progress.s
            self.window_end = min(self.progress.arc[-1],self.sent_s+self.window)
            self.last_progress_time = now
            out['send'] = (token,self.progress.window(self.window))
            out['state'] = 'WAIT_ACCEPT'
        return out


def create_tree(mission, observation):
    """Import py_trees only for live BT/mock BT execution, never geometry tests."""
    import py_trees

    class Guard(py_trees.behaviour.Behaviour):
        def __init__(self,name,attribute):
            super().__init__(name);self.attribute=attribute
        def update(self):
            obs=observation()
            if getattr(obs,self.attribute):
                mission.tick(obs)
                return py_trees.common.Status.RUNNING
            return py_trees.common.Status.SUCCESS

    class Execute(py_trees.behaviour.Behaviour):
        def __init__(self):super().__init__('PersistentCoverageSession')
        def update(self):
            result=mission.tick(observation())
            self.feedback_message=f"{result['state']} segment={result['segment']} s={result['progress_m']:.2f}"
            if result['state']=='DONE':return py_trees.common.Status.SUCCESS
            if result['state']=='FAILED':return py_trees.common.Status.FAILURE
            return py_trees.common.Status.RUNNING
        def terminate(self,new_status):
            if new_status==py_trees.common.Status.INVALID:
                mission.output['enabled']=False
                if mission.action.cancel(observation().now,'tree_invalidated'):
                    mission.output['cancel']=True

    root=py_trees.composites.Sequence(name='GuardedCoverage',memory=False)
    root.add_children([Guard('EStop','estop'),Guard('Pause','pause'),Execute()])
    return py_trees.trees.BehaviourTree(root)
