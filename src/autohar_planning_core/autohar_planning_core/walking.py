"""Shared causal walking loop: the same code runs on the vehicle, in the kinematic simulations and in the
recorded-data shadow simulation.

plan_step()    map deltas (LiDAR height consistency), periodic map regularization, executed-passage
               harvest history, local planner or whole-field mission -> plan (path with speed profile)
control_step() dual-track pursuit on the latest plan; a plan older than its lease is still tracked while
               the speed is brought down to a stop (no jump to zero, no command gap)
step()         both, for offline/kinematic loops that run planning and control in one thread
No ROS, hardware I/O or assumed harvest feedback.
"""
import math
import time
import numpy as np
from . import planning_core as pc
from . import map_regularize as mr
from .harvest_grid import HarvestGrid
from .field_grid import FieldGrid


def executable_plan(plan):
    """Admit a controller target only while its active segment contains a trackable path."""
    if not plan or plan.get('stop'):
        return False
    pieces = plan.get('path') or ()
    active = (plan.get('maneuver') or {}).get('seg', 0)
    return (isinstance(active, (int, np.integer)) and 0 <= active < len(pieces)
            and all(len(piece.get('xy', ())) >= 2 for piece in pieces[active:]))


class CommandCore:
    """Control half of the loop: dual-track pursuit on the latest plan with a plan lease. Runs wherever the
    command timer runs (the vehicle runtime keeps it in the ROS process while planning has its own process)."""
    def __init__(self, config, vehicle):
        self.config = config
        self.geom = pc.Geometry(vehicle)
        self.controller = pc.TrackController(config, self.geom)
        self.plan = dict(path=None, maneuver=None, stop=True)
        self.plan_lease_s = float(config.get('timing', {}).get('plan_lease_s', .6))

    def reset_motion(self):
        self.controller = pc.TrackController(self.config, self.geom)

    def control_step(self, t, pose, actual_v=0., plan=None, plan_age=0., pose_ok=True):
        plan = self.plan if plan is None else plan
        stale = plan_age > self.plan_lease_s
        if pose is None or not pose_ok or not executable_plan(plan):
            self.reset_motion()
            command = self.controller.step(t, None, {}, 0.)
            command.update(v=0., w=0., v_left=0., v_right=0., lease='stopped')
            return command
        # past the lease: keep tracking the last path while slowing down at the controller's decel limit
        command = self.controller.step(t, pose, plan, actual_v, v_cap=0. if stale else None)
        command['lease'] = 'stale_slowdown' if stale else 'fresh'
        return command


class WalkingCore(CommandCore):
    def __init__(self, config, vehicle, bounds=None, mission='first_corner'):
        super().__init__(config, vehicle)
        self.grid = FieldGrid() if bounds is None else HarvestGrid(bounds)
        self.grid.geometry_id = vehicle.get('input_sha256', '')
        P = config['planning']
        self.grid.height_cfg = P.get('height_consistency', pc.HEIGHT_CONSISTENCY)
        self.reg_cfg = P.get('map_regularization', {})
        self.grid.use_reg = bool(self.reg_cfg.get('enabled'))
        self.tall_m = P.get('map', {}).get('cleared_tall_blocked_m', 1.4)
        visual = P.get('map', {}).get('visual_harvested', 'label')
        if visual not in ('crop', 'label'):
            raise ValueError("planning.map.visual_harvested must be 'crop' or 'label'")
        self.grid.unswept_harvested_is_crop = visual == 'crop'
        self.last_reg = None
        self.reg_info = dict(ms=None, changed=None, occ=0, edges=0)
        self.planner = pc.Planner(config, self.geom)
        self.previous = None
        self.previous_time = None
        ground = np.asarray(self.geom.ground_rects)
        self.ground_reach = math.hypot(np.max(np.abs(ground[:,:2])), np.max(np.abs(ground[:,2:])))
        n = int(math.ceil(self.ground_reach/self.grid.cell))+1
        yy, xx = np.mgrid[-n:n+1,-n:n+1]
        self.ground_offsets = np.column_stack((xx.ravel(), yy.ravel()))
        from .field_mission import FieldMission
        self.outer_policy = FieldMission(config, self.geom, self.planner, whole_field=(mission == 'whole_field'))
        self.field = self.outer_policy if mission == 'whole_field' else None
        self.plan_t = None

    # ------------------------------------------------------------ map
    def apply_delta(self, rows, avail_s, ground_z=None):
        return self.grid.apply_delta(rows, avail_s, ground_z, self.tall_m)

    def regularize(self, t, pose):
        """Window regularization around the vehicle at the configured period (raw observations untouched)."""
        R = self.reg_cfg
        self.reg_info['ms'] = None
        if not self.grid.use_reg or pose is None or (self.last_reg is not None and t - self.last_reg < R.get('period_s', 1.)):
            return None
        r0 = time.perf_counter()
        st = mr.regularize_window(self.grid, pose[0], pose[1], t, R.get('window_half_m', 48.), R.get('commit_half_m', 40.),
                                  R.get('params'))
        self.last_reg = t
        if st is not None:
            self.reg_info = dict(ms=(time.perf_counter() - r0) * 1e3, changed=st['committed_changed'],
                                 occ=st['changed'].get('occupancy', 0), edges=len(st['edges']))
        return st

    def record_motion(self, t, pose, actual_v=0.):
        """Record forward passage. A reverse passage can confirm existing open ground only."""
        if pose is None:
            self.previous = self.previous_time = None
            return
        if self.previous is not None and self.previous_time is not None:
            distance = math.hypot(pose[0] - self.previous[0], pose[1] - self.previous[1])
            dt = t - self.previous_time
            angle = abs(pc.wrap(pose[2] - self.previous[2]))
            if 0 < dt <= .5 and .005 < distance < min(1., 2.5 * dt + .1) and angle < .35:
                forward = ((pose[0]-self.previous[0])*math.cos(pose[2]) +
                           (pose[1]-self.previous[1])*math.sin(pose[2])) > 0 and actual_v >= -.015
                # Bound the spacing at the blade as well as at the vehicle centre on a curve.
                reach = math.hypot(self.geom.cutter_x, max(abs(self.geom.left_end), abs(self.geom.right_end)))
                steps = max(1, math.ceil((distance + reach*angle) / .08))
                for a in np.linspace(0, 1, steps + 1):
                    q = (self.previous[0] + a * (pose[0] - self.previous[0]),
                         self.previous[1] + a * (pose[1] - self.previous[1]),
                         self.previous[2] + a * pc.wrap(pose[2] - self.previous[2]))
                    # Use the same cell/rectangle convention for measured forward passage and reverse checks.
                    # This avoids holes at body corners caused by the old 10 cm point lattice.
                    keys = self.ground_offsets + np.floor(np.asarray(q[:2])/self.grid.cell)
                    centres = (keys+.5)*self.grid.cell
                    covered = pc.rectangle_cells(centres,np.asarray([q]),self.geom.ground_rects,self.grid.cell/2)[0]
                    blade = pc.to_world(q, self.geom.cut_line)
                    if forward:
                        self.grid.harvest(centres[covered], t)
                        self.grid.harvest(blade, t, cutter=True)
                    else:
                        pts = np.vstack((centres[covered], blade))
                        ix, iy, ok = self.grid.index(pts[:,0], pts[:,1])
                        self.grid.harvest(pts[ok][self.grid.confirmed_reverse_ground(iy[ok], ix[ok])], t, forward=False)
        self.previous, self.previous_time = tuple(pose), t
        # heights are field-relative only while the vehicle stands in the field (not on a raised road)
        ix, iy, ok = self.grid.index(np.array([pose[0]]), np.array([pose[1]]))
        self.grid.ground_is_road = bool(ok[0] and self.grid.cls[iy[0], ix[0]] == pc.ROAD)

    # ------------------------------------------------------------ planning / control
    def plan_step(self, t, pose, actual_v=0., pose_ok=True, map_ok=True, mission_active=True,
                  pose_reason='localization unavailable', map_reason='semantic map unavailable', sample_time=None):
        self.outer_policy.sample_time = t if sample_time is None else sample_time
        if pose_ok and pose is not None and isinstance(self.grid,FieldGrid):
            self.grid.follow(pose)
        self.grid.remember_crop()
        surveyed = getattr(self.grid, 'requires_active_harvest', False)
        motion_pose = pose if pose_ok and (mission_active or not surveyed) else None
        self.record_motion(self.outer_policy.sample_time if surveyed else t, motion_pose, actual_v)
        self.regularize(t, pose if pose_ok else None)
        self.plan = self.outer_policy.step(t, self.grid, pose, actual_v, pose_ok, map_ok,
                                           mission_active=mission_active, pose_reason=pose_reason, map_reason=map_reason)
        self.plan_t = t
        return self.plan

    def step(self, t, pose, actual_v=0., pose_ok=True, map_ok=True, mission_active=True):
        """Planning and control in one call (offline loops); pose is measured C = (x, y, yaw)."""
        plan = self.plan_step(t, pose, actual_v, pose_ok, map_ok, mission_active)
        return self.control_step(t, pose, actual_v, plan, 0., pose_ok and map_ok), plan
