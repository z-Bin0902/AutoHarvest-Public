"""Online field task tree. All motion uses observed terrain and measured coverage.

A stored surveyed outline identifies the field; only live observations and executed passage
supply terrain and harvest history. Without an outline, trace the field at the vehicle's entry.
"""
import math
import json
import time
from collections import deque
from functools import cached_property
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
import py_trees
from . import planning_core as pc
from .outer_corner import Corner, contour_vertices, field_corners
from .field_outline import NEIGHBOURS, rasterize, select_at, solid

LANE_RUN_OUT_M = .4     # a lane runs the cutter this far past the crop at either end
LANE_END_STEP, LANE_END_MAX = math.radians(5.), math.radians(60.)   # lane_end_angle resolution and range
OWN_PASS_CHECK_S = 5.   # own_pass: how often the executed passage is checked for a closed pass around the field


class Stage(py_trees.behaviour.Behaviour):
    def __init__(self, owner, name, action):
        super().__init__(name=name)
        self.owner, self.action = owner, action

    def update(self):
        if self.owner.selected_stage != self.name:
            return py_trees.common.Status.FAILURE
        self.action()
        # This planning update is ready. The field stage may span many updates.
        return py_trees.common.Status.SUCCESS


class ExecuteWalkingPlan(py_trees.behaviour.Behaviour):
    """Hand the checked goal to the independent controller on every planning tick."""
    def __init__(self, mission):
        super().__init__(name='ExecuteWalkingPlan')
        self.mission = mission

    def update(self):
        mission = self.mission
        if mission.whole_field and mission.selected_stage is not None:
            mission.review_field_progress()
        mission.walking_plan = mission.checked_walking_plan()
        if mission.phase == 'BLOCKED':
            return py_trees.common.Status.FAILURE
        if mission.phase == 'COMPLETE':
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class FieldMission:
    phases = ('ACQUIRE', 'PREPARE', 'HEADLAND_LAPS', 'PERIMETER', 'COVERAGE', 'CLEANUP', 'AUDIT')

    def __init__(self, config, geom, local, whole_field=True):
        self.cfg, self.geom, self.local = config, geom, local
        self.options = config.get('field_mission', {})
        self.phase, self.reason = 'ACQUIRE', 'waiting_for_observed_crop_boundary'
        self.queue, self.deferred = deque(), []
        self.active = None
        self.choosing = None          # next-task connections being tried over several ticks (choose)
        self.components = []
        self.domain = None
        self.heading = None
        self.last_scan = -1e9
        self.started = None
        self.last_progress = 0.
        self.last_remaining = None
        self.known_count = self.harvest_count = 0
        self.closed = self.fully_closed = False
        self.whole_field = whole_field
        self.field_id, self.outline, self.entry, self.seed = '', None, None, None
        self.target_point = None
        self.target_pending = False
        self.map_source = 'checking'
        self.boundary_swept = 0.
        self.boundary_accounted = False
        self.field_ambiguous = False
        self.outline_cache = None
        self.completed_tasks = 0
        self.preparation = 'not_evaluated'
        self.cleanup_round = 0
        self.history = []
        self.corners, self.outer_queue = [], deque()
        self.corner = None
        self.observing = None         # bounded advance along the current pass while the next edge is not observed
        # the same corner seen again (another scan, a local row end) within this distance and with both edge
        # directions alike is one obligation; reduced field corners move by more than a cell between scans
        self.match_m = self.options.get('outer_corner_match_m', 3.)
        self.corner_fail_streak = 0
        self.trail = deque(maxlen=200)
        self.forward_poses = deque(maxlen=4500)
        self.forward_times = deque(maxlen=4500)
        self.last_forward_sample = None
        self.gave_up = []             # places given up after repeated reverse-outs (unreachable residual crop)
        self.laps_left = []           # places a headland lap left after no_progress_s without a path
        self.progress_xy = None       # where the last progress was counted (travel beyond progress_move_m counts too)
        if self.whole_field:
            self.local.candidate_admission = self.candidate_rejection
            self.local.target_crop_mask = self.target_crop_mask
        self.local.corner_handler = self.local_corner
        self.local.reverse_handler = self.corner_reverse
        self.corner_tries = None      # edge-follow policy: reverse-outs already spent at the current corner
        self.stop_since = None
        self.last_pose = None
        self.report = {}

    @cached_property
    def tree(self):
        """The preview plant uses only geometry and a grid; only a planning client needs a tree."""
        if self.whole_field:
            stages = [Stage(self, 'ACQUIRE', self.acquire),
                      Stage(self, 'PREPARE', self.prepare),
                      Stage(self, 'HEADLAND_LAPS', self.headland_laps),
                      Stage(self, 'PERIMETER', self.execute_tasks),
                      Stage(self, 'COVERAGE', self.execute_tasks),
                      Stage(self, 'CLEANUP', self.execute_tasks),
                      Stage(self, 'AUDIT', self.audit)]
        else:
            stages = [Stage(self, 'FIRST_CORNER', self.plan_first_corner)]
        stages.append(py_trees.behaviours.Success(name='HoldPosition'))
        select = py_trees.composites.Selector(name='SelectWork', memory=False, children=stages)
        root = py_trees.composites.Sequence(
            name='WholeFieldMission' if self.whole_field else 'FirstCornerMission', memory=False,
            children=[select, ExecuteWalkingPlan(self)])
        return py_trees.trees.BehaviourTree(root)

    @property
    def edge_follow(self):
        # Perimeter by edge following: corners are turned where reachable, otherwise after backing up along the
        # driven track; no per-corner cut count. Corner tips left uncut stay as remaining crop for coverage.
        return self.options.get('corner_failure', 'three_cuts') == 'edge_follow'

    @property
    def continue_reachable(self):
        return self.options.get('corner_failure', 'three_cuts') in ('continue','three_cuts','edge_follow')

    @property
    def require_three_cuts(self):
        return self.options.get('corner_failure', 'three_cuts') == 'three_cuts'

    def outstanding_corner(self, corner):
        if self.require_three_cuts and corner.count < 3:
            return True
        return corner.stage != 'done' and not (self.continue_reachable and corner.stage == 'residual')

    def transition(self, phase, reason):
        self.phase, self.reason = phase, reason
        self.history.append(dict(t=self.t, phase=phase, reason=reason))
        self.last_progress = self.t

    def resume(self):
        self.started = None
        if self.corner is not None:
            c = self.corner
            if c.stage in ('approach','cut'):
                c.stage = 'approach'   # repeat the current uncredited pass from its start
            c.man, c.error, c.frame = None, '', None
            if self.phase == 'BLOCKED':
                self.phase = 'PERIMETER' if self.outer_queue or self.preparation == 'per_corner_three_cuts' else 'ACQUIRE'
                self.reason = 'retry_same_outer_corner'
            return
        if self.active:
            self.queue.appendleft(self.active['task'])
            self.active = None
        if self.phase == 'BLOCKED':
            self.corner_fail_streak = 0
            self.active = None
            self.queue.clear()
            self.deferred.clear()
            self.phase = 'ACQUIRE'
            self.reason = 'operator_requested_reassessment'
            self.started = None
            self.cleanup_round = self.idle_rounds = self.stalls = 0

    def step(self, t, grid, pose, actual_v, pose_ok, map_ok, *, mission_active=True,
             pose_reason='localization unavailable', map_reason='semantic map unavailable'):
        self.t, self.grid, self.pose, self.actual_v = t, grid, pose, actual_v
        self.pose_ok, self.map_ok = pose_ok, map_ok
        self.output = dict(path=None, maneuver=None, stop=True)
        # Only ExecuteWalkingPlan may replace this tick's stop with an executable goal.
        self.walking_plan = self.output.copy()
        self.selected_stage = None
        if mission_active:
            if self.whole_field:
                self.selected_stage = self.select_field_stage()
            else:
                self.pose_reason, self.map_reason = pose_reason, map_reason
                self.selected_stage = 'FIRST_CORNER'
        self.tree.tick()
        return self.walking_plan

    def plan_first_corner(self):
        self.output = self.local_step(self.t, self.grid, self.pose, self.actual_v, self.pose_ok,
                                      self.map_ok, self.pose_reason, self.map_reason)

    def select_field_stage(self):
        t, pose = self.t, self.pose
        if not self.pose_ok or not self.map_ok or pose is None:
            self.forward_poses.clear()
            self.forward_times.clear()
            self.last_forward_sample = None
            self.last_pose = None
            self.stop_since = None
            return None
        if self.started is None:
            self.started = self.last_progress = t
        self.track(pose)
        if self.heading is None:
            self.heading = pose[2]
        if t-self.last_scan >= 1. or self.domain is None:
            self.observe()
            self.last_scan = t
        self.require_closed_map()
        if self.target_pending:
            self.reason = 'waiting_for_observed_target_and_entry'
            return 'HoldPosition'
        return self.phase

    def review_field_progress(self):
        t, grid, pose = self.t, self.grid, self.pose
        # travel to a new place is progress too (a reverse-out then 50 s to another crop edge over harvested ground
        # was judged no progress in the recorded world v12); back and forth within progress_move_m is not
        p = np.asarray(pose[:2], float)
        if self.progress_xy is None or self.last_progress >= t:
            self.progress_xy = p.copy()
        elif np.linalg.norm(p-self.progress_xy) > self.options.get('progress_move_m', 8.):
            self.last_progress, self.progress_xy = t, p.copy()
        if self.phase not in ('BLOCKED', 'COMPLETE') and t-self.last_progress > self.options.get('no_progress_s', 45.):
            if (self.continue_reachable and not self.field_ambiguous and not self.output.get('path')
                    and self.phase in ('ACQUIRE','COVERAGE','CLEANUP')):
                # A missing connection can be replanned; a commanded vehicle that keeps
                # failing to track is still handled by the watchdog.
                self.reason = 'waiting_for_observed_route_to_remaining_work'
            elif self.phase == 'HEADLAND_LAPS' and not self.output.get('path') and (
                    not self.edge_follow or self.field_ambiguous or any(
                        np.linalg.norm(p-q) < self.options.get('unstick_avoid_m', 15.) for q in self.laps_left)):
                # No further lap reachable before the headland room suffices: the lanes take the room there is.
                self.transition('COVERAGE', 'headland_laps_without_progress')
                self.queue = deque(self.tasks())
            elif self.phase == 'HEADLAND_LAPS' and not self.output.get('path'):
                # The first place a lap is stuck at is left for a while, the laps go on at another uncut edge; stuck
                # again near a place left before, the lanes take the room. Handing over at the first one (field A,
                # wedged after a corner turn, every edge candidate in the keep-out band) ended the laps at 1570 s
                # instead of 2291 s, and the lanes then lacked the room: 55 % harvested instead of 89 %.
                O = self.options
                self.laps_left.append(p.copy())
                self.local.avoid = dict(xy=p.copy(), radius=O.get('unstick_avoid_m', 15.),
                                        until=t+O.get('unstick_avoid_s', 180.), seek_min=O.get('unstick_avoid_seek_m', 25.))
                self.local.maneuver = self.local.row_end = None
                self.last_progress, self.progress_xy = t, p.copy()
                self.reason = 'headland_lap_left_stuck_place'
                self.output = dict(path=None, maneuver=None, stop=True)
            elif self.edge_follow and self.phase in ('COVERAGE', 'CLEANUP'):
                # A task the vehicle does not move along (the run-time reverse guard holds it) is set aside like a
                # stalled one and the next task follows; waiting for the operator stopped field A's cleanup at 3817 s
                # (2026-11-09: the flow must not stop).
                if self.active is not None:
                    self.task_failed(self.active['task'], 'no_progress_task_deferred')
                    self.active = None
                self.local.maneuver = self.local.row_end = None
                self.last_progress, self.progress_xy = t, p.copy()
                self.output = dict(path=None, maneuver=None, stop=True)
            elif self.edge_follow and self.phase in ('ACQUIRE', 'HEADLAND_LAPS') and not self.field_ambiguous:
                # Edge-follow perimeter: back and forth here without harvesting. Leave this place (its crop stays
                # remaining work for coverage/cleanup) and continue at another uncut edge instead of a dead stop.
                O = self.options
                self.gave_up.append(p.copy())
                self.local.avoid = dict(xy=p.copy(), radius=O.get('unstick_avoid_m', 15.), until=float('inf'),
                                        seek_min=O.get('unstick_avoid_seek_m', 25.))
                self.local.maneuver = self.local.row_end = None
                self.last_progress, self.progress_xy = t, p.copy()
                self.reason = 'edge_follow_left_unreachable_place'
                self.output = dict(path=None, maneuver=None, stop=True)
            else:
                self.transition('BLOCKED', 'no_progress_requires_operator')
                self.output = dict(path=None, maneuver=None, stop=True)
        if self.target_point is not None and self.output.get('path') and not self.safe(self.output['path'], near=True):
            self.reason = 'target_field_corridor_rejected'
            self.output = dict(path=None, maneuver=None, stop=True)
        remaining = self.mission_crop & ~self.coverage.harvested
        self.report = dict(phase=self.phase, reason=self.reason, boundary_closed=self.fully_closed,
            observed_outer_ring_closed=self.closed,
            fully_closed=getattr(self, 'fully_closed', False), closed_fraction=round(getattr(self, 'closed_fraction', 0.), 3),
            main_open_ring=getattr(self, 'main_open_ring', None),
            field_map_source=self.map_source, field_id=self.field_id,
            target_enu=self.target_point.tolist() if self.target_point is not None else None,
            target_observation_pending=self.target_pending,
            perimeter_swept_fraction=(round(self.boundary_swept, 4) if self.map_source == 'surveyed_perimeter' or
                                      self.map_source == 'surveying' and self.closed else None),
            closed_work_m2=float(getattr(self, 'closed_work', 0)*grid.cell**2),
            crop_area_m2=float(self.mission_crop.sum()*grid.cell**2),
            assumed_crop_m2=float(getattr(self, 'assumed_crop', 0)*grid.cell**2),
            harvested_crop_m2=float((self.mission_crop & self.coverage.harvested).sum()*grid.cell**2),
            remaining_m2=float(remaining.sum()*grid.cell**2),
            unknown_inside_m2=float(self.unknown_inside*grid.cell**2),
            pending_tasks=len(self.queue)+len(self.outer_queue), outer_corners=[c.report() for c in self.corners], deferred_tasks=len(self.deferred),
            unstick_done=getattr(self, 'unstick_done', 0), unstick_declined=getattr(self, 'unstick_declined', 0),
            completed_tasks=self.completed_tasks, preparation=self.preparation,
            residual_corners=sum(c.stage=='residual' for c in self.corners),
            full_coverage=self.phase=='COMPLETE' and not remaining.any() and self.unknown_inside==0,
            components=len(self.components), field_ambiguous=self.field_ambiguous,
            corridor_rejection=getattr(self, 'last_corridor_rejection', None),
            candidate_rejections=getattr(self.local, 'candidate_rejections', {}),
            turning_room=self._room[1] if getattr(self, '_room', None) else None,
            deferred_targets=[np.asarray(task['end']).tolist() for task in self.deferred[:50]],
            complete=self.phase == 'COMPLETE', blocked=self.phase == 'BLOCKED',
            phases=list(dict.fromkeys(['ACQUIRE'] + [h['phase'] for h in self.history])),
            harvest_basis='executed_vehicle_footprint', scope='field_at_vehicle_or_observed_entry')
        self.last_pose = tuple(pose)

    def checked_walking_plan(self):
        plan = self.output
        if self.selected_stage is None or self.phase in ('BLOCKED', 'COMPLETE'):
            return dict(path=None, maneuver=None, stop=True)
        if not self.pose_ok or not self.map_ok or self.pose is None:
            return dict(plan, stop=True)
        settings = self.cfg['planning']
        if not pc.reverse_guard(self.grid, self.geom, self.pose, plan, settings['guard_distance_m'],
                                **pc.reverse_rules(self.cfg), deviation_m=settings.get('reverse_deviation_m')):
            if self.whole_field:
                self.reject_reverse_connection(plan)
            if self.corner is not None and self.corner.stage == 'retrace' and plan.get('strict_corner'):
                self.corner.stop('retrace_deviated_or_ground_not_confirmed')
            self.local._set(self.t, 'OBSTACLE_STOP', '倒车偏离原刀道或车身、履带、割台通行检查失败，停车')
            return dict(plan, stop=True, path=None, maneuver=None)
        if plan.get('path'):
            pc.speed_profile(plan['path'], self.cfg['control'])
        return plan

    @property
    def coverage(self):
        return getattr(self,'_overview',self.grid)

    def set_outline(self, vertices, entry, source, field_id=''):
        self.outline = np.asarray(vertices, dtype=float)
        self.entry = np.asarray(entry, dtype=float)
        self.map_source, self.field_id = source, field_id
        self.outline_cache = None
        self.last_scan = -1e9

    def observe(self):
        self.grid.remember_crop()
        self._overview = g = self.grid.overview(self.outline)
        known = g.cls <= pc.BLOCKED
        crop = g.crop_seen
        # planning.map.visual_harvested 'crop': ground the camera calls harvested and the vehicle has not cut counts as
        # crop too, on weaker evidence (it may be bare ground or a neighbour's stubble beyond the bank)
        assumed = g.crop_assumed & ~crop & (g.cls != pc.BLOCKED) & (g.cls != pc.ROAD)
        own = None
        if assumed.any():
            if self.map_source not in ('catalog', 'checkpoint', 'surveyed'):
                own = self.own_pass(g, crop | assumed)
            if own is not None:
                discarded = assumed & ~own[1]
                assumed &= own[1]
                if discarded.any():
                    # Cropping assumed rice must not create its own evidence of a closed field. A new rim
                    # through that discarded ground needs a real bank/road within the existing headland reach.
                    barriers = (g.cls == pc.BLOCKED) | (g.cls == pc.ROAD)
                    distance = ndimage.distance_transform_edt(~barriers)*g.cell if barriers.any() else np.inf
                    known &= ~(discarded & (distance > self.headland_depth()))
            crop = crop | assumed
        self.components = []
        previous_outline = self.outline
        self.domain = np.zeros(g.shape, bool)
        self.closed = self.field_ambiguous = self.target_pending = False
        self.main_open_ring = None
        cell = g.cell
        self.boundary_swept = 0. if self.outline is None else self.boundary_swept
        self.boundary_accounted = False
        if self.map_source in ('catalog', 'checkpoint', 'surveyed'):
            key = (tuple(g.k0), g.shape, cell)
            if self.outline_cache is None or self.outline_cache[0] != key:
                self.outline_cache = key, rasterize(self.outline, g)
            self.domain = self.outline_cache[1]
            self.closed = self.map_source == 'surveyed'
            sl = ndimage.find_objects(self.domain, max_label=1)[0]
            if sl is not None:
                if self.map_source != 'surveyed':
                    # Catalog/checkpoint outlines constrain the job; their entire outer rim must be observed.
                    # Unknown interior is explored after the semantic rim closes.
                    rim = ndimage.binary_dilation(self.domain, structure=NEIGHBOURS) & ~self.domain
                    clipped = any(a.start == 0 or a.stop == size for a, size in zip(sl, g.shape))
                    self.closed = bool(not clipped and rim.any() and (known[rim] | g.harvested[rim]).all())
                    self.boundary_swept = 0.
                self.components = [(sl, crop[sl] & self.domain[sl], self.domain[sl], self.closed)]
        else:
            # Eight-neighbour exterior: a diagonal or a long narrow gap is still a gap.
            labels, n = ndimage.label(crop, structure=NEIGHBOURS)
            areas = np.bincount(labels.ravel(), minlength=n+1)
            options = []
            for number, box in enumerate(ndimage.find_objects(labels), 1):
                if box is None or areas[number]*cell**2 < self.options.get('min_component_m2', 1.):
                    continue
                sy, sx = box
                sl = (slice(max(0, sy.start-1), min(g.shape[0], sy.stop+1)),
                      slice(max(0, sx.start-1), min(g.shape[1], sx.stop+1)))
                mask = labels[sl] == number
                region = ndimage.binary_fill_holes(mask, structure=NEIGHBOURS)
                ring = ndimage.binary_dilation(region, structure=NEIGHBOURS) & ~region
                clipped = sy.start==0 or sx.start==0 or sy.stop==g.shape[0] or sx.stop==g.shape[1]
                gap = int((ring & ~known[sl]).sum())
                options.append((sl, mask, region, None if clipped else gap/max(1, int(ring.sum()))))
            anchor = self.seed if self.seed is not None else getattr(self, 'pose', None)
            reach = 0. if self.seed is not None else self.options.get('field_entry_reach_m', 8.)
            passable = (g.cls == pc.ROAD) | (g.cls == pc.HARVESTED) | (g.harvested & (g.cls != pc.BLOCKED))
            idx, self.field_ambiguous = select_at(g, options, anchor, reach, passable)
            if self.target_point is not None:
                # A geographic goal identifies a field only with observed crop at that point.
                # Vehicle entry and the subsequent footprint checks remain independent.
                tx, ty = np.floor(self.target_point / cell).astype(int) - g.k0
                idx = None
                if (0 <= ty < g.shape[0] and 0 <= tx < g.shape[1] and g.crop_seen[ty, tx]
                        and g.cls[ty, tx] not in (pc.ROAD, pc.BLOCKED)):
                    for k, (box, observed, _, _) in enumerate(options):
                        sy, sx = box
                        if (sy.start <= ty < sy.stop and sx.start <= tx < sx.stop
                                and observed[ty-sy.start, tx-sx.start]):
                            selected, _ = select_at(g, [options[k]], anchor, reach, passable)
                            if selected is not None:
                                idx = k
                            break
                self.target_pending = idx is None
                self.field_ambiguous = False
            elif own is not None:
                inside = [i for i, option in enumerate(options) if (option[1] & own[0][option[0]]).any()]
                if idx not in inside:
                    idx = inside[0] if len(inside) == 1 else None
                self.field_ambiguous = idx is None and len(inside) > 1
            elif self.field_ambiguous and assumed.any():
                # ground that is crop only by assumption (stubble beside the entrance road) does not compete with a
                # field in which the camera saw rice
                seen = [k for k, option in enumerate(options) if (option[1] & g.crop_seen[option[0]]).any()]
                idx, self.field_ambiguous = select_at(g, [options[k] for k in seen], anchor, reach, passable)
                idx = None if idx is None else seen[idx]
            if idx is not None:
                sl, mask, region, gap = options[idx]
                self.domain[sl] = region
                self.main_open_ring = gap
                self.closed = gap == 0.
                self.components = [(sl, mask, region, self.closed)]
                if self.seed is None:
                    yy, xx = np.nonzero(mask)
                    xy = (np.column_stack((xx+sl[1].start, yy+sl[0].start))+g.k0+.5)*cell
                    self.seed = xy[np.argmin(np.sum((xy-np.asarray(anchor[:2]))**2, axis=1))]
                    self.entry = np.array(anchor[:2], dtype=float)
                if self.closed:
                    rim = region & ~ndimage.binary_erosion(region, structure=NEIGHBOURS)
                    # Clearance leaves a strip beside a hard bank. Measure the entire rim against actual passage.
                    reach_m = self.geom.half_width + cell
                    pad = int(math.ceil(reach_m/cell))+1
                    y0, x0 = max(0,sl[0].start-pad), max(0,sl[1].start-pad)
                    cut = g.harvested[y0:sl[0].stop+pad, x0:sl[1].stop+pad]
                    yy, xx = np.nonzero(rim)
                    self.boundary_swept = 0.
                    if cut.any():
                        distance = ndimage.distance_transform_edt(~cut)
                        rim_distance = distance[yy+sl[0].start-y0, xx+sl[1].start-x0]*cell
                        near = rim_distance <= reach_m
                        self.boundary_swept = float(near.mean())
                        accounted = near.copy()
                        if self.continue_reachable and not near.all():
                            rim_xy = (np.column_stack((xx+sl[1].start, yy+sl[0].start))+g.k0+.5)*cell
                            for corner in self.corners:
                                if corner.exit_flown:
                                    # Only an executed exit can account for its local, observed unswept tip.
                                    radius = self.geom.header_front + self.geom.half_width + corner.radius
                                    accounted |= np.linalg.norm(rim_xy-corner.xy, axis=1) <= radius
                        self.boundary_accounted = bool(accounted.all())
                        if self.continue_reachable and not self.boundary_accounted:
                            # A closed, executed outer pass can leave standing rice within the headland.
                            # A cut across the field or a pass with a gap cannot certify this enclosure.
                            depth = self.headland_depth()
                            if np.all(rim_distance[~accounted] <= depth):
                                interior = ndimage.distance_transform_edt(region)*cell > depth
                                if interior.any():
                                    enclosed = ndimage.binary_fill_holes(g.harvested[sl], structure=NEIGHBOURS)
                                    self.boundary_accounted = bool(enclosed[interior].all())
                    if self.boundary_accounted:
                        try:
                            # assumed crop cut back to the own pass leaves a ragged rim: trace its solid form
                            ring = contour_vertices(solid(region), g.k0+[sl[1].start, sl[0].start], cell)
                        except ValueError:
                            self.closed = False
                            self.components = [(sl, mask, region, False)]
                        else:
                            self.map_source = 'surveyed_perimeter'
                            self.outline = ring
            if previous_outline is not None and (not self.closed or not self.boundary_accounted):
                self.outline, self.field_id, self.map_source = None, '', 'surveying'
            if self.map_source == 'checking':
                self.map_source = 'surveying'
        self.mission_crop = crop & self.domain & (g.cls != pc.BLOCKED)
        self.assumed_crop = int((assumed & self.domain).sum())
        self.interior = self.domain & ~known & ~g.harvested
        self.unknown_inside = int(self.interior.sum())
        self.fully_closed = bool(self.closed and self.outline is not None and self.domain.any()
                                 and (self.map_source in ('catalog', 'checkpoint', 'surveyed')
                                      or self.boundary_accounted))
        self.require_closed_map()
        self.closed_fraction = 1.-self.main_open_ring if self.main_open_ring is not None else float(self.fully_closed)
        self.closed_work = int(((self.mission_crop | self.interior) & ~g.harvested).sum()) if self.closed else 0
        known_count = int(known.sum())
        harvest_count = int((crop & self.coverage.harvested).sum())
        if known_count > self.known_count or harvest_count > self.harvest_count:
            self.last_progress = self.t
        self.known_count,self.harvest_count = known_count,harvest_count
        count = int((crop & ~self.coverage.harvested).sum())
        if self.last_remaining is None or count < self.last_remaining:
            self.last_progress = self.t
        self.last_remaining = count

    def own_pass(self, g, crop):
        """The vehicle's own closed pass: (the ground it encloses together with the pass, where assumed crop counts
        as this field), or None until the executed passage encloses ground deeper than a headland. A pocket left by
        a corner turn is not a pass around the field.
        Crop that is only assumed (a camera 'harvested' label on uncut ground) can run on past the bank, through the
        entrance or into a neighbour's stubble. That side is never seen to its end, so the ring around it never
        closes. A piece of crop outside the pass that runs on farther than a pass can account for (a headland depth)
        therefore counts only as far as the pass accounts for it directly, half a cut width and a cell. Pieces that
        stay within that depth (the strip at the bank, corner tips) count whole. Rice the camera did see stays in
        either way, and the pass still has to account for it. Laps inside the pass leave it as it is: it is worked
        out again only after the vehicle has driven outside it, and looked for every OWN_PASS_CHECK_S before."""
        key = (tuple(g.k0), g.shape)
        cache = getattr(self, '_own_pass', None)
        if cache is not None and cache[0] == key:
            if cache[1] is not None and not (g.harvested & ~cache[1][0]).any():
                return cache[1]
            if cache[1] is None and self.t - cache[2] < OWN_PASS_CHECK_S:
                return None
        filled = ndimage.binary_fill_holes(g.harvested, structure=NEIGHBOURS)
        inside = filled & ~g.harvested
        depth, found = self.headland_depth(), None
        if inside.any() and ndimage.distance_transform_edt(~g.harvested)[inside].max()*g.cell > depth:
            away = ndimage.distance_transform_edt(~filled)*g.cell
            pieces, n = ndimage.label(crop & ~filled, structure=NEIGHBOURS)
            stays = np.zeros(n+1, bool)
            if n:
                stays[1:] = ndimage.maximum(away, pieces, np.arange(1, n+1)) <= depth
            found = filled, filled | (away <= self.geom.half_width + g.cell) | stays[pieces]
        self._own_pass = key, found, self.t
        return found

    def require_closed_map(self):
        if self.fully_closed:
            return True
        if self.phase not in ('ACQUIRE', 'BLOCKED', 'COMPLETE'):
            # No interior connection, pending search or stop timer survives losing global closure.
            self.active = self.choosing = None
            self.queue.clear()
            self.deferred.clear()
            self.local.maneuver = self.local.row_end = self.local.search_job = None
            self.stop_since = None
            self.transition('ACQUIRE', 'recheck_current_field_boundary')
        return False

    def acquire(self):
        if self.corner is not None:
            self.output = self.drive_corner()
            return
        if self.field_ambiguous:
            self.reason = 'ambiguous_field_at_entry'
            return
        if self.fully_closed and \
                self.t - getattr(self, 'prepare_retry_t', -1e9) > self.options.get('prepare_retry_s', 20.):
            self.transition('PREPARE', 'current_field_boundary_confirmed')
            return
        self.follow_edges()

    def target_crop_mask(self, x, y):
        """Limit alternative crop-edge goals to the identified field on the current grid."""
        if self.domain is None or not self.components:
            return np.zeros(np.shape(x), dtype=bool)
        overview = self.coverage
        ix = np.floor(x / overview.cell).astype(int) - overview.k0[0]
        iy = np.floor(y / overview.cell).astype(int) - overview.k0[1]
        h, w = self.domain.shape
        valid = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
        return valid & self.domain[np.clip(iy, 0, h-1), np.clip(ix, 0, w-1)]

    def candidate_rejection(self, path):
        if self.safe(path, near=True):
            return None
        return self.last_corridor_rejection

    def follow_edges(self):
        """The local planner along the observed crop edges (outer pass, headland laps). Where the crop still reaches
        the bank (headland under half a cut width: the outer pass of a field whose boundary came from the catalog or a
        checkpoint), the observed bank is followed as while surveying."""
        room = self.turning_room() if self.phase == 'HEADLAND_LAPS' else {}
        self.local.survey_boundary = not self.fully_closed or self.map_source == 'surveying' or (
            room.get('room_m') is not None and room['room_m'] < self.geom.half_width)
        if not self.fully_closed:
            self.reason = 'finish_measured_outer_pass' if self.closed else 'surveying_outer_boundary'
        plan = self.local.step(self.t, self.grid, self.pose, True, '', True, '')
        if plan.get('edge'):
            self.heading = plan['edge']['heading'] if self.heading is None else self.heading
        if self.corner is not None or plan.get('strict_corner'):
            self.output = plan
            return
        if plan.get('path') and self.safe(plan['path'], near=True):
            self.output = self.unstick(self.t, plan)
            return
        rerouted = self.reroute(plan)
        if rerouted is not None:
            self.output = self.unstick(self.t, rerouted)
            return
        self.reason = 'exploration_waits_for_observed_feasible_corridor'
        self.output = self.unstick(self.t, dict(plan, path=None, maneuver=None, stop=True))

    def reroute(self, plan):
        """A local manoeuvre to another crop edge that the mission rejects (its body passes unknown cells, which the
        local planner tolerates up to unknown_body_reject): the same entry over a route on observed ground."""
        man, path = plan.get('maneuver'), plan.get('path')
        if not man or not path or not path[-1]['kind'].endswith('_FOLLOW') or man.get('word') == 'ROUTE':
            return None
        follow = path[-1]
        entry = (float(follow['xy'][0][0]), float(follow['xy'][0][1]), float(follow['yaw'][0]))
        hops = self.route_path(self.pose, entry)
        if hops is None:
            return None
        hops[-1]['stop_at_end'] = False
        new = hops+[follow]
        if not self.safe(new, near=True):
            return None
        self.local.maneuver = dict(man, path=new, seg=0, word='ROUTE', created=self.t, checked=self.t)
        self.reason = 'exploration_rerouted_over_observed_ground'
        return dict(plan, path=new, maneuver=self.local.maneuver)

    def uv(self, mask, heading):
        y, x = np.where(mask)
        world = np.column_stack(((x+self.coverage.k0[0]+.5)*self.grid.cell,
                                 (y+self.coverage.k0[1]+.5)*self.grid.cell))
        c, s = math.cos(heading), math.sin(heading)
        return world @ np.array([[c, -s], [s, c]])

    def lane(self, lo, hi, v, heading, kind):
        direction = np.array([math.cos(heading), math.sin(heading)])
        normal = np.array([-direction[1], direction[0]])
        # Crop longitudinal coordinates refer to cutter, path coordinates to C.
        a = (lo-self.geom.cutter_x-LANE_RUN_OUT_M)*direction + (v-self.geom.cutter_y)*normal
        b = (hi-self.geom.cutter_x+LANE_RUN_OUT_M)*direction + (v-self.geom.cutter_y)*normal
        return dict(start=np.r_[a, heading], end=np.r_[b, heading], kind=kind)

    def strip_tasks(self, uv, heading, kind, headland=0., lateral_bounds=None):
        """Parallel lanes over cells uv (along, across heading), alternating direction; each task keeps its lane
        parameters so it can be driven either way (choose). headland > 0 leaves the first headland m at both ends of
        every crop run out of the lanes and returns those cells (mask over uv rows)."""
        width = 2*self.geom.half_width
        stride = width-self.cfg['planning']['overlap_m']
        cell = self.grid.cell
        tasks, head = [], np.zeros(len(uv), bool)
        lo, hi = (uv[:,1].min(), uv[:,1].max()) if lateral_bounds is None else lateral_bounds
        centers = list(np.arange(lo+width/2-.15,hi,stride)) or [(lo+hi)/2]
        if centers[-1]+width/2<hi+.1:
            centers.append(hi-width/2+.15)
        for index, v in enumerate(centers):
            sel = np.flatnonzero(abs(uv[:, 1]-v) <= width/2-.05)
            if not len(sel):
                continue
            cu = np.floor(uv[sel, 0]/cell).astype(int)
            u = np.unique(cu)
            for run in np.split(u, np.where(np.diff(u)>1)[0]+1):
                if not len(run):
                    continue
                a, b = (run[0]+.5)*cell, (run[-1]+.5)*cell
                if headland > 0:
                    inrun = sel[(cu >= run[0]) & (cu <= run[-1])]
                    head[inrun[(uv[inrun, 0] < a+headland) | (uv[inrun, 0] > b-headland)]] = True
                    if b-a <= 2*headland+1.:
                        continue
                    a, b = a+headland, b-headland
                # Alternate lane direction, retaining exact cutter lateral offset.
                params = (-b, -a, -v, pc.wrap(heading+math.pi)) if index%2 else (a, b, v, heading)
                task = self.lane(*params, kind)
                task['lane'] = params
                tasks.append(task)
        return tasks, head

    def headland_depth(self):
        stride = 2*self.geom.half_width-self.cfg['planning']['overlap_m']
        return self.options.get('headland_passes', 2)*stride

    def headland_need(self, alpha=0.):
        """Room (crop edge to keep-out line) the interior lanes need at their ends: the smallest headland in which the
        connection connect plans (a Reeds–Shepp curve of a planning.turn_radii_m radius into the straight lane) turns
        from a lane end into the neighbouring lane on the uncut side, the lanes meeting the headland edge alpha off its
        normal (the worse turn side). Found by bisection to a cell on a synthetic straight headland with this vehicle,
        its keep-out and reverse rules, once per angle. Turning out of a lane alone needs less (4.5 m at R 4 m): the
        vehicle must stand aligned before the next lane and reverse once in between."""
        cache = self.__dict__.setdefault('_need', {})
        key = round(abs(float(alpha)), 4)
        if key in cache:
            return cache[key]
        P, C, cell = self.cfg['planning'], self.cfg['control'], self.grid.cell
        keep, hw = self.local.clearance + cell, self.geom.half_width
        stride = 2*hw - P['overlap_m']
        head = self.options.get('lane_check_m', 10.)

        def turns(room, a):
            g = pc.PlanningGrid((-30., -15., room+keep+12., 15.), cell)
            yy, xx = np.indices(g.shape)
            X, Y = (xx+g.k0[0]+.5)*cell, (yy+g.k0[1]+.5)*cell
            across = X*math.cos(a) + Y*math.sin(a)                            # distance past the crop edge
            g.cls[:] = pc.RICE
            g.cls[(across >= 0.) | (Y < hw)] = pc.HARVESTED                   # headland, this lane and those before
            g.cls[across >= room+keep] = pc.BLOCKED
            g.t_obs[:] = 100.; g.refresh()

            def crop_end(v):                                                   # last rice cell of the lane at v
                band = abs(Y[:, 0]-v) <= hw-.05
                return float(X[band][across[band] < 0.].max()) + cell/2
            end = tuple(self.lane(-20., crop_end(0.), 0., 0., 'COVERAGE')['end'])        # lane along +x
            s0 = self.lane(-crop_end(stride), 20., -stride, math.pi, 'COVERAGE')['start']  # uncut neighbour, back
            n = int(math.ceil(head/.15))+1
            lane = pc.segment(np.linspace(s0[:2], s0[:2]+head*np.array([math.cos(s0[2]), math.sin(s0[2])]), n),
                              np.full(n, s0[2]), 1, True, C['v_harvest'], 'COVERAGE')
            hard = pc.HardBoundary(g, 0., 0., 45., self.local.clearance)
            for radius in P['turn_radii_m']:
                for words in pc.reeds_shepp(end, s0, radius)[:6]:
                    runs = pc.sample_segments(words, end, radius, step=.15)
                    path = [pc.segment(r['xy'], r['yaw'], r['gear'], True,
                                       C['v_reverse'] if r['gear'] < 0 else C['v_turn_cut'], 'CONNECT') for r in runs]
                    if pc.evaluate_path(g, self.geom, path+[lane], self.cfg, hard)['feasible']:
                        return True
            return False
        need = 0.
        for a in ((key, -key) if key else (0.,)):
            lo, hi = 0., 20.
            if turns(hi, a):
                while hi-lo > cell:
                    mid = (lo+hi)/2
                    lo, hi = (lo, mid) if turns(mid, a) else (mid, hi)
            need = max(need, hi)
        cache[key] = need
        return need

    def lane_end_angle(self, heading):
        """How far off the headland normal the lanes along heading meet the field boundary at their ends: over the
        outline edges at least lane_end_edge_m long that lanes end against (within 60 degrees of their normal; steeper
        edges run beside the lanes), the largest angle, rounded up to 5 degrees."""
        if self.outline is None or len(self.outline) < 3:
            return 0.
        v = np.asarray(self.outline, float)
        e = np.roll(v, -1, axis=0) - v
        length = np.hypot(e[:, 0], e[:, 1])
        e = e[length >= self.options.get('lane_end_edge_m', 8.)]
        if not len(e):
            return 0.
        off = np.pi/2 - np.arccos(np.clip(abs(e @ np.array([math.cos(heading), math.sin(heading)]))
                                          / np.hypot(e[:, 0], e[:, 1]), 0., 1.))
        off = off[off <= LANE_END_MAX+1e-9]
        return float(math.ceil(off.max()/LANE_END_STEP-1e-9)*LANE_END_STEP) if len(off) else 0.

    def headland_table(self, grid):
        """headland_need at every angle lane_end_angle can return, computed up front. On the vehicle the planner
        must answer within timing.plan_timeout_s: computing it when the boundary closes would take about a second
        per angle on top of that scan."""
        self.grid = grid
        for k in range(int(round(LANE_END_MAX/LANE_END_STEP))+1):
            self.headland_need(k*LANE_END_STEP)

    def turning_room(self):
        """Headland room around the crop still standing, from the map: over the rim of the largest remaining crop
        piece, the distance to the nearest impassable cell (or unobserved ground outside the field) less the half cell
        to the crop edge and the keep-out (clearance plus a cell). Enough when the headland_room_quantile of these
        distances reaches headland_need at the angle the piece's lanes meet the boundary (lane_end_angle). Parts of the
        piece narrower than a cut width (a corner tip, a crop bridge left where the outer pass closed) are cleanup work,
        not lane ends: they are opened away first. Rice closer to a bank than the header can reach (the strip edge
        following leaves beside it) and the rim along unobserved interior ground do not count. A piece narrower than a
        cut width needs no more laps. Evaluated once per scan."""
        if getattr(self, '_room', None) is not None and self._room[0] == self.last_scan:
            return self._room[1]
        g, geom, cell = self.coverage, self.geom, self.coverage.cell
        need = self.headland_need()
        room = dict(need_m=round(need, 2), room_m=None, lane_end_deg=0., enough=True)
        self.piece = None            # the crop whose lane ends the room is measured for (tasks lays lanes over it)
        impassable = (g.cls == pc.BLOCKED) | (~self.domain & ~g.harvested &
                                              np.isin(g.cls, (pc.UNKNOWN, pc.CONFLICT, pc.NEVER)))
        if impassable.any():
            keep = self.local.clearance + cell
            overhang = max(geom.right_end-geom.header[2], geom.header[3]-geom.left_end, 0.)
            edge = ndimage.distance_transform_edt(~impassable)*cell - cell/2     # crop edge to the impassable cell
            labels, n = ndimage.label(self.mission_crop & ~g.harvested & (edge > keep+overhang), structure=NEIGHBOURS)
            if n:
                main = labels == 1+int(np.argmax(np.bincount(labels.ravel())[1:]))
                core = ndimage.distance_transform_edt(main)*cell > geom.half_width
                if core.any():
                    piece = self.piece = main & (ndimage.distance_transform_edt(~core)*cell <= geom.half_width)
                    rim = piece & ndimage.binary_dilation(~piece & ~self.interior, structure=NEIGHBOURS)
                    if rim.any():
                        base = self.heading if self.heading is not None else 0.
                        alpha = self.lane_end_angle(self.lane_heading(piece, base))
                        need = self.headland_need(alpha)
                        q = float(np.quantile(edge[rim]-keep, self.options.get('headland_room_quantile', .05)))
                        room.update(need_m=round(need, 2), room_m=round(q, 2), lane_end_deg=round(math.degrees(alpha)),
                                    enough=q >= need)
        self._room = (self.last_scan, room)
        return room

    def lane_heading(self, target, fallback):
        """Lane direction over the crop cells target. lane_heading 'fewest_lanes': the direction (1 degree steps)
        across which the piece is narrowest, i.e. the fewest lanes and lane-end turns; otherwise fallback."""
        if self.options.get('lane_heading', 'entry') != 'fewest_lanes':
            return fallback
        y, x = np.nonzero(target)
        xy = np.column_stack((x, y))*self.grid.cell
        try:
            xy = xy[ConvexHull(xy).vertices]
        except (ValueError, RuntimeError):      # fewer than three cells, or all in one line
            return fallback
        th = np.radians(np.arange(180.))
        across = xy @ np.vstack((-np.sin(th), np.cos(th)))
        return float(th[int(np.argmin(across.max(axis=0)-across.min(axis=0)))])

    def tasks(self):
        # Interior coverage/cleanup only. Uncut perimeter turns have ordered, per-vertex tasks. In COVERAGE the
        # headland_passes swaths at both ends of every lane are cut first, along the headland, so the turns between
        # interior lanes run on harvested ground (choose takes HEADLAND tasks first). After headland laps that room
        # is harvested already: lanes run to the crop edge, over the crop piece the room was measured for (and the
        # interior not yet seen); the strip edge following leaves at a bank and the corner tips are cleanup work.
        if not self.fully_closed:
            return []
        tasks = []
        laps = self.phase == 'COVERAGE' and self.preparation == 'headland_laps'
        headland = self.headland_depth() if self.phase == 'COVERAGE' and not laps else 0.
        if laps:
            self.turning_room()
        blocked = self.coverage.cls == pc.BLOCKED
        field = self.mission_crop | getattr(self, 'interior', np.zeros_like(self.mission_crop))
        retry_lanes = []
        if self.phase == 'CLEANUP' and self.whole_field and self.edge_follow and self.continue_reachable:
            retry_lanes = [task for task in self.deferred if 'lane' in task and task.get('residual_reason') in
                           ('reverse_connection_rejected', 'connection_infeasible_task_deferred', 'path_invalidated_by_map')]
        lab_f, nf = ndimage.label(field)
        for k in range(1, nf+1):
            target = (lab_f==k) & ~self.coverage.harvested & ~blocked
            if laps and self.piece is not None:
                target &= self.piece | self.interior
            if not target.any():
                continue
            base = self.heading if self.heading is not None else (self.pose[2] if getattr(self,'pose',None) is not None else 0.)
            heading = self.lane_heading(target, base + (math.pi/2 if self.phase=='CLEANUP' else 0.))
            if retry_lanes:
                local = self.retry_cleanup_tasks(target, heading, retry_lanes)
                if local is not None:
                    tasks += local
                    continue
            lanes, head = self.strip_tasks(self.uv(target,heading), heading, self.phase, headland)
            if head.any():
                y, x = np.where(target)
                band = np.zeros_like(target)
                band[y[head], x[head]] = True
                tasks += self.strip_tasks(self.uv(band, heading+math.pi/2), heading+math.pi/2, 'HEADLAND')[0]
            tasks += lanes
        return tasks

    def checkpoint(self):
        return json.dumps(dict(rule='outer_three_v2', width=2*self.geom.half_width,
            overlap=self.cfg['planning']['overlap_m'], corners=[
            [*map(float,c.xy),float(c.h),float(c.h2),int(c.side),c.stage=='done' and c.count==3,float(c.offset),bool(c.hard_end)]
            for c in self.corners], residuals=[
            dict(index=i, cuts=c.count, reason=c.residual_reason, exit_flown=c.exit_flown)
            for i,c in enumerate(self.corners) if c.stage=='residual']))

    def restore_corners(self, saved):
        self.corners.clear()
        self.corner = None
        self.outer_queue.clear()
        self.legacy_history = saved is None
        if saved is None:
            return
        doc = json.loads(str(saved))
        if (doc['rule'] not in ('outer_three_v1', 'outer_three_v2') or doc['width']!=2*self.geom.half_width or
                doc['overlap']!=self.cfg['planning']['overlap_m']):
            raise ValueError('outer-corner checkpoint policy mismatch')
        for x,y,h,h2,side,done,*geometry in doc['corners']:
            c = Corner((x,y),h,h2,side,self.cfg,self.geom,*geometry)
            if done and doc['rule'] == 'outer_three_v2':
                c.count,c.stage=3,'done'
            self.corners.append(c)   # No active path or movement permission survives a restart.
        if self.continue_reachable and doc['rule']=='outer_three_v2':
            for record in doc.get('residuals', []):
                idx, cuts = record['index'], record['cuts']
                if not 0 <= idx < len(self.corners) or not 0 <= cuts <= 3:
                    raise ValueError('invalid corner residual in checkpoint')
                c = self.corners[idx]
                if self.require_three_cuts and cuts < 3:
                    # An earlier bypass left this corner unpaid. Its live reverse trace
                    # did not survive the restart; reacquire the approach before resuming.
                    c.count, c.stage = cuts, 'approach'
                    continue
                c.count, c.stage = cuts, 'residual'
                c.residual_reason, c.exit_flown = record['reason'], bool(record['exit_flown'])

    def remember_corner(self, candidate):
        # Identity includes the vertex AND both edge directions; neighbouring vertices never share a pass count.
        match = next((c for c in self.corners if c.matches(candidate, self.match_m)), None)
        if match is not None:
            return match
        self.corners.append(candidate)
        return candidate

    def register_perimeter(self):
        # Freeze all obligations for an observed component before travelling through it. Outside road/headland
        # does not discharge a crop corner. Only completed work at this same vertex can discharge it.
        # Obligations are the field's actual corners (field_corners): raster stair steps and small crop pieces
        # (below outer_corner_min_area_m2, coverage work) carry none.
        self.outer_queue.clear()
        this_scan = set()
        per_component = []
        O = self.options
        for sl, mask, region, closed in self.components:
            if not closed or not ((self.mission_crop[sl] | self.interior[sl]) & ~self.coverage.harvested[sl]).any():
                continue
            if region.sum()*self.grid.cell**2 < O.get('outer_corner_min_area_m2', 50.):
                continue
            try:
                vertices = contour_vertices(region, self.coverage.k0+[sl[1].start, sl[0].start], self.grid.cell)
            except ValueError as exc:
                if self.whole_field or O.get('corner_failure', 'defer') == 'stop':
                    self.transition('BLOCKED',str(exc))
                    return
                self.reason = 'outer_contour_skipped:%s' % exc   # left to coverage; never counted as opened
                continue
            vertices = field_corners(vertices, O.get('outer_corner_min_turn_deg', 45.), O.get('outer_corner_min_edge_m', 6.))
            side = self.cfg['mission']['crop_side']
            if side < 0:
                vertices = vertices[::-1]
            jobs = []
            for i, vertex in enumerate(vertices):
                prev, nxt = vertices[i-1], vertices[(i+1)%len(vertices)]
                h = math.atan2(*(vertex-prev)[::-1])
                h2 = math.atan2(*(nxt-vertex)[::-1])
                d = np.array([math.cos(h2), math.sin(h2)])
                probes = vertex + np.array([[1.], [2.], [3.]])*d - side*.5*np.array([-d[1],d[0]])
                bank = (self.coverage.classes_at(probes[:,0], probes[:,1]) == pc.BLOCKED).sum() >= 2
                candidate = Corner(vertex,h,h2,side,self.cfg,self.geom,hard_end=bank,cell=self.grid.cell)
                c = self.remember_corner(candidate)
                if c in this_scan:
                    # two outline vertices (this piece or a neighbouring one) within outer_corner_match_m and with
                    # alike edges are one obligation: queued once under 'defer'; 'stop' keeps the strict refusal
                    if O.get('corner_failure', 'defer') == 'stop':
                        self.transition('BLOCKED','ambiguous_outer_corner_identity')
                        return
                    continue
                this_scan.add(c)
                if self.outstanding_corner(c):
                    jobs.append(c)
            if jobs:
                # Start at the corner nearest the vehicle, then keep contour order; pieces nearest first.
                # Cleanup cannot skip an unfinished corner.
                d = [np.linalg.norm(c.base-self.pose[:2]) for c in jobs]
                j = int(np.argmin(d))
                per_component.append((d[j], jobs[j:]+jobs[:j]))
        for _, jobs in sorted(per_component, key=lambda q: q[0]):
            self.outer_queue.extend(jobs)
        self.outer_queue.extend(c for c in self.corners if self.outstanding_corner(c) and c not in self.outer_queue)

    def prepare(self):
        if self.edge_follow:
            # The outer pass was harvested by edge following. Corner tips it could not reach are ordinary
            # remaining crop for the interior lanes and cleanup; no per-vertex obligations are registered.
            # Edge following goes on inside the closed boundary until the headland leaves room to turn.
            self.preparation = 'headland_laps'
            self.transition('HEADLAND_LAPS','perimeter_harvested_by_edge_following')
            self.headland_laps()
            return
        self.register_perimeter()
        if self.phase == 'BLOCKED':
            return
        self.preparation = 'per_corner_three_cuts'
        self.transition('PERIMETER','execute_three_measured_cuts_at_each_outer_corner')

    def headland_laps(self):
        """Edge-following laps inside the closed boundary, the same policy as the outer pass, until the harvested
        headland leaves room to turn at every lane end (turning_room); then the interior lanes. No lap count: an edge
        beside a road or harvested ground needs none, and a field that never leaves the room is harvested by laps.
        A turn under way is finished first: left halfway (the boundary closing mid-corner) the vehicle stood in the
        middle of it, and no lane could be connected from there."""
        if self.turning_room()['enough']:
            if self.local.maneuver is None and self.corner is None:
                self.transition('COVERAGE', 'headland_leaves_turning_room')
                self.queue = deque(self.tasks())
                return
            self.reason = 'headland_room_enough_finishing_turn'
        else:
            self.reason = 'headland_lap_for_turning_room'
        self.follow_edges()

    def track(self, pose):
        """The last metres the vehicle actually drove forward (0.3 m spacing): the pass that runs into a corner, and
        the ground an unstick may reverse over. Reversing along it drops only the part reversed over."""
        stamp = getattr(self, 'sample_time', self.t)
        q = np.asarray(pose, float)
        last = self.last_forward_sample
        self.last_forward_sample = (stamp, q.copy())
        if last is not None:
            old_t, old = last
            dt = stamp-old_t
            dist = np.linalg.norm(q[:2]-old[:2])
            if (dt < 0 or dt > self.options.get('corner_pose_gap_s', 1.5) or
                    dist > min(1., max(0., dt)*2.5+.1) or abs(pc.wrap(q[2]-old[2])) > .35 or self.actual_v < -.015):
                self.forward_poses.clear()
                self.forward_times.clear()
            elif self.actual_v > .015 and dt > 0 and (q[:2]-old[:2]) @ [math.cos(q[2]),math.sin(q[2])] > 0:
                if not self.forward_poses:
                    self.forward_poses.append(old.copy())
                    self.forward_times.append(old_t)
                if np.linalg.norm(q[:2]-self.forward_poses[-1][:2]) > 1e-9:
                    self.forward_poses.append(q.copy())
                    self.forward_times.append(stamp)
        trail = self.trail
        p = np.asarray(pose[:2], float)
        if trail and np.linalg.norm(p-trail[-1]) > 2.5:
            trail.clear()         # pose jump or a reverse off the track: a new pass starts
        if self.actual_v < -.03:
            while len(trail) > 1:
                seg = trail[-1]-trail[-2]
                if (p-trail[-2]) @ seg >= seg @ seg:
                    break
                trail.pop()
            return
        if trail and np.linalg.norm(p-trail[-1]) < .3:
            return
        trail.append(p)

    def pass_heading(self, length):
        """Heading of the straight pass just driven (last `length` m of the trail), None if it is shorter than half of
        that or not straight (lateral spread > 0.6 m)."""
        if len(self.trail) < 3:
            return None
        pts = np.array(self.trail)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        pts = pts[s >= s[-1]-length]
        if np.linalg.norm(pts[-1]-pts[0]) < length/2:
            return None
        d = pts[-1]-pts[0]
        d = d/np.linalg.norm(d)
        if np.abs((pts-pts[0]) @ np.array([-d[1], d[0]])).max() > .6:
            return None
        return math.atan2(d[1], d[0])

    def mapped_edge_ahead(self, pose, edge):
        # A bend in the bank can cut across the old fitted line. A currently observed
        # longitudinal bank with crop continuing beyond the apparent tip is still a pass.
        if not self.continue_reachable or not edge.get('outer_bank') or edge.get('remembered'):
            return None
        support = edge.get('points_world', [])
        fractions = edge.get('strip_rice', [])
        if not len(support) or len(fractions)!=len(pc.EDGE_XS):
            return None
        ahead = self.geom.header_front+max(2.,self.options.get('corner_observe_step_m',2.))
        begin = max(ahead,(edge.get('x_end') or 0.)+.5)
        end = min(edge['x_vis'],edge['x_hi'],begin+6.)
        if end-begin < 2.:
            return None
        stations = (pc.EDGE_XS>=begin) & (pc.EDGE_XS<=end)
        along = pc.to_vehicle(pose,np.asarray(support))[:,0]
        if ((along>=begin)&(along<=end)).sum()<3 or (np.asarray(fractions)[stations]>=.4).mean()<.75:
            return None
        # Try the closest continuation first. Every candidate must fit the kinematics and
        # observed full footprint, including the bank; the rolling plan ends inside view.
        for inward in (0., self.geom.half_width/2, self.geom.half_width):
            current = dict(edge, a=edge['a']+edge['side']*inward, x_end=None, x_block=None, x_hi=end, x_vis=end)
            path,_ = self.local._edge_path(pose,current)
            sg=path[0];length=sg['s'][-1]
            if length<2. or len(sg['s'])<2:
                continue
            curvature = np.abs(np.diff(np.unwrap(sg['yaw'])))/np.maximum(np.diff(sg['s']),1e-6)
            if curvature.max()>1/self.geom.min_radius or not self.safe(path,hard=self.local.hard):
                continue
            sg['stop_at_end']=True
            return path
        return None

    def observe_corner(self,t,pose,e,out):
        """The next edge is not observed (no corner is guessed). Standing still never shows it to a forward camera:
        continue the current pass a bounded distance through observed, clear ground; where that is impossible (a real
        headland) leave this row end for a later approach and continue at another uncut edge; wait only if none."""
        limit = self.options.get('corner_observe_max_m', 8.)
        step = self.options.get('corner_observe_step_m', 2.)
        # straight on along the pass just driven, frozen when the observation starts: following the edge here
        # turned with a curved harvested boundary into a ridge (synthetic two plots, 13 -> 40 deg)
        h = self.pass_heading(self.options.get('corner_pass_m', 15.))
        if h is None or abs(pc.wrap(h-e['heading'])) > math.radians(30):
            h = e['heading']
        ob = self.observing
        if ob is None or np.linalg.norm(np.asarray(pose[:2])-ob['start']) > limit+5. or abs(pc.wrap(h-ob['h'])) > .5:
            ob = self.observing = dict(start=np.array(pose[:2],float), h=h, d=np.array([math.cos(h),math.sin(h)]))
        moved = max(0., float((np.asarray(pose[:2])-ob['start'])@ob['d']))
        for adv in (step, step/2, step/4):
            adv = min(adv, limit-moved)
            if adv < .3:
                break
            xy = np.asarray(pose[:2], float) + np.arange(0., adv+.01, .2)[:, None]*ob['d']
            seg = pc.segment(xy, np.full(len(xy), ob['h']), 1, True, self.cfg['control']['v_harvest_low_conf'], 'OBSERVE')
            seg['stop_at_end'] = True
            path = [seg]
            if self.safe(path):
                ob.pop('stuck', None)
                self.local._set(t,'ROW_END','看不到下一条边：沿当前刀道前移观察 %.1f/%.0f m（不猜测转角）' % (moved,limit))
                return dict(out,path=path,maneuver=None,stop=False,strict_corner=True,header='工作',cutting=True)
        # If the original observation pass has genuinely run out, look again using the
        # newly observed longitudinal bank. Keep normal corner acquisition untouched.
        extension = self.mapped_edge_ahead(pose,e)
        if extension:
            self.local.row_end = None
            self.local._set(t,'EDGE_HARVEST','沿已观测到的田埂和连续稻带向前收割')
            return dict(out,path=extension,maneuver=None,stop=False,strict_corner=True,header='工作',cutting=True)
        # a few seconds for map deltas still in flight, then this row end is left for later
        ob.setdefault('stuck', t)
        wait = self.options.get('corner_observe_wait_s', 3.)
        if ((not self.local.survey_boundary or self.continue_reachable) and t-ob['stuck'] >= wait
                and t >= ob.get('next_seek',-1e9)):
            ob['next_seek'] = t+wait
            left = self.leave_corner(t,pose,out,'（看不到出边）')
            if left is not None:
                self.observing = None
                return left
        self.local._set(t,'ROW_END',('前移 %.1f m 后' % moved if moved > .3 else '')+'等待观测到下一条边，禁止猜测转角')
        return dict(out,stop=True,strict_corner=True)

    def leave_corner(self,t,pose,out,why):
        """Continue at another uncut crop edge; this corner keeps its obligation (no turn without three cuts)."""
        sought = self.local._seek_elsewhere(t,self.grid,pose,out,why)
        if self.continue_reachable and sought is not None and (not sought.get('path') or not self.safe(sought['path'])):
            self.local.maneuver = None
            return None
        return None if sought is None else dict(sought,strict_corner=True)

    def local_corner(self,t,grid,pose,e,out):
        front = pc.detect_front(grid,pose,e,self.geom,self.cfg)
        if self.edge_follow:
            # Edge-follow policy: still advance along the pass to look at an unseen next edge where that is clear;
            # otherwise the local planner turns (backing up along the driven track when no turn reaches the edge).
            if front['assumed']:
                observed = self.observe_corner(t,pose,e,out)
                if observed.get('path'):
                    return dict(observed,strict_corner=False)
            self.observing = None
            return self.cut_to_end(t,pose,out)
        if front['assumed']:
            return self.observe_corner(t,pose,e,out)
        self.observing = None
        v, follow = np.asarray(front['world'])
        h2 = math.atan2(*((follow-v)[::-1]))
        # Incoming direction = the pass the vehicle actually drove into the corner. A short edge fit at the row end
        # (or the remembered boundary) can be off by more than 10 degrees (synthetic rectangle: -12 deg against a
        # 0 deg pass), which would cut all three passes diagonally.
        h = e['heading']
        driven = self.pass_heading(self.options.get('corner_pass_m', 15.))
        if driven is not None and abs(pc.wrap(driven-h)) < math.radians(30):
            h = driven
        n = np.array([-math.sin(h), math.cos(h)])
        offset = float((np.asarray(pose[:2])-v) @ n) if driven is not None else None
        candidate = Corner(v,h,h2,e['side'],self.cfg,self.geom,offset,front.get('hard_end',False),grid.cell)
        old = next((c for c in self.corners if c.matches(candidate,self.match_m)),None)
        if old is None:
            # the row end of a partly cut corner moves between visits (synthetic obstacle field: a new corner every
            # cycle, so its failures never added up): an unfinished corner near it with the same incoming edge
            old = next((c for c in self.corners if c.stage != 'done' and np.linalg.norm(c.xy-candidate.xy) < 2*self.match_m
                        and abs(pc.wrap(c.h-candidate.h)) < .3), None)
        av = self.local.avoid
        if not self.require_three_cuts and av is not None and t < av['until'] and np.linalg.norm(candidate.xy-av['xy']) < av['radius']:
            # a place the vehicle got stuck at repeatedly: leave this row end for later, do not start its corner now
            left = self.leave_corner(t,pose,out,'（反复卡住处，稍后再来）')
            if left is not None:
                return left
        if old and old.stage=='residual' and self.continue_reachable:
            # Do not send the vehicle back into a dead end just because its tip still shows rice.
            if t >= getattr(old,'next_seek',-1e9):
                old.next_seek = t+self.options.get('corner_observe_wait_s',3.)
                # A candidate rejected by a newer map is not evidence that the entire
                # outgoing edge is unreachable. Re-enter only with a newly verified path.
                if not old.exit_flown:
                    alternative = self.mapped_exit(old,old.residual_reason)
                    if alternative is not None:
                        self.corner = old
                        return alternative
                sought = self.leave_corner(t,pose,out,'（本角余量已记录）')
                if sought is not None and sought.get('path'):
                    return sought
                self.local.maneuver = None
            self.reason = 'waiting_for_safe_exit_at_residual'
            self.local._set(t,'ROW_END','本角未割余量已记录，正在寻找可通行的出边')
            return dict(out,stop=True,path=None,maneuver=None,strict_corner=True)
        if old and old.stage=='done' and old.count == 3:
            return None   # The same observed corner is already worked; ordinary manoeuvres may resume.
        if old is not None and t < getattr(old,'retry_after',-1e9):
            # failed here a moment ago: other edges first; never turn here without its three cuts
            left = self.leave_corner(t,pose,out,'（该角稍后重试）')
            if left is not None:
                return left
            self.local._set(t,'ROW_END','该角三刀暂不可行，附近也没有其他未收边：等待')
            return dict(out,stop=True,strict_corner=True)
        if old is None and driven is not None:
            candidate.use_incoming_pass(self.forward_poses, self.forward_times)
            if candidate.stage == 'cut' and candidate.hard_end:
                candidate.observe_bank_ends(grid, self.local.hard)
                direct = candidate.segment(np.array([pose[:2],candidate.end]),
                                           np.full(2,candidate.h),1,'OUTER_CUT_1')
                if not self.safe([direct]):
                    # A curved incoming pass can extrapolate into the bank. Refit
                    # only from current local observations, then keep the return
                    # base on the measured pass and validate both forward joins.
                    bank, _ = pc.detect_edge(grid,pose,self.cfg,self.geom,None,True)
                    if bank and bank.get('outer_bank') and abs(pc.wrap(bank['heading']-h)) < .3:
                        bh = bank['heading']
                        bn = np.array([-math.sin(bh),math.cos(bh)])
                        adjusted = Corner(v,bh,h2,e['side'],self.cfg,self.geom,
                                          float((np.asarray(pose[:2])-v) @ bn),True,grid.cell)
                        adjusted.observe_bank_ends(grid,self.local.hard)
                        adjusted.use_incoming_pass(self.forward_poses,self.forward_times,align_to_bank=True)
                        if adjusted.stage == 'cut':
                            first = adjusted.joined_cut(pose,0)
                            second = adjusted.joined_cut(adjusted.incoming_trace[0],1)
                            if first is not None and second is not None and self.safe([first]) and self.safe([second]):
                                candidate = adjusted
        self.corner = old if old is not None else self.remember_corner(candidate)
        return self.drive_corner()

    def cut_to_end(self, t, pose, out):
        """Edge-follow policy, before any turn: cut straight on along the pass just driven while standing crop lies
        ahead of the blade and the full footprint stays clear (an early boundary stop, a bevel at the corner). Only on
        that pass: a heading taken in a manoeuvre would run straight into the field interior. None when the pass is not
        straight or the vehicle is off its heading, nothing is left ahead, or no advance of at least 1 m is safe."""
        h = self.pass_heading(self.options.get('corner_pass_m', 15.))
        if h is None or abs(pc.wrap(h-pose[2])) > math.radians(self.options.get('cut_to_end_heading_deg', 8.)):
            return None
        d = np.array([math.cos(h), math.sin(h)])
        for advance in (4., 2., 1.):
            xy = np.asarray(pose[:2], float) + np.arange(0., advance+.01, .2)[:, None]*d
            blade = np.vstack([pc.to_world((x, y, h), self.geom.cut_line) for x, y in xy[2:]])
            if not (self.grid.classes_at(blade[:, 0], blade[:, 1]) == pc.RICE).any():
                return None
            seg = pc.segment(xy, np.full(len(xy), h), 1, True, self.cfg['control']['v_harvest_low_conf'], 'CUT_TO_END')
            seg['stop_at_end'] = True
            if self.safe([seg]):
                self.local._set(t, 'ROW_END', '转向前沿当前刀道直行收割：前方 %.0f m 内仍有未收作物' % advance)
                return dict(out, path=[seg], maneuver=None, stop=False, header='工作', cutting=True)
        return None

    def back_along_track(self, pose, length, kind='REVERSE'):
        """Reverse segment over the track just driven forward (at most length m, at least 1 m), checked like any
        mission path; None when that ground is not available."""
        if len(self.trail) < 2:
            return None
        p = np.asarray(pose[:2], float)
        pts = np.array(self.trail)[::-1]
        if np.linalg.norm(pts[0]-p) > .05:
            pts = np.vstack((p, pts))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        pts = pts[s <= length]
        if len(pts) < 3 or np.linalg.norm(pts[-1]-pts[0]) < 1.:
            return None
        d = np.diff(pts, axis=0)
        yaw = np.r_[float(pose[2]), np.arctan2(-d[:, 1], -d[:, 0])]     # forward heading along the reversed track
        back = pc.segment(pts, yaw, -1, False, self.cfg['control']['v_reverse'], kind)
        back['stop_at_end'] = True
        return back if self.safe([back]) else None

    def inward_lane(self, pose, side, ref, lane):
        """Back up along the lane just cut, then cut lane `lane` of the pass that ran into the corner (ref: its C point
        o and heading h): parallel to that pass and lane swaths further into the crop, joined by a bounded-curvature S
        from wherever the reverse ended and cut straight on to the observed safe limit. Lanes started on the heading the
        reverse ended with fanned out by about 20 deg per lane. The S is lengthened while its start would swing the
        tail into the keep-out. None when no lane is safe."""
        O, g, P = self.options, self.geom, self.cfg['planning']
        stride = 2*g.half_width - P['overlap_m']
        radius = max(g.min_radius, min(P['turn_radii_m']))
        back = self.back_along_track(pose, O.get('corner_lane_back_m', 15.), kind='INWARD_BACK')
        if back is None:
            return None
        h, o = float(ref['h']), np.asarray(ref['o'], float)
        d = np.array([math.cos(h), math.sin(h)])
        n = side*np.array([-d[1], d[0]])
        x0, y0, yt = float((back['xy'][-1]-o) @ d), float((back['xy'][-1]-o) @ n), lane*stride
        m0 = side*math.tan(max(-.6, min(.6, pc.wrap(float(back['yaw'][-1])-h))))   # start slope in the lane frame
        span = float(back['s'][-1])+O.get('corner_lane_beyond_m', 6.)
        u = np.arange(0., span+.01, .15)
        hard = self.hard_here()
        for length in np.arange(max(2., math.sqrt(6*abs(yt-y0)*radius)), span-1., 1.):
            # cubic Hermite from (y0, slope m0) to (yt, slope 0), then straight along the lane
            q = np.clip(u/length, 0., 1.)
            y = (2*q**3-3*q**2+1)*y0 + (q**3-2*q**2+q)*length*m0 + (3*q**2-2*q**3)*yt
            dy = (6*q**2-6*q)*(y0-yt)/length + (3*q**2-4*q+1)*m0
            ddy = np.where(q < 1., (12*q-6)*(y0-yt)/length**2 + (6*q-4)*m0/length, 0.)
            if (np.abs(ddy)/(1+dy**2)**1.5).max() > 1./radius:
                continue
            xy = o + (x0+u)[:, None]*d + y[:, None]*n
            yaw = h + side*np.arctan(dy)
            # cut on until the machine would enter the bank keep-out (stop margin before it)
            hit = hard.first_hit(np.column_stack((xy, yaw)), g.keepout_pts, None, u, 0.)
            end = len(u) if hit is None else int(np.searchsorted(u, u[hit]-self.local.B['stop_margin_m']))
            if end < 2 or u[end-1] < length+1.:
                continue
            cut = pc.segment(xy[:end], yaw[:end], 1, True, self.cfg['control']['v_turn_cut'], 'INWARD_CUT')
            cut['stop_at_end'] = True
            if self.safe([back, cut]):
                return [back, cut]
        return None

    def corner_reverse(self, t, grid, pose, e, out, why=''):
        """Edge-follow policy: neither a Reeds–Shepp curve nor the searched multi-point turn reaches the next edge from
        here. Optionally back up along the track just driven first (corner_reverse_m); then cut the next lane into the
        crop parallel to the pass that ran into the corner (inward_lane, up to corner_inward_lanes) and plan the same
        corner again from its end (Planner.step). None when this corner's attempts are spent or nothing is safe: the
        local planner then tries an opening pass, another edge, and finally the reverse-out of unstick."""
        if not self.edge_follow:
            return None
        O = self.options
        steps = [float(d) for d in O.get('corner_reverse_m', [])]
        total = len(steps)+int(O.get('corner_inward_lanes', 3))
        at = np.asarray(e.get('end_world') if e.get('end_world') is not None else pose[:2], float)
        tries = self.corner_tries
        if (tries is None or np.linalg.norm(at-tries['at']) > O.get('corner_reverse_same_m', 12.)
                or t-tries['t'] > O.get('corner_reverse_reset_s', 300.)):
            # the pass that ran into this corner: inward lanes are laid parallel to it
            h = self.pass_heading(O.get('corner_pass_m', 15.))
            tries = self.corner_tries = dict(at=at.copy(), t=t, count=0,
                                             ref=dict(o=np.asarray(pose[:2], float), h=float(pose[2]) if h is None else h))
        if tries['count'] >= total:
            return None
        lane = 0
        if tries['count'] < len(steps):
            back = self.back_along_track(pose, steps[tries['count']])
            path, kind = ([back] if back is not None else None), 'REVERSE'
        else:
            side = e.get('side') or self.cfg['mission']['crop_side']
            ref = tries['ref']
            n = side*np.array([-math.sin(ref['h']), math.cos(ref['h'])])
            stride = 2*self.geom.half_width-self.cfg['planning']['overlap_m']
            lane = max(1, int(round(float((np.asarray(pose[:2])-ref['o']) @ n)/stride))+1)
            path, kind = self.inward_lane(pose, side, ref, lane), 'INWARD'
        if path is None:
            return None
        tries['count'] += 1
        man = dict(kind=kind, path=path, seg=0, eval=None, radius=0., word='BACK' if kind == 'REVERSE' else 'BACK+S',
                   candidates=total, feasible=tries['count'], target_heading=float(path[-1]['yaw'][-1]), id=-1,
                   created=t, info={}, checked=t, hold=True, retry_corner=dict(e))
        self.local.maneuver = man
        self.local.row_end = None
        if kind == 'REVERSE':
            text = '沿刚走过的轨迹倒车 %.1f m 后重试该角' % float(path[0]['s'][-1])
        else:
            text = '倒车 %.1f m，收与来向刀道平行的第 %d 条内侧刀道（%.1f m）后重试该角' % (
                float(path[0]['s'][-1]), lane, float(path[1]['s'][-1]))
        self.local._set(t, kind, '前进转向不可达%s：%s（%d/%d）' % (why, text, tries['count'], total))
        out.update(path=path, maneuver=man, target_heading=man['target_heading'],
                   header='工作' if kind == 'INWARD' else '保持', cutting=kind == 'INWARD')
        return out

    def defer_corner(self, c):
        """Optional retry scheduling keeps the verified cut count and the outstanding obligation."""
        c.stage = 'approach'
        c.man, c.error, c.frame, c.last_move = None, '', None, None
        c.retry_after = self.t+self.options.get('corner_retry_s', 60.)
        self.corner = None
        self.corner_fail_streak += 1
        self.local.row_end = self.local.maneuver = None
        if self.phase == 'PERIMETER':
            self.outer_queue.append(c)

    def observed_exits(self, c):
        yield c
        # Refit with the current view if none of the paths to the initially observed
        # outgoing line fits. A bevel seen from far away can give it a different tangent.
        boundary_line = pc.line_in_frame([c.xy, c.xy+10*c.d], self.pose)
        if boundary_line is None or abs(pc.wrap(self.pose[2]-c.h))>.35:
            return
        a,b = boundary_line
        x_end = pc.to_vehicle(self.pose,np.asarray([c.xy]))[0,0]
        front = pc.detect_front(self.grid,self.pose,dict(a=a,b=b,x_end=x_end,side=c.side,outer_bank=c.hard_end),
                                self.geom,self.cfg)
        if front['assumed']:
            return
        vertex, along = np.asarray(front['world'])
        h2 = math.atan2(*((along-vertex)[::-1]))
        if np.linalg.norm(vertex-c.xy)<=2*self.match_m and abs(pc.wrap(h2-c.h2))<.6:
            yield Corner(vertex,c.h,h2,c.side,self.cfg,self.geom,c.offset,front.get('hard_end',c.hard_end),self.grid.cell)

    def mapped_exit(self, c, reason):
        if self.require_three_cuts and c.count < 3:
            return None
        if np.linalg.norm(np.asarray(self.pose[:2])-c.xy) > c.length+c.shift+2*self.geom.header_front:
            return None
        radii = [r for r in self.cfg['planning']['turn_radii_m'] if r >= self.geom.min_radius]
        radii = dict.fromkeys([*radii, 2*c.radius, self.geom.min_radius])
        hard = self.hard_here()
        for observed in self.observed_exits(c):
            for inset in (0., c.stride/2, c.stride):
                for radius in radii:
                    exit_segment = observed.turn(self.pose,radius=radius,inset=inset)
                    if exit_segment is None or not self.safe([exit_segment],hard=hard):
                        continue
                    c.stage, c.error, c.residual_reason = 'bypass', '', reason
                    c.man = dict(path=[exit_segment], seg=0, created=self.t, checked=self.t)
                    c.last_move = (np.array(self.pose[:2]), self.t)
                    self.reason = 'outer_corner_forward_exit:'+reason
                    self.local._set(self.t,'CORNER',self.reason)
                    return dict(path=c.man['path'], maneuver=c.man, stop=False, strict_corner=True)
        return None

    def check_return_before_head(self, c):
        # Test the measured part already behind the cutter while there is still turning
        # space. A hypothetical future swath never authorizes reversing.
        if (c.stage!='cut' or len(c.trace)<2 or self.t < getattr(c,'next_return_check',-1e9)
                or (c.lane_end(c.count)-self.pose[:2]) @ c.d > c.length+c.shift+self.geom.header_front):
            return None
        c.next_return_check = self.t+1.
        trace = np.asarray(c.trace)
        target = c.staging_for(c.count+1)
        first = int(np.argmin(np.linalg.norm(trace[:,:2]-target,axis=1)))
        if (trace[-1,:2]-target) @ c.d < self.geom.header_front or len(trace)-first<2:
            return None
        measured = trace[first:][::-1]
        if pc.reverse_is_open(self.grid,self.geom,measured[:,:2],measured[:,2],True,
                              crop_edge_allowance_m=self.cfg['planning'].get('crop_edge_allowance_m',0.)):
            return None
        return self.mapped_exit(c,'required_measured_return_unavailable')

    def drive_corner(self):
        c = self.corner
        if c.hard_end and c.man is None and c.stage in ('approach','cut') and c.count < 3 and not c.bank_observed[c.count]:
            c.observe_bank_ends(self.grid, self.local.hard)
        plan = c.tick(self.t,self.pose,self.actual_v,self.safe,getattr(self,'sample_time',None),self.route_path,self.assess)
        self.last_progress = max(self.last_progress,c.last_move[1]) if c.last_move else self.last_progress
        if self.options.get('corner_failure') == 'continue' and not c.error and plan.get('path'):
            alternative = self.check_return_before_head(c)
            if alternative is not None:
                return alternative
        mandatory = self.require_three_cuts
        if c.error and mandatory and c.count < 3 and c.error.endswith(('_not_observed_or_infeasible','_path_invalidated')):
            # Retry the same obligation against later observations. Keep the measured
            # forward pass for the return; a failed route must never release this corner.
            self.reason = 'waiting_for_current_corner:'+c.error
            self.local._set(self.t,'ROW_END',self.reason)
            refresh = getattr(c,'retry_corner_at',None)
            if refresh is None:
                c.retry_corner_at = self.t+self.options.get('corner_observe_wait_s',3.)
            elif self.t >= refresh:
                c.retry_corner_at = None
                c.retry_measured_stage()
            return dict(path=None,maneuver=None,stop=True,strict_corner=True)
        if c.error:
            if c.stage=='retrace' and c.error=='retrace_not_observed_or_infeasible' and getattr(self,'reverse_rejected',False):
                c.error = 'retrace_outside_confirmed_open_ground'
            self.reason = 'outer_corner_%d_of_3:%s' % (c.count,c.error)
            local_geometry = (c.error.endswith(('_not_observed_or_infeasible','_path_invalidated')) or c.error in
                              ('incomplete_measured_cut','unresolved_terminal_edge','retrace_outside_confirmed_open_ground',
                               'retrace_staging_not_on_measured_pass','bypass_needs_fresh_route'))
            if self.continue_reachable and local_geometry and (not mandatory or c.count == 3):
                alternative = self.mapped_exit(c,c.residual_reason or c.error)
                if alternative is not None:
                    return alternative
                c.stage, c.residual_reason, c.error = 'residual', c.error, ''
                self.corner = None
                self.local.row_end = self.local.maneuver = self.local.edge_prior = self.local.last_edge = None
                self.reason = 'local_corner_residual:'+c.residual_reason
                self.local._set(self.t,'SEEK_CROP',self.reason)
            elif self.options.get('corner_failure','stop') != 'defer':
                self.local._set(self.t,'OBSTACLE_STOP',self.reason)
                if self.phase != 'BLOCKED':
                    self.transition('BLOCKED',self.reason)
            else:
                self.reason += ':deferred'
                self.local._set(self.t,'OBSTACLE_STOP',self.reason)
                self.defer_corner(c)
        else:
            state = 'CORNER' if c.stage in ('turn','done','bypass','residual') else 'OPENING'
            self.reason = 'outer_corner_%d_of_3:%s' % (c.count,c.stage)
            self.local._set(self.t,state,self.reason)
            if c.stage in ('done','residual'):
                self.corner = None
                self.corner_fail_streak = 0
                self.local.row_end = self.local.maneuver = self.local.edge_prior = self.local.last_edge = None
                if c.stage == 'done':
                    self.completed_tasks += 1
                else:
                    self.reason = 'next_edge_after_local_residual'
        return dict(plan,strict_corner=True)

    def local_step(self,t,grid,pose,v,pose_ok,map_ok,pose_reason,map_reason):
        self.t,self.grid,self.pose,self.actual_v = t,grid,pose,v
        if pose_ok and pose is not None:
            self.track(pose)
        if self.corner and pose_ok and map_ok and pose is not None:
            return self.drive_corner()
        pk = getattr(self,'parked',None)
        if pk is not None and pose_ok and map_ok and pose is not None and np.linalg.norm(np.asarray(pose[:2])-pk[0]) < .3 \
                and t-pk[1] < self.options.get('unstick_s',10.):
            return dict(pk[2])    # given up here (unstick): hold that end state until the next re-check
        plan = self.local.step(t,grid,pose,pose_ok,pose_reason,map_ok,map_reason)
        if not pose_ok or not map_ok or pose is None:
            self.forward_poses.clear()
            self.forward_times.clear()
            self.last_forward_sample = None
            return plan
        return plan if plan.get('strict_corner') else self.unstick(t, plan)

    def safe(self, path, near=False, hard=None):
        self.last_eval = None
        self.reverse_rejected = False
        self.last_corridor_rejection = None
        if not path:
            self.last_corridor_rejection = 'no_path'
            return False
        poses, distances = pc.path_poses(path, .25)
        if near:
            k = int(np.argmin(np.linalg.norm(poses[:, :2]-self.pose[:2], axis=1)))
            poses, distances = poses[k:k+25], distances[k:k+25]
        x, y = pc.place(poses, self.geom.keepout_pts)
        values = self.grid.classes_at(x, y)
        if pc.NOT_KNOWN_LUT[values].any():
            self.last_corridor_rejection = 'unobserved_vehicle_footprint'
            self.reverse_rejected = any(sg['gear']<0 for sg in path)
            return False
        if self.target_point is not None and ((values == pc.RICE) & ~self.target_crop_mask(x, y)).any():
            self.last_corridor_rejection = 'crop_outside_requested_field'
            return False
        blocked = (values == pc.BLOCKED).sum(1)
        escaping = False
        if blocked.any():
            # Escape, same rule as the local planner: a vehicle that already overlaps impassable cells may
            # leave without overlapping more of them within escape_relax_m, and with none after that.
            X0, Y0 = pc.place([tuple(self.pose)], self.geom.keepout_pts)
            n0 = int((self.grid.classes_at(X0, Y0) == pc.BLOCKED).sum())
            if not n0:
                self.last_corridor_rejection = 'blocked_vehicle_footprint'
                return False
            B = self.local.B
            floor = n0 + max(2, math.ceil(B['escape_tolerance']*n0))
            s0 = distances - distances[0]
            if (blocked[s0 > B['escape_relax_m']] > 0).any() or (blocked > floor).any():
                self.last_corridor_rejection = 'blocked_escape_envelope'
                return False
            escaping = True
        if near:
            return True
        # Preserve the original obstacle clearance constraint as well (escape floor while leaving).
        self.last_eval = pc.evaluate_path(self.grid, self.geom, path, self.cfg, hard,
                                          self.local.floor if escaping else None, self.local._relax() if escaping else 0.)
        self.reverse_rejected = self.last_eval['reverse_unconfirmed']
        return self.last_eval['feasible']

    def assess(self, path):
        """The path's evaluation (cost, crushed_m2, ...) when it passes safe(), else None."""
        return self.last_eval if self.safe(path) else None

    def hard_here(self):
        B = self.local.B
        return pc.HardBoundary(self.grid, self.pose[0], self.pose[1], B['window_half_m'], self.local.clearance)

    def route_path(self, pose, goal, kind='ROUTE'):
        """planning_core.route_hops checked like any connection of the mission (observed, clear ground)."""
        for inflate in (None, pc.route_reach(self.geom, self.local.clearance)):
            path = pc.route_hops(self.grid, self.geom, self.cfg, pose, goal, self.local.clearance, kind, inflate)
            if path and self.safe(path):
                path[-1]['stop_at_end'] = True   # a corner approach ends at its base; connect() clears it before a lane
                return path
        return None

    def watch_seeks(self, t):
        """Seeking back and forth in one small area without harvesting (recorded world v8: 100 s of seeks within 13 m,
        20 m² harvested, then no-progress BLOCKED): after seek_loop_count new seek manoeuvres within seek_loop_m in
        seek_loop_s that gained less than seek_loop_gain_m2, avoid that area like a repeated reverse-out."""
        O = self.options
        man = self.local.maneuver
        if not man or man.get('kind') != 'SEEK_CROP' or man.get('id') == getattr(self, 'last_seek_id', None):
            return
        self.last_seek_id = man.get('id')
        p = np.asarray(self.pose[:2], float)
        g = self.coverage
        harvested = float(((g.crop_seen | g.crop_assumed) & g.harvested).sum())*self.grid.cell**2
        seeks = [q for q in getattr(self, 'seeks', []) if t-q[1] < O.get('seek_loop_s', 180.)] + [(p.copy(), t, harvested)]
        near = [q for q in seeks if np.linalg.norm(q[0]-p) < O.get('seek_loop_m', 15.)]
        if len(near) >= O.get('seek_loop_count', 4) and harvested-near[0][2] < O.get('seek_loop_gain_m2', 30.):
            centre = np.mean([q[0] for q in near], axis=0)
            self.local.avoid = dict(xy=centre, radius=O.get('unstick_avoid_m', 15.), until=t+O.get('unstick_avoid_s', 180.),
                                    seek_min=O.get('unstick_avoid_seek_m', 25.))
            seeks = []
        self.seeks = seeks

    def unstick(self, t, plan):
        """No stop for good: a vehicle that has stood without a plan for unstick_s (wedged against a ridge, every
        candidate in the keep-out band) reverses up to unstick_m along the track it has just driven forward -- ground
        it really drove -- and the planners start again from there."""
        O = self.options
        self.watch_seeks(t)
        # stuck = no displacement, whatever the planners claim (a plan that appears for a tick and is dropped again
        # never moved the synthetic obstacle field's vehicle for 180 s)
        p = np.asarray(self.pose[:2], float)
        anchor = getattr(self, 'still_at', None)
        if anchor is None or np.linalg.norm(p-anchor[0]) > .3:
            self.still_at = (p.copy(), t)
            return plan
        if self.local.state == 'IDLE' and self.local.reason.startswith('局部地图中没有可达'):
            return plan     # nothing left to reach: standing is the end of the work, not a stall
        if t-anchor[1] < O.get('unstick_s', 10.):
            return plan
        radius = O.get('unstick_avoid_m', 15.)
        gave_up = '局部地图中没有可达的未收作物边（此处反复卡住 %d 次，已放弃，余下作物不可达）' % O.get('unstick_give_up', 4)
        if any(np.linalg.norm(p-g) < radius for g in self.gave_up):
            # given up here: no further reverse-out cycle. Standing still here is the end of the reachable work, not a
            # wait for the next edge (synthetic obstacle field v13: 170 s labelled as that wait): say so, and hold it
            # between re-checks every unstick_s (local_step) instead of a planner state flicker
            if plan.get('stop') or not plan.get('path'):
                self.local._set(t, 'IDLE', gave_up)
                self.parked = (p.copy(), t, dict(plan, path=None, maneuver=None, stop=True))
                return self.parked[2]
            return plan
        if sum(1 for u in getattr(self, 'unsticks', []) if t-u[1] < 900. and np.linalg.norm(u[0]-p) < radius) >= O.get('unstick_give_up', 4):
            # reverse-outs keep bringing the vehicle back to the same place (synthetic obstacle field: a 41 s, later a
            # 230 s cycle with no harvest): what is left here is unreachable. Given up for good -- no reverse-out, no
            # seek target and no corner there any more -- independent of the avoid timer
            self.gave_up.append(p.copy())
            self.local.avoid = dict(xy=p.copy(), radius=radius, until=float('inf'), seek_min=O.get('unstick_avoid_seek_m', 25.))
            self.local._set(t, 'IDLE', gave_up)
            self.still_at = (p.copy(), t)
            return dict(plan, path=None, maneuver=None, stop=True)
        # candidates: back along the driven track (unstick_m, half, 2 m), then straight back along the heading;
        # the first one that passes the mission check (escape rule if the body already overlaps impassable cells)
        cands = []
        if len(self.trail) >= 2:
            pts_all = np.array(self.trail)[::-1]
            s_all = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts_all, axis=0), axis=1))]
            for L in (O.get('unstick_m', 8.), O.get('unstick_m', 8.)/2, 2.):
                pts = pts_all[s_all <= L]
                if len(pts) >= 3 and np.linalg.norm(pts[-1]-pts[0]) >= 1.:
                    d = np.diff(pts, axis=0)
                    yaw = np.r_[math.atan2(-d[0, 1], -d[0, 0]), np.arctan2(-d[:, 1], -d[:, 0])]  # forward heading
                    cands.append((float(s_all[len(pts)-1]), pts, yaw))
        h = float(self.pose[2])
        straight = p - np.arange(0., 2.01, .2)[:, None]*np.array([math.cos(h), math.sin(h)])
        cands.append((2., straight, np.full(len(straight), h)))
        back = None
        for length, pts, yaw in cands:
            trial = pc.segment(pts, yaw, -1, False, self.cfg['control']['v_reverse'], 'UNSTICK')
            trial['stop_at_end'] = True
            if self.safe([trial]):
                back = trial
                break
        if back is None:
            self.unstick_declined = getattr(self, 'unstick_declined', 0)+1
            if '倒车退出不可行' not in self.local.reason:
                self.local.reason += ' · 倒车退出不可行（%d 条候选都不安全）' % len(cands)
            return plan
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(back['xy'], axis=0), axis=1))]
        pts, yaw = back['xy'], back['yaw']
        self.still_at = None
        self.local.row_end = self.local.maneuver = None
        # the same place again and again (synthetic narrow headland: 6 reverse-outs at one corner): avoid it for a
        # while and look for crop farther away
        here = [u for u in getattr(self, 'unsticks', []) if t-u[1] < 300. and np.linalg.norm(u[0]-p) < 15.]
        self.unsticks = [u for u in getattr(self, 'unsticks', []) if t-u[1] < 300.] + [(p.copy(), t)]
        if len(here) >= O.get('unstick_avoid_after', 2):
            self.local.avoid = dict(xy=p.copy(), radius=O.get('unstick_avoid_m', 15.), until=t+O.get('unstick_avoid_s', 180.),
                                    seek_min=O.get('unstick_avoid_seek_m', 25.))
        self.unstick_done = getattr(self, 'unstick_done', 0)+1
        self.local._set(t, 'SEEK_CROP', '原地无可行计划 %.0f s：沿刚走过的轨迹倒退 %.1f m 后重新规划' % (
            O.get('unstick_s', 10.), float(s[-1])))
        self.local.maneuver = dict(kind='SEEK_CROP', path=[back], seg=0, eval=None, radius=0., word='UNSTICK',
                                   candidates=0, feasible=1, target_heading=float(yaw[-1]), id=-1, created=t,
                                   info={}, checked=t, hold=True)
        return dict(plan, path=[back], maneuver=self.local.maneuver, stop=False)

    def connect_steps(self, task, route=True, hard=None):
        """Connection to a lane: of the Reeds–Shepp candidates that are observed and clear, the cheapest by the local
        planner's path cost (length, reverse, gear changes, crushed crop, raised header over crop), not the shortest;
        a direct connection that does not exist, or crushes more than route_crush_m2, is compared with a route
        over observed ground (route_path). A generator: yields None between candidate checks once the tick's slice
        is spent (slice_spent), returns the connection (or None)."""
        O = self.options
        start, end = task['start'], task['end']
        length = np.linalg.norm(end[:2]-start[:2])
        starts = [start]
        lead = O.get('short_lane_lead_in_m', 3.)
        if length < O.get('short_lane_m', 5.) and lead > 0:
            # A short (residual) lane leaves no room to settle the lateral offset of the connection: enter it
            # lead metres earlier along the lane where that run-in is observed and clear.
            d = (end[:2]-start[:2])/max(length, 1e-6)
            starts.insert(0, np.r_[start[:2]-lead*d, start[2]])
        # The connection and the first lane_check_m of the lane must be observed and clear now; the rest of a
        # lane through the not yet seen interior is checked as the camera reveals it (execute_tasks, near).
        head_m = O.get('lane_check_m', 10.)
        hard = hard if hard is not None else self.hard_here()

        def head_of(path):
            lane = path[-1]
            k = int(np.searchsorted(lane['s'], head_m)) + 1
            return path[:-1] + [dict(lane, xy=lane['xy'][:k], yaw=lane['yaw'][:k], s=lane['s'][:k]) if k < len(lane['s']) else lane]

        best = None
        for s0 in starts:
            n = max(2, math.ceil(np.linalg.norm(end[:2]-s0[:2])/.15)+1)
            straight = pc.segment(np.linspace(s0[:2], end[:2], n), np.full(n, s0[2]),
                                  1, True, self.cfg['control']['v_harvest'], task['kind'])
            straight['stop_at_end'] = True
            candidates = []
            if np.linalg.norm(self.pose[:2]-s0[:2]) < .25 and abs(pc.wrap(self.pose[2]-s0[2])) < .15:
                candidates.append([straight])
            for radius in self.cfg['planning']['turn_radii_m']:
                for words in pc.reeds_shepp(self.pose, s0, radius)[:6]:
                    runs = pc.sample_segments(words, self.pose, radius, step=.15)
                    path = [pc.segment(r['xy'], r['yaw'], r['gear'], True,
                        self.cfg['control']['v_reverse'] if r['gear']<0 else self.cfg['control']['v_turn_cut'],
                        'CONNECT') for r in runs]+[straight]
                    candidates.append(path)
            candidates.sort(key=lambda p: sum(s['s'][-1] for s in p))
            found = 0
            for path in candidates:
                ok = self.safe(head_of(path), hard=hard)
                ev = self.last_eval
                if self.slice_spent():
                    yield None
                if ok:
                    if best is None or ev['cost'] < best[1]['cost']:
                        best = (path, ev)
                    found += 1
                    if found >= O.get('connect_evaluate', 3):
                        break
            if best is not None:
                break
        if route and (best is None or best[1]['crushed_m2'] > self.cfg['planning'].get('route', {}).get('crush_m2', 10.)):
            s0 = starts[0]
            if self.slice_spent():
                yield None
            hops = self.route_path(self.pose, s0)
            if hops is not None:
                hops[-1]['stop_at_end'] = False
                n = max(2, math.ceil(np.linalg.norm(end[:2]-s0[:2])/.15)+1)
                straight = pc.segment(np.linspace(s0[:2], end[:2], n), np.full(n, s0[2]),
                                      1, True, self.cfg['control']['v_harvest'], task['kind'])
                straight['stop_at_end'] = True
                path = hops + [straight]
                if self.safe(head_of(path), hard=hard) and (best is None or self.last_eval['cost'] < best[1]['cost']):
                    best = (path, self.last_eval)
        if best is None:
            return None
        return dict(path=best[0], seg=0, task=task, checked=self.t, entered=self.t, cost=best[1]['cost'],
                    crushed_m2=best[1]['crushed_m2'], last_pose=np.array(self.pose[:2], copy=True), moved=self.t)

    def connect(self, task, route=True, hard=None):
        """connect_steps in one call."""
        steps = self.connect_steps(task, route, hard)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def slice_spent(self):
        """The planning tick's share for choosing (connect_slice_s) is used up: choose goes on next tick."""
        s, c = self.options.get('connect_slice_s'), self.choosing
        return s is not None and c is not None and time.perf_counter()-c['tick_t0'] >= s

    def reverse_lane(self, task):
        lo, hi, v, h = task['lane']
        r = self.lane(-hi, -lo, -v, pc.wrap(h+math.pi), task['kind'])
        r['lane'] = (-hi, -lo, -v, pc.wrap(h+math.pi))
        return r

    def choose(self):
        """Next lane by connection cost: of the connect_choices lanes nearest the vehicle, in either direction, the
        cheapest feasible direct connection. A forward U-turn into a lane far enough away costs less than a
        reversing fishtail into the neighbouring one (crushed crop and gear changes), so lanes are skipped where the
        headland allows. Without any direct connection the nearest lane gets a route.
        On the vehicle a plan must come within timing.plan_timeout_s, so the candidate checks go on over successive
        ticks while the vehicle holds, connect_slice_s of each tick (the choice is the one a single pass makes).
        Connections start where the vehicle stands still: planned from a moving pose (the boundary closing mid-turn)
        the vehicle stopped off the start, and the reverse guard held it there. Returns (task, active), or None while
        still connecting."""
        if abs(self.actual_v) >= .03:
            self.choosing = None
            return None
        c = self.choosing
        if c is not None and (any(not any(q is task for q in self.queue) for task in c['tasks'])
                              or np.linalg.norm(np.asarray(self.pose[:2])-c['pose'][:2]) > .1
                              or abs(pc.wrap(self.pose[2]-c['pose'][2])) > .05):
            c = None                                     # the queue changed or the vehicle moved: start again
        if c is None:
            here = np.asarray(self.pose[:2])
            def reach(q):
                ends = [q['start'][:2]] + ([q['end'][:2]] if 'lane' in q else [])
                return min(np.linalg.norm(np.asarray(e)-here) for e in ends)
            pool = [i for i, q in enumerate(self.queue) if q['kind'] == 'HEADLAND'] or range(len(self.queue))
            order = sorted(pool, key=lambda i: reach(self.queue[i]))[:max(1, self.options.get('connect_choices', 3))]
            tasks = [self.queue[i] for i in order]
            c = self.choosing = dict(pose=np.array(self.pose, float), tasks=tasks,
                                     steps=self.choose_steps(tasks, self.hard_here()))
        c['tick_t0'] = time.perf_counter()
        try:
            next(c['steps'])
            return None                                  # this tick's slice is spent
        except StopIteration as done:
            self.choosing = None
            queued, task, active = done.value
            self.drop_task(queued)
            return task, active

    def choose_steps(self, tasks, hard):
        """choose's search as a generator; returns (queued task, task to run, active connection or None)."""
        best = None
        for task in tasks:
            for t in ([task, self.reverse_lane(task)] if 'lane' in task else [task]):
                active = yield from self.connect_steps(t, False, hard)
                if active is not None and (best is None or active['cost'] < best[1]['cost']):
                    best = (task, active)
        if best is not None and best[1]['crushed_m2'] <= self.cfg['planning'].get('route', {}).get('crush_m2', 10.):
            return best[0], best[1]['task'], best[1]
        task = best[0] if best is not None else tasks[0]
        active = yield from self.connect_steps(best[1]['task'] if best is not None else task, True, hard)
        if active is None and self.continue_reachable and 'lane' in task:
            active = yield from self.connect_steps(self.reverse_lane(task), True, hard)
        return task, task, active

    def drop_task(self, task):
        for i, q in enumerate(self.queue):
            if q is task:
                del self.queue[i]
                return

    def next_task(self):
        """Opening cuts run in their order (each one swath further into the crop); otherwise the task whose
        start is nearest the vehicle, so lanes chain locally instead of crossing the field between pieces."""
        if len(self.queue) < 2:
            return self.queue.popleft()
        here = np.asarray(self.pose[:2])
        k = int(np.argmin([np.linalg.norm(np.asarray(q['start'][:2])-here) for q in self.queue]))
        self.queue.rotate(-k)
        task = self.queue.popleft()
        self.queue.rotate(k)
        return task

    def cells_on_lane(self, task, points):
        local = pc.to_vehicle(task['start'], points)
        length = np.linalg.norm(np.asarray(task['end'])[:2] - np.asarray(task['start'])[:2])
        margin = self.grid.cell / 2
        return ((local[:, 0] >= self.geom.cutter_x - margin)
                & (local[:, 0] <= length + self.geom.cutter_x + margin)
                & (local[:, 1] >= self.geom.right_end - margin)
                & (local[:, 1] <= self.geom.left_end + margin))

    def retry_cleanup_tasks(self, target, heading, retry_lanes):
        """Retain the original strip layout wherever no rejected cutter pass touched residual crop."""
        points = self.uv(target, 0.)
        hits = np.zeros(len(points), bool)
        for task in retry_lanes:
            hits |= self.cells_on_lane(task, points)
        if not hits.any():
            return None

        labels, _ = ndimage.label(target)
        cell_ids = labels[target]
        affected = np.unique(cell_ids[hits])
        keep = ~np.isin(cell_ids, affected)
        tasks = []
        if keep.any():
            # The original cross-track range fixes strip centres and alternating directions.
            uv = self.uv(target, heading)
            tasks = self.strip_tasks(uv[keep], heading, 'CLEANUP',
                                     lateral_bounds=(uv[:,1].min(), uv[:,1].max()))[0]
        for label in affected:
            island = labels == label
            local_heading = self.lane_heading(island, heading)
            xy = points[cell_ids == label]
            parallel, transverse = 0, 0
            for task in retry_lanes:
                overlap = int(self.cells_on_lane(task, xy).sum())
                angle = task['start'][2] - local_heading
                if abs(math.cos(angle)) >= abs(math.sin(angle)):
                    parallel += overlap
                else:
                    transverse += overlap
            if parallel > transverse:
                local_heading = pc.wrap(local_heading + math.pi / 2)
            tasks += self.strip_tasks(self.uv(island, local_heading), local_heading, 'CLEANUP')[0]
        return tasks

    def reject_reverse_connection(self, plan):
        # This is called only after the live footprint/return-ground check failed on valid inputs.
        if (self.whole_field and self.fully_closed and self.edge_follow and self.continue_reachable
                and self.phase in ('COVERAGE', 'CLEANUP')
                and self.active is not None and plan.get('maneuver') is self.active):
            self.task_failed(self.active['task'], 'reverse_connection_rejected')
            self.active = None

    def residual_cells_accounted(self, cells):
        # A single failed corner must not excuse rice elsewhere in the field.
        y,x = np.nonzero(cells)
        points = (np.column_stack((x,y))+self.coverage.k0+.5)*self.grid.cell
        for corner in self.corners:
            if corner.stage=='residual' and not self.outstanding_corner(corner):
                radius = self.geom.header_front + self.geom.half_width + corner.radius
                points = points[np.linalg.norm(points-corner.xy,axis=1)>radius]
        for task in self.deferred:
            if not len(points):
                break
            if task.get('residual_reason') not in ('connection_infeasible_task_deferred','path_invalidated_by_map') and not (
                    self.edge_follow and task.get('residual_reason') in ('tracking_stalled_task_deferred',
                                                                          'no_progress_task_deferred')):
                continue
            points = points[~self.cells_on_lane(task, points)]
        return not len(points)

    def task_failed(self, task, reason):
        """A task that could not be connected or was stopped while tracking: residual work, not a stop."""
        self.deferred.append(dict(task,residual_reason=reason))
        self.reason = reason

    def execute_tasks(self):
        if self.phase == 'PERIMETER':
            if self.whole_field and (not self.closed or self.outline is None):
                self.transition('ACQUIRE', 'recheck_current_field_boundary')
                return
            if self.corner is None and self.outer_queue:
                if self.corner_fail_streak >= len(self.outer_queue):
                    self.transition('BLOCKED', 'unfinished_outer_corner_before_interior')
                    return
                self.corner = self.outer_queue.popleft()
            if self.corner is not None:
                self.output = self.drive_corner()
                return
            if any(self.outstanding_corner(c) for c in self.corners):
                if self.options.get('corner_failure','stop') == 'stop':
                    self.transition('BLOCKED','unfinished_outer_corner')
                    return
                self.outer_queue.extend(c for c in self.corners if self.outstanding_corner(c))
                return
            reason = ('reachable_perimeter_work_dispatched' if any(c.stage=='residual' for c in self.corners)
                      else 'all_outer_three_cut_turns_executed')
            self.transition('COVERAGE',reason)
            self.queue = deque(self.tasks())
            return
        if self.active:
            a = self.active
            # Revalidate only the remaining segment: already traversed paths need not be replayed.
            if self.t-a['checked'] >= .5:
                a['checked'] = self.t
                if not self.safe(a['path'][a['seg']:], near=True):
                    self.task_failed(a['task'],'path_invalidated_by_map')
                    self.active = None
                    return
            if np.linalg.norm(np.asarray(self.pose[:2])-a['last_pose']) > .1:
                a['last_pose'], a['moved'] = np.array(self.pose[:2], copy=True), self.t
                self.last_progress = self.t
            goal = a['task']['end']
            d = np.array([math.cos(goal[2]), math.sin(goal[2])])
            rel = np.asarray(self.pose[:2]) - goal[:2]
            # Stopped at the end of the lane (the controller halts ~0.15 m short of it). A lateral offset that a
            # short lane could not settle is accepted: crop it left is residual work for the next round.
            at_end = (a['seg']==len(a['path'])-1 and rel @ d > -.5
                      and abs(rel @ np.array([-d[1], d[0]])) < self.geom.half_width
                      and abs(pc.wrap(self.pose[2]-goal[2])) < .5 and abs(self.actual_v) < .03)
            if not at_end and self.t-a['moved'] > self.options.get('stall_s', 20.):
                # tracking stopped short (heading limit, map-gated stop): set the task aside; only repeated
                # stalls without a completed task in between block the mission
                self.active = None
                self.stalls = getattr(self, 'stalls', 0) + 1
                if self.stalls >= self.options.get('stall_limit', 3) and not self.edge_follow:
                    # edge follow: every stalled task is set aside, the flow goes on (residual for the audit)
                    self.transition('BLOCKED', 'tracking_stalled')
                else:
                    self.task_failed(a['task'], 'tracking_stalled_task_deferred')
                return
            if at_end:
                self.completed_tasks += 1
                self.stalls = 0
                self.active = None
                return
            self.output = dict(path=a['path'], maneuver=a, stop=False)
            return
        if self.queue:
            # One connection search at a time (spread over ticks, see choose), finite queue; failed tasks remain
            # explicit.
            picked = self.choose()
            if picked is None:
                return
            task, self.active = picked
            if self.active is None:
                self.task_failed(task, 'connection_infeasible_task_deferred')
            return
        if self.phase == 'COVERAGE':
            self.transition('CLEANUP', 'check_remaining_components')
            self.queue = deque(self.tasks())
            self.deferred.clear()
        else:
            self.transition('AUDIT', 'coverage_queue_exhausted')

    def audit(self):
        self.observe()
        if not self.require_closed_map():
            return
        unfinished = [c for c in self.corners if self.outstanding_corner(c)]
        if unfinished:
            rounds = getattr(self,'corner_rounds',0)
            if self.options.get('corner_failure','stop') == 'stop' or rounds >= self.options.get('corner_retry_rounds', 3):
                self.transition('BLOCKED','unfinished_outer_corner')
                return
            self.corner_rounds = rounds+1
            for c in unfinished:
                c.retry_after = -1e9
            self.corner_fail_streak = 0
            self.outer_queue = deque(sorted(unfinished, key=lambda c: np.linalg.norm(c.base-self.pose[:2])))
            self.transition('PERIMETER','retry_deferred_outer_corners')
            return
        if self.preparation == 'per_corner_three_cuts':
            self.register_perimeter()
            if self.phase == 'BLOCKED':
                return
            if self.outer_queue:
                self.transition('PERIMETER','newly_observed_outer_corners')
                return
        remaining = int((self.mission_crop & ~self.coverage.harvested).sum())
        tolerance = self.options.get('residual_tolerance_m2', 0.)
        open_work = remaining*self.grid.cell**2 > tolerance or \
            self.unknown_inside*self.grid.cell**2 > self.options.get('unknown_tolerance_m2', 0.)
        finish_reason = 'closed_observed_field_harvested_and_stopped'
        if not self.fully_closed or open_work:
            # Rounds continue while they still harvest (a large field is observed and opened as coverage goes);
            # cleanup_rounds rounds in a row without new harvested crop end in an explicit BLOCKED.
            harvested = int((self.mission_crop & self.coverage.harvested).sum())
            gained = (harvested - getattr(self, 'round_harvest', 0))*self.grid.cell**2
            self.round_harvest = harvested
            self.idle_rounds = 0 if gained >= self.options.get('cleanup_min_gain_m2', 2.) else getattr(self, 'idle_rounds', 0)+1
            if self.idle_rounds >= self.options.get('cleanup_rounds', 2):
                if self.continue_reachable and not self.fully_closed:
                    self.transition('ACQUIRE','seek_remaining_observed_boundary')
                    return
                known_residual = (self.continue_reachable and self.fully_closed and not self.unknown_inside
                                  and self.cleanup_round>0 and not self.active and not self.queue and harvested>0
                                  and (self.edge_follow or not getattr(self,'stalls',0))
                                  and self.residual_cells_accounted(self.mission_crop & ~self.coverage.harvested))
                if not known_residual:
                    self.transition('BLOCKED','remaining_crop_unreachable_or_tracking_gap' if self.fully_closed
                                    else 'unobserved_boundary_unreachable')
                    return
                finish_reason = 'reachable_work_complete_with_residual'
            elif not self.fully_closed:
                self.transition('ACQUIRE', 'unobserved_boundary_or_hole')
                return
            else:
                self.cleanup_round += 1
                self.transition('CLEANUP', 'residual_tasks_require_actual_coverage')
                self.queue = deque(self.tasks())
                self.deferred.clear()
                return
        angular_still = self.last_pose is not None and abs(pc.wrap(self.pose[2]-self.last_pose[2])) < .002
        if abs(self.actual_v) < .02 and angular_still:
            if self.stop_since is None:
                self.stop_since = self.t
            elif self.t-self.stop_since >= .6:
                self.transition('COMPLETE',finish_reason)
        else:
            self.stop_since = None
