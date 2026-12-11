"""Planning in its own process (spawn): map deltas, regularization, local planner / whole-field mission.

scipy.ndimage and large numpy operations hold the GIL for tens to hundreds of milliseconds; in the ROS
process they would delay the 20 Hz command timer and the C8/pose/map callbacks past their freshness
limits. The ROS node therefore keeps only I/O, the drive gate and the controller (CommandCore) and talks
to this process through queues. Request/response: one 'tick' in flight, so plans are never queued up.
"""
from collections import deque
import multiprocessing as mp
import os
import queue
import time
import traceback
from pathlib import Path
import numpy as np


def _serve(config, vehicle, mission, inbox, outbox, field_map_dir, surveyed_boundary=''):
    try:
        _serve_loop(config, vehicle, mission, inbox, outbox, field_map_dir, surveyed_boundary)
    except Exception:
        outbox.put(('error', traceback.format_exc()))


def _serve_loop(config, vehicle, mission, inbox, outbox, field_map_dir, surveyed_boundary=''):
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    from autohar_planning_core.walking import WalkingCore
    from autohar_planning_core import native        # C++ hot loops, compiled on first use (or the Python reference)
    from .surveyed_boundary import SurveyedBoundary
    survey = SurveyedBoundary(surveyed_boundary) if surveyed_boundary else None
    if survey and mission != 'whole_field':
        raise ValueError('surveyed boundary requires whole_field mission')
    core = WalkingCore(config, vehicle, mission=mission)
    grid = core.grid
    grid.path_diagnostics = deque(maxlen=64)
    if core.field is not None and core.field.edge_follow:
        core.field.headland_table(grid)   # before the first tick, not inside one (plan_timeout_s)
    outbox.put(('grid', grid.k0.copy(), grid.shape, grid.cell))
    from .field_maps import AmbiguousField, FieldMaps, datum
    from autohar_planning_core.field_outline import contains
    reach = config.get('field_mission', {}).get('field_entry_reach_m', 8.)
    catalog = FieldMaps(field_map_dir, reach) if field_map_dir and core.field and not survey else None
    target_lla = config.get('field_mission', {}).get('target_lla')
    if target_lla is not None:
        from pkg_harvester_localization.gnss_parser import lla_to_enu
        target_lla = datum(target_lla)
        if not core.field:
            raise ValueError('field_target_lla requires a whole_field mission')
    origin, restored_origin = None, None
    lookup_pending, restored, resume_verified = True, False, False
    saved_ground = None
    plan_id, last = 0, None
    last_save_ms = None
    diagnostic_context = {}
    from .fault_recording import PlannerSnapshots
    snapshots = PlannerSnapshots(lambda directory, detail: outbox.put(('diagnostic_error', directory, detail)))
    while True:
        msg = inbox.get()
        received_ns = time.monotonic_ns()
        kind = msg[0]
        if kind == 'stop':
            snapshots.close()
            break
        try:
            if kind == 'reference':
                new_origin = datum(msg[1])
                if (survey or target_lla) and origin is not None and not np.allclose(origin, new_origin, rtol=0., atol=1e-8):
                    raise ValueError('georeferenced job GNSS datum changed')
                first_reference = origin is None
                origin = new_origin
                if target_lla and first_reference:
                    core.field.target_point = np.asarray(lla_to_enu(*target_lla, origin)[:2])
                if survey and first_reference:
                    from autohar_planning_core.surveyed_grid import SurveyedGrid
                    ring = survey.local_ring(origin)
                    if target_lla and not contains(ring, core.field.target_point):
                        raise ValueError('requested_target_outside_surveyed_field')
                    grid = core.grid = SurveyedGrid(ring, survey.identity, vehicle.get('input_sha256', ''))
                    # Visual regularization must never infer progress or soften the measured bank.
                    core.reg_cfg = dict(enabled=False)
                    core.field.set_outline(ring, ring[0], 'surveyed', survey.field_id)
                    lookup_pending = False
                if restored_origin is not None and not np.allclose(origin, restored_origin, rtol=0., atol=1e-8):
                    raise ValueError('checkpoint GNSS datum mismatch')
            elif kind == 'restore':
                with np.load(msg[1], allow_pickle=False) as saved:
                    if str(saved.get('progress_source', '')) == 'surveyed_boundary' and not survey:
                        raise ValueError('surveyed checkpoint requires surveyed_boundary parameter')
                    if survey and origin is None:
                        raise ValueError('surveyed checkpoint requires navigation reference first')
                    if 'geodetic_origin' in saved:
                        restored_origin = datum(saved['geodetic_origin'])
                        if origin is not None and not np.allclose(origin, restored_origin, rtol=0., atol=1e-8):
                            raise ValueError('checkpoint GNSS datum mismatch')
                    grid.restore(saved, msg[2])
                    restored = True
                    old = grid.overview()
                    saved_ground = old.k0.copy(), old.cell, (old.cls <= 3) | old.harvested
                    if core.field and 'field_entry' in saved:
                        core.field.entry = saved['field_entry'].copy()
                        if 'field_seed' in saved:
                            core.field.seed = saved['field_seed'].copy()
                        if 'field_ring' in saved:
                            core.field.set_outline(saved['field_ring'], core.field.entry, 'surveyed' if survey else 'checkpoint',
                                                   str(saved['field_id']))
                        else:
                            core.field.map_source = 'surveying'
                    core.outer_policy.restore_corners(saved.get('outer_corners'))
            elif kind == 'save':
                save_started = time.monotonic_ns()
                destination = Path(msg[1])
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix('.writing.npz')
                state = grid.snapshot(msg[2])
                if origin is not None:
                    state['geodetic_origin'] = origin
                if core.field and core.field.entry is not None:
                    state['field_entry'] = core.field.entry
                    if core.field.seed is not None:
                        state['field_seed'] = core.field.seed
                    if core.field.outline is not None:
                        state.update(field_ring=core.field.outline, field_id=core.field.field_id)
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, outer_corners=core.outer_policy.checkpoint(), **state)
                os.replace(temporary, destination)
                last_save_ms = (time.monotonic_ns()-save_started)/1e6
            elif kind == 'diagnostic':
                # Capture between planning requests; background writer owns the detached arrays.
                try:
                    snapshots.submit(msg[1],grid,last,diagnostic_context,msg[2])
                except Exception:
                    outbox.put(('diagnostic_error',str(msg[1]),traceback.format_exc()))
            elif kind == 'resume':
                core.outer_policy.resume()
                lookup_pending = True
            elif kind == 'seg':
                # controller progress on the last plan (same dict object as planner.maneuver / mission task)
                if last and last[0] == msg[1] and last[1].get('maneuver'):
                    last[1]['maneuver']['seg'] = msg[2]
            elif kind == 'tick':
                _, t, deltas, pose, v, pose_ok, map_ok, active, harvest, stamp = msg[:10]
                requested_ns = msg[10] if len(msg)>10 else None
                grid.path_diagnostics.clear()
                diagnostic_context = dict(started_unix_ns=time.time_ns(),tick_s=t,sample_time_s=stamp,
                    pose=pose,velocity=v,pose_ok=pose_ok,map_ok=map_ok,active=active,
                    input_deltas=[dict(rows=len(r),available_s=a,ground_z=z) for r,a,z in deltas])
                waiting_ref = bool((catalog or survey or target_lla) and origin is None)
                if pose_ok and pose is not None and active and core.field and lookup_pending and not waiting_ref:
                    field = core.field
                    if restored and not resume_verified:
                        if target_lla and field.outline is not None and not contains(field.outline, field.target_point):
                            raise ValueError('requested_target_outside_resume_field')
                        if field.outline is not None:
                            at_job = contains(field.outline, pose) or np.linalg.norm(np.asarray(pose[:2])-field.entry) <= reach
                        else:
                            old_k0, cell, ground = saved_ground
                            x, y = np.floor(np.asarray(pose[:2])/cell).astype(int)-old_k0
                            at_job = bool(0 <= x < ground.shape[1] and 0 <= y < ground.shape[0] and ground[y, x])
                            at_job |= field.entry is not None and np.linalg.norm(np.asarray(pose[:2])-field.entry) <= reach
                        if not at_job:
                            raise ValueError('vehicle_outside_requested_resume_field')
                        resume_verified = True
                    if catalog and field.outline is None and not restored:
                        try:
                            if target_lla:
                                match = catalog.find(origin, field.target_point, allow_entry=False)
                                if match and not (contains(match[1], pose) or np.linalg.norm(np.asarray(pose[:2])-match[2]) <= reach):
                                    raise ValueError('vehicle_outside_requested_catalog_field')
                            else:
                                match = catalog.find(origin, pose)
                        except AmbiguousField:
                            field.t = t
                            field.transition('BLOCKED', 'ambiguous_geographic_field_match')
                            match = None
                        if match is not None:
                            field_id, ring, entry = match
                            field.set_outline(ring, entry, 'catalog', field_id)
                    lookup_pending = False
                if pose_ok and pose is not None:
                    grid.follow(pose)
                delta_started = time.monotonic_ns()
                for rows, avail_s, ground_z in deltas:
                    core.apply_delta(rows, avail_s, ground_z)
                delta_ms = (time.monotonic_ns()-delta_started)/1e6
                local_stamp = grid.local_observation(pose) if pose_ok and pose is not None else None
                map_ok = map_ok and local_stamp is not None and -.05 <= t-local_stamp < config['timing']['map_stale_s']
                survey_reason = ''
                if survey:
                    if waiting_ref:
                        survey_reason = 'waiting_for_geodetic_origin'
                    elif not survey.confirmed:
                        survey_reason = 'surveyed_alignment_unconfirmed'
                    elif not pose_ok or pose is None or not contains(grid.ring, pose):
                        survey_reason = 'vehicle_outside_surveyed_boundary_or_pose_unavailable'
                    map_ok = bool(map_ok and not survey_reason)
                started = time.monotonic()
                plan_started_ns = time.monotonic_ns()
                plan = core.plan_step(t, pose, v, pose_ok and not (survey and waiting_ref), map_ok,
                    mission_active=active and not waiting_ref and not survey_reason, sample_time=stamp)
                plan_done_ns = time.monotonic_ns()
                if (catalog and origin is not None and core.field.outline is not None and not core.field.field_id
                        and core.field.boundary_accounted and core.field.phase != 'BLOCKED'):
                    core.field.field_id = catalog.register(origin, core.field.outline, core.field.entry)
                    core.field.report['field_id'] = core.field.field_id
                plan_id += 1
                last = (plan_id, plan)
                corridor_stamp=grid.corridor_observation(pose,plan,core.geom.half_width) if pose_ok and pose is not None else None
                info = dict(corridor_observed_s=corridor_stamp,local_observed_s=local_stamp, local_map_ready=bool(map_ok), grid_shifts=grid.shifts,
                            history_ready=not core.field or (not lookup_pending and not waiting_ref
                                and core.field.reason != 'ambiguous_geographic_field_match'),
                            state=core.field.phase if core.field else core.planner.state,
                            reason=core.field.reason if core.field else core.planner.reason,
                            local=dict(state=core.planner.state, reason=core.planner.reason), native=native.status,
                            field=dict(core.field.report) if core.field else dict(outer_corners=[c.report() for c in core.outer_policy.corners], blocked=core.outer_policy.phase=='BLOCKED', reason=core.outer_policy.reason),
                            plan_ms=(time.monotonic() - started) * 1e3, reg_ms=core.reg_info.get('ms'))
                if waiting_ref:
                    info.update(state='CHECK_MAP', reason='waiting_for_geodetic_origin')
                if survey:
                    info['surveyed_boundary'] = survey.status()
                    if not waiting_ref:
                        info['surveyed_boundary'].update(
                            unharvested_m2=float(np.count_nonzero(grid.domain & ~grid.harvested)*grid.cell**2),
                            harvested_m2=float(np.count_nonzero(grid.domain & grid.harvested)*grid.cell**2))
                    if survey_reason:
                        info.update(state='CHECK_MAP', reason=survey_reason, history_ready=False)
                h = None
                harvest_started = time.monotonic_ns()
                if harvest:
                    changed = np.asarray(list(grid.changed),dtype=np.int64).reshape(-1,2)
                    grid.changed.clear()
                    h = (changed,*grid.world_harvest())
                    if survey and not waiting_ref:
                        h += (grid.world_progress(),)
                harvest_ms = (time.monotonic_ns()-harvest_started)/1e6
                diagnostic_context['completed_unix_ns'] = time.time_ns()
                response_ns = time.monotonic_ns()
                info['timing'] = dict(requested_mono_ns=requested_ns,response_ready_mono_ns=response_ns,
                    input_queue_ms=(received_ns-requested_ns)/1e6 if requested_ns is not None else None,
                    pre_plan_ms=(plan_started_ns-received_ns)/1e6,plan_step_ms=(plan_done_ns-plan_started_ns)/1e6,
                    post_plan_ms=(response_ns-plan_done_ns)/1e6,apply_delta_ms=delta_ms,
                    harvest_snapshot_ms=harvest_ms,last_checkpoint_ms=last_save_ms)
                outbox.put(('plan', plan_id, plan, info, h))
        except Exception:
            outbox.put(('error', traceback.format_exc()))


class PlanningProcess:
    def __init__(self, config, vehicle, mission, field_map_dir='', surveyed_boundary=''):
        ctx = mp.get_context('spawn')
        self.inbox, self.outbox = ctx.Queue(), ctx.Queue()
        self.process = ctx.Process(target=_serve, args=(config, vehicle, mission, self.inbox, self.outbox, field_map_dir, surveyed_boundary),
                                   name='walking-planner', daemon=True)
        self.process.start()
        try:
            reply = self.outbox.get(timeout=60.)
            if reply[0] != 'grid':
                raise RuntimeError('planner process failed to start: %r' % (reply,))
        except Exception:
            self.close()
            raise
        _, self.k0, self.shape, self.cell = reply

    def send(self, *msg):
        self.inbox.put(msg)

    def receive(self, timeout):
        try:
            return self.outbox.get(timeout=timeout)
        except queue.Empty:
            return None

    def alive(self):
        return self.process.is_alive()

    def close(self, timeout=5.):
        try:
            self.inbox.put(('stop',))
            self.process.join(timeout)
        finally:
            if self.process.is_alive():
                self.process.terminate()
