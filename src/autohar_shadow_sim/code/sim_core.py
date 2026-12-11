"""Recorded-data shadow simulation around the shared vehicle loop (autohar_planning_core.walking.WalkingCore):
causal inputs -> WalkingCore.plan_step (map deltas with LiDAR height consistency, regularization,
executed-passage history, planner) -> WalkingCore.control_step -> log (and optional render).
The planning/control code is the one the vehicle runtime runs; only the inputs (recorded) differ.

Clock: original receipt (recorder) time, the same timeline as the replay video.
At tick tau only these are visible:
  * poses whose emit receipt time <= tau (latest one, extrapolated by its age),
  * map deltas whose modelled availability <= tau,
  * the executed sweep of the actual vehicle up to tau.
"""
import bisect
import heapq
import json
import math
import time
from collections import deque

import numpy as np

import planning_core as pc          # alias of autohar_planning_core.planning_core
from autohar_planning_core.walking import WalkingCore


def r3(x):
    return None if x is None else round(float(x), 3)


class SimCore:
    def __init__(self, cfg, navcfg, start_ns, bounds, reference_state, out, renderer=None):
        self.cfg = cfg
        self.navcfg = navcfg
        self.start = int(start_ns)
        self.reference_state = reference_state
        self.core = WalkingCore(cfg, navcfg['vehicle_geometry'], bounds, mission=cfg.get('sim_mission', 'first_corner'))
        self.geom = self.core.geom
        self.grid = self.core.grid
        self.planner = self.core.planner
        self.renderer = renderer
        self.out = out
        self.log = (out / 'ticks.jsonl').open('w')
        self.pose_stamps, self.pose_emit, self.pose_rows = [], [], []
        self.quality_stamps, self.quality = [], []
        self.cache = {}
        self.queue = []
        self.seq = 0
        self.tick_index = 0
        self.prev_pose = None
        self.last_body_mark = None
        self.trail = deque(maxlen=900)
        self.map_latency = deque(maxlen=50)
        self.last_map_info = None
        self.counts = dict(deltas_applied=0, ticks=0)
        self.timings = dict(plan=deque(maxlen=50), ctrl=deque(maxlen=50))
        self.camera = None
        self.ground_z = None          # vehicle ground height (C) of the latest pose: reference for carved tall objects

    # ------------------------------------------------------------ inputs
    def add_pose(self, stamp, chain, p, q, emit_ns):
        if self.pose_stamps and stamp <= self.pose_stamps[-1]:
            return
        self.pose_stamps.append(int(stamp))
        self.pose_emit.append(int(emit_ns))
        self.pose_rows.append((int(stamp), int(chain), np.asarray(p, float), np.asarray(q, float)))

    def add_quality(self, stamp, eligible, reason):
        if self.quality_stamps and stamp <= self.quality_stamps[-1]:
            return
        self.quality_stamps.append(int(stamp))
        self.quality.append((bool(eligible), str(reason)))

    def pose_emitted_after(self, stamp_ns):
        """Receipt time at which a pose at/after stamp_ns had been emitted (bracketing support)."""
        i = bisect.bisect_left(self.pose_stamps, stamp_ns)
        return self.pose_emit[i] if i < len(self.pose_emit) else None

    def add_map_delta(self, rows, available_ns, info):
        heapq.heappush(self.queue, (int(available_ns), self.seq, rows, info))
        self.seq += 1

    # ------------------------------------------------------------ pose
    def _c_pose(self, i):
        if i not in self.cache:
            s, chain, p, q = self.pose_rows[i]
            ref = self.reference_state(s, chain, p, q, self.navcfg)
            c = ref['points']['vehicle']
            self.cache[i] = (float(c[0]), float(c[1]), float(ref['yaw_rad']), chain, s, float(c[2]))
            if len(self.cache) > 4000:
                for k in sorted(self.cache)[:2000]:
                    del self.cache[k]
        return self.cache[i]

    def pose_at(self, tau):
        T = self.cfg['timing']
        i = bisect.bisect_right(self.pose_emit, tau) - 1
        if i < 1:
            return None, '尚无融合定位输出'
        x1, y1, yaw1, chain, s1, z1 = self._c_pose(i)
        age = (tau - s1) / 1e9
        if age > T['pose_extrapolation_max_s']:
            return None, '定位输出中断 %.1f s' % age
        j = max(0, min(i - 1, bisect.bisect_left(self.pose_stamps, s1 - 200_000_000)))
        x0, y0, yaw0, chain0, s0, _ = self._c_pose(j)
        v = w = 0.
        fresh_chain = chain0 != chain or s1 - s0 < 50_000_000
        if not fresh_chain:
            dt = (s1 - s0) / 1e9
            v = ((x1 - x0) * math.cos(yaw1) + (y1 - y0) * math.sin(yaw1)) / dt
            w = pc.wrap(yaw1 - yaw0) / dt
        yaw = yaw1 + w * age
        mid = yaw1 + w * age / 2
        x = x1 + v * age * math.cos(mid)
        y = y1 + v * age * math.sin(mid)
        q_ok, q_reason = True, '无质量门控记录（保存轨迹模式）'
        if self.quality_stamps:
            k = bisect.bisect_right(self.quality_stamps, s1) - 1
            if k >= 0:
                q_ok, q_reason = self.quality[k]
            else:
                q_ok, q_reason = False, '定位质量尚未评估'
        return dict(x=x, y=y, z=z1, yaw=yaw, v=v, w=w, chain=chain, stamp=s1, age=age, quality_ok=q_ok,
                    quality_reason=q_reason, fresh_chain=fresh_chain), None

    # ------------------------------------------------------------ executed history
    def _executed(self, pose, t):
        """Executed history (diagnostic tools): the shared loop's executed-passage policy."""
        self.core.record_motion(t, (pose['x'], pose['y'], pose['yaw']))

    @property
    def ctrl(self):
        return self.core.controller

    @property
    def reg_info(self):
        return self.core.reg_info

    # ------------------------------------------------------------ tick
    def tick(self, tau):
        t = (tau - self.start) / 1e9
        applied = 0
        while self.queue and self.queue[0][0] <= tau:
            avail, _, rows, info = heapq.heappop(self.queue)
            self.core.apply_delta(rows, (avail - self.start) / 1e9, self.ground_z)
            self.map_latency.append((avail - info['image_record_ns']) / 1e9)
            self.last_map_info = dict(info, available_s=(avail - self.start) / 1e9)
            applied += 1
        self.counts['deltas_applied'] += applied
        T = self.cfg['timing']
        pose, pose_reason = self.pose_at(tau)
        pose_ok = pose is not None and pose['quality_ok']
        if pose is not None and not pose['quality_ok']:
            pose_reason = '定位质量门控：' + pose['quality_reason']
        map_age = None if self.grid.last_delta_s is None else t - self.grid.last_delta_s
        map_ok = map_age is not None and map_age <= T['map_stale_s']
        map_reason = '尚无可用语义地图' if map_age is None else '语义地图 %.1f s 未更新' % map_age
        if pose is not None:
            self.ground_z = pose['z']
            self.trail.append((pose['x'], pose['y']))
        P = None if pose is None else (pose['x'], pose['y'], pose['yaw'])
        actual_v = 0. if pose is None else pose['v']
        c0 = time.perf_counter()
        plan = self.core.plan_step(t, P, actual_v, pose_ok, map_ok, True, pose_reason, map_reason)
        c1 = time.perf_counter()
        cmd = self.core.control_step(t, P, actual_v, plan, 0., pose_ok)
        c2 = time.perf_counter()
        reg_ms = self.core.reg_info.get('ms') or 0.
        self.timings['plan'].append((c1 - c0) * 1e3 - reg_ms)
        self.timings['ctrl'].append((c2 - c1) * 1e3)
        c8 = pc.c8_preview(cmd['v_left'], cmd['v_right'], self.cfg, self.geom)
        header = '工作' if cmd.get('cut') and abs(cmd['v']) > 0 else '保持'
        if self.planner.state in ('LOCALIZATION_WAIT', 'PERCEPTION_WAIT', 'IDLE', 'OBSTACLE_STOP'):
            header = '保持'
        tracking = self._tracking(pose, plan, cmd)
        row = self._row(t, pose, pose_reason, plan, cmd, c8, header, tracking, map_age, (c1 - c0) * 1e3 - reg_ms, (c2 - c1) * 1e3)
        self.log.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        self.counts['ticks'] += 1
        self.prev_pose = pose
        if self.renderer is not None:
            self.renderer.frame(dict(t=t, tau=tau, pose=pose, plan=plan, cmd=cmd, c8=c8, header=header, row=row,
                                     tracking=tracking, core=self))
        self.tick_index += 1
        return row

    def _tracking(self, pose, plan, cmd):
        if pose is None or not plan.get('path'):
            return None
        e = plan.get('edge')
        if not plan.get('maneuver') and e is not None:
            off = self.geom.edge_offset(e['side'], self.cfg['planning']['overlap_m'])
            return dict(lateral=-(e['a'] + off), heading=-math.degrees(math.atan(e['b'])),
                        dv=cmd['v'] - pose['v'], dw=math.degrees(cmd['w'] - pose['w']))
        seg = plan['maneuver']['seg'] if plan.get('maneuver') else 0
        sg = plan['path'][min(seg, len(plan['path']) - 1)]
        d = np.hypot(sg['xy'][:, 0] - pose['x'], sg['xy'][:, 1] - pose['y'])
        k = int(np.argmin(d))
        hx, hy = math.cos(sg['yaw'][k]), math.sin(sg['yaw'][k])
        lat = hx * (pose['y'] - sg['xy'][k, 1]) - hy * (pose['x'] - sg['xy'][k, 0])
        return dict(lateral=float(lat), heading=math.degrees(pc.wrap(pose['yaw'] - sg['yaw'][k])),
                    dv=cmd['v'] - pose['v'], dw=math.degrees(cmd['w'] - pose['w']))

    def _row(self, t, pose, pose_reason, plan, cmd, c8, header, tracking, map_age, plan_ms, ctrl_ms):
        e = plan.get('edge')
        m = plan.get('maneuver')
        b = self.geom.gauge
        act = None
        if pose is not None:
            act = dict(x=r3(pose['x']), y=r3(pose['y']), yaw=r3(math.degrees(pose['yaw'])), v=r3(pose['v']),
                       w=r3(math.degrees(pose['w'])), vl=r3(pose['v'] - b * pose['w'] / 2),
                       vr=r3(pose['v'] + b * pose['w'] / 2), chain=pose['chain'], age=r3(pose['age']),
                       q=pose['quality_ok'], qr=pose['quality_reason'])
        path = None
        if plan.get('path'):
            path = [dict(g=s['gear'], c=s['cut'], k=s['kind'],
                         p=np.round(s['xy'][::max(1, len(s['xy']) // 40)], 2).tolist() + [np.round(s['xy'][-1], 2).tolist()])
                    for s in plan['path']]
        return dict(
            t=round(t, 2), state=self.planner.state, reason=self.planner.reason, replan=plan.get('replan_reason'),
            cmd=dict(v=r3(cmd['v']), w=r3(math.degrees(cmd['w'])), vl=r3(cmd['v_left']), vr=r3(cmd['v_right']),
                     vt=r3(cmd['v_target']), k=r3(cmd['kappa']), R=r3(cmd['radius']), gear=cmd['gear'],
                     seg=cmd['seg'], segs=cmd['segs'], rem=r3(cmd['d_remaining']), note=cmd['note'],
                     tgt=None if cmd['target'] is None else [r3(v) for v in cmd['target']], header=header,
                     cut=bool(cmd.get('cut')),
                     no_pivot=bool(abs(cmd['w']) <= abs(cmd['v']) / self.geom.min_radius + 1e-12)),
            c8=dict(walk=c8['walk'], steer=c8['steer_frame'], valid=c8['valid']),
            act=act, pose_reason=pose_reason,
            edge=None if not e else dict(side=e['side'], a=r3(e['a']), b=r3(e['b']), x_end=r3(e['x_end']),
                                         x_vis=r3(e['x_vis']), ov=r3(e['overlap_actual']), n=e['n'],
                                         resid=r3(e['resid']), cut_now=e['cutting_now'],
                                         world=np.round(e['world'], 2).tolist()),
            man=None if not m else dict(id=m['id'], kind=m['kind'], word=m['word'], R=m['radius'],
                                        cand=m['candidates'], ok=m['feasible'], cost=r3(m['eval']['cost']),
                                        crush=r3(m['eval']['crushed_m2']), rev=r3(m['eval']['reverse']),
                                        len=r3(m['eval']['length']), gears=m['eval']['gear_changes'],
                                        assumed=m['info'].get('front_assumed')),
            path=path, track=None if not tracking else {k: r3(v) for k, v in tracking.items()},
            map=dict(updates=self.grid.updates, age=r3(map_age),
                     lat=r3(self.map_latency[-1]) if self.map_latency else None,
                     seg_ms=None if not self.last_map_info else r3(self.last_map_info.get('seg_ms')),
                     map_ms=None if not self.last_map_info else r3(self.last_map_info.get('map_ms'))),
            ms=dict(plan=r3(plan_ms), ctrl=r3(ctrl_ms), reg=r3(self.reg_info['ms'])),
            bnd=self._boundary_row(plan, cmd),
            reg=None if not self.grid.use_reg else dict(changed=self.reg_info['changed'], occ=self.reg_info['occ'],
                                                        edges=self.reg_info['edges']))

    def _boundary_row(self, plan, cmd):
        b = plan.get('boundary')
        if not b:
            return None
        gd = plan.get('guard') or {}
        sg = (plan.get('path') or [{}])[0]
        return dict(clr=b['clearance'], req=b['required'], esc=b['escape'], unk=b['unknown_near'],
                    hit=r3(gd.get('hit_s')), pclr=gd.get('path_clearance'), stop=bool(plan.get('stop')),
                    moving=bool(abs(cmd['v_target']) > 1e-3), shift=(sg.get('boundary') or {}).get('shift_max'),
                    kept=self.grid.cleared_kept, dropped=self.grid.cleared_dropped)

    def close(self):
        self.log.close()
