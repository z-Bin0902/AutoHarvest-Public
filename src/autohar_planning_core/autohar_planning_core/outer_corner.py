"""Three measured forward passes at one perimeter vertex, retrace, then one forward turn."""
import math
import numpy as np
from . import planning_core as pc


def direction(h):
    return np.array([math.cos(h), math.sin(h)])


def normal(d):
    return np.array([-d[1], d[0]])


def line(a, b, step=.15):
    return np.linspace(a, b, max(2, math.ceil(np.linalg.norm(b-a)/step)+1))


def contour_vertices(region, origin, cell):
    """Trace the observed exterior (interior holes are already filled by the caller).
    Fail closed at ambiguous junctions; simplify raster stair steps in metres."""
    pad = np.pad(region, 1)
    edges = {}
    for dy, dx, a, b in [(-1,0,(0,0),(1,0)), (0,1,(1,0),(1,1)),
                          (1,0,(1,1),(0,1)), (0,-1,(0,1),(0,0))]:
        neigh = pad[1+dy:1+dy+region.shape[0], 1+dx:1+dx+region.shape[1]]
        for y, x in zip(*np.where(region & ~neigh)):
            v = (x+a[0], y+a[1])
            if v in edges:
                raise ValueError('ambiguous_outer_contour')
            edges[v] = (x+b[0], y+b[1])
    if not edges:
        raise ValueError('empty_outer_contour')
    v = start = min(edges)
    points = []
    while v in edges:
        points.append(v)
        v = edges.pop(v)
    if v != start or edges:
        raise ValueError('ambiguous_outer_contour')
    ring = (np.asarray(points, dtype=float)+origin)*cell
    def simplify(p):
        # Iterative Ramer-Douglas-Peucker; bound error at one grid-cell diagonal.
        keep = {0, len(p)-1}
        todo = [(0, len(p)-1)]
        while todo:
            lo, hi = todo.pop()
            if hi-lo < 2:
                continue
            delta = p[hi]-p[lo]
            v = p[lo+1:hi]-p[lo]
            f = np.clip(v@delta/max(float(delta@delta),1e-12), 0, 1)
            dist = np.linalg.norm(v-f[:,None]*delta, axis=1)
            i = int(np.argmax(dist))
            if dist[i] > cell*math.sqrt(2)+1e-6:
                k = lo+i+1
                keep.add(k)
                todo.extend([(lo,k),(k,hi)])
        return p[sorted(keep)]
    far = int(np.argmax(np.linalg.norm(ring-ring[0], axis=1)))
    vertices = np.vstack([simplify(ring[:far+1])[:-1],simplify(np.vstack([ring[far:],ring[:1]]))[:-1]])
    if len(vertices)<3:
        raise ValueError('unresolved_outer_contour')
    return vertices


def field_corners(vertices, min_turn_deg=45., min_edge_m=6.):
    """The field's actual corners on a simplified raster contour. A real perception boundary simplified at one cell
    yields hundreds of stair steps and jags (2026-11-01 recorded world: 822 vertices, median spacing 1.0 m). Drop the
    vertex that turns least while it turns less than min_turn, and an end of the shortest edge while it is shorter
    than min_edge, until neither applies. Order and concave (inward) corners are kept."""
    v = [np.asarray(p, float) for p in vertices]
    def turns():
        n = len(v)
        return [abs(pc.wrap(math.atan2(*(v[(i+1) % n]-v[i])[::-1]) - math.atan2(*(v[i]-v[i-1])[::-1])))
                for i in range(n)]
    while len(v) > 3:
        n = len(v)
        t = turns()
        i = int(np.argmin(t))
        if t[i] < math.radians(min_turn_deg):
            del v[i]
            continue
        edges = [np.linalg.norm(v[(i+1) % n]-v[i]) for i in range(n)]
        j = int(np.argmin(edges))
        if edges[j] >= min_edge_m:
            break
        del v[j if t[j] <= t[(j+1) % n] else (j+1) % n]
    return np.asarray(v)


class Corner:
    def __init__(self, vertex, incoming, outgoing, side, cfg, geom, offset=None, hard_end=False, cell=.25):
        self.xy, self.h, self.h2, self.side = np.array(vertex, float), incoming, outgoing, side
        self.cfg, self.g = cfg, geom
        self.width = 2*geom.half_width
        self.stride = self.width - cfg['planning']['overlap_m']
        self.d, self.n = direction(incoming), normal(direction(incoming))
        self.offset = geom.edge_offset(side, cfg['planning']['overlap_m']) if offset is None else offset
        self.cell = cell
        self.end_normal = normal(direction(outgoing))
        if self.end_normal @ self.d < 0:
            self.end_normal *= -1
        self.incidence = float(self.end_normal @ self.d)
        self.hard_end = hard_end
        self.end_clearance = pc.boundary_clearance(cfg,geom) + cell*math.sqrt(2)/2 if hard_end else 0.
        self.exit_offset = geom.edge_offset(side, cfg['planning']['overlap_m'])
        if hard_end:
            outside = min(geom.body[2], geom.header[2]) if side>0 else -max(geom.body[3], geom.header[3])
            self.exit_offset = side*max(side*self.exit_offset, -outside+pc.boundary_clearance(cfg,geom)+cell)
        tip_normal = np.array([self.d @ self.end_normal, self.n @ self.end_normal])
        if hard_end:
            # Closest safe approach of the *entire machine* to the observed bank.
            self.setback = max(geom.keepout_pts @ tip_normal) + self.end_clearance
        else:
            # On open headland the last point of the blade must clear an oblique crop edge.
            self.setback = min(geom.cut_line @ tip_normal)
        self.bank_shift = np.zeros(3)
        self.bank_observed = np.zeros(3, bool)
        self.end = self.lane_end(0)
        self.length = 3*self.width
        # Each forward transition moves inward by one swath. Leave enough straight
        # ground on lane two to start lane three without reversing through the entry S.
        self.radius = max(geom.min_radius, min(cfg['planning']['turn_radii_m']))
        self.shift = math.sqrt(6*self.stride*self.radius)+.5
        self.settle = 3.
        staging = min(-self.length, (self.second_staging()-self.end) @ self.d-self.shift-self.settle)
        self.base = self.end + self.d*staging
        self.incoming_trace = None
        self.incoming_times = None
        self.bank_aligned_entry = False
        self.cut_start = None
        self.count, self.stage = 0, 'approach'
        self.man, self.error = None, ''
        self.residual_reason = ''
        self.exit_flown = False
        self.proof = np.zeros(max(2,math.ceil(self.length/.35)), bool)
        self.bins = np.linspace(.35, self.length-.35, len(self.proof))
        self.trace, self.previous = [], None
        self.trace_times = []
        self.last_move = None
        self.frame = None

    def lane_end(self, index):
        p = self.xy + self.n*(self.offset+self.side*index*self.stride)
        # Intersection of this parallel lane with the observed terminal edge.
        return p + self.d*(((self.xy-p) @ self.end_normal-self.setback)/max(self.incidence, .01) + self.bank_shift[index])

    def second_staging(self):
        second, third = self.lane_end(1), self.lane_end(2)
        lead = min(-self.length, (third-second) @ self.d-self.shift-self.length-self.settle)
        return second + self.d*lead

    def turn_entry(self, origin=None, heading=None, radius=None, inset=0.):
        heading = self.h if heading is None else heading
        radius = self.radius if radius is None else radius
        d = direction(heading)
        delta = pc.wrap(self.h2-heading)
        if not .09 < abs(delta) < math.pi-.12:
            return None
        outgoing = direction(self.h2)
        origin = self.lane_end(2) if origin is None else origin
        outside = self.xy + (self.exit_offset+self.side*inset)*normal(outgoing)
        station = np.linalg.solve(np.column_stack((d, -outgoing)), outside-origin)[0]
        return origin + d*(station-radius*math.tan(abs(delta)/2))

    def staging_for(self, completed):
        if completed <= 1:
            return self.base
        if completed == 2:
            return self.second_staging()
        end, entry = self.lane_end(2), self.turn_entry()
        if entry is None:
            return end-self.d*self.settle
        return end + self.d*(min(0., (entry-end) @ self.d)-self.settle)

    def observe_bank_ends(self, grid, hard=None):
        """Resolve bevels at each swath against the locally observed physical bank."""
        if not self.hard_end or self.incidence < .15:
            return
        step = grid.cell/4
        u = np.arange(-2*self.width, 2*self.width+step, step)
        front = self.g.keepout_pts[np.isclose(self.g.keepout_pts[:,0], self.g.header_front)]
        margin = pc.boundary_clearance(self.cfg,self.g)
        if hard is None:
            half = 4*self.width+self.g.header_front+4
            hard = pc.HardBoundary(grid,*self.end,half,margin)
        for k in np.flatnonzero(~self.bank_observed):
            end = self.lane_end(k)
            pts = end + u[:,None]*self.d
            poses = np.column_stack((pts,np.full(len(pts),self.h)))
            hit = hard.hits(poses, self.g.keepout_pts)
            contacts = np.flatnonzero(hit)
            if not len(contacts) or contacts[0]==0:
                continue
            i = int(contacts[0])
            x,y = pc.place(poses[i:],front)
            forbidden = hard.masks(x[:1],y[:1])[0][0]
            ix,iy,ok = grid.index(x,y)
            blocked = np.zeros(ok.shape, bool)
            blocked[ok] = grid.cls[iy[ok],ix[ok]] == pc.BLOCKED
            # A front point first touches the keep-out, then a continuous observed bank beyond.
            # An obstacle inside the field or the edge of visibility cannot end a swath early.
            beyond = int(math.ceil((margin+2*grid.cell)/step))
            far = beyond + int(math.ceil(self.width/2/step))
            if len(blocked)<=far:
                continue
            beyond_edge = (x[far]-self.xy[0])*self.end_normal[0] + (y[far]-self.xy[1])*self.end_normal[1] >= 0
            if not (forbidden & beyond_edge & blocked[beyond:far+1].all(axis=0)).any():
                continue
            self.bank_shift[k] = u[i-1] - grid.cell/2
            self.bank_observed[k] = True
        self.end = self.lane_end(0)


    def use_incoming_pass(self, poses, times=None, align_to_bank=False):
        """Continue the measured first pass from here; retain its actual trace for the return."""
        if len(poses) < 2 or self.incidence < .15:
            return
        points = np.asarray(poses)
        along = (points[:,:2]-self.base) @ self.d
        start = int(np.argmin(np.abs(along)))
        if along[start] > .35:
            return
        if align_to_bank:
            # Changing the cutting axis must not move the return target off the
            # driven pass. The next forward join starts at this measured pose.
            if abs(pc.wrap(points[start,2]-self.h)) > .25:
                return
        elif abs((points[start,:2]-self.base) @ self.n) > .45:
            return
        if (points[-1,:2]-self.end) @ self.d > self.cell:
            return
        if align_to_bank:
            self.base = points[start,:2].copy()
            self.bank_aligned_entry = True
        self.incoming_trace = points[start:].copy()
        self.incoming_times = None if times is None else np.asarray(times)[start:].copy()
        self.stage = 'cut'

    def credit_forward(self, old, pose):
        origin = self.lane_end(self.count)-self.d*self.length
        a, b = old[:2]-origin, pose[:2]-origin
        if (abs(a @ self.n) <= .45 and abs(b @ self.n) <= .45 and
                abs(pc.wrap(old[2]-self.h)) < .25 and abs(pc.wrap(pose[2]-self.h)) < .25 and b @ self.d > a @ self.d):
            self.proof |= (self.bins >= a @ self.d-.18) & (self.bins <= b @ self.d+.18)

    def matches(self, other, tolerance):
        return (np.linalg.norm(self.xy-other.xy) <= tolerance and self.side == other.side and
                abs(pc.wrap(self.h-other.h)) < .30 and abs(pc.wrap(self.h2-other.h2)) < .35)

    def report(self):
        return dict(vertex=self.xy.round(2).tolist(), incoming_rad=round(float(self.h),3),
                    cut_ends_m=[self.lane_end(k).round(2).tolist() for k in range(3)],
                    completed_cuts=self.count, stage=self.stage, reason=self.error or self.residual_reason,
                    mapped_exit_completed=self.exit_flown, bank_aligned_entry=self.bank_aligned_entry,
                    released=getattr(self,'released',None))

    def segment(self, xy, yaw, gear, kind):
        c = self.cfg['control']
        s = pc.segment(xy,yaw,gear,gear>0,c['v_reverse'] if gear<0 else c['v_turn_cut'],kind)
        s['stop_at_end'] = True
        return s

    def joined_cut(self, pose, index):
        """Forward Hermite join from an actual pose onto the common parallel axis.

        The analytic second-derivative bound keeps curvature <= 1/radius. Leave
        the full measured cutting span straight, including the second return
        staging point, so later reverse targets remain on executed ground.
        """
        pose = np.asarray(pose, float)
        angle = pc.wrap(pose[2]-self.h)
        if abs(angle) > .25:
            return None
        end = self.lane_end(index)
        length = float((end-pose[:2]) @ self.d)
        off = float((end-pose[:2]) @ self.n)
        slope = math.tan(angle)
        blend = .5+2*self.radius*abs(slope)+math.sqrt(4*self.radius**2*slope**2+6*self.radius*abs(off))
        straight = self.length
        if index == 1:
            straight = max(straight, float((end-self.second_staging()) @ self.d))
        if length < blend+straight:
            return None
        u = np.linspace(0., length, math.ceil(length/.15)+1)
        q = np.clip(u/blend,0.,1.)
        y = off*q*q*(3-2*q)+slope*blend*q*(1-q)**2
        dy = off/blend*6*q*(1-q)+slope*(1-4*q+3*q*q)
        cut = self.segment(pose[:2]+u[:,None]*self.d+y[:,None]*self.n,
                           self.h+np.arctan(dy),1,'OUTER_CUT_%d'%(index+1))
        cut['stop_buffer_m'] = .04
        return cut

    def forward_cut(self):
        if self.bank_aligned_entry:
            return None if self.cut_start is None else self.joined_cut(self.cut_start, self.count)
        start = self.staging_for(self.count)
        off = self.side*self.stride if self.count else 0.
        length = float((self.lane_end(self.count)-start) @ self.d)
        if length < self.length or (self.count and length < self.shift+self.length):
            return None
        u = np.linspace(0., length, math.ceil(length/.15)+1)
        q = np.clip(u/self.shift,0.,1.)
        y = off*q*q*(3-2*q)
        dy = off*6*q*(1-q)/self.shift
        cut = self.segment(start+u[:,None]*self.d+y[:,None]*self.n,
                           self.h+np.arctan(dy),1,'OUTER_CUT_%d'%(self.count+1))
        cut['stop_buffer_m'] = .04
        return cut

    def turn(self, pose, radius=None, inset=0.):
        # A normal turn leaves the measured third swath. An alternative starts at the
        # actual pose and joins the observed outgoing edge before the machine is boxed in.
        bypass = radius is not None
        h = float(pose[2]) if bypass else self.h
        r = radius if bypass else self.radius
        delta = pc.wrap(self.h2-h)
        if bypass and delta*pc.wrap(self.h2-self.h) <= 0:
            return None
        origin = np.asarray(pose[:2])
        entry = self.turn_entry(origin,h,r,inset) if bypass else self.turn_entry()
        if entry is None or (entry-origin) @ direction(h) < 0:
            return None
        center = entry+math.copysign(r,delta)*normal(direction(h))
        angles = np.linspace(h,h+delta,max(3,math.ceil(r*abs(delta)/.15)+1))
        arc = center+math.copysign(r,delta)*np.column_stack((np.sin(angles),-np.cos(angles)))
        pre = line(origin,entry)[:-1]
        post = line(arc[-1],arc[-1]+direction(self.h2)*3.)[1:]
        return self.segment(np.vstack([pre,arc,post]),np.r_[np.full(len(pre),h), angles,
                            np.full(len(post),self.h2)],1,'OUTER_BYPASS' if bypass else 'OUTER_TURN')

    def approach(self, pose, safe, route=None, assess=None):
        """Connection to the staging pose behind the corner. With assess (path -> evaluation or None) the cheapest of
        the first safe candidates by path cost (crushed crop, reverse, gear changes), not the shortest; a route over
        observed ground replaces it when none is safe or the best still crushes more than planning.route.crush_m2."""
        staging = self.staging_for(self.count)
        target = np.r_[staging,self.h]
        if np.linalg.norm(pose[:2]-staging)<.45 and abs(pc.wrap(pose[2]-self.h))<.18:
            return []
        candidates = []
        for r in self.cfg['planning']['turn_radii_m']:
            forward = [words for words in pc.reeds_shepp(pose,target,r) if all(dist>0 for _,dist in words)]
            for words in forward[:6]:
                runs = pc.sample_segments(words,pose,r,step=.15)
                path = [self.segment(s['xy'],s['yaw'],s['gear'],'OUTER_APPROACH') for s in runs]
                if path:
                    candidates.append((sum(s['s'][-1] for s in path),path))
        best, found = None, 0
        for _, p in sorted(candidates,key=lambda kv:kv[0]):
            ev = assess(p) if assess else ({'cost': 0., 'crushed_m2': 0.} if safe(p) else None)
            if ev is None:
                continue
            if best is None or ev['cost'] < best[0]['cost']:
                best = (ev, p)
            found += 1
            if assess is None or found >= 3:
                break
        if route is not None and (best is None or best[0]['crushed_m2'] > self.cfg['planning'].get('route', {}).get('crush_m2', 10.)):
            alt = route(pose,target)    # a route over observed ground (field mission)
            if alt is not None and any(sg['gear']<0 for sg in alt):
                alt = None    # only the recorded incoming swath is available for a corner reverse
            ev = assess(alt) if (alt is not None and assess) else None
            if alt is not None and (best is None or (ev is not None and ev['cost'] < best[0]['cost'])):
                return alt
        return None if best is None else best[1]

    def retry_measured_stage(self):
        self.error, self.man, self.frame = '', None, None
        if self.stage == 'cut' and len(self.trace) > 1:
            self.incoming_trace = np.asarray(self.trace).copy()
            self.incoming_times = np.asarray(self.trace_times).copy()

    def stop(self, reason):
        self.error = reason
        self.man = None
        return dict(path=None,maneuver=None,stop=True)

    def tick(self,t,pose,v,safe,sample_time=None,route=None,assess=None):
        pose = np.asarray(pose, dtype=float)
        if self.incidence < .15:
            return self.stop('unresolved_terminal_edge')
        if self.error or self.stage in ('done','residual'):
            return self.stop(self.error)
        stamp = t if sample_time is None else sample_time
        if self.man is not None and self.frame is not None:
            old_t,old_p = self.frame
            travel = np.linalg.norm(pose[:2]-old_p[:2])
            # Use the localization timestamp, not the time spent producing a plan. A long solve
            # at standstill cannot imply a jump. Do not bridge an unobserved moving cut/retrace.
            # A moving cut/retrace is not bridged over a gap longer than corner_pose_gap_s (default 1.5 s): the
            # planning cadence itself reaches 0.5-1 s under load (ROS loop at load 13: p95 0.50 s, max 1.03 s), and
            # the old 0.5 s limit voided every first cut there. Motion over the gap must stay plausible (below).
            gap = self.cfg.get('field_mission', {}).get('corner_pose_gap_s', 1.5)
            if ((self.stage in ('cut','retrace') and stamp-old_t>gap and travel>.15)
                    or stamp < old_t or travel > min(1., 2.5*(stamp-old_t)+.1)
                    or abs(pc.wrap(pose[2]-old_p[2])) > .35):
                return self.stop(self.stage+'_pose_discontinuity')
        self.frame = (stamp,pose.copy())
        if self.man is None:
            if self.stage=='approach':
                path = self.approach(pose,safe,route,assess)
                if path is None and self.count==0 and self.settle==3.:
                    # Keep the same swaths and bounded-curvature S; trim only the optional straight lead-in
                    # when the nominal staging tail falls outside the observed corridor.
                    self.settle = 1.5
                    self.base = self.base+1.5*self.d
                    path = self.approach(pose,safe,route,assess)
                if path == []:
                    # a corner retried after its third measured cut only turns out (never a fourth cut)
                    self.stage = 'cut' if self.count < 3 else 'turn'
                    return self.tick(t,pose,v,safe,sample_time,route,assess)
            elif self.stage=='cut':
                self.proof[:] = False
                self.trace, self.previous = [pose.copy()], pose.copy()
                self.trace_times = [stamp]
                if self.bank_aligned_entry and (self.incoming_trace is None or self.cut_start is None):
                    self.cut_start = pose.copy()
                if self.incoming_trace is None:
                    cut = self.forward_cut()
                    path = [cut] if cut is not None else None
                else:
                    self.trace = list(self.incoming_trace)
                    self.trace_times = [] if self.incoming_times is None else list(self.incoming_times)
                    self.incoming_times = None
                    self.incoming_trace = None
                    for old, new in zip(self.trace, self.trace[1:]):
                        self.credit_forward(old, new)
                    if np.linalg.norm(pose[:2]-self.trace[-1][:2]) > 1e-9:
                        self.credit_forward(self.trace[-1], pose)
                        self.trace.append(pose.copy())
                        self.trace_times.append(stamp)
                    if self.count == 0 and not self.bank_aligned_entry:
                        xy = line(pose[:2], self.lane_end(0))
                        yaw = np.full(len(xy), self.h)
                    else:
                        # Retain the forward lane-change geometry if a map update made
                        # the first attempt wait partway through an inner cut.
                        reference = self.forward_cut()
                        if reference is None:
                            return self.stop('cut_not_observed_or_infeasible')
                        k = min(len(reference['xy'])-2, int(np.argmin(np.linalg.norm(reference['xy']-pose[:2],axis=1))))
                        xy, yaw = reference['xy'][k:], reference['yaw'][k:]
                    cut = self.segment(xy, yaw, 1, 'OUTER_CUT_%d'%(self.count+1))
                    cut['stop_buffer_m'] = .04
                    path = [cut]
            elif self.stage=='retrace':
                measured = np.asarray(self.trace)
                staging = self.staging_for(self.count)
                if len(measured) < 2:
                    return self.stop('retrace_missing_measured_pass')
                distances = np.linalg.norm(measured[:,:2]-staging, axis=1)
                start = int(np.argmin(distances))
                if distances[start] > .45 or abs(pc.wrap(measured[start,2]-self.h)) > .25:
                    return self.stop('retrace_staging_not_on_measured_pass')
                p = measured[start:][::-1]
                path = [self.segment(p[:,:2],p[:,2],-1,'OUTER_RETRACE')] if len(p)>1 else None
                if path:
                    # Immutable, executed poses of this cut, in return order. A generic
                    # reverse segment or an old coverage raster cannot supply this proof.
                    path[0]['measured_return'] = p.copy()
                    if len(self.trace_times)==len(measured):
                        times = np.asarray(self.trace_times)[start:][::-1]
                        path[0]['measured_times'] = times[0]-times
            elif self.stage=='bypass':
                return self.stop('bypass_needs_fresh_route')
            else:
                if self.count != 3:
                    return self.stop('turn_requires_three_measured_cuts')
                turn = self.turn(pose)
                path = [turn] if turn else None
            if not path or not safe(path):
                return self.stop(self.stage+'_not_observed_or_infeasible')
            self.man = dict(path=path,seg=0,created=t,checked=t)
            self.last_move = (pose[:2].copy(),t)
        a = self.man
        if t-a['checked'] >= .4:
            a['checked'] = t
            sg = a['path'][a['seg']]
            k = int(np.argmin(np.linalg.norm(sg['xy']-pose[:2],axis=1)))
            # Validate the yet-to-be-driven trajectory, including its safety margin.
            tail = self.segment(sg['xy'][k:],sg['yaw'][k:],sg['gear'],sg['kind']) if k+1<len(sg['xy']) else None
            if tail is not None and 'measured_return' in sg:
                tail['measured_return'] = sg['measured_return']
            rem = ([tail] if tail else []) + a['path'][a['seg']+1:]
            if rem and not safe(rem):
                return self.stop(self.stage+'_path_invalidated')
        if self.stage=='cut':
            delta = pose[:2]-self.previous[:2]
            distance = np.linalg.norm(delta)
            jump = max(1., self.cfg['control']['v_harvest']*self.cfg.get('field_mission', {}).get('corner_pose_gap_s', 1.5)+.1)
            if distance>jump or abs(pc.wrap(pose[2]-self.previous[2]))>.4:
                return self.stop('cut_pose_discontinuity')
            if np.linalg.norm(pose[:2]-self.trace[-1][:2]) > 1e-9:
                self.trace.append(pose.copy())
                self.trace_times.append(stamp)
            # Credit measured forward traversal of the actual straight swath, never a route or endpoint alone: the
            # stretch between two measured poses both on the swath line and heading (no gap above, plausible motion)
            # is credited, so a slower planning cadence leaves no uncredited bins between samples.
            if v>.015:
                self.credit_forward(self.previous, pose)
            self.previous = pose.copy()
        if np.linalg.norm(pose[:2]-self.last_move[0])>.10:
            self.last_move = (pose[:2].copy(),t)
        elif t-self.last_move[1] > self.cfg.get('field_mission',{}).get('stall_s',20.):
            return self.stop(self.stage+'_tracking_stalled')
        last = a['path'][-1]
        goal = last['xy'][-1]
        end_tol = self.cell if self.stage == 'cut' else .45
        if (a['seg']==len(a['path'])-1 and np.linalg.norm(pose[:2]-goal)<end_tol and
                abs(pc.wrap(pose[2]-last['yaw'][-1]))<.25 and abs(v)<.03):
            if self.stage=='cut':
                actual_outline = self.g.keepout_pts if self.hard_end else self.g.cut_line
                projection = (pc.to_world(pose, actual_outline)-self.xy) @ self.end_normal
                gap = -max(projection) if self.hard_end else -min(projection)
                if (not self.proof.all() or abs(gap-(self.end_clearance-self.bank_shift[self.count]*self.incidence)) > self.cell or
                        self.hard_end and not self.bank_observed[self.count] and gap < pc.boundary_clearance(self.cfg,self.g)):
                    return self.stop('incomplete_measured_cut')
                self.count += 1
                if np.linalg.norm(pose[:2]-self.trace[-1][:2])>1e-9:
                    self.trace.append(pose.copy())
                    self.trace_times.append(stamp)
                self.stage = 'retrace'
            elif self.stage=='retrace':
                self.stage = 'cut' if self.count<3 else 'turn'
            elif self.stage=='turn':
                self.stage = 'done'
            elif self.stage=='bypass':
                self.stage, self.exit_flown = ('done' if self.count == 3 else 'residual'), True
            else:
                # end of the approach: the next uncredited cut, or only the turn once three cuts are credited
                # (a corner deferred after its third cut; synthetic narrow headland cut a 4th and 5th time)
                self.stage = 'cut' if self.count<3 else 'turn'
            self.man = None
            return dict(path=None,maneuver=None,stop=True)
        return dict(path=a['path'],maneuver=a,stop=False)

