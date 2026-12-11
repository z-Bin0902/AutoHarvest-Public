import json
import math
from pathlib import Path
import numpy as np
from scipy import ndimage
from pkg_harvester_walk_runtime.core import WalkingCore
from autohar_planning_core.harvest_grid import HarvestGrid
from autohar_planning_core import planning_core as pc, load_config
from autohar_planning_core.outer_corner import contour_vertices, field_corners

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = load_config(ROOT.parent/'autohar_planning_core/config/planning.json')
# The tests below were written for the mandatory three-cut policy and its reverse rule. That policy stays
# selectable, so they pin it; the shipped edge-follow policy (2026-11-08) has its own tests at the end.
CONFIG = dict(SHIPPED, field_mission=dict(SHIPPED['field_mission'], corner_failure='three_cuts'),
              planning=dict(SHIPPED['planning'], crop_edge_allowance_m=.15, reverse_on_driven_ground=False))
VEHICLE = json.loads((ROOT.parent/'pkg_harvester_description/config/tracked_measured.json').read_text())


def core():
    c = WalkingCore(CONFIG, VEHICLE, (-20,-20,20,20), mission='whole_field')
    c.grid.cls[:] = pc.HARVESTED
    c.grid.conf[:] = 1
    c.grid.refresh()
    return c


def test_shared_walk_action_hands_off_each_new_plan_and_replaces_it_with_a_stop(monkeypatch):
    from py_trees.common import Status

    pose = (0., 0., 0.)
    for mode, stage in [('whole_field', 'ACQUIRE'), ('first_corner', 'FIRST_CORNER')]:
        c = WalkingCore(CONFIG, VEHICLE, (-20, -20, 20, 20), mission=mode)
        c.grid.cls[:] = pc.HARVESTED
        c.grid.conf[:] = 1
        c.grid.refresh()
        mission = c.outer_policy
        select, execute = mission.tree.root.children
        assert select.name == 'SelectWork' and execute.name == 'ExecuteWalkingPlan'

        # Give the two real planning branches a deterministic forward path.
        piece = pc.segment(np.array([[0., 0.], [1., 0.]]), np.zeros(2), 1, False, .3, 'TEST')
        moving = dict(path=[piece], maneuver=None, stop=False)
        monkeypatch.setattr(mission, 'follow_edges', lambda: setattr(mission, 'output', moving))
        monkeypatch.setattr(mission, 'local_step', lambda *args: moving)
        plan = c.plan_step(1., pose)
        assert select.current_child.name == stage and select.status == Status.SUCCESS
        assert execute.status == Status.RUNNING and plan is mission.walking_plan is c.plan
        assert plan is moving and not plan['stop']

        with monkeypatch.context() as waiting:
            waiting.setattr(select.current_child, 'update', lambda: Status.RUNNING)
            assert c.plan_step(1.1, pose) == dict(path=None, maneuver=None, stop=True)

        plan = c.plan_step(2., pose, mission_active=False)
        assert select.current_child.name == 'HoldPosition' and plan is not moving
        assert plan == dict(path=None, maneuver=None, stop=True)
        assert c.plan_step(3., pose) is moving
        plan = c.plan_step(4., pose, map_ok=False)
        command = c.control_step(4., pose, plan=plan)
        assert plan['stop'] and command['v_left'] == command['v_right'] == 0.
        if mode == 'whole_field':
            for phase, status in [('COMPLETE', Status.SUCCESS), ('BLOCKED', Status.FAILURE)]:
                mission.phase = phase
                plan = c.plan_step(5., pose)
                assert mission.tree.root.status == status and select.current_child.name == 'HoldPosition'
                assert plan == dict(path=None, maneuver=None, stop=True)


def test_revoked_or_untrackable_path_clears_previous_command_immediately():
    c = core()
    for plan in ({'path':None}, {'path':[]}, {'path':[{'xy':[(0.,0.)]}]},
                 {'path':[{'xy':[(0.,0.),(1.,0.)]}], 'stop':True}):
        c.controller.v, c.controller.w = .35, .08
        command = c.control_step(2., (0.,0.,0.), .35, plan=plan)
        assert command['v_left']==command['v_right']==c.controller.v==c.controller.w==0.
        assert command['lease']=='stopped'


def test_reverse_cannot_create_a_harvested_corridor_in_standing_rice():
    c = core()
    c.grid.cls[:] = pc.RICE
    c.step(0.,(0.,0.,0.),mission_active=False)
    c.step(.1,(.1,0.,0.),mission_active=False)
    assert c.grid.harvested.any()
    ix,iy,ok = c.grid.index(np.array([2.5]),np.array([0.]))
    assert c.grid.effective(iy,ix)[0] == pc.HARVESTED
    c.grid.t_obs[:] = 100
    c.grid.refresh()
    assert c.grid.effective(iy,ix)[0] == pc.HARVESTED
    before = c.grid.harvested.sum()
    c.step(.3,(-.4,0.,0.),mission_active=False)
    assert c.grid.harvested.sum() == before
    ix,iy,_ = c.grid.index(np.array([-2.8]),np.array([0.]))
    assert c.grid.effective(iy,ix)[0] == pc.RICE


def test_obstacle_wins_over_passage():
    g = HarvestGrid((-5,-5,5,5))
    ix,iy,_ = g.index(np.array([0.]),np.array([0.]))
    g.cls[iy,ix] = pc.BLOCKED
    g.harvest(np.array([[0.,0.]]),1.)
    assert not g.harvested[iy,ix].any()
    g.cls[iy,ix] = pc.RICE
    g.harvest(np.array([[0.,0.]]),2.)
    g.cls[iy,ix] = pc.BLOCKED
    assert g.effective(iy,ix)[0] == pc.BLOCKED


def test_pose_gap_teleport_or_stationary_does_not_paint():
    c = core()
    c.step(0.,(0.,0.,0.),mission_active=False)
    c.step(.1,(0.,0.,0.),mission_active=False)
    c.step(.2,None,pose_ok=False,mission_active=False)
    c.step(.3,(10.,0.,0.),mission_active=False)
    c.step(.4,(-10.,0.,0.),mission_active=False)
    assert not c.grid.harvested.any()


def test_checkpoint_requires_same_frame_and_grid(tmp_path):
    g = HarvestGrid((-5,-5,5,5));g.harvest(np.array([[0.,0.]]),1.)
    path = tmp_path/'history.npz'
    np.savez_compressed(path,**g.snapshot('field_A'))
    h = HarvestGrid((-5,-5,5,5))
    with np.load(path) as saved:
        h.restore(saved,'field_A')
        assert np.array_equal(h.harvested,g.harvested)
        import pytest
        with pytest.raises(ValueError,match='mismatch'):
            h.restore(saved,'field_B')


def test_unknown_hole_and_frontier_prevent_completion():
    c = core();g=c.grid
    g.cls[70:90,70:90] = pc.RICE
    g.cls[78:82,78:82] = pc.UNKNOWN
    g.harvested[70,70:90]=g.harvested[89,70:90]=True
    g.harvested[70:90,70]=g.harvested[70:90,89]=True
    c.field.t=0.;c.field.grid=g;c.field.pose=np.zeros(3);c.field.observe()
    # The observed outer ring closes the field even with an unknown hole inside (coverage observes it), but the
    # audit never completes while unknown cells remain inside.
    assert c.field.closed and c.field.unknown_inside > 0
    c.field.pose=np.array([0.,0.,0.]);c.field.actual_v=0.;c.field.phase='AUDIT';c.field.audit()
    assert c.field.phase=='CLEANUP'
    g.cls[78:82,78:82] = pc.RICE
    c.field.observe();assert c.field.closed and c.field.unknown_inside == 0
    # A missing observation on the exterior itself cannot certify the ring.
    g.cls[69,75] = pc.NEVER
    c.field.observe();assert not c.field.closed
    g.cls[:70,70:90] = pc.NEVER
    c.field.observe();assert not c.field.closed


def test_empty_view_never_means_complete():
    c=core()
    for i in range(3):
        c.step(i*.1,(0.,0.,0.))
    assert c.field.phase != 'COMPLETE'


def test_remaining_crop_blocks_audit_and_real_stop_is_required():
    c=core();g=c.grid
    g.cls[75:80,75:80]=pc.RICE
    c.field.set_outline([[-1.25,-1.25],[0,-1.25],[0,0],[-1.25,0]],[0,0],'catalog')
    c.field.phase='AUDIT'
    c.step(0.,(0.,0.,0.))
    assert c.field.phase == 'CLEANUP'
    g.harvested[75:80,75:80]=True
    c.field.phase='AUDIT'
    for i in range(10):
        c.step(i*.1,(0.,0.,0.),actual_v=.2)
    assert c.field.phase != 'COMPLETE'
    for i in range(10,20):
        c.step(i*.1,(0.,0.,0.),actual_v=0.)
    assert c.field.phase == 'COMPLETE'


def test_idle_does_not_dispatch_and_resume_rechecks_active_path():
    c=core();c.grid.cls[75:80,75:80]=pc.RICE
    c.step(0.,(0.,0.,0.),mission_active=False)
    assert c.field.phase=='ACQUIRE'
    task={'start':[0,0,0],'end':[1,0,0],'kind':'COVERAGE'}
    c.field.active={'task':task}
    c.field.resume()
    assert c.field.active is None and c.field.queue[0]==task


def test_unknown_or_obstacle_in_connector_is_rejected():
    c=core();field=c.field;field.grid=c.grid;field.pose=np.array([0.,0.,0.])
    path=[pc.segment([[0,0],[5,0]],[0,0],1,True,.5,'test')]
    assert field.safe(path)
    ix,iy,_=c.grid.index(np.array([4.]),np.array([0.]))
    c.grid.cls[iy,ix]=pc.BLOCKED
    c.grid.refresh()
    assert not field.safe(path)


def rectangle():
    c=core(); f=c.field; f.grid=c.grid; f.pose=np.zeros(3); f.t=0.; f.actual_v=0.; f.heading=0.
    c.grid.cls[60:100,60:100]=pc.RICE
    f.observe()
    sl, _, region, _ = f.components[0]
    outline = contour_vertices(region, f.coverage.k0+[sl[1].start, sl[0].start], f.grid.cell)
    f.set_outline(outline, f.pose[:2], 'catalog', 'rectangle')
    f.observe(); f.prepare()
    return f


def test_existing_headland_does_not_skip_any_uncut_outer_vertex():
    f=rectangle()
    assert f.phase=='PERIMETER' and len(f.outer_queue)==4
    assert all(c.count==0 for c in f.outer_queue)
    first,second=list(f.outer_queue)[:2]
    first.count,first.stage=3,'done'
    assert second.count==0 and second.stage=='approach'
    assert len({tuple(c.xy) for c in f.outer_queue})==4
    f.options = dict(f.options, corner_failure='defer')
    # With explicit 'defer', unfinished corners are sent back to PERIMETER, a bounded number of times
    for _ in range(CONFIG['field_mission']['corner_retry_rounds']):
        f.phase='AUDIT';f.audit()
        assert f.phase=='PERIMETER' and f.reason=='retry_deferred_outer_corners' and len(f.outer_queue)==3
    f.phase='AUDIT';f.audit()
    assert f.phase=='BLOCKED' and f.reason=='unfinished_outer_corner'
    strict=rectangle();strict.options=dict(strict.options,corner_failure='stop')
    strict.outer_queue[0].count,strict.outer_queue[0].stage=3,'done'
    strict.phase='AUDIT';strict.audit()
    assert strict.phase=='BLOCKED' and strict.reason=='unfinished_outer_corner'


def test_third_cut_failure_stops_even_when_other_tasks_are_reachable():
    f=rectangle();f.options=dict(f.options,corner_failure='stop')
    f.corner=f.outer_queue.popleft()
    c=f.corner; c.count,c.stage=2,'cut'
    f.safe=lambda path:False
    f.execute_tasks()
    assert f.phase=='BLOCKED' and c.count==2 and len(f.outer_queue)==3
    assert f.output['stop'] and 'cut_not_observed_or_infeasible' in f.reason
    f.resume()
    assert f.corner is c and c.count==2 and c.stage=='approach'


def test_explicit_defer_keeps_credited_cuts():
    f=rectangle();f.options=dict(f.options,corner_failure='defer');f.corner=f.outer_queue.popleft()
    c=f.corner;c.count,c.stage=2,'cut'
    f.safe=lambda path:False
    f.execute_tasks()
    assert f.phase=='PERIMETER' and f.corner is None and f.outer_queue[-1] is c and len(f.outer_queue)==4
    assert c.count==2 and c.stage=='approach' and not c.error and f.reason.endswith(':deferred')
    # after the third cut only the turn remains: a retried corner never cuts a fourth pass
    c.count=3
    c.tick(1.,np.r_[c.staging_for(3),c.h],0.,lambda path:True)
    assert c.stage=='turn' and c.count==3


def test_failed_corners_cannot_dispatch_interior_work():
    f=rectangle();f.options=dict(f.options,corner_failure='defer');f.safe=lambda path:False
    for _ in range(4):
        f.execute_tasks()
        assert f.phase=='PERIMETER'
    f.execute_tasks()
    assert f.phase=='BLOCKED' and f.reason=='unfinished_outer_corner_before_interior'
    assert not f.queue
    assert all(c.stage!='done' for c in f.corners) and len(f.corners)==4


def test_three_passes_geometry_and_no_credit_from_an_endpoint():
    f=rectangle();c=f.outer_queue[0]
    ends=[]
    for n in range(3):
        c.count=n; ends.append(c.forward_cut()['xy'][-1])
    assert np.allclose(np.diff(ends,axis=0)@c.n,c.side*(2*f.geom.half_width-.2))
    c.count,c.stage=0,'cut'
    pose=np.r_[ends[0],c.h]
    stopped=c.tick(0.,pose,0.,lambda path:True)
    assert stopped['stop'] and c.count==0 and c.error=='incomplete_measured_cut'


def test_concave_observed_boundary_keeps_its_inward_vertex():
    from autohar_planning_core.outer_corner import contour_vertices
    m=np.ones((32,40),bool); m[16:,20:]=False
    v=contour_vertices(m,np.array([0,0]),.25)
    assert len(v)==6 and np.min(np.linalg.norm(v-[5.,4.],axis=1))<.01


def _active(f, start, end, seg_last=True):
    task={'start':np.array(start,float),'end':np.array(end,float),'kind':'CLEANUP'}
    path=[pc.segment([[0,0],[1,0]],[0,0],1,True,.5,'CONNECT'),pc.segment([start[:2],end[:2]],[end[2]]*2,1,True,.5,'CLEANUP')]
    f.active=dict(path=path,seg=1 if seg_last else 0,task=task,checked=f.t,entered=f.t,last_pose=np.array(f.pose[:2]),moved=f.t)
    return task


def test_stop_at_short_lane_end_with_lateral_offset_completes():
    # v13 closed loop: a 0.7 m residual lane, the vehicle stopped 0.13 m short of its end, 0.5 m beside it
    c=core();f=c.field;f.grid=c.grid;f.t=0.;f.phase='CLEANUP';f.actual_v=0.
    f.pose=np.array([2.85,.55,.1])
    _active(f,[2.3,0.,0.],[3.,0.,0.])
    f.t=30.;f.execute_tasks()
    assert f.active is None and f.completed_tasks==1 and f.phase=='CLEANUP'


def test_stalled_task_is_deferred_and_only_repeated_stalls_block():
    c=core();f=c.field;f.grid=c.grid;f.phase='CLEANUP';f.actual_v=0.;f.pose=np.array([0.,0.,0.])
    for n in range(3):
        f.t=100.*n;_active(f,[5.,0.,0.],[15.,0.,0.],seg_last=False)
        f.t+=25.;f.execute_tasks()
        assert f.active is None
        if n<2:
            assert f.phase=='CLEANUP' and f.reason=='tracking_stalled_task_deferred' and len(f.deferred)==n+1
    assert f.phase=='BLOCKED' and f.reason=='tracking_stalled'


def test_ordinary_coverage_queue_still_takes_nearest_task():
    c=core();f=c.field;f.pose=np.array([0.,0.,0.])
    far,near={'start':np.array([30.,0.,0.])},{'start':np.array([2.,1.,0.])}
    f.queue.extend([far,near])
    assert f.next_task() is near and list(f.queue)==[far]


def test_cleanup_rounds_continue_while_harvesting_and_block_when_idle():
    c=core();g=c.grid;f=c.field
    g.cls[60:100,60:100]=pc.RICE
    f.t=0.;f.grid=g;f.pose=np.array([0.,0.,0.]);f.actual_v=0.
    f.set_outline([[-5,-5],[5,-5],[5,5],[-5,5]],[0,0],'catalog');f.observe()
    for r in range(4):
        g.harvested[60:100,60+r:61+r]=True          # every round harvests a strip
        f.phase='AUDIT';f.audit();assert f.phase=='CLEANUP'
    f.phase='AUDIT';f.audit();assert f.phase=='CLEANUP'   # first round without gain
    f.phase='AUDIT';f.audit();assert f.phase=='BLOCKED' and f.reason=='remaining_crop_unreachable_or_tracking_gap'


def test_checkpoint_cannot_release_a_partially_completed_corner():
    f=rectangle()
    f.corners[0].stage,f.corners[0].count='done',3
    f.corners[1].stage,f.corners[1].count='cut',2
    other=rectangle()
    other.restore_corners(f.checkpoint())
    assert [c.count for c in other.corners]==[3,0,0,0]
    other.prepare()
    assert len(other.outer_queue)==3 and other.corners[0] not in other.outer_queue


def test_planning_delay_is_not_pose_motion_but_moving_gap_cannot_credit_a_cut():
    c=rectangle().outer_queue[0];c.stage='cut'
    p=np.r_[c.base,c.h]
    safe=lambda path:True
    c.tick(0.,p,0.,safe,sample_time=100.)
    c.tick(1.2,p,0.,safe,sample_time=100.1)
    assert not c.error and c.count==0
    # a 1.2 s gap with plausible motion along the swath is bridged and credited (planning cadence under load)
    moved=p.copy();moved[:2]+=.6*c.d
    plan=c.tick(2.4,moved,.5,safe,sample_time=101.3)
    assert not c.error and c.count==0
    # beyond corner_pose_gap_s a moving cut is never bridged
    gap=CONFIG['field_mission']['corner_pose_gap_s']
    far=moved.copy();far[:2]+=.6*c.d
    plan=c.tick(4.,far,.5,safe,sample_time=101.3+gap+.2)
    assert plan['stop'] and c.error=='cut_pose_discontinuity' and c.count==0


def test_unobserved_next_edge_advances_along_the_pass_then_waits():
    # recorded-world loop 2026-11-01: a forward camera never sees the next edge from a standstill at the row end
    c=core();g=c.grid;f=c.field;f.grid=g;f.t=0.;f.actual_v=0.
    ky,kx=np.mgrid[0:g.shape[0],0:g.shape[1]]
    X,Y=(kx+g.k0[0]+.5)*g.cell,(ky+g.k0[1]+.5)*g.cell
    g.cls[(Y>-1.2)&(X<5)]=pc.RICE
    g.refresh()
    pose=(0.,0.,0.);f.pose=np.array(pose)
    c.planner._update_hard(g,pose)
    e,_=pc.detect_edge(g,pose,CONFIG,c.geom)
    plan=f.observe_corner(0.,pose,e,{})
    assert not plan['stop'] and plan['strict_corner'] and plan['cutting']
    end=plan['path'][0]['xy'][-1]
    assert 1.5<end[0]<2.6 and abs(end[1])<.6          # one step forward along the current pass, no turn
    far=(8.,0.,0.)
    plan=f.observe_corner(1.,far,e,{})
    assert plan['stop'] and plan.get('path') is None and c.planner.reason.startswith('前移 8.0 m 后')
    f.observing=None;f.safe=lambda path:False
    plan=f.observe_corner(2.,pose,e,{})
    assert plan['stop'] and c.planner.reason=='等待观测到下一条边，禁止猜测转角'


def jagged_rectangle(r0, r1, c0, c1, shape, depth=3, every=10):
    """Axis-aligned rectangle with 0.75 m bumps and notches all along its outline (as a perception boundary has);
    each touches the outline along a full side, so the contour has no diagonal-only pinch."""
    m=np.zeros(shape,bool);m[r0:r1,c0:c1]=True
    for k,c in enumerate(range(c0+6,c1-8,every)):
        if k%2:
            m[r0-depth:r0,c:c+3]=True;m[r1:r1+depth,c+4:c+7]=True
        else:
            m[r0:r0+depth,c:c+3]=False;m[r1-depth:r1,c+4:c+7]=False
    for k,r in enumerate(range(r0+6,r1-8,every)):
        if k%2:
            m[r:r+3,c0-depth:c0]=True;m[r+4:r+7,c1:c1+depth]=True
        else:
            m[r:r+3,c0:c0+depth]=False;m[r+4:r+7,c1-depth:c1]=False
    return m


def test_field_corners_are_the_real_corners_of_a_jagged_outline():
    m=jagged_rectangle(10,50,10,80,(60,90))                   # 17.5 m x 10 m at 0.25 m
    v=contour_vertices(m,np.array([0,0]),.25)
    assert len(v)>12                                           # stair steps and jags
    c=field_corners(v)
    assert len(c)==4
    expect=np.array([[2.5,2.5],[20.,2.5],[20.,12.5],[2.5,12.5]])
    assert max(np.min(np.linalg.norm(expect-p,axis=1)) for p in c)<1.
    L=np.ones((160,120),bool);L[80:,60:]=False                 # 30 m x 40 m L: its concave corner is kept
    assert len(field_corners(contour_vertices(L,np.array([0,0]),.25)))==6
    small=np.ones((32,40),bool);small[16:,20:]=False            # 4-5 m notch: too small for three cuts
    assert len(field_corners(contour_vertices(small,np.array([0,0]),.25)))<6


def test_small_pieces_and_jags_register_only_the_field_corners():
    c=core();f=c.field;f.grid=c.grid;f.pose=np.zeros(3);f.t=0.;f.actual_v=0.;f.heading=0.
    c.grid.cls[jagged_rectangle(60,100,60,100,c.grid.shape)]=pc.RICE
    c.grid.cls[20:28,20:28]=pc.RICE                            # a 2 m x 2 m crop piece: coverage work only
    f.observe();f.prepare()
    assert f.phase=='PERIMETER' and len(f.outer_queue)==4


def test_choose_takes_the_cheaper_connection_not_the_nearest_lane():
    # near lane A is reached only by reversing over standing crop (crushed); lane B, farther, straight ahead
    c=core();g=c.grid;f=c.field;f.grid=g;f.pose=np.zeros(3);f.t=0.;f.actual_v=0.;f.phase='COVERAGE'
    ky,kx=np.mgrid[0:g.shape[0],0:g.shape[1]]
    X,Y=(kx+g.k0[0]+.5)*g.cell,(ky+g.k0[1]+.5)*g.cell
    g.cls[(X>-4)&(X<-1)&(abs(Y)<4)]=pc.RICE;g.refresh()
    c.planner._update_hard(g,tuple(f.pose))
    A={'start':np.array([-5.,0.,0.]),'end':np.array([5.,0.,0.]),'kind':'COVERAGE'}
    B={'start':np.array([7.,0.,0.]),'end':np.array([12.,0.,0.]),'kind':'COVERAGE'}
    f.queue.extend([A,B])
    task,active=choose(f)
    assert task is B and active is not None and list(f.queue)==[A]


def choose(f):
    """The next task as the planning ticks find it: connect_slice_s of checks per tick, None until done."""
    for ticks in range(1,200):
        picked=f.choose()
        if picked is not None:
            f.choose_ticks=ticks
            return picked
    raise AssertionError('no choice within 200 ticks')


def test_choosing_over_ticks_picks_what_one_tick_picks():
    # On the vehicle a plan must come within plan_timeout_s: choose spreads its connections over ticks while the
    # vehicle holds, and ends with the same choice as all of them in one tick.
    picks=[]
    for slice_s in (None,0.):
        c=core();g=c.grid;f=c.field;f.grid=g;f.pose=np.zeros(3);f.t=0.;f.actual_v=0.;f.phase='COVERAGE'
        f.options=dict(f.options,connect_slice_s=slice_s)
        ky,kx=np.mgrid[0:g.shape[0],0:g.shape[1]]
        X,Y=(kx+g.k0[0]+.5)*g.cell,(ky+g.k0[1]+.5)*g.cell
        g.cls[(X>-4)&(X<-1)&(abs(Y)<4)]=pc.RICE;g.refresh()
        c.planner._update_hard(g,tuple(f.pose))
        lanes=[f.lane(x,x+6.,y,0.,'COVERAGE') for x,y in ((-5.,0.),(7.,0.),(7.,5.))]
        for x,y,q in zip((-5.,7.,7.),(0.,0.,5.),lanes):
            q['lane']=(x,x+6.,y,0.)
        f.queue.extend(lanes)
        task,active=choose(f)
        picks.append(([q is task for q in lanes].index(True),np.round(active['task']['start'],6).tolist(),round(active['cost'],6),f.choose_ticks))
        assert f.choosing is None and len(f.queue)==2
    assert picks[0][:3]==picks[1][:3] and picks[0][3]==1 and picks[1][3]>6    # one candidate check per tick
    # a queue change in between starts the choice again, and so does the vehicle moving
    f.queue.clear();f.queue.extend(lanes[1:]);f.choose()
    assert f.choosing is not None
    f.queue.popleft();f.choose()
    assert f.choosing is None or f.choosing['tasks']==[lanes[2]]
    f.actual_v=.2
    assert f.choose() is None and f.choosing is None                         # connections start at standstill


def test_reversed_lane_cuts_the_same_strip():
    c=core();f=c.field
    t=f.lane(2.,12.,3.,.3,'COVERAGE');t['lane']=(2.,12.,3.,.3)
    r=f.reverse_lane(t);rr=f.reverse_lane(r)
    assert np.allclose(rr['start'],t['start']) and np.allclose(rr['end'],t['end'])
    cut=lambda q:q['start'][:2]+f.geom.cutter_y*np.array([-np.sin(q['start'][2]),np.cos(q['start'][2])])
    n=np.array([-np.sin(.3),np.cos(.3)])
    assert abs(cut(t)@n-cut(r)@n)<1e-6 and abs(pc.wrap(r['start'][2]-t['start'][2]-np.pi))<1e-9


def test_coverage_cuts_the_headland_first_along_it():
    c=core();g=c.grid;f=c.field;f.grid=g;f.pose=np.zeros(3);f.t=0.;f.actual_v=0.;f.heading=0.
    g.cls[40:100,20:140]=pc.RICE                               # 30 m along x, 15 m across
    f.set_outline([[-15,-10],[15,-10],[15,5],[-15,5]],[0,0],'catalog');f.observe();f.phase='COVERAGE'
    tasks=f.tasks()
    head=[t for t in tasks if t['kind']=='HEADLAND'];lanes=[t for t in tasks if t['kind']=='COVERAGE']
    assert head and lanes
    assert all(abs(abs(pc.wrap(t['start'][2]))-np.pi/2)<1e-6 for t in head)     # along the headland
    W=CONFIG['field_mission']['headland_passes']*(2*f.geom.half_width-.2)
    xs=np.array([[t['start'][0],t['end'][0]] for t in lanes])
    assert xs.min()>-15+W-f.geom.cutter_x-1. and xs.max()<15-W+f.geom.cutter_x+1.
    f.queue.extend(tasks)
    f.pose=np.array([-20.,0.,0.]);c.planner._update_hard(g,tuple(f.pose))
    task,_=choose(f)
    assert task['kind']=='HEADLAND'


def test_route_goes_around_a_wall_no_direct_connection_crosses():
    c=core();g=c.grid;f=c.field;f.grid=g;f.pose=np.array([0.,0.,0.]);f.t=0.;f.actual_v=0.
    ky,kx=np.mgrid[0:g.shape[0],0:g.shape[1]]
    X,Y=(kx+g.k0[0]+.5)*g.cell,(ky+g.k0[1]+.5)*g.cell
    g.cls[(abs(X-5)<.5)&(Y<6)]=pc.BLOCKED;g.refresh()
    c.planner._update_hard(g,tuple(f.pose))
    task={'start':np.array([10.,0.,0.]),'end':np.array([16.,0.,0.]),'kind':'COVERAGE'}
    assert f.connect(task,route=False) is None
    active=f.connect(task)
    assert active is not None and any(s['kind']=='ROUTE' for s in active['path'])
    xy=np.vstack([s['xy'] for s in active['path'] if s['kind']=='ROUTE'])
    assert xy[:,1].max()>6.                                    # around the end of the wall


def test_two_vertices_of_one_corner_are_one_obligation():
    # recorded world v3: two outline vertices matched the same remembered corner -> BLOCKED under the strict rule
    f=rectangle();f.options=dict(f.options,corner_failure='defer');first=f.corners[0]
    f.remember_corner=lambda candidate:first
    f.outer_queue.clear();f.register_perimeter()
    assert f.phase=='PERIMETER' and list(f.outer_queue).count(first)==1
    f.options=dict(f.options,corner_failure='stop')
    f.register_perimeter()
    assert f.phase=='BLOCKED' and f.reason=='ambiguous_outer_corner_identity'


def test_corner_approach_takes_the_cheapest_safe_candidate_not_the_shortest():
    f=rectangle();c=f.outer_queue[0]
    pose=np.r_[c.base-12.*c.d+2.*c.n,c.h+.2]
    lengths=[]
    def assess(path):
        lengths.append(sum(s['s'][-1] for s in path))
        return {'cost':-lengths[-1],'crushed_m2':0.}       # pretend longer is cheaper
    chosen=c.approach(pose,lambda p:True,None,assess)
    assert len(lengths)==3 and abs(sum(s['s'][-1] for s in chosen)-max(lengths))<1e-9
    assert all(sg['gear']>0 for sg in chosen)
    shortest=c.approach(pose,lambda p:True)               # without assess: the shortest safe one, as before
    assert abs(sum(s['s'][-1] for s in shortest)-min(lengths))<1e-9


def test_unreachable_staging_never_releases_an_unworked_corner():
    f=rectangle(); f.whole_field=False; c=f.outer_queue.popleft()
    for attempt in range(4):
        c.error='approach_not_observed_or_infeasible'
        f.corner=c
        f.defer_corner(c)
        assert c.stage=='approach' and c.count==0 and c.report()['released'] is None


def test_approach_after_the_third_cut_leads_to_the_turn_never_a_fourth_cut():
    # synthetic narrow headland: a corner deferred after three cuts was re-approached and cut a 4th and 5th time
    f=rectangle();c=f.outer_queue[0]
    c.count,c.stage=3,'approach'
    target=np.r_[c.staging_for(3),c.h]
    start=target.copy();start[:2]-=3*c.d                      # behind the staging pose: a real approach path
    plan=c.tick(0.,start,0.,lambda path:True)
    assert c.stage=='approach' and plan['path']
    c.frame=None
    c.tick(1.,target,0.,lambda path:True)                      # approach finished at the staging pose
    assert c.stage=='turn' and c.count==3


def test_passage_on_other_swaths_cannot_complete_a_corner():
    f=rectangle();f.options=dict(f.options,corner_failure='stop');f.whole_field=False;g=f.grid
    g.harvested[60:100,60:100]=True;g.cls[60:100,60:100]=pc.HARVESTED;g.refresh()
    f.phase='AUDIT';f.audit()
    assert f.phase=='BLOCKED' and f.reason=='unfinished_outer_corner'
    assert all(c.count==0 and c.report()['released'] is None for c in f.corners)


def test_corner_takes_the_heading_of_the_pass_driven_into_it(monkeypatch):
    # synthetic rectangle: the edge estimate at the row end said -12 deg while the pass was driven at 0 deg
    c=core();f=c.field;f.grid=c.grid;f.t=0.;f.actual_v=.8
    for x in np.arange(0.,20.01,.5):
        f.track((x,.05*math.sin(x),0.))
    assert abs(f.pass_heading(15.))<.01
    monkeypatch.setattr(pc,'detect_front',lambda *a,**k:{'assumed':False,'world':[[22.,0.],[22.,10.]]})
    f.pose=np.array([20.,0.,0.]);f.safe=lambda path,**k:False
    f.local_corner(0.,c.grid,(20.,0.,0.),{'heading':math.radians(-12),'side':1},{})
    assert abs(f.corners[-1].h)<.01
    f.trail.clear()                                            # no driven pass: the edge estimate is used
    f.track((0.,0.,0.))
    assert f.pass_heading(15.) is None


def test_vehicle_without_any_plan_reverses_along_its_own_track():
    # recorded world v7: wedged against a ridge inside the keep-out band, every seek candidate infeasible
    c=core();f=c.field;f.grid=c.grid;f.actual_v=.8
    for x in np.arange(0.,12.01,.5):
        f.t=x;f.pose=np.array([x,0.,0.]);f.track(f.pose)
    f.actual_v=0.;c.planner._update_hard(c.grid,tuple(f.pose))
    stop=dict(path=None,maneuver=None,stop=True)
    assert f.unstick(20.,stop)['path'] is None                 # standing still starts the clock
    out=f.unstick(31.,stop)
    back=out['path'][0]
    assert not out['stop'] and back['gear']==-1 and back['kind']=='UNSTICK'
    assert np.allclose(back['xy'][0],[12.,0.]) and 3.5<12.-back['xy'][-1][0]<=8.01
    assert abs(back['yaw']).max()<1e-6                          # heading stays the forward one while reversing


def test_stuck_means_no_displacement_and_repeated_reverse_outs_avoid_the_place():
    c=core();f=c.field;f.grid=c.grid;f.actual_v=.8
    for x in np.arange(0.,20.01,.5):
        f.t=x;f.pose=np.array([x,0.,0.]);f.track(f.pose)
    f.actual_v=-.4                                              # reversing along the track trims, keeps the rest
    for x in np.arange(19.8,17.19,-.2):
        f.pose=np.array([x,0.,0.]);f.track(f.pose)
    assert 16.9<=f.trail[-1][0]<=17.5 and f.trail[0][0]==0.
    f.actual_v=0.;c.planner._update_hard(c.grid,tuple(f.pose))
    flicker=dict(path=[pc.segment([[17.2,0.],[18.,0.]],[0.,0.],1,True,.5,'SEEK_CROP')],stop=False)
    f.unstick(100.,flicker)
    out=f.unstick(111.,flicker)                                 # a plan that never moves the vehicle is still stuck
    assert out['path'][0]['kind']=='UNSTICK'
    for k in range(2):                                          # back at the same place twice more
        f.pose=np.array([17.2,0.,0.]);f.unstick(200.+30*k,flicker);f.unstick(211.+30*k,flicker)
    assert c.planner.avoid is not None and np.linalg.norm(c.planner.avoid['xy']-[17.2,0.])<.5


def test_repeated_seeks_in_one_small_area_without_harvest_avoid_it():
    # recorded world v8: seeks back and forth within 13 m for 100 s, 20 m2 harvested, then no-progress BLOCKED
    c=core();f=c.field;f.grid=c.grid;f.actual_v=.3;f.pose=np.zeros(3)
    for k in range(4):
        f.pose=np.array([3.*(k%2),0.,0.])
        c.planner.maneuver=dict(kind='SEEK_CROP',id=100+k,path=[])
        f.watch_seeks(30.*k)
    assert c.planner.avoid is not None and np.linalg.norm(c.planner.avoid['xy']-[1.5,0.])<.1


def test_unstick_reverse_is_not_handed_over_and_no_unstick_when_nothing_is_left():
    # synthetic obstacle field: the reverse-out was replaced by the row-end logic on the next tick, every 10 s
    c=core();f=c.field;f.grid=c.grid;f.actual_v=.8
    for x in np.arange(0.,12.01,.5):
        f.t=x;f.pose=np.array([x,0.,0.]);f.track(f.pose)
    f.actual_v=0.;c.planner._update_hard(c.grid,tuple(f.pose))
    stop=dict(path=None,maneuver=None,stop=True)
    f.unstick(20.,stop);out=f.unstick(31.,stop)
    assert c.planner.maneuver['hold'] and out['path'][0]['kind']=='UNSTICK'
    plan=c.planner.step(31.1,c.grid,tuple(f.pose),True,'',True,'')
    assert plan['path'] and plan['path'][0]['kind']=='UNSTICK'      # still the reverse-out, not the edge
    done=core().field;done.grid=core().grid;done.actual_v=.8
    for x in np.arange(0.,12.01,.5):
        done.t=x;done.pose=np.array([x,0.,0.]);done.track(done.pose)
    done.actual_v=0.;done.local._set(0.,'IDLE','局部地图中没有可达的未收作物边')
    done.unstick(20.,stop)
    assert done.unstick(40.,stop)['path'] is None                   # field finished: standing is the end


def test_unstick_falls_back_to_a_straight_reverse_and_reports_when_nothing_is_safe():
    # recorded world v9: stopped 0.6 m before the keep-out band with no usable track; nothing reversed it
    c=core();f=c.field;f.grid=c.grid;f.actual_v=0.;f.pose=np.array([0.,0.,0.]);f.trail.clear()
    c.planner._update_hard(c.grid,tuple(f.pose))
    stop=dict(path=None,maneuver=None,stop=True)
    f.unstick(0.,stop);out=f.unstick(11.,stop)
    back=out['path'][0]
    assert back['gear']==-1 and np.allclose(back['xy'][-1],[-2.,0.]) and f.unstick_done==1
    g=core();m=g.field;m.grid=g.grid;m.actual_v=0.;m.pose=np.zeros(3);m.trail.clear();m.safe=lambda path,**k:False
    m.local._set(0.,'OBSTACLE_STOP','边界硬约束')
    m.unstick(0.,stop);assert m.unstick(11.,stop)['path'] is None
    assert m.unstick_declined==1 and '倒车退出不可行' in m.local.reason


def test_reverse_outs_that_keep_returning_to_one_place_give_it_up():
    # synthetic obstacle field: a 41 s reverse-out cycle for 1200 s with no harvest
    c=core();f=c.field;f.grid=c.grid;f.actual_v=0.;f.pose=np.array([17.,12.,0.])
    f.unsticks=[(np.array([17.,12.]),100.*k) for k in range(4)]   # no avoid zone active any more (it had expired)
    stop=dict(path=None,maneuver=None,stop=True)
    f.unstick(500.,stop);out=f.unstick(511.,stop)
    assert out['path'] is None and c.planner.state=='IDLE' and c.planner.reason.startswith('局部地图中没有可达')
    assert c.planner.avoid['until']==float('inf') and len(f.gave_up)==1
    c.planner._set(520.,'ROW_END','等待观测到下一条边，禁止猜测转角')   # the local planner waits again ...
    assert f.unstick(600.,stop)['path'] is None                       # ... still no new reverse-out cycle ...
    # ... and the standstill is reported as the give-up, not as that wait (synthetic obstacle field v13)
    assert c.planner.state=='IDLE' and '已放弃' in c.planner.reason
    def no_planning(*a,**k):
        raise AssertionError('planner called while parked')
    step,c.planner.step=c.planner.step,no_planning
    f.corner=None
    assert f.local_step(605.,c.grid,(17.,12.,0.),0.,True,True,'','')['stop']   # held between re-checks
    c.planner.step=step
    c.planner._set(700.,'ROW_END','等待观测到下一条边，禁止猜测转角')
    moving=dict(path=['seek elsewhere'],maneuver=None,stop=False)
    assert f.unstick(700.,moving) is moving                           # a plan that leaves is not held back


def test_travel_to_a_new_place_counts_as_progress_but_back_and_forth_does_not():
    c=core();f=c.field;g=c.grid
    f.step(0.,g,(0.,0.,0.),0.,True,True)
    for k in range(1,60):                                       # 59 s over known ground, 0.5 m/s, no harvest
        f.step(float(k),g,(.5*k,0.,0.),.5,True,True)
    assert f.phase!='BLOCKED' and f.last_progress>=50.
    c2=core();h=c2.field;g2=c2.grid;h.options=dict(h.options,corner_failure='stop')
    h.step(0.,g2,(0.,0.,0.),0.,True,True)
    for k in range(1,60):                                       # back and forth within 4 m
        h.step(float(k),g2,(4.*(k%2),0.,0.),.5,True,True)
    assert h.phase=='BLOCKED' and h.reason=='no_progress_requires_operator'



def test_open_field_at_vehicle_is_not_closed_by_neighbour_or_four_metre_gap():
    c = WalkingCore(CONFIG, VEHICLE, (-10,-10,85,65), mission='whole_field')
    f, g = c.field, c.grid
    yy, xx = np.indices(g.shape)
    x, y = (xx+g.k0[0]+.5)*g.cell, (yy+g.k0[1]+.5)*g.cell
    g.cls[:] = pc.HARVESTED
    g.cls[(x>0)&(x<12)&(y>0)&(y<9)] = pc.RICE
    g.cls[(x>0)&(x<12)&(y>=9)] = pc.NEVER
    g.cls[(x>25)&(x<70)&(y>0)&(y<35)] = pc.RICE
    f.grid, f.pose, f.t = g, np.array([6.,5.,0.]), 0.
    f.observe()
    assert not f.closed and not f.tasks() and not f.mission_crop[x>25].any()
    g.cls[:] = pc.ROAD
    g.cls[(x>0)&(x<54)&(y>0)&(y<35)] = pc.RICE
    g.cls[(x>12)&(x<16)&(y>=35)] = pc.NEVER
    g.crop_seen[:] = False
    f.observe()
    assert 0 < f.main_open_ring < .05 and not f.closed and f.outline is None


def test_survey_requires_the_entire_measured_rim_before_interior():
    c=core(); f, g=c.field,c.grid
    g.cls[:] = pc.NEVER
    g.cls[59:101,59:101] = pc.RICE
    f.grid, f.pose, f.t, f.actual_v = g, np.zeros(3), 0., 0.
    f.observe()
    assert f.map_source=='surveying' and not f.closed
    g.cls[:]=pc.ROAD
    g.cls[59:101,59:101]=pc.RICE
    g.cls[73:86,73:86]=pc.NEVER
    g.harvested[59,59:101]=True
    f.observe()
    assert f.closed and f.outline is None and 0 < f.boundary_swept < 1 and f.tasks()==[]
    g.harvested[100,59:101]=True
    g.harvested[59:101,59]=g.harvested[59:101,100]=True
    f.observe(); f.acquire()
    assert f.map_source=='surveyed_perimeter' and f.phase=='PREPARE' and f.unknown_inside==13**2
    assert f.boundary_swept==1 and f.outline is not None


def test_observed_boundary_and_executed_inset_loop_release_interior_with_uncut_rim():
    c = core()
    f, g = c.field, c.grid
    g.cls[20:140,20:140] = pc.RICE
    g.harvested[32,32:128] = g.harvested[127,32:128] = True
    g.harvested[32:128,32] = g.harvested[32:128,127] = True
    g.harvested[32,70:75] = False
    f.grid, f.pose, f.t, f.actual_v = g, np.zeros(3), 0., 0.
    f.observe()
    assert f.closed and not f.fully_closed

    g.harvested[32,70:75] = True
    before = g.harvested.copy()
    f.observe()
    f.acquire()
    assert f.fully_closed and f.phase == 'PREPARE' and f.boundary_swept < 1.
    assert np.array_equal(g.harvested, before) and not g.harvested[20,75]

    g.cls[:20,70:75] = pc.NEVER
    f.observe()
    assert not f.closed and f.outline is None and f.phase == 'ACQUIRE'


def test_stored_concave_outline_creates_no_ground_observations_or_harvest():
    c=core(); f,g=c.field,c.grid
    g.cls[:] = pc.NEVER
    f.grid, f.pose, f.t, f.heading = g, np.zeros(3), 0., 0.
    f.set_outline([[-7,-7],[7,-7],[7,0],[0,0],[0,7],[-7,7]],[-5,-5],'catalog','field1')
    f.observe()
    assert not f.closed and not f.fully_closed and not f.mission_crop.any() and not g.harvested.any()
    assert f.unknown_inside*g.cell**2==147.
    f.phase='COVERAGE'
    assert not f.tasks() and not f.safe([pc.segment([[-4.,-4.],[2.,-4.]],[0,0],1,True,.5,'test')])


def test_newly_discovered_extension_revokes_unswept_field_boundary():
    c = core()
    f, g = c.field, c.grid
    g.cls[50:110, 50:90] = pc.RICE
    g.harvested[50,50:90] = g.harvested[109,50:90] = True
    g.harvested[50:110,50] = g.harvested[50:110,89] = True
    f.grid, f.t, f.pose = g, 0., np.zeros(3)
    f.observe()
    assert f.fully_closed
    f.phase = 'COVERAGE'
    g.cls[50:110, 90:115] = pc.RICE
    f.observe()
    assert f.closed and not f.fully_closed and f.boundary_swept < 1.
    assert f.phase == 'ACQUIRE' and f.tasks() == []


def test_reverse_requires_preexisting_clearance_under_header_body_and_between_plan_samples():
    c=core(); grid=c.grid
    back=pc.segment([[6.,0.],[0.,0.]],[0.,0.],-1,False,.5,'UNSTICK')
    assert pc.reverse_is_open(grid,c.geom,back['xy'],back['yaw'])
    # The left edge of the header reaches y=1.8; the centre and track lines all miss this cell.
    ix,iy,_=grid.index(np.array([4.1]),np.array([1.76]))
    grid.cls[iy,ix]=pc.RICE
    grid.use_reg=True; grid.reg[iy,ix]=pc.HARVESTED; grid.t_reg[iy,ix]=1.
    assert not pc.reverse_is_open(grid,c.geom,back['xy'],back['yaw'])
    assert not pc.evaluate_path(grid,c.geom,[back],CONFIG)['feasible']
    ahead=pc.segment([[0.,0.],[6.,0.]],[0.,0.],1,True,.5,'CUT')
    assert not pc.evaluate_path(grid,c.geom,[ahead,back],CONFIG)['feasible']
    for unknown in (pc.NEVER,pc.CONFLICT,pc.UNKNOWN,pc.BLOCKED):
        grid.cls[iy,ix]=unknown
        assert not pc.reverse_guard(grid,c.geom,[6.,0.,0.],{'path':[back]},5.)
    grid.cls[iy,ix]=pc.ROAD
    assert pc.reverse_guard(grid,c.geom,[6.,0.,0.],{'path':[back]},5.)


def test_oblique_corner_uses_incoming_pass_then_two_inward_full_length_cuts():
    from autohar_planning_core.outer_corner import Corner
    for side in (-1,1):
        c=Corner([6.,0.],0.,side*math.radians(70),side,CONFIG,core().geom)
        ends=np.array([c.lane_end(i) for i in range(3)])
        assert np.allclose(np.diff(ends,axis=0)@c.n,side*2.68)
        assert np.allclose(np.diff(ends,axis=0)@c.d,2.68/math.tan(math.radians(70)))
        for end in ends:
            tips=pc.to_world([*end,c.h],c.g.cut_line)
            assert abs(np.min((tips-c.xy)@c.end_normal))<1e-8
        # Measurements on the existing incoming straight span the whole first swath and stop at its own head.
        observed=np.column_stack((np.linspace(c.base,c.end,180),np.full(180,c.h)))
        c.use_incoming_pass(observed)
        assert c.stage=='cut' and c.count==0
        c.tick(0.,observed[-1],0.,lambda path:True)
        assert c.count==1 and c.stage=='retrace'
        back=c.tick(.1,observed[-1],0.,lambda path:True)['path'][0]
        assert back['gear']==-1 and np.allclose(back['xy'],observed[::-1,:2])
        # Exercise the measured cut/retrace/turn sequence with space for every move, stopping each time.
        t=.1; pose=observed[-1]; stages=[]
        for gear in (-1,1,-1,1,-1,1):
            segment=c.tick(t,pose,0.,lambda path:True)['path'][0]
            assert segment['gear']==gear
            stages.append(segment['kind'])
            if segment['gear'] < 0 and c.count > 1:
                # The executed return stays on this swath, before the previous forward S.
                assert np.allclose(segment['yaw'], c.h)
                assert np.ptp(segment['xy'] @ c.n) < 1e-9
                assert np.min(np.linalg.norm(np.asarray(c.trace)[:,:2]-segment['xy'][-1], axis=1)) < 1e-9
            for xy,yaw in zip(segment['xy'][1:],segment['yaw'][1:]):
                t+=.3;pose=np.array([*xy,yaw])
                c.tick(t,pose,gear*.5,lambda path:True)
            t+=.1;c.tick(t,pose,0.,lambda path:True)
        assert stages==['OUTER_RETRACE','OUTER_CUT_2','OUTER_RETRACE','OUTER_CUT_3','OUTER_RETRACE','OUTER_TURN']
        assert c.stage=='done' and c.count==3


def test_bank_aligned_corner_keeps_measured_return_base_and_parallel_inner_cuts():
    from autohar_planning_core.outer_corner import Corner
    for side in (-1,1):
        c=Corner([30.,0.],0.,side*math.pi/2,side,CONFIG,core().geom,offset=side*2.,hard_end=True)
        nominal=c.base.copy()
        xs=np.linspace(c.base[0]-1.,c.end[0]-12.,180)
        q=np.linspace(0.,1.,len(xs)); span=xs[-1]-xs[0]
        ys=c.offset+side*(.8*(1-3*q*q+2*q**3)+.06*span*(q**3-q*q))
        dy=side*(.8*(-6*q+6*q*q)/span+.06*(3*q*q-2*q))
        observed=np.column_stack((xs,ys,np.arctan(dy)))
        c.use_incoming_pass(observed,np.arange(len(xs))*.1-18.,align_to_bank=True)
        assert c.bank_aligned_entry and c.stage=='cut'
        assert np.linalg.norm(c.base-nominal)>.45
        assert np.array_equal(c.base,c.incoming_trace[0,:2])
        pose=observed[-1].copy();t=0.;kinds=[]
        for gear in (1,-1,1,-1,1,-1):
            path=c.tick(t,pose,0.,lambda path:True)['path']
            assert path and len(path)==1
            sg=path[0];kinds.append(sg['kind'])
            assert sg['gear']==gear
            if gear>0:
                assert np.allclose(sg['xy'][0],pose[:2])
                assert abs(pc.wrap(sg['yaw'][0]-pose[2]))<1e-9
                assert np.allclose(sg['xy'][-1],c.lane_end(c.count))
                assert abs(pc.wrap(sg['yaw'][-1]-c.h))<1e-9
                curvature=np.abs(np.gradient(np.unwrap(sg['yaw']))/np.gradient(sg['s']))
                assert curvature.max()<=1/c.radius+1e-3
                tail=sg['s']>=sg['s'][-1]-c.length
                assert np.ptp(sg['xy'][tail]@c.n)<1e-8
            else:
                # Every reverse waypoint is an executed pose, including its real endpoint.
                measured=np.asarray(c.trace)
                assert all(np.min(np.linalg.norm(measured[:,:2]-xy,axis=1))<1e-9 for xy in sg['xy'])
                if c.count==1:assert np.array_equal(sg['xy'][-1],c.base)
            for xy,yaw in zip(sg['xy'][1:],sg['yaw'][1:]):
                t+=.3;pose=np.array([*xy,yaw]);c.tick(t,pose,gear*.5,lambda path:True)
            t+=.1;c.tick(t,pose,0.,lambda path:True)
        assert c.count==3 and c.stage=='turn' and not c.error
        assert kinds==['OUTER_CUT_1','OUTER_RETRACE','OUTER_CUT_2','OUTER_RETRACE','OUTER_CUT_3','OUTER_RETRACE']
        ends=np.array([c.lane_end(i) for i in range(3)])
        assert np.allclose(np.diff(ends,axis=0)@c.n,side*2.68)
        assert c.joined_cut(np.r_[c.end-c.d,c.h],0) is None  # no room for a full measured cut
        assert c.joined_cut(np.r_[c.base,c.h+.3],1) is None # no heading jump / pivot


def test_old_checkpoint_cannot_certify_the_new_terminal_rule():
    f=rectangle()
    doc=json.loads(f.checkpoint())
    doc['rule']='outer_three_v1'
    doc['corners']=[row[:5]+[True] for row in doc['corners']]
    f.restore_corners(json.dumps(doc))
    assert f.corners and all(c.count==0 and c.stage=='approach' for c in f.corners)


def test_only_measured_return_can_overhang_crop_with_the_header_at_working_height():
    c=core();g=c.grid
    xy=np.array([[5.,0.],[0.,0.]])
    yaw=np.zeros(2)
    xx,yy=np.meshgrid(np.arange(g.shape[1]),np.arange(g.shape[0]))
    y=(yy+g.k0[1]+.5)*g.cell
    g.cls[(y>1.7)&(y<2.)]=pc.RICE                  # only the header's left overhang
    g.refresh()
    assert not pc.reverse_is_open(g,c.geom,xy,yaw)
    assert pc.reverse_is_open(g,c.geom,xy,yaw,True)
    sg=pc.segment(xy,yaw,-1,False,.5,'OUTER_RETRACE')
    assert pc.reverse_guard(g,c.geom,[5.,0.,0.],{'path':[sg]},5.)
    assert not pc.reverse_guard(g,c.geom,[5.,.22,0.],{'path':[sg]},5.)   # no side-slip permission
    g.cls[(y>.9)&(y<1.3)]=pc.RICE; g.refresh()                          # body / track over crop
    assert not pc.reverse_is_open(g,c.geom,xy,yaw,True)
    g.cls[:]=pc.HARVESTED
    for label in (pc.BLOCKED,pc.UNKNOWN,pc.NEVER):
        g.cls[y>1.7]=label;g.refresh()
        assert not pc.reverse_is_open(g,c.geom,xy,yaw,True)

def test_turning_chassis_grazes_corner_of_open_cell_without_entering_neighbour():
    # Three poses from the second real simulated swath. The coarse sweep box touched the next
    # standing-crop cell at (103.625, 1.625), although the measured rectangle cleared it.
    rect=[-2.46,1.44,-1.35,1.55]
    start=np.array([[105.6128,3.6676,.2464]])
    end=np.array([[105.5224,3.6451,.2412]])
    cell=np.array([[103.625,1.625]])
    assert not pc.sweep_intersects(cell,start,end,[rect],.125,3.)
    assert pc.sweep_intersects(cell+np.array([0.,.02]),start,end,[rect],.125,3.)


def test_reverse_needs_observed_harvest_or_the_executed_blade():
    c = core()
    g = c.grid
    g.cls[:] = pc.RICE
    p = np.array([[0., 0.]])
    ix, iy, _ = g.index(p[:,0], p[:,1])
    g.harvest(p, 1.)  # measured body passage, also the only evidence in legacy display history
    assert g.effective(iy,ix)[0] == pc.HARVESTED
    assert not g.confirmed_reverse_ground(iy,ix,'harvested')[0]
    old = g.snapshot('local')
    g.harvest(p, 2., cutter=True)
    assert g.confirmed_reverse_ground(iy,ix,'harvested')[0]
    g.t_obs[iy,ix] = 3.  # newer standing rice contradicts the old cut
    assert not g.confirmed_reverse_ground(iy,ix,'harvested')[0]
    for label in (pc.NEVER, pc.UNKNOWN, pc.CONFLICT, pc.BLOCKED):
        g.cls[iy,ix] = label
        assert not g.confirmed_reverse_ground(iy,ix,'observed')[0]
    fresh = core().grid
    fresh.cls[:] = pc.RICE
    fresh.restore(old, 'local')
    assert not fresh.confirmed_reverse_ground(iy,ix,'harvested')[0]


def test_continue_records_only_local_geometry_and_dispatches_other_work():
    f=rectangle()
    f.options=dict(f.options,corner_failure='continue')  # explicitly exercise the legacy bypass policy
    assert f.continue_reachable
    c=f.outer_queue.popleft();f.corner=c
    c.stage,c.count,c.error='retrace',1,'retrace_outside_confirmed_open_ground'
    f.safe=lambda path,**kw:False
    before=f.grid.harvested.copy()
    f.execute_tasks()
    assert f.corner is None and c.stage=='residual' and c.count==1 and f.phase=='PERIMETER'
    assert not c.exit_flown and np.array_equal(before,f.grid.harvested)
    saved=f.checkpoint()
    restored=rectangle();restored.options=dict(restored.options,corner_failure='continue');restored.restore_corners(saved);restored.prepare()
    assert restored.corners[0].count==1 and restored.corners[0] not in restored.outer_queue
    for other in f.outer_queue:other.stage,other.count='done',3
    f.outer_queue.clear();f.execute_tasks()
    assert f.phase=='COVERAGE' and f.queue and c.stage=='residual'


def test_map_exit_uses_observed_forward_path_and_rejects_a_blocked_exit():
    from autohar_planning_core.outer_corner import Corner
    w=core();f=w.field;g=w.grid
    f.options=dict(f.options,corner_failure='continue')  # explicitly exercise the legacy bypass policy
    c=Corner((10.,0.),0.,math.pi/2,1,CONFIG,w.geom,offset=0.,hard_end=True)
    f.t,f.pose,f.grid=1.,np.array([-4.,0.,0.]),g
    plan=f.mapped_exit(c,'required_measured_return_unavailable')
    assert plan and c.stage=='bypass' and c.count==0
    sg=plan['path'][0]
    assert sg['gear']==1 and sg['cut'] and np.allclose(sg['xy'][0],f.pose[:2])
    assert abs(pc.wrap(sg['yaw'][-1]-c.h2))<1e-8
    for label in (pc.NEVER,pc.BLOCKED):
        g.cls[:]=label;g.refresh()
        assert f.mapped_exit(c,'no_forward_corridor') is None


def test_continue_preserves_localization_fault_and_open_field_audit():
    f=rectangle();c=f.outer_queue.popleft();f.corner=c
    c.stage,c.count,c.error='cut',1,'cut_pose_discontinuity'
    f.execute_tasks()
    assert f.phase=='BLOCKED' and f.corner is c and c.stage!='residual'
    h=rectangle();h.grid.cls[74:76,74:76]=pc.NEVER
    h.outer_queue.clear();h.corners.clear()
    h.phase='AUDIT';h.idle_rounds=4;h.cleanup_round=2
    h.audit()
    assert h.phase!='COMPLETE'


def test_observed_residual_can_finish_after_cleanup_and_measured_stop():
    f=rectangle(); f.phase='AUDIT'; f.preparation='checked'; f.outer_queue.clear()
    f.options=dict(f.options,corner_failure='continue')  # explicitly exercise the legacy bypass policy
    c=f.corners[0]
    for corner in f.corners:corner.stage,corner.count='done',3
    c.stage,c.count,c.residual_reason='residual',1,'required_measured_return_unavailable'
    f.grid.harvested[60:100,60:100]=True; f.grid.harvested[75,75]=False
    f.observe(); f.cleanup_round=2; f.idle_rounds=2
    f.round_harvest=int((f.mission_crop & f.coverage.harvested).sum())
    f.last_pose=f.pose;f.actual_v=.3;f.audit()
    assert f.phase=='AUDIT' and not f.grid.harvested[75,75]
    f.actual_v=0.;f.t+=.2;f.audit();f.t+=.7;f.audit()
    assert f.phase=='COMPLETE' and f.reason=='reachable_work_complete_with_residual'


def test_no_route_in_new_field_waits_for_observation_without_latching_vehicle():
    c=core();f,g=c.field,c.grid
    g.cls[:]=pc.NEVER;g.refresh()
    f.step(0.,g,(0.,0.,0.),0.,True,True)
    plan=f.step(60.,g,(0.,0.,0.),0.,True,True)
    assert plan.get('stop') or not plan.get('path')
    assert f.phase=='ACQUIRE' and not f.report['complete'] and not f.report['blocked']


def test_observation_limit_reuses_a_mapped_forward_bank_but_never_promotes_unknown_ground():
    w=core(); f=w.field; g=w.grid
    y,x=np.indices(g.shape); Y=(y+g.k0[1]+.5)*g.cell
    g.cls[:]=pc.RICE; g.cls[Y< -2.5]=pc.BLOCKED;g.refresh()
    pose=np.zeros(3); f.t=1.; f.grid=g; f.pose=pose
    w.planner._grid=g; w.planner._now=1.; w.planner._update_hard(g,pose)
    edge,_=pc.detect_edge(g,pose,CONFIG,w.geom,None,True)
    assert edge and edge['outer_bank'] and edge['x_hi']>8
    assert f.mapped_edge_ahead(pose,dict(edge,x_end=6.))[0]['s'][-1]>2.
    assert f.mapped_edge_ahead(pose,dict(edge,strip_rice=[0.]*len(pc.EDGE_XS))) is None
    assert f.mapped_edge_ahead(pose,dict(edge,remembered=True)) is None
    g.cls[:,(x[0]+g.k0[0]+.5)*g.cell>1.]=pc.NEVER;g.refresh()
    assert f.mapped_edge_ahead(pose,edge) is None


def test_survey_bank_survives_harvested_strip_without_promoting_unknown():
    # Once the blade has opened the bank edge, crop no longer directly touches it.
    # The physical bank must still win over the parallel, inward crop edge.
    w=core(); g=w.grid; pose=np.zeros(3)
    y,x=np.indices(g.shape); Y=(y+g.k0[1]+.5)*g.cell
    g.cls[:]=pc.RICE; g.cls[Y < -2.5]=pc.BLOCKED
    X=(x+g.k0[0]+.5)*g.cell
    g.cls[(Y >= -.5) & (X > 10.)]=pc.HARVESTED
    strip=(Y >= -2.5) & (Y < -.5)
    for opened in (pc.HARVESTED,pc.SWEPT):
        g.cls[strip]=opened; g.refresh()
        edge,_=pc.detect_edge(g,pose,CONFIG,w.geom,None,True)
        assert edge and edge['outer_bank'] and abs(edge['a']+2.5)<.4
        assert abs(edge['heading'])<.03
        w.planner._grid=g; w.planner._update_hard(g,pose)
        path,_=w.planner._edge_path(pose,edge)
        assert pc.evaluate_path(g,w.geom,path,CONFIG,w.planner.hard)['feasible']
    g.cls[strip]=pc.UNKNOWN; g.refresh()
    edge,_=pc.detect_edge(g,pose,CONFIG,w.geom,None,True)
    assert edge is None or not edge.get('outer_bank')
    # Observed passage is bank support, not evidence of more standing crop.
    g.cls[Y >= -2.5]=pc.HARVESTED; g.refresh()
    edge,_=pc.detect_edge(g,pose,CONFIG,w.geom,None,True)
    assert edge and edge['outer_bank'] and not edge['cutting_now']
    assert not any(edge['strip_rice'])


def test_unrelated_remaining_crop_is_not_excused_by_a_skipped_corner():
    f=rectangle();c=f.corners[0];c.stage='residual'
    cells=np.zeros(f.grid.shape,bool)
    ix,iy,_=f.grid.index(np.array([18.]),np.array([18.]))
    cells[iy,ix]=True
    assert not f.residual_cells_accounted(cells)
    f.task_failed(dict(start=np.array([10.,18.,0.]),end=np.array([18.,18.,0.])),
                  'connection_infeasible_task_deferred')
    assert f.residual_cells_accounted(cells)


def test_map_update_replaces_invalid_exit_at_current_pose_before_deferring():
    from autohar_planning_core.outer_corner import Corner
    w=core(); f=w.field; g=w.grid
    f.options=dict(f.options,corner_failure='continue')  # explicitly exercise the legacy bypass policy
    f.pose=np.array([-3.,0.,0.]);f.grid=g;f.t=4.;f.actual_v=.4
    c=Corner((10.,0.),0.,math.pi/2,1,CONFIG,w.geom,offset=0.,hard_end=True)
    c.stage,c.error,c.residual_reason='bypass','bypass_path_invalidated','required_measured_return_unavailable'
    f.corner=c
    plan=f.drive_corner()
    assert plan.get('path') and not plan['stop'] and f.corner is c
    assert c.stage=='bypass' and not c.error and c.count==0 and not c.exit_flown
    assert np.allclose(plan['path'][0]['xy'][0],f.pose[:2])


def test_mandatory_three_cuts_cannot_exit_early_or_discharge_an_old_partial_corner():
    f=rectangle()
    assert f.require_three_cuts
    c=f.outer_queue.popleft()
    for count in range(3):
        c.count=count
        assert f.mapped_exit(c,'terminal_cut_not_yet_feasible') is None
    c.count,c.stage,c.residual_reason=1,'residual','legacy_bypass'
    restored=rectangle()
    restored.restore_corners(f.checkpoint())
    restored.prepare()
    assert restored.corners[0].count==1 and restored.corners[0] in restored.outer_queue


def test_only_the_executed_part_of_a_grazed_rice_cell_is_available_on_this_return():
    w=core()
    g=w.grid
    ref=np.column_stack((np.arange(6.,-.1,-.25),np.full(25,.05),np.zeros(25)))
    sg=pc.segment(ref[:,:2],ref[:,2],-1,False,.3,'OUTER_RETRACE')
    p=np.array([[4.625,-1.375]])
    ix,iy,_=g.index(p[:,0],p[:,1])
    g.cls[iy,ix]=pc.RICE
    g.t_obs[iy,ix]=1.
    g.harvest(p,2.)
    g.refresh()
    assert not pc.reverse_is_open(g,w.geom,ref[:,:2],ref[:,2],True)
    sg['measured_return']=ref.copy()
    assert pc.reverse_is_open(g,w.geom,ref[:,:2],ref[:,2],True,ref)
    assert pc.reverse_guard(g,w.geom,[5.,.07,0.],{'path':[sg]},2.)
    # 2 cm further out is still in the same quarter-metre cell; its centre is
    # still outside the chassis. Only the exact previous footprint disallows it.
    assert not pc.reverse_guard(g,w.geom,[5.,.03,0.],{'path':[sg]},2.)
    assert not pc.reverse_guard(g,w.geom,[5.,.0499,0.],{'path':[sg]},2.)  # 0.1 mm outward, same cell
    assert not pc.reverse_guard(g,w.geom,[5.,.05,.02],{'path':[sg]},2.)  # changed chassis heading
    g.t_obs[iy,ix]=3.
    assert not pc.reverse_guard(g,w.geom,[5.,.05,0.],{'path':[sg]},2.)
    g.harvest(p,4.,forward=False)
    assert not pc.reverse_guard(g,w.geom,[5.,.05,0.],{'path':[sg]},2.)


def test_measured_return_projects_between_samples_on_the_turn_not_its_chord():
    a=np.array([0.,0.,.1])
    turn=.02
    b=np.r_[pc.to_world(a,[3.*np.sin(turn),3.*(1-np.cos(turn))]),a[2]+turn]
    mid=pc.measured_pose(a,b,.5)
    expected=np.r_[pc.to_world(a,[3.*np.sin(turn/2),3.*(1-np.cos(turn/2))]),a[2]+turn/2]
    assert np.linalg.norm(mid-expected)<1e-12
    assert np.linalg.norm(mid[:2]-(a[:2]+b[:2])/2)>1e-5
    projected,_,u=pc.measured_projection(mid,np.array([a,b]))
    assert np.linalg.norm(projected-mid)<1e-12 and abs(u-.5)<1e-9


def test_timed_return_tracks_measured_motion_without_pursuit_corner_cutting():
    from pkg_harvester_walk_runtime.simulation import KinematicPlant
    w=core(); plant=KinematicPlant(w.geom)
    samples=[plant.pose.copy()]; times=[0.]
    for i in range(120):
        v=.4*min(1.,(120-i)/20)
        omega=v*.04*np.sin(i*.06)
        for _ in range(2):
            plant.advance(v-w.geom.gauge*omega/2,v+w.geom.gauge*omega/2,.05)
        samples.append(plant.pose.copy());times.append((i+1)*.1)
    ref=np.array(samples)[::-1]; times=np.array(times)[::-1]
    sg=pc.segment(ref[:,:2],ref[:,2],-1,False,.5,'OUTER_RETRACE')
    sg.update(measured_return=ref,measured_times=times[0]-times,stop_at_end=True)
    plan=dict(path=[sg],maneuver=dict(seg=0,created=0.))
    control=pc.TrackController(w.config,w.geom);plant.v=0.
    for i in range(230):
        cmd=control.step(i*.1,plant.pose,plan,plant.v)
        for _ in range(2):plant.advance(cmd['v_left'],cmd['v_right'],.05)
        projected,_,_=pc.measured_projection(plant.pose,ref)
        assert np.linalg.norm(plant.pose[:2]-projected[:2])<1e-8
        assert abs(pc.wrap(plant.pose[2]-projected[2]))<1e-8
        assert abs(cmd['v'])<=.5 and abs(cmd['w'])<=abs(cmd['v'])/w.geom.min_radius+1e-12
    assert np.linalg.norm(plant.pose[:2]-ref[-1,:2])<.4


def test_timed_return_resumes_from_the_current_measured_station():
    w=core()
    ref=np.column_stack((np.arange(10.,-.01,-.05),np.zeros(201),np.zeros(201)))
    sg=pc.segment(ref[:,:2],ref[:,2],-1,False,.5,'OUTER_RETRACE')
    sg.update(measured_return=ref,measured_times=np.arange(len(ref))*.1,stop_at_end=True)
    control=pc.TrackController(w.config,w.geom)
    cmd=control.step(80.,ref[100],dict(path=[sg],maneuver=dict(seg=0,created=0.)),0.)
    assert cmd['v']<0 and cmd['w']==0.
    assert cmd['target'][0]<ref[100,0]


def test_crop_edge_allowance_is_15cm_not_a_whole_raster_cell():
    w=core();g=HarvestGrid((-6.,-4.,6.,4.),cell=.05)
    yy,xx=np.indices(g.shape)
    Y=(yy+g.k0[1]+.5)*g.cell
    # Right chassis edge = -1.35; rice ends at -1.20: exactly 15 cm overlap.
    g.cls[:]=np.where(Y < -1.20,pc.RICE,pc.HARVESTED)
    g.t_obs[:]=100.;g.refresh()
    ref=np.array([[2.,0.,0.],[0.,0.,0.]])
    sg=pc.segment(ref[:,:2],ref[:,2],-1,False,.3,'OUTER_RETRACE')
    sg['measured_return']=ref.copy()
    plan=dict(path=[sg]);pose=np.array([1.,0.,0.])
    assert not pc.reverse_guard(g,w.geom,pose,plan,1.,0.)
    before=g.harvested.copy()
    assert pc.reverse_guard(g,w.geom,pose,plan,1.,.15)
    assert np.array_equal(g.harvested,before)  # tolerance is not cutting evidence
    assert pc.reverse_is_open(g,w.geom,ref[:,:2]+[0.,.001],ref[:,2],True,
                              crop_edge_allowance_m=.15)  # complete sweep at 14.9 cm
    assert not pc.reverse_is_open(g,w.geom,ref[:,:2]-[0.,.001],ref[:,2],True,
                                  crop_edge_allowance_m=.15)  # complete sweep at 15.1 cm
    # Fresh crop in the inner footprint still invalidates the return.
    ix,iy,_=g.index(np.array([0.]),np.array([0.]))
    g.cls[iy,ix]=pc.RICE;g.refresh()
    assert not pc.reverse_guard(g,w.geom,pose,plan,1.,.15)
    g.cls[iy,ix]=pc.HARVESTED
    ix,iy,_=g.index(np.array([0.]),np.array([-1.325]))
    for cls in (pc.BLOCKED,pc.UNKNOWN,pc.CONFLICT,pc.NEVER):
        g.cls[iy,ix]=cls;g.refresh()
        assert not pc.reverse_guard(g,w.geom,pose,plan,1.,.15)
    g.cls[iy,ix]=pc.RICE;g.refresh()
    assert not pc.reverse_guard(g,w.geom,[1.,.3,0.],plan,1.,.15)  # tracking error still checked


def test_crop_edge_allowance_keeps_ordinary_header_and_between_sample_checks():
    w=core();g=HarvestGrid((-10.,-4.,10.,4.),cell=.05)
    g.cls[:]=pc.HARVESTED;g.t_obs[:]=1.;g.refresh()
    xy=np.array([[6.,0.],[-6.,0.]]);yaw=np.zeros(2)
    # New rice/obstacle between sparse endpoints, entirely outside both endpoint bodies.
    ix,iy,_=g.index(np.array([0.]),np.array([-1.325]))
    g.cls[iy,ix]=pc.RICE;g.refresh()
    assert pc.reverse_is_open(g,w.geom,xy,yaw,True,crop_edge_allowance_m=.15)
    assert not pc.reverse_is_open(g,w.geom,xy,yaw,False,crop_edge_allowance_m=.15)
    g.cls[iy,ix]=pc.BLOCKED;g.refresh()
    assert not pc.reverse_is_open(g,w.geom,xy,yaw,True,crop_edge_allowance_m=.15)


# ---- shipped edge-follow perimeter policy (operator decision 2026-11-08) ----

def shipped_core(bounds=(-20,-20,20,20)):
    c = WalkingCore(SHIPPED, VEHICLE, bounds, mission='whole_field')
    c.grid.cls[:] = pc.HARVESTED
    c.grid.conf[:] = 1
    c.grid.refresh()
    return c


def test_shipped_policy_is_edge_follow_with_20cm_and_reverse_on_driven_ground():
    assert SHIPPED['field_mission']['corner_failure'] == 'edge_follow'
    assert pc.reverse_rules(SHIPPED) == dict(crop_edge_allowance_m=.2, driven_ground=True)
    f = shipped_core().field
    assert f.edge_follow and f.continue_reachable and not f.require_three_cuts


def test_reverse_on_driven_ground_allows_header_overhang_and_20cm_of_body_only():
    w = shipped_core(); g = HarvestGrid((-10.,-4.,10.,4.), cell=.05)
    yy, xx = np.indices(g.shape); Y = (yy+g.k0[1]+.5)*g.cell
    # Right body edge -1.35 m: standing rice from -1.15 m outward is exactly the 20 cm band. Rice also lies
    # beside the header on the left (header +1.80 m, body +1.55 m).
    g.cls[:] = np.where((Y < -1.15) | (Y > 1.6), pc.RICE, pc.HARVESTED)
    g.t_obs[:] = 100.; g.refresh()
    xy = np.column_stack((np.linspace(4.,-4.,41), np.zeros(41))); yaw = np.zeros(41)
    rules = pc.reverse_rules(SHIPPED)
    assert pc.reverse_is_open(g,w.geom,xy,yaw,**rules)
    assert pc.reverse_is_open(g,w.geom,xy+[0.,.001],yaw,**rules)        # 19.9 cm
    assert not pc.reverse_is_open(g,w.geom,xy-[0.,.001],yaw,**rules)    # 20.1 cm
    # The previous rule kept the header over harvested ground only.
    assert not pc.reverse_is_open(g,w.geom,xy,yaw,crop_edge_allowance_m=.15)
    assert not pc.reverse_is_open(g,w.geom,xy,yaw,crop_edge_allowance_m=.2)
    # Rice the vehicle drove over after it was observed is driven ground; rice observed again later is not.
    ix, iy, _ = g.index(np.array([0.]), np.array([-.4]))
    g.cls[iy,ix] = pc.RICE; g.harvested[iy,ix] = True; g.t_trav[iy,ix] = 150.; g.refresh()
    assert pc.reverse_is_open(g,w.geom,xy,yaw,**rules)
    g.t_obs[iy,ix] = 200.; g.refresh()
    assert not pc.reverse_is_open(g,w.geom,xy,yaw,**rules)
    g.cls[iy,ix] = pc.HARVESTED; g.t_obs[iy,ix] = 100.; g.refresh()
    assert pc.reverse_is_open(g,w.geom,xy,yaw,**rules)
    # Never an obstacle or unknown ground, neither in the outer band nor under the header.
    for y in (-1.30, 1.70):
        ix, iy, _ = g.index(np.array([0.]), np.array([y]))
        keep = g.cls[iy,ix].copy()
        for cls in (pc.BLOCKED, pc.UNKNOWN):
            g.cls[iy,ix] = cls; g.refresh()
            assert not pc.reverse_is_open(g,w.geom,xy,yaw,**rules)
        g.cls[iy,ix] = keep; g.refresh()


def test_edge_follow_registers_no_corner_obligations_and_lets_the_local_planner_turn():
    c = shipped_core(); f = c.field; f.grid = c.grid; f.pose = np.zeros(3); f.t = 0.; f.actual_v = 0.; f.heading = 0.
    c.grid.cls[60:100,60:100] = pc.RICE
    f.trail.extend(np.column_stack((np.arange(-15., .01, .3), np.zeros(51))))     # the pass driven into the corner
    f.observe()
    sl, _, region, _ = f.components[0]
    f.set_outline(contour_vertices(region, f.coverage.k0+[sl[1].start, sl[0].start], f.grid.cell), f.pose[:2],
                  'catalog', 'rectangle')
    f.observe(); f.prepare()
    # harvested ground all around and no bank: the headland already leaves room to turn, no lap is needed
    assert f.phase == 'COVERAGE' and f.preparation == 'headland_laps'
    assert f.history[-1]['reason'] == 'headland_leaves_turning_room'
    assert not f.corners and not f.outer_queue and f.queue
    normal = pc.detect_front
    try:
        # observed next edge: no Corner object; crop still ahead is cut straight on first
        pc.detect_front = lambda *a, **k: dict(assumed=False, world=[[5.,0.],[5.,5.]], hard_end=True)
        ahead = f.local_corner(0., c.grid, np.zeros(3), dict(heading=0., side=1), {})
        assert ahead['path'][0]['kind'] == 'CUT_TO_END' and not ahead.get('strict_corner')
        assert not f.corners and f.corner is None
        # nothing left ahead: the local planner turns (or backs up first)
        c.grid.cls[:] = pc.HARVESTED; c.grid.refresh()
        assert f.local_corner(0., c.grid, np.zeros(3), dict(heading=0., side=1), {}) is None
        assert not f.corners and f.corner is None
        # unseen next edge: still advance along the pass to look, without the strict three-cut flag
        pc.detect_front = lambda *a, **k: dict(assumed=True)
        seen = f.local_corner(0., c.grid, np.zeros(3), dict(heading=0., side=1), {})
        assert seen['path'] and seen['strict_corner'] is False
    finally:
        pc.detect_front = normal


def test_edge_follow_cuts_inward_lanes_parallel_to_the_incoming_pass_then_plans_the_corner_again():
    c = shipped_core(); f = c.field; pl = c.planner
    pose = np.array([10., 0., 0.])
    f.t, f.grid, f.pose, f.actual_v = 0., c.grid, pose, 0.
    f.trail.extend(np.column_stack((np.arange(-10., 10.01, .3), np.zeros(67))))
    pl._grid = c.grid; pl._now = 0.; pl._update_hard(c.grid, pose)
    e = dict(side=1, end_world=[13., 0.], world=[[0.,-.5],[13.,-.5]], heading=0.)
    radius = max(c.geom.min_radius, min(SHIPPED['planning']['turn_radii_m']))
    for k in (1, 2, 3):
        out = f.corner_reverse(float(k), c.grid, pose, e, dict(path=None), '')
        back, cut = out['path']
        assert back['gear'] < 0 and np.allclose(back['xy'][0], pose[:2]) and abs(back['s'][-1]-15.) < .31
        assert pl.maneuver['kind'] == 'INWARD' and pl.maneuver['hold']
        assert pl.maneuver['retry_corner']['end_world'] == e['end_world']
        # lane k of the incoming pass: k swaths into the crop and parallel to it, whatever heading the reverse
        # ended with (from the second lane on it ends inside the previous lane's S)
        assert cut['gear'] > 0 and cut['cut'] and cut['kind'] == 'INWARD_CUT' and out['cutting']
        assert np.allclose(cut['xy'][0], back['xy'][-1])
        straight = cut['s'] >= cut['s'][-1]-3.
        assert np.abs(cut['xy'][straight, 1]-2.68*k).max() < 1e-6 and np.abs(cut['yaw'][straight]).max() < 1e-9
        curvature = np.abs(np.gradient(np.unwrap(cut['yaw']))/np.gradient(cut['s']))
        assert curvature.max() <= 1/radius+1e-2
        # drive it: the lane just cut is the track the next reverse runs along
        f.trail.clear()
        f.trail.extend(cut['xy'][::2])
        pose = np.r_[cut['xy'][-1], cut['yaw'][-1]]
    assert f.corner_reverse(4., c.grid, pose, e, dict(path=None), '') is None   # attempts at this corner spent
    # An optional reverse-only attempt still comes first when configured.
    f.options = dict(f.options, corner_reverse_m=[3.]); f.corner_tries = None
    out = f.corner_reverse(5., c.grid, pose, e, dict(path=None), '')
    assert len(out['path']) == 1 and abs(out['path'][0]['s'][-1]-3.) < .31 and pl.maneuver['kind'] == 'REVERSE'
    # The three-cut policy never backs up this way.
    f.options = dict(f.options, corner_failure='three_cuts'); f.corner_tries = None
    assert f.corner_reverse(5., c.grid, pose, e, dict(path=None), '') is None
    # Once the manoeuvre is driven, the planner plans the same corner again from where it ended.
    called = []
    pl._start_corner = lambda t, g, p, edge, out, recompute=False: called.append((edge, recompute)) or out
    pl.maneuver['seg'] = len(pl.maneuver['path'])-1
    end = pl.maneuver['path'][-1]
    pl.step(6., c.grid, np.r_[end['xy'][-1], end['yaw'][-1]], True, '', True, '')
    assert called and called[0][1] and called[0][0]['end_world'] == e['end_world'] and pl.maneuver is None


def test_edge_follow_cuts_straight_on_while_crop_is_ahead_and_the_footprint_is_clear():
    c = shipped_core(); f = c.field; g = c.grid; pose = np.zeros(3)
    f.t, f.grid, f.pose, f.actual_v = 0., g, pose, 0.
    f.trail.extend(np.column_stack((np.arange(-15., .01, .3), np.zeros(51))))     # the pass driven into the corner
    yy, xx = np.indices(g.shape); X = (xx+g.k0[0]+.5)*g.cell
    # header front 3.08 m, bank clearance 0.20 m: the longest straight advance that keeps the machine off the bank
    for bank, length in ((12., 4.), (6.5, 2.), (4.6, 1.), (3.9, None)):
        g.cls[:] = np.where(X > 3., pc.RICE, pc.HARVESTED); g.cls[X > bank] = pc.BLOCKED; g.refresh()
        out = f.cut_to_end(0., pose, {})
        if length is None:
            assert out is None
        else:
            sg = out['path'][0]
            assert sg['kind'] == 'CUT_TO_END' and sg['cut'] and sg['gear'] > 0 and abs(sg['s'][-1]-length) < 1e-6
    # only along the pass: never straight on along a heading taken in a manoeuvre (into the field interior)
    g.cls[:] = np.where(X > 3., pc.RICE, pc.HARVESTED); g.refresh()
    assert f.cut_to_end(0., pose, {}) is not None
    assert f.cut_to_end(0., np.array([0., 0., math.radians(20.)]), {}) is None
    f.trail.clear()
    f.trail.extend(np.column_stack((np.arange(-15., .01, .3), .05*np.arange(-15., .01, .3)**2)))   # not a straight pass
    assert f.cut_to_end(0., pose, {}) is None
    f.trail.clear()
    f.trail.extend(np.column_stack((np.arange(-15., .01, .3), np.zeros(51))))
    g.cls[:] = pc.HARVESTED; g.refresh()
    assert f.cut_to_end(0., pose, {}) is None        # nothing left ahead: turn instead


def test_a_reverse_may_use_ground_an_earlier_forward_run_of_the_same_plan_cuts():
    c = shipped_core(); g = HarvestGrid((-12., -6., 14., 6.)); geom = c.geom
    yy, xx = np.indices(g.shape); X = (xx+g.k0[0]+.5)*g.cell
    g.cls[:] = np.where(X > -1., pc.RICE, pc.HARVESTED); g.t_obs[:] = 100.; g.refresh()
    xs = np.arange(0., 4.01, .1)
    forward = pc.segment(np.column_stack((xs, np.zeros(len(xs)))), np.zeros(len(xs)), 1, True, .5, 'CORNER')
    back = pc.segment(np.column_stack((xs[::-1][:31], np.zeros(31))), np.zeros(31), -1, False, .5, 'CORNER')
    hard = pc.HardBoundary(g, 0., 0., 30., pc.boundary_clearance(SHIPPED, geom))
    assert not pc.evaluate_path(g, geom, [back], SHIPPED, hard, plan_sweep=True)['feasible']   # standing rice behind
    ev = pc.evaluate_path(g, geom, [forward, back], SHIPPED, hard, plan_sweep=True)
    assert ev['feasible'] and not ev['reverse_unconfirmed']                         # cut by the run before it
    # only for the searched corner turn: ordinary connections keep needing ground cut or driven before the plan
    assert pc.evaluate_path(g, geom, [forward, back], SHIPPED, hard)['reverse_unconfirmed']
    # only ground the forward run actually covers: 0.5 m beside its swath the body core would be on standing rice
    aside = pc.segment(np.column_stack((xs[::-1][:31], np.full(31, .5))), np.zeros(31), -1, False, .5, 'CORNER')
    assert pc.evaluate_path(g, geom, [forward, aside], SHIPPED, hard, plan_sweep=True)['reverse_unconfirmed']


def test_corner_search_turns_a_bank_corner_with_forward_cuts_and_reverses():
    c = shipped_core(); g = HarvestGrid((-30., -8., 12., 25.)); geom = c.geom
    yy, xx = np.indices(g.shape)
    X, Y = (xx+g.k0[0]+.5)*g.cell, (yy+g.k0[1]+.5)*g.cell
    # Banks south (y < -2.5) and east (x > 6); the pass along the south bank is cut up to the vehicle's blade.
    g.cls[:] = pc.RICE
    g.cls[(X < 2.+geom.cutter_x) & (Y > -2.5) & (Y < 1.55)] = pc.HARVESTED
    g.cls[(Y < -2.5) | (X > 6.)] = pc.BLOCKED
    g.t_obs[:] = 100.; g.refresh()
    pose = (2., 0., 0.)
    hard = pc.HardBoundary(g, pose[0], pose[1], 30., pc.boundary_clearance(SHIPPED, geom))
    assert not hard.hits(np.asarray([pose]), geom.keepout_pts).any()
    lat = 1.6+pc.boundary_clearance(SHIPPED, geom)+g.cell
    goal = dict(o=(6., -2.5), h=math.pi/2, m=(-1., 0.), lat=(lat, lat+1.2), along=(-2., 15.))
    path, info = pc.corner_search(g, geom, SHIPPED, pose, goal, hard)
    assert path is not None, info
    gears = [sg['gear'] for sg in path]
    assert -1 in gears and gears[-1] == 1 and path[-1]['kind'] == 'CORNER_FOLLOW'
    assert all(sg['cut'] == (sg['gear'] > 0) for sg in path)                       # forward runs cut, reverses do not
    end = path[-2]
    assert abs(pc.wrap(end['yaw'][-1]-math.pi/2)) <= math.radians(8.)
    assert lat-1e-6 <= 6.-end['xy'][-1][0] <= lat+1.2+1e-6
    for a, b in zip(path[:-1], path[1:]):
        assert np.allclose(a['xy'][-1], b['xy'][0])                                  # one continuous path
    ev = pc.evaluate_path(g, geom, path, SHIPPED, hard, plan_sweep=True)
    assert ev['feasible'] and ev['boundary_hit_s'] is None
    # no single Reeds–Shepp curve fits this corner
    pl = c.planner; pl._grid = g; pl.hard = hard
    entry = (6.-lat, 1.5, math.pi/2)
    assert not any(math.isfinite(q[0]) for q in pc.rs_candidates(g, geom, SHIPPED, pose, [entry], 8., 'CORNER', hard))
    # On the vehicle the search runs in slices over planning ticks (plan_timeout_s): the same turn comes out. The
    # map changing in between does not change it (rasters and keep-out are taken when the search starts).
    steps = pc.corner_search_steps(g, geom, SHIPPED, pose, goal, hard, slice_s=0.)
    first = next(steps)
    g.cls[(X < 2.) & (Y > 3.)] = pc.BLOCKED; g.refresh()
    results = [first]+list(steps)
    assert results[:-1] and all(r is None for r in results[:-1])
    sliced, sliced_info = results[-1]
    assert sliced_info['expanded'] == info['expanded'] and sliced_info['word'] == info['word']
    assert all(np.allclose(a['xy'], b['xy']) and a['gear'] == b['gear'] for a, b in zip(path, sliced))


def test_corner_search_spreads_over_ticks_while_the_vehicle_holds():
    # The planner resumes a corner search left unfinished on the previous tick (no path: the vehicle holds) and drops
    # it once the vehicle has moved (still rolling to a stop: the turn must start where it stands) or the search was
    # not resumed for resume_gap_s.
    c = shipped_core(); pl = c.planner
    pl.search_job = dict(pose=(2., 0., 0.), t=10., steps=iter(()), goal={}, rs_why='')
    assert pl._resumable_search(10.1, (2.03, 0., .01)) is pl.search_job
    assert pl._resumable_search(10.2, (2.1, 0., 0.)) is None and pl.search_job is None
    pl.search_job = dict(pose=(2., 0., 0.), t=10., steps=iter(()), goal={}, rs_why='')
    assert pl._resumable_search(13.5, (2., 0., 0.)) is None


def test_headland_need_is_the_room_the_lane_connection_turns_in():
    c = shipped_core(); f = c.field; f.grid = c.grid
    need = f.headland_need()
    # more than turning out of a lane (4.5 m at R 4 m): the vehicle stands aligned before the next lane and reverses
    # once; less than three laps leave (3.15 + 2 x 2.68 m)
    assert 5.5 < need < 8.5
    assert f.headland_need() == need                   # found once
    # lanes meeting the headland obliquely need more room (either turn side)
    assert f.headland_need(math.radians(30.)) > need


def test_lane_end_angle_takes_the_boundary_edges_the_lanes_end_against():
    c = shipped_core(); f = c.field
    f.outline = np.array([[0., 0.], [40., 0.], [40., 20.], [0., 30.]])     # top edge 14 deg off horizontal
    assert f.lane_end_angle(0.) == 0.                                       # lanes along x end at the vertical sides
    assert abs(math.degrees(f.lane_end_angle(math.pi/2))-15.) < 1e-6       # along y: the oblique top edge, 5 deg steps


def banked_field(ring_m, sliver_m=0., bridge_m=0.):
    """A 40 m x 24 m rice field inside banks, its outer ring_m harvested as edge-following laps leave it, except a
    sliver_m rice strip at the bank (closer than the header reaches) and a bridge_m wide crop bridge across the ring
    on the south side."""
    c = shipped_core((-30., -30., 30., 30.)); g = c.grid; f = c.field
    f.grid, f.pose, f.t, f.actual_v, f.heading = g, np.array([-17., -9., 1.]), 0., 0., 1.
    yy, xx = np.indices(g.shape)
    X, Y = (xx+g.k0[0]+.5)*g.cell, (yy+g.k0[1]+.5)*g.cell
    bank = np.minimum(20.-abs(X), 12.-abs(Y))          # distance inside the field to its banks
    g.cls[:] = pc.RICE
    g.cls[bank <= 0] = pc.BLOCKED
    g.refresh()
    f.set_outline([[-20., -12.], [20., -12.], [20., 12.], [-20., 12.]], f.pose[:2], 'catalog', 'banked')
    f.observe()
    cut = (bank > sliver_m) & (bank < ring_m) & ~((abs(X) < bridge_m/2) & (Y < 0))
    g.cls[cut] = pc.HARVESTED; g.harvested[cut] = True
    g.refresh(); f.observe(); f.last_scan += 1.
    f.follow_edges = lambda: None                      # a lap itself is the local planner's edge following
    return c, f, bank


def test_headland_laps_continue_until_the_measured_room_lets_lane_ends_turn():
    c, f, bank = banked_field(3.4)                     # one outer pass
    room = f.turning_room()
    assert not room['enough'] and room['room_m'] < 3.4 < room['need_m']
    f.prepare()
    assert f.phase == 'HEADLAND_LAPS' and f.preparation == 'headland_laps' and not f.queue
    g = c.grid
    for ring, enough in ((6.1, False), (8.8, True)):  # a second lap inside the first, then a third
        lap = (bank > 0.) & (bank < ring)
        g.cls[lap] = pc.HARVESTED; g.harvested[lap] = True
        g.refresh(); f.observe(); f.last_scan += 1.
        room = f.turning_room()
        assert room['enough'] == enough and (room['room_m'] >= room['need_m']) == enough
        f.headland_laps()
        assert f.phase == ('COVERAGE' if enough else 'HEADLAND_LAPS')
    assert f.phase == 'COVERAGE' and f.history[-1]['reason'] == 'headland_leaves_turning_room'
    tasks = list(f.queue)
    assert tasks and all(t['kind'] == 'COVERAGE' for t in tasks)      # no cross headland strips after the laps
    # lanes along the long side, not the entry heading (1 rad), and up to the crop edge (no headland left uncut)
    assert all(abs(math.sin(t['start'][2])) < 1e-6 for t in tasks)
    ends = np.array([[t['start'][0], t['end'][0]] for t in tasks])
    reach = 20.-8.8+f.geom.cutter_x+.4+2*g.cell
    assert abs(ends).max() <= reach and abs(ends).max() > reach-1.


def test_turning_room_ignores_the_bank_strip_and_a_narrow_crop_bridge():
    # the strip edge following leaves at the bank and a 2 m crop bridge to it where the outer pass closed: neither
    # is a lane end, so three laps are room enough all the same
    c, f, _ = banked_field(8.8, sliver_m=.5, bridge_m=2.)
    room = f.turning_room()
    assert room['enough'], room
    # and the lanes cover the measured piece only: none along the bank strip or over the bridge (cleanup work)
    f.preparation, f.phase = 'headland_laps', 'COVERAGE'
    tasks = f.tasks()
    assert tasks and all(abs(t['start'][1]) < 12.-8.8+f.geom.half_width+1. for t in tasks)
    c, f, _ = banked_field(6.1, sliver_m=.5, bridge_m=2.)
    assert not f.turning_room()['enough']


def test_headland_table_covers_every_lane_end_angle():
    # the vehicle computes headland_need before its first tick (plan_timeout_s); turning_room then only looks it up
    c = shipped_core(); f = c.field
    asked = []
    f.headland_need = lambda a=0.: asked.append(round(abs(float(a)), 4))
    f.headland_table(c.grid)
    assert asked == [round(math.radians(5.*k), 4) for k in range(13)]
    f.outline = np.array([[0., 0.], [40., 0.], [40., 20.], [0., 30.]])
    assert all(round(f.lane_end_angle(h), 4) in asked for h in np.radians(np.arange(0., 180., 7.)))


def test_outer_pass_of_a_reused_boundary_follows_the_bank():
    # With a catalog or checkpoint boundary the survey is skipped: the outer pass is the first headland lap and
    # follows the bank as the survey does (otherwise no edge candidate is found at the entry), until a headland
    # is harvested; later laps follow the cut edge.
    class Seen(Exception):
        pass
    from autohar_planning_core.field_mission import FieldMission
    for ring, bank in ((0., True), (3.4, False)):
        c, f, _ = banked_field(ring)
        f.prepare()
        assert f.phase == 'HEADLAND_LAPS' and f.map_source == 'catalog'
        def step(*a, **k):
            raise Seen(f.local.survey_boundary)
        f.local.step = step
        try:
            FieldMission.follow_edges(f)
        except Seen as seen:
            assert seen.args[0] == bank, (ring, f.turning_room())
        else:
            raise AssertionError('local planner not reached')
        assert f.reason == 'headland_lap_for_turning_room'


def test_lanes_start_after_the_turn_under_way():
    # the room suffices while the local planner is mid-turn (the boundary closing at a corner): the turn is finished
    # on the edges first, no lane is connected from the middle of it
    c, f, _ = banked_field(8.8)
    f.local.maneuver = dict(kind='CORNER')
    f.prepare()
    assert f.phase == 'HEADLAND_LAPS' and f.reason == 'headland_room_enough_finishing_turn' and not f.queue
    f.local.maneuver = None
    f.headland_laps()
    assert f.phase == 'COVERAGE' and f.queue


def test_corner_front_is_the_crop_block_not_the_strip_left_at_the_bank():
    # a headland lap's row end: past the crop block lie the harvested ring and the thin rice strip the outer pass left
    # at the bank. The next edge is the block's end; where the block reaches the bank it is the bank
    for ring_east, x_front, hard in ((6.1, 13.9, False), (0., 20., True)):
        c, f, bank = banked_field(0.)
        g, geom, cfg = c.grid, c.geom, c.planner.cfg
        yy, xx = np.indices(g.shape)
        X, Y = (xx+g.k0[0]+.5)*g.cell, (yy+g.k0[1]+.5)*g.cell
        cut = (bank > .6) & ((Y < -5.9) | (X > 20.-ring_east))
        g.cls[cut] = pc.HARVESTED; g.harvested[cut] = True; g.refresh()
        pose = np.array([6., -5.9+geom.edge_offset(1, cfg['planning']['overlap_m']), 0.])
        e, _ = pc.detect_edge(g, pose, cfg, geom)
        assert e is not None and e['side'] == 1 and e['x_end'] is not None, e
        front = pc.detect_front(g, pose, e, geom, cfg)
        assert not front['assumed'] and front['hard_end'] == hard, (ring_east, front)
        assert all(abs(p[0]-x_front) < .5 for p in front['world']), (ring_east, front['world'])


def test_headland_laps_without_progress_hand_over_to_the_lanes():
    # stuck without a path: the first place is left for a while (laps go on elsewhere), the same place again hands over
    c, f, _ = banked_field(3.4)
    f.prepare()
    assert f.phase == 'HEADLAND_LAPS'
    f.started, f.last_progress, f.last_scan = 0., 0., 100.
    f.step(100.5, c.grid, f.pose, 0., True, True)
    assert f.phase == 'HEADLAND_LAPS' and f.reason == 'headland_lap_left_stuck_place' and not f.queue
    av = f.local.avoid
    assert np.allclose(av['xy'], f.pose[:2]) and av['until'] == 100.5+f.options.get('unstick_avoid_s', 180.)
    assert f.last_progress == 100.5 and f.output['stop'] and not f.output['path']
    f.last_scan = 146.
    f.step(146.5, c.grid, f.pose, 0., True, True)
    assert f.phase == 'COVERAGE' and f.history[-1]['reason'] == 'headland_laps_without_progress' and f.queue


def test_reverse_guard_accepts_twenty_centimetres_off_the_plan():
    # operator rule 2026-11-09: 20 cm off the planned reverse is accepted (planning.reverse_deviation_m); the planned run
    # is checked again on the current map and the actual footprint must stay off impassable cells
    c = shipped_core(); g = c.grid; geom = c.geom
    rules, dev = pc.reverse_rules(SHIPPED), SHIPPED['planning']['reverse_deviation_m']
    assert dev == .2
    yy, xx = np.indices(g.shape)
    Y = (yy+g.k0[1]+.5)*g.cell
    core_edge = max(r[3] for r in geom.ground_rects)-rules['crop_edge_allowance_m']
    g.cls[Y > core_edge+.16] = pc.RICE                      # observed crop whole cells beyond the planned body core
    g.t_obs[:] = 0.; g.refresh()
    xs = np.arange(6., -.01, -.1)
    plan = {'path': [pc.segment(np.column_stack((xs, np.zeros(len(xs)))), np.zeros(len(xs)), -1, False, .3, 'CONNECT')]}
    assert pc.reverse_guard(g, geom, [5., 0., 0.], plan, 2., **rules, deviation_m=dev)
    assert not pc.reverse_guard(g, geom, [5., .18, 0.], plan, 2., **rules)                  # the old check stopped here
    assert pc.reverse_guard(g, geom, [5., .18, 0.], plan, 2., **rules, deviation_m=dev)
    assert pc.reverse_guard(g, geom, [5., .05, .02], plan, 2., **rules, deviation_m=dev)
    # the allowance only adds runs: open at the actual pose goes on although 0.02+3.08*0.07 m counts more than 20 cm
    # (field A corner 2026-11-10, 1.8 cm sideways and 3.5 deg off the plan, stopped)
    assert pc.reverse_guard(g, geom, [5., .02, .07], plan, 2., **rules)
    assert pc.reverse_guard(g, geom, [5., .02, .07], plan, 2., **rules, deviation_m=dev)
    assert not pc.reverse_guard(g, geom, [5., .25, 0.], plan, 2., **rules, deviation_m=dev)  # beyond 20 cm
    ix, iy, _ = g.index(np.array([5.]), np.array([0.]))
    g.cls[iy, ix] = pc.BLOCKED; g.refresh()                 # impassable under the footprint
    assert not pc.reverse_guard(g, geom, [5., .1, 0.], plan, 2., **rules, deviation_m=dev)
    g.cls[iy, ix] = pc.RICE; g.refresh()                    # crop observed on the planned run since it was planned
    assert not pc.reverse_guard(g, geom, [5., .1, 0.], plan, 2., **rules, deviation_m=dev)


def test_edge_follow_cleanup_sets_aside_held_tasks_and_never_blocks():
    # 2026-11-09: the flow must not stop. Stalled tasks are set aside every time (the three-cut policy blocks after
    # stall_limit), and a task the vehicle does not move along for no_progress_s (the run-time reverse guard holds it)
    # is set aside instead of waiting for the operator
    c = shipped_core(); f = c.field; f.grid = c.grid; f.phase = 'CLEANUP'; f.actual_v = 0.; f.pose = np.array([0., 0., 0.])
    assert f.edge_follow
    for n in range(4):
        f.t = 100.*n; _active(f, [5., 0., 0.], [15., 0., 0.], seg_last=False)
        f.t += 25.; f.execute_tasks()
        assert f.active is None and f.phase == 'CLEANUP' and f.reason == 'tracking_stalled_task_deferred'
    c, f, _ = banked_field(3.4)                            # a closed field: the mission runs its tasks
    f.phase, f.pose = 'CLEANUP', np.array([-18., -10., 0.])
    t = 1000.
    f.t = t; _active(f, [5., 0., 0.], [15., 0., 0.], seg_last=False)
    f.active.update(moved=t+40., checked=t+46.)             # tracking not yet stalled, path checked
    f.started, f.last_progress, f.progress_xy, f.last_scan = 0., t, None, t+50.
    f.step(t+46., c.grid, f.pose, 0., True, True)
    assert f.phase == 'CLEANUP' and f.active is None and f.deferred[-1]['residual_reason'] == 'no_progress_task_deferred'
    assert f.output['stop'] and f.last_progress == t+46.
    # their crop is known residual at the end, not a tracking gap
    task = f.deferred[-1]
    cells = np.zeros(c.grid.shape, bool)
    ix, iy, _ = c.grid.index(np.array([9., 10.]), np.array([0., 0.]))
    cells[iy, ix] = True
    assert f.residual_cells_accounted(cells)
    f.deferred = [dict(task, residual_reason='tracking_stalled_task_deferred')]
    assert f.residual_cells_accounted(cells)


# ---- camera 'harvested' labels on ground the vehicle has not cut (operator decision 2026-11-10) ----

def _visual(policy, bounds):
    cfg = dict(SHIPPED, planning=dict(SHIPPED['planning'], map=dict(SHIPPED['planning']['map'], visual_harvested=policy)))
    c = WalkingCore(cfg, VEHICLE, bounds, mission='whole_field'); g = c.grid
    yy, xx = np.indices(g.shape)
    return c, (xx+g.k0[0]+.5)*g.cell, (yy+g.k0[1]+.5)*g.cell


def _observed(c, classes, t=0.):
    """The class raster as the camera reports it: map delta rows through the grid's own ingestion."""
    g = c.grid
    yy, xx = np.nonzero(classes != pc.NEVER)
    rows = np.zeros(len(xx), dtype=[('kx', '<i4'), ('ky', '<i4'), ('semantic', '<u2'), ('confidence', '<f4'), ('flags', '<u2'),
                                    ('active', 'u1'), ('layer', 'u1'), ('z', '<f4'), ('observed_s', '<f4')])
    rows['kx'], rows['ky'], rows['semantic'] = xx+g.k0[0], yy+g.k0[1], classes[yy, xx]
    rows['confidence'], rows['active'], rows['layer'], rows['observed_s'] = 1., 1, 1, t
    c.apply_delta(rows, t)


def test_shipped_policy_reads_a_harvested_label_on_uncut_ground_as_crop():
    assert SHIPPED['planning']['map']['visual_harvested'] == 'crop'
    assert shipped_core().grid.unswept_harvested_is_crop
    assert WalkingCore(SHIPPED, VEHICLE, mission='whole_field').grid.unswept_harvested_is_crop     # the vehicle's grid
    assert not _visual('label', (-5, -5, 5, 5))[0].grid.unswept_harvested_is_crop
    try:
        _visual('guess', (-5, -5, 5, 5))
    except ValueError:
        pass
    else:
        assert False, 'unknown policy accepted'


def test_harvested_label_on_uncut_crop_does_not_end_the_pass_along_the_bank():
    # field test 2026-11-10: the strip to cut along the bank was labelled harvested (9 % rice) and the planner saw a
    # row end 11.8 m ahead, in the middle of a side. Read as crop the pass goes on along the bank.
    def field(policy):
        c, X, Y = _visual(policy, (-10., -20., 40., 20.))
        seen = np.full(c.grid.shape, pc.RICE, np.uint8)
        seen[Y < -2.] = pc.BLOCKED                                   # the bank on the right of the pass
        seen[(Y >= -2.) & (Y < 1.5) & (X > 8.)] = pc.HARVESTED       # standing crop in the strip to cut
        _observed(c, seen)
        return c
    pose = (0., 0., 0.)
    c = field('label')
    e, _ = pc.detect_edge(c.grid, pose, SHIPPED, c.geom, None, True)
    assert e['outer_bank'] and e['x_end'] is not None and e['x_end'] < 12. and not c.grid.crop_assumed.any()
    c = field('crop')
    e, _ = pc.detect_edge(c.grid, pose, SHIPPED, c.geom, None, True)
    assert e['outer_bank'] and e['x_end'] is None and e['x_block'] is None and c.grid.crop_assumed.any()


def test_assumed_crop_counts_as_field_only_inside_the_vehicles_own_pass():
    # A 40 m x 24 m field in banks, all of it labelled harvested but one patch. A neighbour's stubble beyond the west
    # bank joins it through the entrance and runs on to ground never seen: read as crop it would keep the outline
    # open for good. What the vehicle's own closed pass encloses is the field.
    def field(policy, entrance=True):
        c, X, Y = _visual(policy, (-40., -30., 40., 30.)); g, f = c.grid, c.field
        inside = np.minimum(20.-abs(X), 12.-abs(Y))        # distance inside the field to its banks
        seen = np.full(g.shape, pc.NEVER, np.uint8)
        seen[inside > 0] = pc.HARVESTED                    # standing crop
        seen[(abs(X) < 5.) & (abs(Y) < 4.)] = pc.RICE      # the patch the camera did call rice
        bank = (inside <= 0) & (inside > -1.)
        seen[bank] = pc.BLOCKED
        if entrance:
            seen[bank & (X < 0) & (abs(Y) < 2.)] = pc.HARVESTED
        seen[(inside <= -1.) & (X > -32.) & (X < 0) & (abs(Y) < 10.)] = pc.HARVESTED     # the neighbour, as far as seen
        _observed(c, seen)
        f.grid, f.pose, f.t, f.actual_v = g, np.array([-9., 0., 0.]), 0., 0.
        return c, f, inside, X, Y
    cell = lambda g, x, y: (int(math.floor(y/g.cell))-g.k0[1], int(math.floor(x/g.cell))-g.k0[0])
    lap = lambda inside: (inside > .5) & (inside < 3.4)    # the outer pass along the bank
    c, f, inside, X, Y = field('crop'); g = c.grid
    f.observe()
    assert not f.closed and f.outline is None
    # the pass under way, with a pocket a corner turn left: no pass around the field yet, nothing is cut away
    g.harvested[lap(inside) & (Y < 0)] = True
    g.harvested[(abs(X-14.) < 3.) & (abs(Y+6.) < 3.) & ~((abs(X-14.) < 1.5) & (abs(Y+6.) < 1.5))] = True
    g.refresh(); f.t = 10.; f.observe()
    assert f._own_pass[1] is None and not f.closed and f.outline is None and f.domain[cell(g, -26., 0.)]
    g.harvested[lap(inside)] = True                        # the pass closed
    g.refresh(); f.t = 20.; f.observe()
    assert f.closed and f.boundary_accounted and f.map_source == 'surveyed_perimeter' and f.outline is not None
    assert f.domain[cell(g, 0., 8.)] and f.mission_crop[cell(g, 0., 8.)]       # crop for the lanes, never labelled rice
    assert f.domain[cell(g, -19.8, 5.)]                                        # up to the bank
    assert not f.domain[cell(g, -26., 0.)] and not f.domain[cell(g, -23., 8.)]  # the neighbour is not this field
    assert 40*24 <= f.domain.sum()*g.cell**2 < 40*24+12
    assert f.assumed_crop*g.cell**2 > 800
    # no way out through the bank, and the pass cuts the north-east corner short: the tip it leaves lies farther
    # from the pass than the pass accounts for, but within a headland of it. It counts whole, assumed crop included.
    c, f, inside, X, Y = field('crop', entrance=False); g = c.grid
    f.observe()
    g.harvested[lap(inside) & ~((X > 16.6) & (Y > 8.6))] = True
    g.harvested[(inside > .5) & (X > 13.5) & (Y > 5.5) & (X+Y >= 23.2) & (X+Y < 26.4)] = True
    g.refresh(); f.t = 10.; f.observe()
    assert f.closed and f.boundary_accounted and f.domain[cell(g, 19.6, 11.6)] and f.mission_crop[cell(g, 19.6, 11.6)]
    assert not f.domain[cell(g, -26., 0.)]
    # the rim of a field cut back at the pass is ragged: its outline is traced on the solid form
    from autohar_planning_core.field_outline import solid
    ragged = np.zeros((6, 6), bool); ragged[:3, :3] = True; ragged[3, 3] = True; ragged[4:, 4:] = True
    assert solid(ragged).sum() == ragged.sum()+4 and (solid(solid(ragged)) == solid(ragged)).all()
    try:
        contour_vertices(ragged, np.array([0, 0]), .25)
    except ValueError:
        pass
    else:
        assert False, 'corner-only contacts traced'
    assert len(contour_vertices(solid(ragged), np.array([0, 0]), .25)) >= 3
    # 'label': the field is what the camera called rice
    c, f, inside, X, Y = field('label'); g = c.grid
    g.harvested[lap(inside)] = True
    g.refresh(); f.observe()
    assert f.domain.sum()*g.cell**2 == 80. and not f.domain[cell(g, 0., 8.)] and f.assumed_crop == 0


def test_assumed_crop_beside_the_entrance_does_not_make_the_field_ambiguous():
    # synthetic field with neighbours, 2026-11-11: from the entrance road the vehicle reaches its field (rice, with a
    # bare margin labelled harvested) and the neighbour's stubble beside the road; read as crop both are candidates
    # and the mission stood at 'ambiguous_field_at_entry'. Only the field holds rice the camera saw.
    def field(policy, neighbour):
        c, X, Y = _visual(policy, (-30., -20., 30., 20.)); g, f = c.grid, c.field
        seen = np.full(g.shape, pc.HARVESTED, np.uint8)
        seen[(X > 3.) & (abs(Y) < 8.)] = pc.RICE                     # the field, a bare margin around it
        seen[(X > -1.) & (X < 0) | (abs(Y) > 11.) & (abs(Y) < 12.) & (X > -1.)] = pc.BLOCKED     # its banks
        seen[(X > -6.) & (X < 1.) & (abs(Y) < 2.)] = pc.ROAD         # the ramp through the west bank
        seen[(X > -6.) & (X < -3.)] = pc.ROAD                        # the road along the bank
        if neighbour == pc.RICE:
            seen[(X < -7.) & (abs(Y) < 8.)] = pc.RICE                # an unharvested neighbour across the road
        _observed(c, seen)
        f.grid, f.pose, f.t, f.actual_v = g, np.array([-2., 0., 0.]), 0., 0.
        f.observe()
        return f, g
    f, g = field('crop', pc.HARVESTED)
    assert not f.field_ambiguous and f.components
    iy, ix = int(math.floor(0./g.cell))-g.k0[1], int(math.floor(10./g.cell))-g.k0[0]
    assert f.domain[iy, ix]                                          # the field with the rice, not the stubble
    f, g = field('crop', pc.RICE)
    assert f.field_ambiguous and not f.components                    # two fields of seen rice stay the operator's call
    f.target_point = np.array([10., 0.])
    f.observe()
    assert not f.target_pending and not f.field_ambiguous and f.components
    assert f.target_crop_mask(np.array([10., -12., 900.]), np.zeros(3)).tolist() == [True,False,False]
    f, _ = field('crop', pc.RICE)
    f.target_point = np.array([-4., 0.])  # a pin on the entrance road supplies no crop witness
    f.observe()
    assert f.target_pending and not f.components
    f, g = field('label', pc.HARVESTED)
    assert not f.field_ambiguous and f.components


def test_candidate_selection_continues_past_cheaper_unobserved_footprint(monkeypatch):
    c = core()
    planner = c.field.local
    candidates = [(cost, dict(cost=cost, crushed_m2=0., boundary_hit_s=None, unknown_frac=0.), path,
                   3., [('L',1.)]) for cost,path in [(1.,'unknown'),(2.,'known')]]
    monkeypatch.setattr(pc, 'rs_candidates', lambda *args: candidates)
    planner.candidate_admission = lambda path: 'unobserved_vehicle_footprint' if path == 'unknown' else None
    args = (0., c.grid, (0.,0.,0.), 'CORNER', [(2.,1.,0.)], {})
    assert planner._plan_maneuver(*args)['path'] == 'known'
    planner.candidate_admission = lambda path: 'blocked_vehicle_footprint'
    assert planner._plan_maneuver(*args)['failed']
    assert planner.candidate_rejections == {'blocked_vehicle_footprint':2}


# Global closure gates every whole-field stage, including stored boundaries and audit refreshes.
def test_saved_outline_requires_global_semantics_before_prepare():
    for source in ('catalog', 'checkpoint'):
        c, f, bank = banked_field(0.)
        f.map_source = source
        ring = f.outline.copy()
        # A saved polygon with only interior observations is not a closed semantic map.
        c.grid.cls[bank <= 0] = pc.NEVER
        c.grid.refresh(); f.observe()
        assert not f.closed and not f.fully_closed
        f.acquire()
        assert f.phase == 'ACQUIRE' and f.tasks() == []
        # Once its actual semantic outer rim is complete, existing later stages may proceed.
        c.grid.cls[bank <= 0] = pc.BLOCKED
        c.grid.refresh()
        f.t += 1.; f.observe(); f.acquire()
        assert f.fully_closed and f.phase == 'PREPARE'
        assert not c.grid.harvested.any()
        np.testing.assert_array_equal(f.outline, ring)


def test_lost_global_closure_revokes_pending_interior_work_in_every_stage():
    for phase in ('PREPARE', 'HEADLAND_LAPS', 'PERIMETER', 'COVERAGE', 'CLEANUP', 'AUDIT'):
        c, f, bank = banked_field(3.4)
        assert f.fully_closed
        f.phase = phase
        pending = {'task': {'kind': 'COVERAGE'}, 'path': [object()]}
        f.active = pending
        f.queue.append(pending['task'])
        f.choosing = iter([pending])
        f.local.maneuver = pending
        f.local.row_end = object()
        f.local.search_job = object()
        f.stop_since = 0.
        # Remove one part of the *outer* semantic rim while retaining the stored polygon and old sweep.
        yy, xx = np.indices(c.grid.shape)
        X, Y = (xx+c.grid.k0[0]+.5)*c.grid.cell, (yy+c.grid.k0[1]+.5)*c.grid.cell
        c.grid.cls[(abs(X) < 2.) & (Y >= 12.) & (Y < 13.)] = pc.NEVER
        c.grid.refresh()
        f.step(2., c.grid, f.pose, 0., True, True)
        assert f.phase == 'ACQUIRE' and not f.fully_closed, phase
        assert f.outline is not None and f.field_id == 'banked'
        assert f.active is f.choosing is f.local.maneuver is f.local.row_end is f.local.search_job is None
        assert not f.queue and f.stop_since is None and not f.tasks()
        assert f.output['stop'] and not f.output['path']


def test_audit_map_refresh_cannot_resume_cleanup_after_closure_is_lost():
    c, f, bank = banked_field(3.4)
    f.phase = 'AUDIT'
    c.grid.cls[bank <= 0] = pc.NEVER
    c.grid.refresh()
    f.audit()
    assert f.phase == 'ACQUIRE' and not f.fully_closed
    assert not f.queue and not f.tasks()


def test_an_internal_closed_pass_cannot_certify_the_global_field_boundary():
    c, X, Y = _visual('crop', (-35., -35., 35., 35.))
    g, f = c.grid, c.field
    inside = np.minimum(28.-abs(X), 28.-abs(Y))
    seen = np.full(g.shape, pc.NEVER, np.uint8)
    seen[inside > 0] = pc.HARVESTED
    seen[(abs(X) < 2.) & (abs(Y) < 2.)] = pc.RICE
    seen[(inside <= 0) & (inside > -1.)] = pc.BLOCKED
    _observed(c, seen)
    f.grid, f.pose, f.t, f.actual_v = g, np.array([0., 0., 0.]), 0., 0.
    f.observe()
    assert not f.fully_closed and f.outline is None
    radius = np.maximum(abs(X), abs(Y))
    g.harvested[(radius > 9.) & (radius < 12.)] = True
    g.refresh(); f.t = 10.; f.observe()
    assert not f.fully_closed and f.outline is None
    assert not f.boundary_accounted and not f.tasks()
    # The same local loop must not erase assumed crop inside an explicitly known field.
    f.set_outline([[-28., -28.], [28., -28.], [28., 28.], [-28., 28.]], [0., 0.], 'catalog', 'large')
    f.observe()
    assert f.fully_closed
    assert f.domain.sum()*g.cell**2 == 3136.
    assert f.mission_crop.sum()*g.cell**2 == 3136.


def test_retry_approach_for_the_recorded_215_cell_residual():
    c = WalkingCore(SHIPPED, VEHICLE, (-20,-20,20,20), mission='whole_field')
    g, m = c.grid, c.field
    m.grid, m.pose, m.actual_v = g, (12.23011383,6.47285514,1.57228275), 0.
    m.phase, m.fully_closed, m.heading = 'CLEANUP', True, 0.
    # Quarter-metre cell indices in world coordinates from the 102.5 m² stop trace.
    mask = np.zeros(g.shape, bool)
    for iy, lo, hi in [(7,16,43),(8,18,43),(9,19,43),(10,20,43),(11,21,43),
                       (12,22,43),(13,23,43),(14,24,43),(15,24,43),
                       (16,25,28),(16,43,43),(17,25,25)]:
        mask[iy-g.k0[1], lo-g.k0[0]:hi-g.k0[0]+1] = True
    m.mission_crop = mask
    assert mask.sum() == 215
    forward, = m.tasks()
    failed = m.reverse_lane(forward)
    np.testing.assert_allclose(failed['end'], [6.155,3.275,-math.pi])
    m.deferred = [dict(failed, residual_reason='reverse_connection_rejected')]
    lanes = m.tasks()
    assert len(lanes) == 3
    assert all(abs(math.cos(q['lane'][3])) < 1e-6 for q in lanes)
    assert not g.harvested[mask].any()

    # A generic tracking delay or another field's failure does not rotate this island.
    m.deferred = [dict(failed, residual_reason='tracking_stalled_task_deferred')]
    assert len(m.tasks()) == 1
    far = dict(failed, start=failed['start']+np.array((0.,40.,0.)),
               end=failed['end']+np.array((0.,40.,0.)), residual_reason='reverse_connection_rejected')
    m.deferred = [far]
    assert len(m.tasks()) == 1


def test_reverse_guard_reschedules_only_the_rejected_active_lane():
    c = WalkingCore(SHIPPED, VEHICLE, (-20,-20,20,20), mission='whole_field')
    m = c.field
    task = m.lane(1.,4.,2.,0.,'CLEANUP')
    task['lane'] = (1.,4.,2.,0.)
    active = dict(task=task)
    m.active = active
    m.phase = 'ACQUIRE'
    m.reject_reverse_connection(dict(maneuver=active))
    assert m.active is active and not m.deferred
    m.phase = 'CLEANUP'
    m.reject_reverse_connection(dict(maneuver=active))
    assert m.active is active and not m.deferred
    m.fully_closed = True
    m.reject_reverse_connection(dict(maneuver=dict(active)))
    assert m.active is active and not m.deferred
    m.reject_reverse_connection(dict(maneuver=active))
    assert m.active is None and len(m.deferred) == 1
    assert m.deferred[0]['residual_reason'] == 'reverse_connection_rejected'


def test_cleanup_retry_is_local_to_intersecting_residual_islands():
    for layout in ('two', 'third_inside', 'third_separate'):
        c = WalkingCore(SHIPPED, VEHICLE, (-20,-20,20,20), mission='whole_field')
        g, m = c.grid, c.field
        m.grid, m.pose, m.heading = g, (0.,0.,0.), 0.
        m.phase, m.fully_closed = 'CLEANUP', True
        m.mission_crop = np.zeros(g.shape, bool)
        m.mission_crop[60:100,50:111] = True
        g.harvested[:] = True
        g.harvested[65:94,54:61] = g.harvested[65:94,97:104] = False
        if layout == 'third_inside':
            g.harvested[69:90,75:84] = False
        if layout == 'third_separate':
            m.mission_crop[115:143,115:135] = True
            g.harvested[119:135,118:129] = False

        baseline = m.tasks()
        # Preserve all endpoints, cutter offsets, lane order and direction for a remote failure.
        def geometry(lanes):
            return [tuple(t['lane']) for t in lanes]

        def failed(lo, hi, across):
            return dict(m.lane(lo,hi,across,0.,'CLEANUP'), lane=(lo,hi,across,0.),
                        residual_reason='reverse_connection_rejected')
        m.deferred = [failed(25.,32.,25.)]
        assert geometry(m.tasks()) == geometry(baseline)

        left = np.zeros(g.shape, bool)
        left[65:94,54:61] = True
        left_xy = m.uv(left, 0.)
        missed = failed(left_xy[:,0].min(), left_xy[:,0].max(), left_xy[:,1].mean())
        right_xy = m.uv(m.mission_crop & ~g.harvested & ~left, 0.)
        assert m.cells_on_lane(missed, left_xy).any() and not m.cells_on_lane(missed, right_xy).any()
        m.deferred = [missed]
        revised = m.tasks()
        original_other = [t for t in baseline if m.cells_on_lane(t, right_xy).any()]
        actual_other = [t for t in revised if m.cells_on_lane(t, right_xy).any()]
        assert original_other and geometry(actual_other) == geometry(original_other)
        # Every target cell assignment outside the failed island retains its original geometry.
        left_after = [t for t in revised if m.cells_on_lane(t, left_xy).any()]
        assert left_after and all(abs(math.cos(t['lane'][3])) < 1e-6 for t in left_after)
