"""CPU acceptance cases, including reproductions from the unmodified baseline."""
import ast
import math
from pathlib import Path
import types
import unittest

from pkg_harvester_autonomy.coverage_planner import CoverageSpec, FieldSpec, generate_segments
from pkg_harvester_autonomy.control_validation.vehicle import Vehicle, integrate
from pkg_harvester_autonomy.control_validation.execution import ActionSession, Progress, HeaderFeedback
from pkg_harvester_autonomy.control_validation.arbiter import Arbiter, Command, Feedback
from pkg_harvester_autonomy.control_validation.planning import (
    checked_segments, envelope_metrics, rectangle_areas, validate_specs)


class VehicleTests(unittest.TestCase):
    def setUp(self): self.v = Vehicle()

    def test_straight_left_right_reverse(self):
        self.assertEqual(integrate((0,0,0),2,0),(2,0,0))
        for k in (1/6.5,-1/6.5):
            q=integrate((0,0,0),2,k)
            self.assertAlmostEqual(q[2],2*k)
            self.assertGreater(q[1]*k,0)
            back=integrate(q,-2,k)
            for value in back: self.assertAlmostEqual(value,0)
            jr,jl=self.v.joint_angles(k)
            self.assertGreater(jr*k,0)
            self.assertGreater(jl*k,0)
            self.assertEqual(abs(jl)>abs(jr),k>0)

    def test_front_axle_frame_and_body_lateral_velocity(self):
        for p in [(1,2,.4),(-2,3,-2.2)]:
            actual=self.v.base_pose(self.v.front_pose(p))
            for a,b in zip(actual,p):self.assertAlmostEqual(a,b)
        self.assertAlmostEqual(self.v.base_twist(.65,.1)[1],-.143324116139)

    def test_inner_joint_limit_and_drive_order(self):
        self.assertAlmostEqual(max(self.v.joint_angles(1/self.v.min_radius)),.6)
        r,l=self.v.drive_rates(.65,1/6.5)
        self.assertGreater(r,l)
        self.assertAlmostEqual((r+l)*self.v.drive_radius/2,.65)

    def test_unequal_tracks_are_not_interchangeable(self):
        correct=self.v.joint_angles(1/6.5)
        legacy=self.v.joint_angles(1/6.5,track=self.v.drive_track)
        self.assertGreater(max(abs(a-b) for a,b in zip(correct,legacy)),.02)

    def test_header_limit(self):
        self.assertGreater(self.v.header_rectangle(0)[1],4.0)
        with self.assertRaises(ValueError):self.v.header_rectangle(-.087)


class PlanningTests(unittest.TestCase):
    def test_existing_default_path_is_rejected_for_envelope(self):
        f,c=FieldSpec(),CoverageSpec()
        # Both the current B interpretation and F contract reveal violations.
        s=generate_segments(f,c)
        for ref in ('base_footprint','front_axle'):
            m=envelope_metrics(s,f,reference=ref)
            self.assertGreater(m['outside_pose_count']['body'],0)
        with self.assertRaisesRegex(ValueError,'ENVELOPE_OUTSIDE'):checked_segments(f,c)

    def test_infeasible_headland_no_silent_fallback(self):
        for h in (0,40,45):
            with self.assertRaisesRegex(ValueError,'NO_WORK_LENGTH'):
                validate_specs(FieldSpec(),CoverageSpec(headland=h))

    def test_invalid_inputs(self):
        for margin in (0, -.1, float('nan')):
            with self.assertRaisesRegex(ValueError,'POSITIVE_CLEARANCE_REQUIRED'):
                checked_segments(FieldSpec(),CoverageSpec(),clearance=margin)
        for c in [CoverageSpec(overlap=1),CoverageSpec(point_spacing=0),
                  CoverageSpec(turning_radius=1),CoverageSpec(turn_spacing=float('nan'))]:
            with self.assertRaises(ValueError):validate_specs(FieldSpec(),c)
        with self.assertRaisesRegex(ValueError,'FIELD_NARROWER'):
            validate_specs(FieldSpec(width=2),CoverageSpec())

    def test_explicit_inset_smoke_route_within_same_outer_boundary(self):
        outer=FieldSpec()
        inner=FieldSpec(origin=(0,7),width=9.5)
        cov=CoverageSpec(headland=22,point_spacing=.2,turn_spacing=.2)
        s=checked_segments(inner,cov,boundary=outer)
        m=envelope_metrics(s,outer)
        self.assertGreater(min(m['interpolation_margin_lower_bound_m'].values()),.1)

    def test_area_denominator_and_overlap_are_explicit(self):
        a=rectangle_areas([(0,3,0,2),(2,5,0,2)],(0,6,0,2))
        self.assertEqual(a['denominator_m2'],12)
        self.assertEqual(a['covered_m2'],10)
        self.assertEqual(a['repeated_m2'],2)
        self.assertEqual(a['missed_m2'],2)


class ProgressTests(unittest.TestCase):
    def test_no_jump_to_adjacent_return_branch(self):
        p=Progress([(0,0,0),(4,0,0),(4,.1,math.pi),(0,.1,math.pi)])
        # Same XY neighbourhood on a returning swath, but opposite heading.
        with self.assertRaisesRegex(ValueError,'OFF_SEGMENT'):p.update((.1,.1,math.pi),.2)
        self.assertEqual(p.s,0)

    def test_crossing_branch_is_beyond_reach_budget(self):
        p=Progress([(0,0,0),(3,0,0),(0,.1,0),(3,.1,0)],corridor=.3)
        p.update((.1,.1,0),.2)
        self.assertLessEqual(p.s,.4)

    def test_monotonic_reacquisition_and_tf_gap(self):
        p=Progress([(0,0,0),(10,0,0)])
        p.update((.3,0,0),.2)
        p.update((.1,0,0),.2)
        self.assertAlmostEqual(p.s,.3)
        with self.assertRaisesRegex(ValueError,'TIME'):p.update((1,0,0),2)
        with self.assertRaisesRegex(ValueError,'OFF_SEGMENT'):p.update((6,0,0),.2)

    def test_window_does_not_cross_cusp_or_segment(self):
        p=Progress([(0,0,0),(1,0,0)])
        self.assertEqual(p.window(12)[-1],(1,0,0))
        self.assertFalse(p.at_end((1,0,math.pi)))

    def test_real_omega_progress_reaches_end_without_skipping(self):
        seg=generate_segments(FieldSpec(),CoverageSpec(point_spacing=.1,turn_spacing=.1))[1]
        p=Progress(seg['poses'])
        old=0
        for q in seg['poses']:
            s=p.update(q,.2)
            self.assertGreaterEqual(s,old)
            self.assertLessEqual(s-old,.400001)
            old=s
        self.assertTrue(p.at_end(seg['poses'][-1]))


class ActionTests(unittest.TestCase):
    def test_no_duplicate_goal_while_acceptance_pending(self):
        a=ActionSession();a.begin(0)
        with self.assertRaises(RuntimeError):a.begin(.2)

    def test_pause_before_acceptance_cancels_late_acceptance(self):
        a=ActionSession();t=a.begin(0);a.cancel(.1,'pause')
        self.assertEqual(a.accepted(t,True,.2),'CANCEL')
        a.acknowledged(t,True)
        self.assertEqual(a.phase,'CANCELING')
        with self.assertRaises(RuntimeError):a.begin(.3)
        a.result(t,'CANCELED');self.assertEqual(a.outcome,'INTERRUPTED')

    def test_old_result_cannot_clear_new_goal(self):
        a=ActionSession();t=a.begin(0);a.accepted(t,True,0)
        a.result(t,'SUCCEEDED');u=a.begin(.2);a.accepted(u,True,.2)
        self.assertFalse(a.result(t,'ABORTED'))
        self.assertEqual(a.phase,'ACTIVE')

    def test_success_racing_with_pause_does_not_advance(self):
        a=ActionSession();t=a.begin(0);a.accepted(t,True,0);a.cancel(.1,'pause')
        a.result(t,'SUCCEEDED');self.assertEqual(a.outcome,'INTERRUPTED')

    def test_cancel_rejection_and_timeout_fail_closed(self):
        for rejected in (True,False):
            a=ActionSession();t=a.begin(0);a.accepted(t,True,0);a.cancel(.1,'pause')
            if rejected:a.acknowledged(t,False)
            else:a.check_timeout(4)
            self.assertEqual(a.phase,'FAILED')
            with self.assertRaises(RuntimeError):a.begin(5)

    def test_accept_timeout_then_late_accepted_is_cancelled(self):
        a=ActionSession();t=a.begin(0);a.check_timeout(4)
        self.assertEqual(a.accepted(t,True,5),'CANCEL')
        self.assertEqual(a.phase,'FAILED')

    def test_bounded_retries(self):
        a=ActionSession()
        for i in range(3):
            t=a.begin(i);a.result(t,'REJECTED')
        self.assertEqual(a.fault,'RETRY_EXHAUSTED')

    def test_process_restart_has_distinct_session(self):
        a,b=ActionSession(),ActionSession();old=a.begin(0);new=b.begin(0)
        self.assertNotEqual(old,new)
        self.assertEqual(b.accepted(old,True,0),'CANCEL')
        self.assertEqual(b.token,new)

    def test_header_requires_fresh_continuous_dwell(self):
        h=HeaderFeedback()
        self.assertFalse(h.ready(.524,.524,0,0))
        self.assertFalse(h.ready(.524,0,.2,.2))
        self.assertFalse(h.ready(.524,.524,.3,.3))
        self.assertTrue(h.ready(.524,.524,.7,.7))
        self.assertFalse(h.ready(.524,.524,.7,1.3))


class ArbiterTests(unittest.TestCase):
    def setUp(self):
        self.a=Arbiter();self.a.claim('mission','session')
        self.assertTrue(self.a.arm(Feedback(0,0,0,0),0))
        self.seq=0

    def command(self,t,v=1,k=.15):
        self.seq+=1
        return Command('mission','session',self.seq,t,v,k,0)

    def test_single_owner_and_sequence(self):
        self.assertFalse(self.a.claim('teleop','other'))
        self.assertFalse(self.a.submit(Command('teleop','other',99,0,1,0,0),0))
        cmd=self.command(0);self.assertTrue(self.a.submit(cmd,0))
        self.assertFalse(self.a.submit(cmd,.1))

    def test_nan_and_future_stamps_fault(self):
        for c in [self.command(1),self.command(0,k=float('nan'))]:
            self.assertFalse(self.a.submit(c,0))
            self.assertEqual(self.a.fault,'INVALID_COMMAND')

    def test_acceleration_curvature_and_both_joint_rates(self):
        old_v=0;old_angles=(0,0)
        for i in range(1,61):
            t=i*.05;self.a.submit(self.command(t,v=5,k=1),t)
            out=self.a.step(Feedback(t,old_v,0,0),t)
            self.assertLessEqual(abs(out.speed-old_v),.0250001)
            self.assertLessEqual(abs(out.speed),1)
            k=out.yaw_rate/out.speed if out.speed else 0
            angles=self.a.vehicle.joint_angles(k)
            self.assertLessEqual(max(abs(a-b) for a,b in zip(angles,old_angles)),.0150001)
            self.assertLessEqual(max(abs(a) for a in angles),.600001)
            old_v,old_angles=out.speed,angles

    def test_command_timeout_fault_and_feedback_loss(self):
        self.a.submit(self.command(0),0)
        out=self.a.step(Feedback(.4,0,0,0),.4)
        self.assertEqual(out.reason,'COMMAND_TIMEOUT');self.assertEqual(out.speed,0)
        self.setUp();self.a.submit(self.command(.1),.1)
        out=self.a.step(Feedback(-1,0,0,0),.1)
        self.assertEqual(out.reason,'FEEDBACK_LOST')

    def test_reverse_waits_for_measured_stop_dwell(self):
        self.a.submit(self.command(.1),.1);self.a.step(Feedback(.1,0,0,0),.1)
        self.a.submit(self.command(.2,v=-.5),.2)
        out=self.a.step(Feedback(.2,.4,.1,0),.2)
        self.assertEqual(out.state,'STOP_FOR_REVERSAL')
        for t in (.3,.4,.5):
            self.a.submit(self.command(t,v=-.5),t)
            out=self.a.step(Feedback(t,0,0,0),t)
            self.assertEqual(out.speed,0)
        self.a.submit(self.command(.7,v=-.5),.7)
        out=self.a.step(Feedback(.7,0,0,0),.7)
        self.assertLess(out.speed,0)

    def test_estop_latches_and_requires_reset_then_new_command(self):
        self.a.submit(self.command(.1),.1)
        out=self.a.step(Feedback(.1,0,0,0),.1,estop=True)
        self.assertEqual(out.reason,'ESTOP_LATCHED')
        self.assertFalse(self.a.arm(Feedback(.2,0,0,0),.2))
        self.assertFalse(self.a.reset(Feedback(.2,.1,0,0),.2,True))
        self.assertTrue(self.a.reset(Feedback(.2,0,0,0),.2,True))
        self.assertTrue(self.a.arm(Feedback(.2,0,0,0),.2))
        self.assertEqual(self.a.step(Feedback(.3,0,0,0),.3).speed,0)

    def test_pause_and_restart_are_disarmed_or_zero(self):
        self.a.submit(self.command(.1),.1)
        self.assertEqual(self.a.step(Feedback(.1,0,0,0),.1,pause=True).speed,0)
        b=Arbiter();self.assertFalse(b.armed)
        self.assertEqual(b.step(Feedback(.1,0,0,0),.1).speed,0)


class BaselineReproductionTests(unittest.TestCase):
    def test_actual_old_result_callback_clears_current_handle(self):
        # Execute the existing method's AST, without importing rclpy or copying
        # a hand-written equivalent. This exposes the baseline callback race.
        root=Path(__file__).parents[1]/'pkg_harvester_autonomy/local_planner.py'
        module=ast.parse(root.read_text())
        cls=next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name=='LocalPlanner')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_on_result')
        ns={};exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(root),'exec'),ns)
        fake=types.SimpleNamespace(goal_handle=object())
        ns['_on_result'](fake,object())
        self.assertIsNone(fake.goal_handle)


if __name__=='__main__':unittest.main()
