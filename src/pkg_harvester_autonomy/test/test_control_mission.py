import unittest
from pkg_harvester_autonomy.control_validation.mission import Mission, Observation, create_tree


class MissionTests(unittest.TestCase):
    def setUp(self):
        self.m=Mission([{'kind':'swath','poses':[(0,0,0),(1,0,0)]},
                        {'kind':'swath','poses':[(1,0,0),(2,0,0)]}])
        self.t=0;self.x=0;self.header=.524;self.stopped=True;self.pause=False

    def tick(self,**kw):
        self.t=round(self.t+.2,8)
        data=dict(now=self.t,pose=(self.x,0,0),pose_received=self.t,
                  header=self.header,header_received=self.t,stopped=self.stopped,pause=self.pause)
        data.update(kw)
        return self.m.tick(Observation(**data))

    def ready(self):
        for _ in range(3):self.tick()
        self.header=0
        for _ in range(4):out=self.tick()
        self.assertEqual(self.m.action.phase,'SENDING')
        self.m.action.accepted(self.m.action.token,True,self.t)

    def complete_segment(self):
        self.stopped=False
        for _ in range(5):self.x=round(self.x+.2,8);self.tick()
        self.m.action.result(self.m.action.token,'SUCCEEDED')
        self.stopped=True
        return self.tick()

    def test_feedback_then_complete_once_and_raise(self):
        self.ready();out=self.complete_segment()
        self.assertEqual(self.m.index,1)
        for _ in range(3):self.tick()
        self.m.action.accepted(self.m.action.token,True,self.t)
        self.complete_segment();self.assertEqual(self.m.phase,'FINISH')
        self.header=.524
        for _ in range(4):out=self.tick()
        self.assertEqual(out['state'],'DONE')
        for _ in range(3):self.assertEqual(self.tick()['state'],'DONE')
        self.assertEqual(self.m.action.sequence,2)

    def test_pause_resume_keeps_segment_and_progress(self):
        self.ready();self.complete_segment()
        for _ in range(3):self.tick()
        self.m.action.accepted(self.m.action.token,True,self.t)
        self.x=1.2;self.stopped=False;self.tick();s=self.m.progress.s
        self.pause=True;out=self.tick();old=self.m.action.token
        self.assertTrue(out['cancel']);self.assertFalse(out['enabled'])
        self.m.action.acknowledged(old,True)
        self.pause=False;self.assertEqual(self.tick()['state'],'CANCELING')
        self.m.action.result(old,'CANCELED');self.stopped=True
        for _ in range(4):out=self.tick()
        self.assertEqual(self.m.index,1);self.assertEqual(self.m.progress.s,s)
        self.assertEqual(self.m.action.phase,'SENDING')
        self.assertFalse(self.m.action.result(old,'SUCCEEDED'))

    def test_false_action_success_does_not_skip_work(self):
        self.ready();self.m.action.result(self.m.action.token,'SUCCEEDED')
        out=self.tick();self.assertEqual(out['fault'],'ACTION_SUCCESS_WITHOUT_ENDPOINT')
        self.assertEqual(self.m.index,0)

    def test_header_no_response_fault(self):
        self.header=0
        for _ in range(45):out=self.tick()
        self.assertEqual(out['fault'],'HEADER_NOT_REACHED')
        self.assertEqual(self.m.action.sequence,0)

    def test_localization_lost_and_estop_hold(self):
        self.ready();out=self.tick(pose_received=-10)
        self.assertEqual(out['fault'],'LOCALIZATION_STALE');self.assertTrue(out['cancel'])
        self.setUp();self.ready();out=self.tick(estop=True)
        self.assertEqual(out['fault'],'ESTOP_REQUIRES_NEW_MISSION')
        self.assertFalse(self.tick()['enabled'])

    def test_window_refresh_waits_for_terminal_and_stop(self):
        self.m=Mission([{'kind':'swath','poses':[(0,0,0),(20,0,0)]}],window=2,refresh=1)
        self.ready();self.stopped=False
        for _ in range(5):self.x+=.2;out=self.tick()
        self.assertTrue(out['cancel']);self.assertFalse(out['enabled'])
        old=self.m.action.token;self.m.action.result(old,'CANCELED')
        self.assertEqual(self.tick()['state'],'WAIT_STOP')
        self.stopped=True
        for _ in range(4):self.tick()
        self.assertEqual(self.m.action.sequence,2)

    def test_py_trees_pause_does_not_restart_completed_segment(self):
        try:import py_trees
        except ImportError:self.skipTest('py_trees is tested in the native ROS environment')
        self.ready();self.complete_segment()
        for _ in range(3):self.tick()
        self.m.action.accepted(self.m.action.token,True,self.t)
        def observation():
            return Observation(self.t,(self.x,0,0),self.t,self.header,self.t,True,pause=self.pause)
        tree=create_tree(self.m,observation)
        self.t+=.2;tree.tick()
        self.pause=True;self.t+=.2;tree.tick()
        self.assertEqual(self.m.output['state'],'PAUSED')
        old=self.m.action.token;self.m.action.result(old,'CANCELED')
        self.pause=False
        for _ in range(5):self.t+=.2;tree.tick()
        self.assertEqual(self.m.index,1)
        self.assertEqual(self.m.action.phase,'SENDING')


if __name__=='__main__':unittest.main()
