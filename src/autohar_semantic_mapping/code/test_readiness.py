from bindings import *
import unittest,threading,time
from types import SimpleNamespace
from collections import deque
from native_node import LiveMap
from dual_fusion import RefinementBuffer
from sensor_msgs.msg import Image
class Readiness(unittest.TestCase):
    def test_wait_for_all_three_time_frontiers(self):
        msg=Image();msg.header.stamp.sec=1;t=1_000_000_000
        n=SimpleNamespace(nav_lock=threading.Lock(),cache_lock=threading.Lock(),
            nav=SimpleNamespace(poses=[(t+150_000_000,)]),clouds={t+7_000_000:None},
            camera=SimpleNamespace(max_delta=60_000_000,lock=threading.Lock(),images=[(t,)]),pending=deque([(msg,0)]),
            refinements=RefinementBuffer(.75),ready_since={},selected_stamp=-1,selected_branch="segformer",
            last_wait=time.monotonic(),wait_rows=[],replaced=0,last_pose_latency=0,last_pose_receive=time.monotonic_ns())
        self.assertIsNone(LiveMap.choose_ready(n));self.assertEqual(len(n.pending),1)
        n.camera.images.append((t+100_000_000,));n.nav.poses=[(t+100_000_000,)]
        self.assertIsNone(LiveMap.choose_ready(n))
        n.nav.poses=[(t+200_000_000,)];self.assertIs(LiveMap.choose_ready(n)[0],msg)
    def test_source_order_and_continuous_readiness(self):
        from native_node import candidates
        from unittest.mock import patch
        t=1_000_000_000
        def msg(offset):
            m=Image();m.header.stamp.sec=1;m.header.stamp.nanosec=offset
            return m
        old,new,later=msg(0),msg(100_000_000),msg(300_000_000)
        n=SimpleNamespace(nav_lock=threading.Lock(),cache_lock=threading.Lock(),
            nav=SimpleNamespace(poses=[(t+250_000_000,)]),
            clouds={t:object(),t+105_000_000:object(),t+300_000_000:object()},
            camera=SimpleNamespace(max_delta=60_000_000,lock=threading.Lock(),images=[(t,),(t+100_000_000,),(t+300_000_000,)]),
            pending=deque([(later,3),(new,2),(old,1)]),replaced=0,
            ready_since={},selected_stamp=-1,refinements=RefinementBuffer(.75))
        with patch('native_node.time.monotonic_ns',return_value=100):
            candidates(n,track=True)
        with patch('native_node.time.monotonic_ns',return_value=110):
            n.clouds[t+100_000_000]=object()
            candidates(n,track=True)
        self.assertEqual(n.ready_since[t][1],100)
        self.assertEqual(n.ready_since[t+100_000_000][1],110)
        self.assertIs(LiveMap.choose_ready(n)[0],new)
        self.assertEqual(n.selected_ready_ns,110)
        self.assertEqual(list(n.pending),[(later,3)])
        n.nav.poses=[(t+450_000_000,)]
        self.assertIs(LiveMap.choose_ready(n)[0],later)
        self.assertIsNone(n.selected_ready_ns)  # the transition was never observed

    def test_mismatched_newest_does_not_hide_correct_older_and_late_input_cannot_rewind(self):
        from native_node import candidates
        t=1_000_000_000
        old,new=Image(),Image()
        old.header.stamp.sec=new.header.stamp.sec=1
        new.header.stamp.nanosec=100_000_000
        n=SimpleNamespace(nav_lock=threading.Lock(),cache_lock=threading.Lock(),
            nav=SimpleNamespace(poses=[(t+400_000_000,)]),
            clouds={t:object(),t+200_000_000:object()},
            camera=SimpleNamespace(max_delta=60_000_000,lock=threading.Lock(),images=[(t,),(t+100_000_000,),(t+200_000_000,)]),
            pending=deque([(old,1),(new,2)]),ready_since={},selected_stamp=-1,
            refinements=RefinementBuffer(.75),condition=threading.Condition(),replaced=0)
        candidates(n,track=True)
        self.assertIs(LiveMap.choose_ready(n)[0],old)
        self.assertIsNotNone(n.selected_ready_ns)
        self.assertIs(LiveMap.choose_ready(n)[0],new)  # retained for geometry rejection audit
        self.assertIsNone(n.selected_ready_ns)
        n.pending.append((old,3))
        with n.condition:LiveMap.inputs_changed(n)
        self.assertFalse(n.pending)
        self.assertEqual(n.selected_stamp,t+100_000_000)
        self.assertEqual(n.replaced,1)

if __name__=='__main__':unittest.main(verbosity=2)
