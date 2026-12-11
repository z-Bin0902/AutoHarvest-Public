"""Explicit native CPU/DDS smoke. Requires an isolated ROS_DOMAIN_ID.

Not auto-collected by pytest: no graph is created by ordinary unit testing.
Only mock actuator endpoints are used; no simulator or physical device.
"""
import json
import os
import time
import unittest

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger
from pkg_harvester_autonomy.control_validation.ros_nodes import SimulationGate, GuardedMission


class NativeTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get('ROS_DOMAIN_ID')!='96' or os.environ.get('ROS_LOCALHOST_ONLY')!='1':
            raise RuntimeError('Run explicitly in localhost domain 96')
        rclpy.init()

    @classmethod
    def tearDownClass(cls):rclpy.try_shutdown()

    def setUp(self):
        self.g=SimulationGate();self.fixture=Node('control_validation_fixture')
        self.executor=SingleThreadedExecutor();self.executor.add_node(self.g);self.executor.add_node(self.fixture)
        self.j=self.fixture.create_publisher(JointState,'/control_validation/mock/joint_states',1)
        self.o=self.fixture.create_publisher(Odometry,'/control_validation/mock/odometry',1)
        self.c=self.fixture.create_publisher(Twist,'/control_validation/nav_cmd_vel',1)
        self.h=self.fixture.create_publisher(Float64MultiArray,'/control_validation/header_target',1)
        self.e=self.fixture.create_publisher(Bool,'/control_validation/enable',1)
        self.estop=self.fixture.create_publisher(Bool,'/mission/estop',1)
        self.speeds=[]
        self.fixture.create_subscription(Twist,'/control_validation/mock/base_cmd',lambda m:self.speeds.append(m.linear.x),1)

    def tearDown(self):
        self.g.stop();self.executor.shutdown();self.g.destroy_node();self.fixture.destroy_node()

    def pump(self,duration,enabled=False,commands=False):
        end=time.monotonic()+duration;next_pub=0
        while time.monotonic()<end:
            if time.monotonic()>=next_pub:
                stamp=self.fixture.get_clock().now().to_msg()
                # This mock follows commanded speeds exactly, NOT dynamics.
                speed=self.g.last_output.speed if self.g.last_output else 0.0
                yaw=self.g.last_output.yaw_rate if self.g.last_output else 0.0
                j=JointState();j.header.stamp=stamp
                j.name=['header_lift_joint','drive_fr_joint','drive_fl_joint']
                j.position=[0.0,0.0,0.0];j.velocity=[0.0,speed/.547,speed/.547];self.j.publish(j)
                o=Odometry();o.header.stamp=stamp;o.twist.twist.angular.z=yaw;self.o.publish(o)
                h=Float64MultiArray();h.data=[0.0];self.h.publish(h)
                self.e.publish(Bool(data=enabled))
                if commands:
                    c=Twist();c.linear.x=.3;c.angular.z=.03;self.c.publish(c)
                next_pub=time.monotonic()+.04
            self.executor.spin_once(timeout_sec=.01)

    def service(self,name):
        client=self.fixture.create_client(Trigger,'/control_validation/'+name)
        self.assertTrue(client.wait_for_service(timeout_sec=2))
        future=client.call_async(Trigger.Request())
        end=time.monotonic()+2
        while not future.done() and time.monotonic()<end:self.executor.spin_once(timeout_sec=.01)
        self.assertTrue(future.done());reply=future.result();self.fixture.destroy_client(client)
        return reply

    def test_mock_wire_watchdogs_and_estop(self):
        self.assertEqual(self.g.base_topic,'/control_validation/mock/base_cmd')
        self.pump(.6)
        self.assertTrue(self.service('arm').success)
        self.pump(.7,enabled=True,commands=True)
        self.assertGreater(max(self.speeds),.1)
        self.pump(.45,enabled=True,commands=False)
        self.assertEqual(self.g.last_output.speed,0)
        self.assertEqual(self.g.last_output.reason,'COMMAND_TIMEOUT')
        self.pump(.4)
        self.assertTrue(self.service('reset').success)
        self.assertFalse(self.g.arbiter.armed)
        self.assertTrue(self.service('arm').success)
        self.estop.publish(Bool(data=True));self.pump(.2)
        self.assertEqual(self.g.last_output.reason,'ESTOP_LATCHED')
        self.estop.publish(Bool(data=False));self.pump(.2)
        self.assertFalse(self.service('arm').success)
        self.assertFalse(self.g.arbiter.armed)

    def test_virgin_field_preflight_cannot_enable_or_send_a_goal(self):
        mission=GuardedMission();self.executor.add_node(mission)
        statuses=[];enables=[];paths=[]
        from nav_msgs.msg import Path
        self.fixture.create_subscription(String,'/control_validation/mission_status',lambda m:statuses.append(json.loads(m.data)),1)
        self.fixture.create_subscription(Bool,'/control_validation/enable',lambda m:enables.append(m.data),1)
        self.fixture.create_subscription(Path,'/control_validation/path',lambda m:paths.append(m),1)
        try:
            self.pump(.6)
            self.assertTrue(self.service('arm').success)
            self.pump(.4)
            self.assertFalse(mission.started)
            self.assertIsNone(mission.mission)
            self.assertFalse(mission.preflight['executable'])
            self.assertTrue(statuses)
            self.assertTrue(all(s['state']=='PLANNING_INFEASIBLE' for s in statuses))
            self.assertTrue(enables)
            self.assertFalse(any(enables))
            self.assertFalse(paths)
            self.assertEqual(self.g.last_output.speed,0)
            self.assertEqual(mission.ac._action_name,'/control_validation/mock/follow_path')
        finally:
            mission.stop();self.executor.remove_node(mission);mission.destroy_node()


if __name__=='__main__':unittest.main(verbosity=2)
