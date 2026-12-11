"""Preview-only C8 feedback and motion plant, publishing local semantic inputs."""
from collections import deque
import json
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import String
from pkg_can_transceiver_cpp.msg import CanFrame
from autohar_planning_core import planning_core as pc
from .core import assets, WalkingCore
from .contracts import DELTA, delta_message
from .simulation import KinematicPlant, LocalWorld


class PlantNode(Node):
    def __init__(self):
        super().__init__('walk_kinematic_plant')
        config, self.vehicle = assets()
        self.core = WalkingCore(config,self.vehicle,(-60,-60,60,60))
        self.model = self.declare_parameter('model','ideal_tracks').value
        if self.model not in ('ideal_tracks','c8_directional'):
            raise ValueError('unsupported plant model')
        self.plant = KinematicPlant(self.core.geom,self.model)
        self.world = LocalWorld(self.core.grid,self.declare_parameter('mission','whole_field').value)
        self.command = [0.]*8
        self.steer = 0
        self.reference = (0.,0.)
        self.reference_time = self.command_time = -1.
        self.hb, self.iteration = 0,0
        self.fault = 'none'
        self.wall_observation_ns = None
        self.poses = deque(maxlen=12)
        self.started = self.last = time.monotonic()
        self.receive = self.create_publisher(CanFrame,'/c8/can_rx_preview',10)
        self.pose_pub = self.create_publisher(String,'/semantic_navigation/poses',10)
        self.map_pub = self.create_publisher(PointCloud2,'/semantic_mapping/delta',10)
        self.truth_pub = self.create_publisher(String,'/walk/simulation',10)
        self.create_subscription(CanFrame,'/c8/can_tx_preview',self.can_command,10)
        self.create_subscription(JointState,'/c8_track_controller/commands',self.track_command,1)
        self.create_subscription(String,'/walk/simulation_fault',self.inject_fault,1)
        self.create_timer(.05,self.tick)

    def track_command(self,msg):
        if len(msg.velocity)==2 and msg.name==['left_track_joint','right_track_joint']:
            self.reference = tuple(msg.velocity)
            self.reference_time = time.monotonic()

    def inject_fault(self,msg):
        if msg.data == 'forward_wall' and self.wall_observation_ns is None:
            # Fixed synthetic wall in the world, one grid cell beyond the current header.
            # The regular local sensor publishes it on its next observation.
            local = pc.to_vehicle(self.plant.pose, self.world.xy)
            near_face = self.core.geom.header_pts[:, 0].max() + self.core.grid.cell
            self.world.truth[local[..., 0] >= near_face] = pc.BLOCKED
            self.wall_observation_ns = 0
        elif msg.data in ('none','map','localization','feedback'):
            self.fault = msg.data

    def can_command(self,msg):
        if not msg.is_extended or msg.dlc != 8:
            return
        if msg.id == 0x18FF0360:
            self.command = list(msg.data)
            self.command_time = time.monotonic()
        elif msg.id == 0x18FF0160:
            self.steer = msg.data[0]

    def tick(self):
        now = time.monotonic()
        dt, self.last = min(.1,now-self.last),now
        enabled = now-self.command_time < .25 and self.command[4] >= 2
        forward = int(self.command[0])+256*int(self.command[1])
        reverse = int(self.command[2])+256*int(self.command[3])
        v = (forward-reverse)*2.5/1000 if enabled else 0.
        w = 0.
        if v and now-self.reference_time < .25:
            if self.model == 'ideal_tracks':
                w = (self.reference[1]-self.reference[0])/self.core.geom.gauge
            else:
                sign = 1 if self.steer==1 else -1 if self.steer==0x10 else 0
                w = sign*(1 if v > 0 else -1)*abs(v)/4.
        self.plant.advance(v-self.core.geom.gauge*w/2,v+self.core.geom.gauge*w/2,dt)
        self.world.traverse(self.core,self.plant.pose)
        stamp = self.get_clock().now().to_msg()
        nsec = int(stamp.sec)*10**9+stamp.nanosec
        self.hb = (self.hb+1)%256
        rpm = round(abs(self.plant.v)*100)
        for identifier,data in [
            (0x18FF0064,[0,0,0,0,0,63,0x40 if enabled else 0,0]),
            (0x18FF0164,[1 if v > .01 else 2 if v < -.01 else 0,self.hb,0,0,0,0,0,0]),
            (0x18FF0364,[rpm&255,rpm>>8,0,0,0,0,0,1])]:
            msg = CanFrame()
            msg.header.stamp = stamp
            msg.id,msg.is_extended,msg.dlc,msg.data = identifier,True,8,data
            if self.fault != 'feedback':
                self.receive.publish(msg)
        yaw = self.plant.pose[2]
        # Publish the SAME IMU-reference contract used by the live ESKF provider.
        rotation = Rotation.from_euler('z',yaw)*Rotation.from_matrix(self.vehicle['rotation_C_from_IMU'])
        center = np.r_[self.plant.pose[:2],0.]
        imu = center-rotation.apply(self.vehicle['imu_to_track_contact_midpoint_m'])
        self.poses.append([nsec,0,imu.tolist(),rotation.as_quat().tolist()])
        payload = String(data=json.dumps(dict(
            poses=list(self.poses),navigation_status={'map_eligible':True},
            reference_schema='autohar.rigid_reference.v1',position_reference='imu_origin',
            rotation_from='imu',rotation_to='enu',frame_id='walk_sim_world')))
        if self.fault != 'localization':
            self.pose_pub.publish(payload)
        if self.iteration % 4 == 0:
            visible = self.world.observe(self.core,self.plant.pose,nsec/1e9)
            y,x = np.where(visible)
            rows = np.zeros(len(x),dtype=DELTA)
            rows['x'],rows['y'] = self.world.xy[y,x,0],self.world.xy[y,x,1]
            rows['kx'],rows['ky'] = x+self.core.grid.k0[0],y+self.core.grid.k0[1]
            rows['layer'],rows['active'],rows['confidence'] = 1,1,1.
            rows['observed_s'] = now-self.started
            rows['semantic'] = self.world.truth[y,x]
            if self.fault != 'map':
                if self.wall_observation_ns == 0:
                    self.wall_observation_ns = nsec
                self.map_pub.publish(delta_message(rows,stamp,'walk_sim_world'))
            self.truth_pub.publish(String(data=json.dumps(dict(
                model=self.model,pose=self.plant.pose.tolist(),v=self.plant.v,w=self.plant.w,
                source_stamp_ns=nsec,wall_observation_ns=self.wall_observation_ns,
                distance_m=self.plant.distance,command_driven=True,physical_can=False,
                ideal_semantic_sensor=True,harvest_map_policy='executed_passage'))))
        self.iteration += 1


def main():
    rclpy.init()
    node = PlantNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
        pass
    except RuntimeError:
        if node.context.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
