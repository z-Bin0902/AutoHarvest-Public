"""ROS raw-topic navigation + mapping node, for new recordings or live sensors."""
from pathlib import Path
from types import SimpleNamespace
import argparse,itertools,json,math,queue,signal,sys,threading,time,traceback
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock,ClockType
from rclpy.qos import QoSProfile,ReliabilityPolicy,HistoryPolicy,qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image,Imu,PointCloud2,PointField
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from std_srvs.srv import Trigger
from autohar_data_capture_interfaces.msg import GnssNav
from ament_index_python.packages import get_package_share_directory
from .navigation_stream import NavigationMap,stamp
from .harvest_map import load_config
from .camera_color import CameraColorizer

TOPICS={'imu':'/imu/data','gnss':'/gnss/nav','cloud':'/iv_points'}

class NavigationNode(Node):
    def __init__(self,args):
        super().__init__('harvest_navigation');self.args=args;self.cfg=load_config(args.config);self.core=None;self.ready=False;self.error=None;self.done=threading.Event();self.finish_requested=threading.Event();self.accepting=True;self.user_stopped=False
        self.queue=queue.Queue(maxsize=20000);self.received={k:0 for k in TOPICS};self.peak_queue=0;self.first_cloud=None;self.last_slot=-1;self.started=time.monotonic();self.first_source_ns=None;self.last_source_ns=None;self.lock=threading.Lock();self.latest=None
        self.camera=CameraColorizer(self.cfg) if getattr(args,'camera_color',False) else None
        if self.camera is not None:
            # Each run chooses its own first GNSS fix; do not claim identical ENU origins.
            self.cfg['frame_id'] += '_'+args.method
            self.create_subscription(Image,'/camera/image_raw',self.camera.add_image,qos_profile_sensor_data)
        self.source=json.loads(Path(args.source_info).read_text()) if args.source_info else {}
        reliable=bool(self.declare_parameter('reliable_inputs',False).value)
        for kind,typ in [('imu',Imu),('gnss',GnssNav),('cloud',PointCloud2)]:
            qos=QoSProfile(history=HistoryPolicy.KEEP_LAST,depth=10000 if kind=='imu' else (1000 if kind=='gnss' else 32),reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(typ,TOPICS[kind],lambda msg,k=kind:self.receive(k,msg),qos)
        self.status_pub=self.create_publisher(String,'~/status',10);self.map_pub=self.create_publisher(PointCloud2,'~/current',qos_profile_sensor_data);self.pose_pub=self.create_publisher(PoseStamped,'~/pose',10)
        self.create_service(Trigger,'~/finish',self.finish_service);self.create_timer(.2,self.publish_status,clock=Clock(clock_type=ClockType.STEADY_TIME));self.last_odom=-1;self.thread=threading.Thread(target=self.work,name='navigation-map-worker');self.thread.start()
    def receive(self,kind,msg):
        if not self.accepting:return
        self.received[kind]+=1;t=stamp(msg)
        if kind=='cloud':
            if self.first_cloud is None:self.first_cloud=t
            slot=(t-self.first_cloud)//round(self.cfg['sample_period_s']*1e9)
            if slot<=self.last_slot:return
            self.last_slot=slot
        arrival=self.get_clock().now().nanoseconds
        if self.first_source_ns is None:self.first_source_ns=t
        self.last_source_ns=max(self.last_source_ns or t,t)
        try:self.queue.put_nowait((kind,msg,arrival));self.peak_queue=max(self.peak_queue,self.queue.qsize())
        except queue.Full:self.error='Input queue full; stop instead of silently discarding sensor data';self.accepting=False;self.finish_requested.set()
    def finish_service(self,request,response):
        self.accepting=False;self.finish_requested.set();response.success=True;response.message='Finish requested; draining received sensor data and saving';return response
    def status(self):
        counts=dict(self.core.counts) if self.core else {};elapsed=time.monotonic()-self.started
        return {'camera_rgb':self.camera is not None,'camera_received':self.camera.received if self.camera else 0,'camera_rejected':self.camera.rejected if self.camera else 0,'ready':self.ready,'done':self.done.is_set(),'error':self.error,'finish_requested':self.finish_requested.is_set(),'user_stopped':self.user_stopped,'method':self.args.method,'received':dict(self.received),'counts':counts,'queued':self.queue.qsize(),'queue_peak':self.peak_queue,'pending_scans':len(self.core.pending) if self.core else 0,'processing_lag_s':max(0.,(self.last_source_ns-self.core.imu_frontier)/1e9) if self.core and self.core.imu_frontier>0 and self.last_source_ns else 0.,'target_rate':self.args.target_rate,'effective_rate':((self.last_source_ns-self.first_source_ns)/1e9/elapsed) if self.last_source_ns and elapsed>0 else 0.,'time_s':((self.core.last_cloud-self.core.anchor)/1e9) if self.core and self.core.anchor and self.core.last_cloud>=self.core.anchor else 0.,'output':self.args.output}
    def publish_status(self):
        self.status_pub.publish(String(data=json.dumps(self.status(),ensure_ascii=False)))
        if self.core and self.core.latest_pose:
            t,p,q,v=self.core.latest_pose
            if t!=self.last_odom:
                msg=PoseStamped();msg.header.frame_id=self.core.cfg['frame_id'];msg.header.stamp.sec=t//10**9;msg.header.stamp.nanosec=t%10**9
                msg.pose.position.x,msg.pose.position.y,msg.pose.position.z=map(float,p);msg.pose.orientation.x,msg.pose.orientation.y,msg.pose.orientation.z,msg.pose.orientation.w=map(float,q)
                # Publish pose only; this interface does not imply a twist/covariance estimate.
                self.pose_pub.publish(msg);self.last_odom=t
    def snapshot(self):
        clouds={};colors={}
        for layer in ['history','current','baseline']:
            records=getattr(self.core.mapper,layer) if self.core.mapper else {}
            step=max(1,math.ceil(len(records)/100000));keys=list(itertools.islice(records,0,None,step))
            clouds[layer]=np.asarray([records[k][0] for k in keys],dtype=np.float32).reshape(-1,4)
            if self.camera is not None:
                colors[layer]=np.asarray([self.core.mapper.color_records[layer][k][0] for k in keys],dtype=np.uint8).reshape(-1,3)
        with self.lock:self.latest={'clouds':clouds,'colors':colors,'status':self.status(),'version':time.monotonic()}
        pts=np.ascontiguousarray(clouds['current']);names=['x','y','z','intensity']
        if self.camera is not None:
            rgb=colors['current'].astype(np.uint32);packed=(rgb[:,0]<<16)|(rgb[:,1]<<8)|rgb[:,2]
            pts=np.column_stack([pts,packed.view(np.float32)]).astype('<f4');names.append('rgb')
        msg=PointCloud2();msg.header.frame_id=self.core.cfg['frame_id'];t=max(0,self.core.last_cloud);msg.header.stamp.sec=t//10**9;msg.header.stamp.nanosec=t%10**9
        msg.height=1;msg.width=len(pts);msg.point_step=4*len(names);msg.row_step=msg.point_step*len(pts);msg.is_dense=True
        msg.fields=[PointField(name=k,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,k in enumerate(names)];msg.data=pts.tobytes()
        # SIGINT may close ROS while the worker drains/saves. Keep the saved
        # snapshot, but do not turn a final publish into a mapping failure.
        if self.context.ok():
            try:self.map_pub.publish(msg)
            except Exception:
                if self.context.ok():raise
    def work(self):
        try:
            self.core=NavigationMap(self.cfg,self.args.method,self.args.output,self.source.get('start_ns'),camera=self.camera);self.ready=True;last_snapshot=0.
            while not self.finish_requested.is_set() or not self.queue.empty():
                if self.error:break
                try:kind,msg,receipt=self.queue.get(timeout=.1)
                except queue.Empty:continue
                self.core.push(kind,msg,receipt);self.queue.task_done()
                if time.monotonic()-last_snapshot>1.:self.snapshot();last_snapshot=time.monotonic()
            if not self.error:self.core.finish()
        except BaseException:self.error=traceback.format_exc();self.get_logger().error(self.error)
        finally:
            self.accepting=False
            try:
                expected=self.source.get('counts');counts_match=expected is None or all(self.received[k]==expected[TOPICS[k]] for k in TOPICS)
                if expected is not None and not counts_match and not self.user_stopped:self.error=(self.error or '')+' Source topic counts do not match received counts.'
                if self.core and self.core.counts['accepted_scans']==0 and not self.user_stopped:self.error=(self.error or '')+' No supported map scans were produced.'
                if self.core:
                    self.core.save({'input_source':self.source,'received_counts':self.received,'expected_input_counts_match':counts_match,'completed':not self.error and self.core.finished and counts_match and self.core.counts['accepted_scans']>0,'user_stopped':self.user_stopped,'error':self.error,'queue_peak':self.peak_queue,'source_validity':self.source.get('validity','not_reclassified'),'live_or_replayed_raw_topics':True,'target_rate':self.args.target_rate});self.core.close();self.snapshot()
            except BaseException:self.error=(self.error or '')+traceback.format_exc();self.get_logger().error(self.error)
            self.done.set()
    def request_stop(self):
        if not self.done.is_set():self.user_stopped=True
        self.accepting=False;self.finish_requested.set()

def show(node,check=False):
    from PyQt5 import QtCore,QtWidgets
    from autohar_lidar_camera_preview.cloud_view import CloudCanvas
    import cv2
    class Window(QtWidgets.QWidget):
        def __init__(self):
            super().__init__();self.resize(1350,880);self.setWindowTitle(('RGB全局建图｜' if node.camera is not None else '几何全局建图｜')+('北斗＋IMU直接定位' if node.args.method=='direct' else 'IMU滤波＋北斗融合'));self.closing=False;self.tag=None
            layout=QtWidgets.QVBoxLayout(self);row=QtWidgets.QHBoxLayout();self.layer=QtWidgets.QComboBox()
            for label,key in [('历史总图','history'),('当前地图','current'),('早期观测基线','baseline')]:self.layer.addItem(label,key)
            row.addWidget(self.layer);self.auto=QtWidgets.QCheckBox('自动显示完整范围');self.auto.setChecked(True);row.addWidget(self.auto);fit=QtWidgets.QPushButton('完整显示');row.addWidget(fit);stop=QtWidgets.QPushButton('停止并保存');row.addWidget(stop);layout.addLayout(row)
            self.canvas=CloudCanvas();layout.addWidget(self.canvas,1);self.info=QtWidgets.QLabel('等待回放或实时传感器消息……');self.info.setWordWrap(True);layout.addWidget(self.info)
            layout.addWidget(QtWidgets.QLabel(('输入：雷达、IMU、北斗、相机。仅有效视场RGB点入图；13°安装，名义标定。' if node.camera is not None else '输入：雷达、IMU、北斗。颜色表示高度。')+'\n最多显示10万个点，保存全部地图点。左键旋转，中/右键平移，滚轮缩放。'))
            fit.clicked.connect(lambda:self.canvas.fit_view(close_up=False));stop.clicked.connect(node.request_stop);self.timer=QtCore.QTimer(self);self.timer.setInterval(200);self.timer.timeout.connect(self.tick);self.timer.start()
        def tick(self):
            with node.lock:data=node.latest
            if data and self.tag!=(data['version'],self.layer.currentData()):
                pts=data['clouds'][self.layer.currentData()];bins=np.round(np.clip((pts[:,2]+8.)/12.,0,1)*255).astype(np.uint8);colors=cv2.applyColorMap(bins[:,None],cv2.COLORMAP_TURBO)[:,0,::-1].copy() if len(pts) else np.empty((0,3),dtype=np.uint8)
                if node.camera is not None:colors=data['colors'][self.layer.currentData()]
                self.canvas.set_cloud(SimpleNamespace(xyz=pts[:,:3]),np.arange(len(pts)),colors)
                if self.auto.isChecked():self.canvas.fit_view(close_up=False)
                self.tag=(data['version'],self.layer.currentData())
            s=node.status();c=s['counts'];state='失败' if node.error else ('完成并已保存' if node.done.is_set() else '正在计算并建图');self.info.setText(f"{state}｜记录时间 {s['time_s']/60:.2f} 分钟｜输入积压 {s['queued']} 条\n有效帧 {c.get('accepted_scans',0)}，位姿不足等原因跳过 {c.get('rejected_scans',0)}｜北斗融合更新 {c.get('updates_used',0)}\n输出：{node.args.output}"+(('\n'+node.error.splitlines()[-1]) if node.error else ''))
            if self.closing and node.done.is_set():self.close()
        def closeEvent(self,event):
            if not node.done.is_set():node.request_stop();self.closing=True;event.ignore()
            else:event.accept()
    app=QtWidgets.QApplication([]);window=Window()
    if check:
        window.timer.stop()
        for i in range(3):
            window.layer.setCurrentIndex(i);window.tick()
            assert len(window.canvas.points)==len(node.latest['clouds'][window.layer.currentData()])
        window.close();return
    # Let the Qt timer close the window after the existing worker has drained
    # and saved. A KeyboardInterrupt escaping a Qt callback cannot do this.
    def stop_from_signal(signum,frame):
        node.request_stop();window.closing=True
    previous_handlers={sig:signal.signal(sig,stop_from_signal) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        window.show();app.exec_()
    finally:
        node.request_stop()
        for sig,handler in previous_handlers.items():signal.signal(sig,handler)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--method',choices=['direct','fused'],default='fused');parser.add_argument('--config',default=str(Path(get_package_share_directory('pkg_harvester_localization'))/'config/harvest_navigation.yaml'));parser.add_argument('--output',required=True);parser.add_argument('--source-info');parser.add_argument('--target-rate',type=float,default=1.);parser.add_argument('--gui',action='store_true');parser.add_argument('--camera-color',action='store_true',help='Insert only camera-visible points with observed RGB')
    args=parser.parse_args(remove_ros_args(sys.argv)[1:]);rclpy.init(signal_handler_options=SignalHandlerOptions.NO if args.gui else None);node=NavigationNode(args)
    try:
        if args.gui:
            def spin():
                try:rclpy.spin(node)
                except ExternalShutdownException:pass
            thread=threading.Thread(target=spin,daemon=True);thread.start();show(node)
        else:
            while rclpy.ok() and not node.done.is_set():rclpy.spin_once(node,timeout_sec=.2)
    except (KeyboardInterrupt,ExternalShutdownException):node.request_stop()
    finally:
        node.request_stop();node.thread.join()
        if rclpy.ok():rclpy.shutdown()
        if args.gui:thread.join(timeout=2.)
        node.destroy_node()
    if node.error:raise SystemExit(1)
if __name__=='__main__':main()
