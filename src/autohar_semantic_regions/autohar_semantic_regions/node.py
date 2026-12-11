"""CPU geometry worker and bounded source-time camera association."""
import json
import yaml
from ament_index_python.packages import get_package_share_directory
from pathlib import Path
import threading
import time
from collections import OrderedDict
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock,ClockType
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from sensor_msgs.msg import PointCloud2,Image
from std_msgs.msg import String
from .core import DEFAULTS,checked_config,geometry_regions,associate,local_columns
from .io import load_configs,decode_cloud,decode_intensity,decode_map,enrich,columns_message,boundary_message,stamp,RegionColorCache
from .pairing import PairCache
from .work_area import WorkAreaPipeline,CLASS_NAMES,PALETTE


class RegionsNode(Node):
    def __init__(self):
        super().__init__('semantic_regions')
        defaults=dict(DEFAULTS,geometry_config='',projection_config='',mount_config='',
            point_topic='/iv_points',labels_topic='/segformer/labels',confidence_topic='/segformer/confidence',
            model_info_topic='/segformer/model_info',input_reliability='reliable',max_rate_hz=1.0,fusion_enabled=True,
            work_area_enabled=True,work_area_config='')
        for k,v in defaults.items():self.declare_parameter(k,v)
        values={k:self.get_parameter(k).value for k in defaults}
        self.settings=checked_config({k:values[k] for k in DEFAULTS})
        self.geometry,self.projection=load_configs(values['geometry_config'],values['projection_config'],values['mount_config'])
        self.work_area_enabled=values['work_area_enabled'];self.work_area=None;self.last_work_area_report=None
        if self.work_area_enabled:
            path=values['work_area_config'] or str(Path(get_package_share_directory('autohar_semantic_regions'))/'config/work_area_rules.yaml')
            self.work_area=WorkAreaPipeline(yaml.safe_load(Path(path).read_text()))
        if not np.isfinite(values['max_rate_hz']) or not 0<values['max_rate_hz']<=20:raise ValueError('invalid geometry rate')
        if values['input_reliability'] not in ('reliable','best_effort'):raise ValueError('invalid input reliability')
        self.period=1./values['max_rate_hz'];self.fusion_enabled=values['fusion_enabled'];self.topic=values['point_topic']
        self.condition=threading.Condition();self.pending=None;self.cache=PairCache(
            max_delta_ns=int(self.projection['max_pair_delta_s']*1e9))
        self.results=OrderedDict();self.model_info=None;self.stopping=False;self.failure=None
        self.received=self.processed=self.fused=self.replaced=self.rejected=0
        self.region_colors=RegionColorCache();self.last_point_audit=None;self.previous_geometry_stamp=None
        reliable=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE)
        self.regions_pub=self.create_publisher(PointCloud2,'~/regions',reliable)
        self.source_pub=self.create_publisher(PointCloud2,'~/source_points',reliable)
        self.work_area_pub=self.create_publisher(PointCloud2,'~/work_area_points',reliable)
        self.boundary_pub=self.create_publisher(PointCloud2,'~/work_area_boundaries',reliable)
        self.tracked_pub=self.create_publisher(PointCloud2,'~/tracked_regions',reliable)
        self.region_statistics_pub=self.create_publisher(String,'~/region_statistics',reliable)
        self.work_area_raw_pub=self.create_publisher(PointCloud2,'~/work_area_raw',reliable)
        self.semantic_pub=self.create_publisher(PointCloud2,'~/semantic_points',reliable)
        self.columns_pub=self.create_publisher(PointCloud2,'~/height_cells',reliable)
        self.status_pub=self.create_publisher(String,'~/status',4)
        transient=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.info_pub=self.create_publisher(String,'~/info',transient)
        self.info=dict(algorithm='voxel geometry + robust height/intensity boundaries + optional camera context',
            settings=self.settings,calibration_state=self.projection['calibration_state'],
            projection_config=values['projection_config'],mount_config=values['mount_config'],
            geometry_config=values['geometry_config'],max_pair_delta_s=self.projection['max_pair_delta_s'],
            status_codes={0:'invalid_or_range',1:'geometry_only',2:'machine_mask',3:'nominal_camera_association',
                          4:'insufficient_or_conflicting_context',5:'no_supported_visible_pixel',
                          6:'geometric_work_area_hypothesis',7:'temporally_held_work_area_hypothesis'},
            region_ids='frame-local computational regions, not semantic classes, object IDs or tracks',
            comparison_source_topic='/semantic_regions/source_points',
            comparison_source='original message for the SAME processed geometry frame; published only when subscribed',
            temporal_region_tracking=bool(self.work_area and self.work_area.settings['hierarchy_enabled']),agricultural_four_class_inference=self.work_area_enabled,
            work_area_class_names=CLASS_NAMES,work_area_palette=PALETTE.tolist(),
            work_area_settings=self.work_area.settings if self.work_area else None,
            work_area_method=("EXPERIMENTAL multiscale regions and local reuse; real-scene accuracy and fully incremental processing remain unvalidated" if self.work_area and self.work_area.settings["hierarchy_enabled"] else "persistent XY boundaries, constrained features, fixed cell rules and class hysteresis"),
            work_area_region_ids='locally tracked regions when hierarchy_enabled=1; reset on time/registration failure; not global object IDs',
            tracked_region_topic='/semantic_regions/tracked_regions',region_statistics_topic='/semantic_regions/region_statistics',
            work_area_boundary_topic='/semantic_regions/work_area_boundaries',
            work_area_boundaries='derived confirmed XY cell-face traces; not sensor returns or ground truth',
            work_area_accuracy_validated=False,work_area_camera_confirmation=False,
            class_confidence="heuristic evidence score, not calibrated probability",
            source_coordinates='unchanged lidar_link; shared pitch used once per temporary feature/filter conversion',
            point_output='all source records retained; gray means unclassified or outside processing mask; RViz shows current frame only',
            region_color_policy='reuse cached colors for existing region IDs; assign only new IDs; full point message still serialized',
            heights='height_cells: observed mount-reference Z; work-area rules: height relative to supported local ground estimate',
            independent_lidar_semantic_classifier=self.work_area_enabled,motion_compensation=False,
            pending_policy='one latest geometry scan; 64 clouds capped at 256 MiB; 3 semantic pairs; no stale label reuse')
        self.info_pub.publish(String(data=json.dumps(self.info)))
        if self.work_area and self.work_area.settings['hierarchy_enabled']:
            self.get_logger().warning('当前为多尺度增量候选：已知合成反例通过，真实区域准确度与完整增量效率尚未验收。')
        qos=QoSProfile(depth=32,reliability=ReliabilityPolicy.RELIABLE if values['input_reliability']=='reliable' else ReliabilityPolicy.BEST_EFFORT)
        self.cloud_sub=self.create_subscription(PointCloud2,self.topic,self.receive_cloud,qos)
        self.subscriptions_extra=[]
        if self.fusion_enabled:
            map_qos=QoSProfile(depth=8,reliability=ReliabilityPolicy.RELIABLE)
            self.subscriptions_extra=[
                self.create_subscription(Image,values['labels_topic'],lambda m:self.receive_map('labels',m),map_qos),
                self.create_subscription(Image,values['confidence_topic'],lambda m:self.receive_map('confidence',m),map_qos),
                self.create_subscription(String,values['model_info_topic'],self.receive_info,transient)]
        self.worker=threading.Thread(target=self.work,daemon=True,name='semantic-region-geometry');self.worker.start()
        self.timer=self.create_timer(5.,self.progress,clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info('CPU neighborhood regions ready; geometry %.1f Hz; camera fusion %s. Projection is NOMINAL preview.' % (values['max_rate_hz'],self.fusion_enabled))
        self.get_logger().info('区域级四类判断：%s；尚未通过农业准确率验收。tracked_regions 使用局部跟踪颜色；旧 regions 仍逐帧编号。' % self.work_area_enabled)

    def receive_cloud(self,message):
        if message.header.frame_id!=self.geometry['input_lidar_frame'] or message.width*message.height>self.settings['max_points']:
            self.rejected+=1;return
        with self.condition:
            self.received+=1
            if self.pending is not None:self.replaced+=1
            self.pending=message
            if self.fusion_enabled:self.cache.add_cloud(message)
            self.condition.notify()

    def receive_map(self,kind,message):
        if message.header.frame_id!=self.projection['expected_camera_frame']:
            self.rejected+=1;return
        if (message.width,message.height)!=(self.projection['expected_image_width'],self.projection['expected_image_height']):
            self.rejected+=1;return
        with self.condition:self.cache.add_map(kind,message,time.monotonic());self.condition.notify()

    def receive_info(self,message):
        try:
            info=json.loads(message.data);names={int(k):v for k,v in info['class_names'].items()}
            colors=np.asarray(info['palette_rgb'],dtype=np.int64)
            if sorted(names)!=list(range(len(names))) or not 1<=len(names)<=256 or colors.shape!=(len(names),3) or np.any((colors<0)|(colors>255)):
                raise ValueError('unsupported class table')
            with self.condition:self.model_info=dict(class_names=names,palette=colors);self.condition.notify()
            self.info['camera_model']=info;self.info_pub.publish(String(data=json.dumps(self.info)))
        except (ValueError,KeyError,TypeError) as exc:self.rejected+=1;self.get_logger().error('model metadata rejected: '+str(exc))

    def progress(self):
        self.get_logger().info('regions: input=%d geometry=%d fused=%d replaced=%d rejected=%d; cached clouds=%d, expired images=%d; camera metadata=%s' %
            (self.received,self.processed,self.fused,self.replaced,self.rejected,len(self.cache.clouds),self.cache.evicted_images,self.model_info is not None))
        if self.last_work_area_report is not None:
            self.get_logger().info('四类点数 %s；未知 %d；本帧时序关联 %d 个单元' % (
                self.last_work_area_report['work_area_class_counts'],self.last_work_area_report['work_area_unknown_points'],
                self.last_work_area_report['temporal_associated_cells']))
        if self.last_point_audit is not None:
            a=self.last_point_audit
            self.get_logger().info('点数核对：输入=%d 输出=%d 区域彩色=%d；累计跳过待处理帧=%d；当前帧显示，无历史累积' % (a['input_points'],a['output_points'],a['region_colored_points'],self.replaced))
        if not self.received:self.get_logger().warning('Waiting for '+self.topic+'; start the complete replay entry or an existing source.')
        elif self.fusion_enabled and not self.fused:self.get_logger().warning('Waiting for matching image labels/confidence and cloud stamps; geometry remains available on /semantic_regions/regions.')

    def get_geometry(self,message):
        key=(stamp(message),message.header.frame_id)
        if key in self.results:return self.results[key],True
        result=geometry_regions(decode_cloud(message),self.geometry,self.settings,intensity=decode_intensity(message))
        self.results[key]=result
        while len(self.results)>3:self.results.popitem(last=False)
        return result,False

    def work(self):
        due=0.
        while True:
            with self.condition:
                while not self.stopping:
                    job=self.cache.ready(time.monotonic()) if self.fusion_enabled and self.model_info is not None else None
                    if job is not None:mode='fusion';message=job[0];model=self.model_info;break
                    if self.pending is not None and time.monotonic()>=due:
                        mode='geometry';message=self.pending;self.pending=None;due=time.monotonic()+self.period;break
                    self.condition.wait(timeout=.05)
                if self.stopping:return
            started=time.monotonic()
            try:
                result,reused=self.get_geometry(message)
                report=dict(result['report'],geometry_cache_reused=reused,kind=mode,source_stamp_ns=stamp(message),frame_id=message.header.frame_id)
                if mode=='geometry':
                    output=enrich(message,result['point_regions'],status=result['status']) if self.regions_pub.get_subscription_count() else None
                    cols=columns_message(local_columns(result,self.geometry,self.settings['voxel_m']),message.header) if self.columns_pub.get_subscription_count() else None
                    work=None
                    if self.work_area is not None:
                        work=self.work_area.process(result,self.geometry,stamp(message),decode_intensity(message))
                        report.update(work['report']);self.last_work_area_report=work['report']
                    if self.stopping or not rclpy.ok():return
                    format_started=time.monotonic();report['new_region_colors']=report['reused_region_colors']=0
                    if work is not None:
                        if self.work_area_pub.get_subscription_count():
                            self.work_area_pub.publish(enrich(message,work['point_regions'],work['labels'],work['scores'],work['status'],PALETTE))
                        if self.tracked_pub.get_subscription_count() and self.work_area.settings['hierarchy_enabled']:
                            color_started=time.monotonic();rgb=self.region_colors.packed(work['point_regions'])
                            report['region_color_lookup_ms']=(time.monotonic()-color_started)*1000
                            report.update(new_region_colors=self.region_colors.new_ids,reused_region_colors=self.region_colors.reused_ids)
                            self.tracked_pub.publish(enrich(message,work['point_regions'],work['labels'],work['scores'],work['status'],packed_rgb=rgb))
                        if self.region_statistics_pub.get_subscription_count() and self.work_area.settings['hierarchy_enabled']:
                            self.region_statistics_pub.publish(String(data=json.dumps(dict(source_stamp_ns=stamp(message),regions=work['region_statistics'],events=work['report'].get('region_events',[])),ensure_ascii=False,allow_nan=False)))
                        if self.work_area_raw_pub.get_subscription_count():
                            raw_status=result['status'].copy();raw_status[work['raw_labels']!=65535]=6
                            self.work_area_raw_pub.publish(enrich(message,work['point_regions'],work['raw_labels'],work['raw_scores'],raw_status,PALETTE))
                        if self.boundary_pub.get_subscription_count():
                            self.boundary_pub.publish(boundary_message(work['features'],self.geometry,message.header,self.work_area.settings['cell_m']))
                    if self.source_pub.get_subscription_count():self.source_pub.publish(message)
                    if output is not None:self.regions_pub.publish(output)
                    if cols is not None:self.columns_pub.publish(cols)
                    self.processed+=1
                    ids=work['point_regions'] if work is not None else result['point_regions']
                    self.last_point_audit=dict(input_points=message.width*message.height,output_points=message.width*message.height,
                        region_colored_points=int(np.count_nonzero(ids)),gray_region_points=int(np.count_nonzero(ids==0)),
                        class_colored_points=int(np.count_nonzero(work['labels']!=65535)) if work is not None else 0,
                        skipped_pending_frames=self.replaced,current_frame_only=True,
                        source_interval_s=None if self.previous_geometry_stamp is None else (stamp(message)-self.previous_geometry_stamp)*1e-9)
                    self.previous_geometry_stamp=stamp(message)
                    report.update(point_audit=self.last_point_audit,output_format_publish_ms=(time.monotonic()-format_started)*1000,
                                  output_points=message.width*message.height,
                                  points_without_region=len(result['xyz'])-len(result['selected']))
                else:
                    _,label_msg,score_msg,delta=job
                    labels=decode_map(label_msg,'16UC1');confidence=decode_map(score_msg,'32FC1')
                    ids,scores,status,regions,extra=associate(result,labels,confidence,self.projection,len(model['class_names']),self.settings)
                    output=enrich(message,regions,ids,scores,status,model['palette'])
                    if self.stopping or not rclpy.ok():return
                    self.semantic_pub.publish(output);self.fused+=1
                    report.update(extra,image_stamp_ns=stamp(label_msg),pair_delta_ns=delta,
                        calibration_state=self.projection['calibration_state'],includes_image_network_time=False)
                report.update(worker_to_publish_ms=(time.monotonic()-started)*1000,received=self.received,processed=self.processed,
                              fused=self.fused,replaced=self.replaced,rejected=self.rejected)
                self.status_pub.publish(String(data=json.dumps(report)))
            except ValueError as exc:self.rejected+=1;self.get_logger().warning('input rejected: '+str(exc))
            except Exception as exc:
                if not self.stopping and rclpy.ok():self.failure=str(exc);self.get_logger().fatal(str(exc));rclpy.try_shutdown()
                return

    def close(self):
        with self.condition:self.stopping=True;self.pending=None;self.condition.notify_all()
        self.worker.join(timeout=10.)


def main(args=None):
    rclpy.init(args=args);node=None
    try:node=RegionsNode();rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        if node is not None:node.close();node.destroy_node()
        rclpy.try_shutdown()
    if node is not None and node.failure is not None:raise RuntimeError(node.failure)
