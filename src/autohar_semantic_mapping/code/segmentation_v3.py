"""Latest-frame inference publishes logits before any visualization work."""
from bindings import *
from perception_native import logits_bytes
from collections import Counter
import threading,time,traceback,resource
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from std_msgs.msg import String
from autohar_segformer.images import decode_rgb
from trt_predictor import TensorRTPredictor
from dual_fusion import settings, semantic_model_id

class AdaptedNode(Node):
    def __init__(self,out,cfg):
        super().__init__('segformer');self.out=out;self.cfg=cfg;self.failure=None
        cv2.setNumThreads(1);self.predictor=TensorRTPredictor(cfg)
        self.condition=threading.Condition();self.pending=None;self.prepared=None;self.finish=threading.Event()
        self.received=0;self.processed=0;self.replaced=0;self.rows=[]
        self.preprocessed=0;self.replaced_prepared=0
        self.prepare_due=0.;self.prepare_lead_s=0.
        self.log=(out/'segmentation.jsonl').open('w')
        self.create_subscription(Image,'/camera/image_raw',self.receive,QoSProfile(depth=8,reliability=ReliabilityPolicy.RELIABLE),raw=True)
        self.pub=self.create_publisher(Image,'~/boxed_logits',QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE))
        self.status_pub=self.create_publisher(String,'~/status',10)
        self.refiner=None;self.refinement_failure=None;self.refinement_count=0
        self.refinement_log=(out/'refinement.jsonl').open('w')
        self.refined_pub=self.create_publisher(Image,'~/refined_logits',QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE))
        self.refinement_status=self.create_publisher(String,'~/refinement_status',10)
        self.dual=settings(cfg)
        if self.dual['enabled']:
            try:
                from unet_refinement import UNetPredictor, RefinementWorker
                predictor=UNetPredictor(self.dual)
                self.refiner=RefinementWorker(predictor,self.dual,self.publish_refinement,self.refinement_failed)
            except Exception:self.refinement_failed(traceback.format_exc())
        self.preprocessor=threading.Thread(target=self.prepare,name='original-preprocessing');self.preprocessor.start()
        self.worker=threading.Thread(target=self.work,name='TensorRT-segmentation');self.worker.start()

    def receive(self,raw):
        if self.finish.is_set():return
        with self.condition:
            self.received+=1
            if self.pending is not None:self.replaced+=1
            self.pending=(raw,time.monotonic_ns());self.condition.notify_all()

    def prepare(self):
        try:
            while not self.finish.is_set():
                with self.condition:
                    # One prepared slot; callbacks retain the newest raw frame until preparation is due.
                    while not self.finish.is_set():
                        delay=self.prepare_due-time.monotonic()
                        if self.pending is not None and self.prepared is None and delay<=0:break
                        self.condition.wait(delay if self.pending is not None and self.prepared is None and delay>0 else None)
                    if self.finish.is_set():return
                    raw,receipt=self.pending;self.pending=None
                start=time.monotonic_ns()
                msg=deserialize_message(raw,Image);t=stamp(msg)
                if not self.cfg['start_ns']<=t<=self.cfg['end_ns']:raise ValueError('Image outside replay scope')
                rgb=decode_rgb(msg);decoded=time.monotonic_ns();x,g=self.predictor.preprocess(rgb);ready=time.monotonic_ns()
                with self.condition:
                    self.preprocessed+=1
                    self.prepare_lead_s=(ready-start)/1e9
                    if self.prepared is not None:self.replaced_prepared+=1
                    self.prepared=(msg.header,t,x,rgb,receipt,start,decoded,ready);self.condition.notify_all()
        except Exception:self.failure=traceback.format_exc();self.get_logger().fatal(self.failure);self.finish.set()

    def work(self):
        next_due=0.;period=1/self.cfg['max_segmentation_rate_hz']
        try:
            while not self.finish.is_set():
                with self.condition:
                    while not self.finish.is_set() and (self.prepared is None or time.monotonic()<next_due):
                        self.condition.wait(timeout=max(.001,next_due-time.monotonic()) if self.prepared is not None else .1)
                    if self.finish.is_set():return
                    header,t,x,rgb,receipt,start,decoded,ready=self.prepared;self.prepared=None
                    now=time.monotonic();next_due=now+period if next_due==0 else max(next_due+period,now)
                    self.prepare_due=next_due-min(period,self.prepare_lead_s)
                    self.condition.notify_all()
                inference_start=time.monotonic_ns()
                p=self.predictor.forward(x);inferred=time.monotonic_ns()
                if not np.isfinite(p).all():raise ValueError('Nonfinite TensorRT logits')
                if self.finish.is_set() or not self.context.ok():return
                out=Image();out.header=header;out.height=512;out.width=512;out.encoding='32FC4';out.step=8192
                out.data=logits_bytes(p);self.pub.publish(out)
                done=time.monotonic_ns();self.processed+=1
                if self.refiner is not None:self.refiner.offer((header,t,rgb,p,receipt))
                row=dict(source_stamp_ns=t,published_mono_ns=done,receive_to_publish_ms=(done-receipt)/1e6,
                    worker_ms=(done-start)/1e6,decode_ms=(decoded-start)/1e6,processed=self.processed,
                    received=self.received,replaced_pending=self.replaced,replaced_prepared=self.replaced_prepared,
                    preprocess_ms=(ready-decoded)/1e6,engine_and_transfer_ms=(inferred-inference_start)/1e6,
                    predictor_ms=(ready-decoded+inferred-inference_start)/1e6,
                    preprocess_worker_ms=(ready-start)/1e6,prepared_queue_ms=(inference_start-ready)/1e6,
                    inference_stage_ms=(done-inference_start)/1e6,preprocessing_overlaps_inference=True,
                    preparation_demand_driven=True,preprocessed=self.preprocessed,
                    refinement_enabled=self.dual['enabled'],refinement_failure=self.refinement_failure)
                self.rows.append(row);self.log.write(json.dumps(row)+'\n');self.status_pub.publish(String(data=json.dumps(row)))
        except Exception:self.failure=traceback.format_exc();self.get_logger().fatal(self.failure);self.finish.set()

    def refinement_failed(self,error):
        self.refinement_failure=error
        self.get_logger().error('U-Net unavailable; SegFormer continues: '+error)
        row=dict(healthy=False,fallback='segformer',error=error)
        self.refinement_log.write(json.dumps(row)+'\n');self.refinement_log.flush()
        if self.context.ok():self.refinement_status.publish(String(data=json.dumps(row)))

    def publish_refinement(self,header,t,scores,details):
        if self.finish.is_set() or not self.context.ok():return
        self.refinement_count+=1
        row=dict(details,source_stamp_ns=t,processed=self.refinement_count,healthy=True,
                 semantic_model_id=semantic_model_id(self.cfg))
        if not details['expired']:
            msg=Image();msg.header=header;msg.height=512;msg.width=512;msg.encoding='32FC4';msg.step=8192
            msg.data=logits_bytes(scores);self.refined_pub.publish(msg)
        self.refinement_log.write(json.dumps(row)+'\n');self.refinement_log.flush()
        self.refinement_status.publish(String(data=json.dumps(row)))

    def close(self):
        self.finish.set()
        with self.condition:self.condition.notify_all()
        self.worker.join(timeout=20)
        self.preprocessor.join(timeout=20)
        if self.worker.is_alive() or self.preprocessor.is_alive():raise RuntimeError('Segmentation failed to stop')
        if self.refiner is not None:self.refiner.close()
        self.log.close();self.refinement_log.close()
    def save(self):
        write(self.out/'segmentation_summary.json',dict(received=self.received,processed=self.processed,
            replaced_pending=self.replaced,preprocessed=self.preprocessed,replaced_prepared=self.replaced_prepared,
            failure=self.failure,model_info=self.predictor.info,
            dual_model=self.dual,refinements=self.refinement_count,refinement_failure=self.refinement_failure,
            semantic_model_id=semantic_model_id(self.cfg),
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
