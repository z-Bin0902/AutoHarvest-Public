"""Existing latest-image ROS node, with a read-only research adapter and probabilities."""
from bindings import *
from array import array
from copy import deepcopy
import argparse
import threading
import time
import traceback
import numpy as np
from PIL import Image as PILImage
import rclpy
from rclpy.utilities import remove_ros_args
from rclpy.qos import QoSProfile,ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
import autohar_segformer.node as deployed
from autohar_segformer.images import decode_rgb,render
from predictor import ResearchPredictor
from rclpy.serialization import deserialize_message

class AdaptedNode(deployed.SegformerNode):
    def __init__(self,out,config):
        self.out=out;self.cfg=config;self.start_gate=threading.Event();self.samples={}
        self.rows=[]
        # This changes only this process's constructor binding. The production
        # files, installed package and default model selection stay untouched.
        deployed.SegformerPredictor=ResearchPredictor
        super().__init__()
        self.destroy_subscription(self.subscription)
        self.subscription=self.create_subscription(Image,self._input_topic,self._receive,
            QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE),raw=True)
        self.prob_pub=self.create_publisher(Image,'~/boxed_logits',QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE))
        self.start_gate.set()

    def _work(self):
        self.start_gate.wait()
        next_due=0.
        while True:
            with self._condition:
                while not self._stop:
                    delay=next_due-time.monotonic()
                    if self._pending is not None and delay<=0:
                        message,received_at,sequence=self._pending;self._pending=None;break
                    self._condition.wait(timeout=max(delay,.001) if self._pending is not None else None)
                if self._stop:return
            started=time.monotonic();next_due=started+self.period
            try:
                if isinstance(message,bytes):message=deserialize_message(message,Image)
                t=stamp(message)
                if not self.cfg['start_ns']<=t<=self.cfg['end_ns']:
                    self._rejected+=1;continue
                rgb=decode_rgb(message)
                labels,confidence,inference_ms,p=self.predictor.predict(rgb,compact=True)
                roi=self.cfg['roi_bottom'];labels[roi:]=65535;confidence[roi:]=0
                _,overlay=render(rgb,labels,self.predictor.colors,self.alpha)
                if self._stop or not rclpy.ok():return
                msg=Image();msg.header=deepcopy(message.header);msg.height,msg.width=p.shape[:2]
                msg.encoding='32FC4';msg.is_bigendian=0;msg.step=msg.width*16;msg.data=array('B',p.astype('<f4',copy=False).tobytes())
                self.prob_pub.publish(msg)
                self.labels_pub.publish(deployed.image_message(labels,'16UC1',message.header))
                self.confidence_pub.publish(deployed.image_message(confidence,'32FC1',message.header))
                if self.publish_overlay:self.overlay_pub.publish(deployed.image_message(overlay,'rgb8',message.header))
                self._processed+=1
                row=dict(sequence=sequence,source_stamp_ns=t,inference_ms=inference_ms,
                    receive_to_publish_ms=(time.monotonic()-received_at)*1000,
                    worker_ms=(time.monotonic()-started)*1000,published_mono_ns=time.monotonic_ns(),
                    processed=self._processed,received=self._received,replaced_pending=self._replaced,
                    rejected_encoding_or_layout=self._rejected,roi_bottom=roi)
                self.rows.append(row);self.status_pub.publish(String(data=json.dumps(row)))
                bucket=min(2,max(0,(t-self.cfg['start_ns'])//20_000_000_000))
                if bucket not in self.samples:self.samples[bucket]=(t,rgb.copy(),labels.copy(),confidence.copy(),overlay.copy())
            except Exception:
                self.failure=traceback.format_exc();self.get_logger().fatal(self.failure);rclpy.try_shutdown();return

    def save(self):
        with (self.out/'segmentation.jsonl').open('w') as f:
            for row in self.rows:f.write(json.dumps(row)+'\n')
        write(self.out/'segmentation_summary.json',dict(received=self._received,processed=self._processed,
            replaced_pending=self._replaced,rejected=self._rejected,failure=self.failure,
            model_info=self.predictor.info,peak_cuda_allocated_bytes=int(self.predictor.torch.cuda.max_memory_allocated())))
        for bucket,(t,rgb,lab,conf,overlay) in self.samples.items():
            d=self.out/'examples'/str(t);d.mkdir(parents=True,exist_ok=True)
            PILImage.fromarray(rgb).save(d/'original.png')
            PILImage.fromarray(overlay).save(d/'overlay.png')
            PILImage.fromarray(lab).save(d/'labels.png')
            np.save(d/'confidence.npy',conf)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    args=parser.parse_args(remove_ros_args(sys.argv)[1:]);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rclpy.init();node=None
    try:
        node=AdaptedNode(out,read(ROOT/'config/run.json'))
        write(out/'segmentation_ready.json',dict(ready=True,model=node.predictor.info))
        rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        if node is not None:node.close();node.save();node.destroy_node()
        rclpy.try_shutdown()
    if node and node.failure:raise RuntimeError(node.failure)

if __name__=='__main__':main()
