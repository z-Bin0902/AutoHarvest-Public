"""The production SegformerNode, unmodified, observed on its existing ROS status topic."""
from bindings import *
import argparse
import time
import rclpy
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String
from autohar_segformer.node import SegformerNode

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    args=parser.parse_args(remove_ros_args(sys.argv)[1:]);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rclpy.init();node=SegformerNode();rows=[]
    def receive(msg):
        d=json.loads(msg.data);d['published_mono_ns']=time.monotonic_ns();rows.append(d)
    node.create_subscription(String,'/segformer/status',receive,100)
    write(out/'segmentation_ready.json',dict(ready=True,model=node.predictor.info))
    try:rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        node.close()
        (out/'segmentation.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        write(out/'segmentation_summary.json',dict(received=node._received,processed=node._processed,replaced_pending=node._replaced,
            rejected=node._rejected,failure=node.failure,model_info=node.predictor.info,
            status_timestamp_is_subscriber_receipt=True,peak_cuda_allocated_bytes=int(node.predictor.torch.cuda.max_memory_allocated())))
        node.destroy_node();rclpy.try_shutdown()

if __name__=='__main__':main()
