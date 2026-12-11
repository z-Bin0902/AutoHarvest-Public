"""Single source cloud inference without ROS transport."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import PointCloud2
from .engine import Predictor
from .points import decode, append_semantics, UNKNOWN


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-path", required=True); p.add_argument("--geometry-config", required=True)
    p.add_argument("--input", required=True, help="serialized PointCloud2 .cdr or .npz with Nx3 points")
    p.add_argument("--output-dir", required=True); p.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    p.add_argument("--max-patches", type=int, default=4);p.add_argument("--confidence-threshold",type=float,default=0.)
    a=p.parse_args(); target=Path(a.output_dir); target.mkdir(parents=True,exist_ok=False)
    source=Path(a.input); geometry=yaml.safe_load(Path(a.geometry_config).read_text())
    message=None
    if source.suffix==".cdr":
        message=deserialize_message(source.read_bytes(),PointCloud2)
        if message.header.frame_id != geometry["input_lidar_frame"]: raise ValueError("source frame mismatch")
        points=decode(message)
    elif source.suffix==".npz":
        with np.load(source,allow_pickle=False) as data: points=data["points"]
    else: p.error("input must be .cdr or .npz")
    predictor=Predictor(a.model_path,geometry,a.device,a.max_patches,a.confidence_threshold)
    labels,scores,status,report=predictor.predict(points)
    np.savez_compressed(target/"segmentation.npz",points=points,labels=labels,confidence=scores,status=status)
    rgb=np.full((len(points),3),90,dtype=np.uint8); good=labels!=UNKNOWN;rgb[good]=predictor.palette[labels[good]]
    valid=np.isfinite(points).all(axis=1)
    record=np.empty(int(valid.sum()),dtype=[("x","<f4"),("y","<f4"),("z","<f4"),("red","u1"),("green","u1"),("blue","u1")])
    for k,name in enumerate(["x","y","z"]): record[name]=points[valid,k]
    for k,name in enumerate(["red","green","blue"]): record[name]=rgb[valid,k]
    header="ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"%len(record)
    (target/"colored.ply").write_bytes(header.encode()+record.tobytes())
    if message is not None:
        enriched=append_semantics(message,labels,scores,status,predictor.palette)
        (target/"semantic.cdr").write_bytes(serialize_message(enriched))
        report["header"]={"stamp_ns":message.header.stamp.sec*10**9+message.header.stamp.nanosec,"frame_id":message.header.frame_id}
    report.update(source=str(source.resolve()),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),model=predictor.info)
    (target/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ["model"]}),flush=True)
