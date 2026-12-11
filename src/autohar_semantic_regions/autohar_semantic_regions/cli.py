"""Offline CDR geometry/association using exactly the ROS worker's core."""
import argparse
import hashlib
import json
import yaml
from pathlib import Path
import numpy as np
from ament_index_python.packages import get_package_share_directory
from rclpy.serialization import deserialize_message,serialize_message
from sensor_msgs.msg import PointCloud2,Image
from autohar_segformer.images import palette
from .core import geometry_regions,associate,local_columns,DEFAULTS
from .io import load_configs,decode_cloud,decode_intensity,decode_map,enrich,boundary_message,stamp
from .work_area import WorkAreaPipeline,PALETTE


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--labels');p.add_argument('--confidence');p.add_argument('--class-count',type=int,default=150)
    p.add_argument('--voxel-m',type=float,default=.25)
    p.add_argument('--work-area',action='store_true',help='also produce fixed-color four-class hypotheses; one frame has no temporal history')
    p.add_argument('--work-area-config',default=str(Path(get_package_share_directory('autohar_semantic_regions'))/'config/work_area_rules.yaml'))
    p.add_argument('--height-jump-m',type=float,default=DEFAULTS['height_jump_m'])
    p.add_argument('--intensity-jump',type=float,default=DEFAULTS['intensity_jump'])
    loc=Path(get_package_share_directory('pkg_harvester_localization'))/'config'
    preview=Path(get_package_share_directory('autohar_lidar_camera_preview'))/'config'
    p.add_argument('--geometry-config',default=str(loc/'harvest_navigation.yaml'))
    p.add_argument('--projection-config',default=str(preview/'nominal_8mm_1624x1240.yaml'))
    p.add_argument('--mount-config',default=str(preview/'rigid_mount.yaml'));a=p.parse_args()
    if bool(a.labels)!=bool(a.confidence):p.error('labels and confidence must be supplied together')
    out=Path(a.output_dir)
    if out.exists():p.error('choose a new output directory; existing output is never overwritten')
    data=Path(a.input).read_bytes();message=deserialize_message(data,PointCloud2)
    geometry,projection=load_configs(a.geometry_config,a.projection_config,a.mount_config)
    if message.header.frame_id!=geometry['input_lidar_frame']:p.error('unexpected lidar frame')
    settings=dict(voxel_m=a.voxel_m,height_jump_m=a.height_jump_m,intensity_jump=a.intensity_jump)
    result=geometry_regions(decode_cloud(message),geometry,settings,intensity=decode_intensity(message))
    report=dict(result['report'],input=str(Path(a.input).resolve()),input_sha256=hashlib.sha256(data).hexdigest(),
                source_stamp_ns=stamp(message),frame_id=message.header.frame_id,calibration_state=projection['calibration_state'])
    cloud=enrich(message,result['point_regions'],status=result['status'])
    fused=None;labels=np.full(len(result['xyz']),65535,dtype=np.uint16);scores=np.zeros(len(labels));status=result['status'];regions=result['point_regions']
    if a.labels:
        lm=deserialize_message(Path(a.labels).read_bytes(),Image);cm=deserialize_message(Path(a.confidence).read_bytes(),Image)
        if (stamp(lm),lm.header.frame_id)!=(stamp(cm),cm.header.frame_id) or lm.header.frame_id!=projection['expected_camera_frame']:
            p.error('semantic image identities do not match')
        delta=stamp(message)-stamp(lm)
        if abs(delta)>projection['max_pair_delta_s']*1e9:p.error('cloud/image time tolerance exceeded')
        labels,scores,status,regions,extra=associate(result,decode_map(lm,'16UC1'),decode_map(cm,'32FC1'),projection,a.class_count,settings)
        fused=enrich(message,regions,labels,scores,status,palette(a.class_count));report.update(extra,image_stamp_ns=stamp(lm),pair_delta_ns=delta)
    out.mkdir(parents=True)
    (out/'regions.cdr').write_bytes(serialize_message(cloud))
    if a.work_area:
        work=WorkAreaPipeline(yaml.safe_load(Path(a.work_area_config).read_text())).process(result,geometry,stamp(message),decode_intensity(message))
        (out/'work_area.cdr').write_bytes(serialize_message(enrich(message,work['point_regions'],work['labels'],work['scores'],work['status'],PALETTE)))
        if 'region_epoch' in work['report']:
            (out/'tracked_regions.cdr').write_bytes(serialize_message(enrich(message,work['point_regions'],work['labels'],work['scores'],work['status'])))
            (out/'region_statistics.json').write_text(json.dumps(work['region_statistics'],ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(out/'work_area_points.npz',labels=work['labels'],scores=work['scores'],status=work['status'],region_id=work['point_regions'])
        cell_m=yaml.safe_load(Path(a.work_area_config).read_text()).get('cell_m',.25)
        (out/'work_area_boundaries.cdr').write_bytes(serialize_message(boundary_message(work['features'],geometry,message.header,cell_m)))
        report.update(work['report'])
    if fused is not None:(out/'semantic.cdr').write_bytes(serialize_message(fused))
    np.savez_compressed(out/'points.npz',points=result['xyz'],region_id=regions,labels=labels,confidence=scores,status=status)
    np.savez_compressed(out/'cells.npz',keys=result['keys'],counts=result['counts'],centers_reference=result['centers_reference'],
                        normals=result['normals'],roughness=result['roughness'],planarity=result['planarity'],cell_regions=result['cell_regions'],
                        intensity_quartiles=result['intensity_quartiles'],height_column_keys=result['height_column_keys'],
                        height_quartiles=result['height_quartiles'],boundary_edges=result['boundary_edges'])
    np.savez_compressed(out/'height_columns.npz',**local_columns(result,geometry,a.voxel_m))
    (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))
