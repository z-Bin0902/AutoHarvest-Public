"""Read saved map coordinates without changing parameters, data or running nodes."""
import argparse, csv, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

REPO = Path('/home/router/Data/ws_AutoHar_v2.0/src/pkg_harvester_localization')
sys.path.insert(0, str(REPO))
from pkg_harvester_localization.gnss_parser import enu_to_lla, lla_to_enu
from pkg_harvester_localization.harvest_geometry import enu_positions

LABELS = {0: '未收获水稻', 1: '道路', 2: '已收获区域', 3: '不可通行区域', 65535: '未知'}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--current-config', type=Path, help='Verify the current rear-body revision against the recorded mapping configuration')
    ap.add_argument('--measurements', type=Path, help='Immutable uploaded measurement JSON paired with --current-config')
    a = ap.parse_args()
    if bool(a.current_config) != bool(a.measurements):
        ap.error('--current-config and --measurements must be supplied together')
    source = a.source.resolve()
    out = a.output.resolve()
    names = ['semantic_map.npz', 'viewer_final.json', 'replay_config.json',
             'playback_summary.json', 'replay_result.json', 'mapping_summary.json']
    paths = [source/n for n in names]
    paths += [REPO/'pkg_harvester_localization'/n for n in ['gnss_parser.py','harvest_geometry.py']]
    if a.current_config:paths += [a.current_config.resolve(),a.measurements.resolve()]
    before = {str(p): digest(p) for p in paths}
    read = lambda name: json.loads((source/name).read_text())
    cfg = read('replay_config.json')
    reuse=None;current=None
    if a.current_config:
        from position_compatibility import validate_coordinate_reuse
        current=json.loads(a.current_config.read_text())
        reuse=validate_coordinate_reuse(cfg,current,json.loads(a.measurements.read_text()),digest(a.measurements))
    viewer = read('viewer_final.json')
    result = read('replay_result.json')
    playback = read('playback_summary.json')
    origin = cfg['navigation']['geodetic_origin']
    with np.load(source/'semantic_map.npz', allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    assert data['frame_id'].item() == cfg['navigation']['frame_id']
    assert np.array_equal(data['origin'], origin)
    assert data['model_id'].item() == cfg['model_id']
    xyz = data['xyzi'][:, :3].astype(float)
    assert np.isfinite(xyz).all()
    assert set(map(int, np.unique(data['semantic']))) <= set(LABELS)
    lla = np.array([enu_to_lla(*p, origin) for p in xyz])
    nav = [dict(latitude_deg=p[0], longitude_deg=p[1], ellipsoid_height_m=p[2]) for p in lla]
    roundtrip = enu_positions(nav, origin)
    error = float(np.linalg.norm(roundtrip-xyz, axis=1).max())
    assert error < 1e-5, error
    out.mkdir(parents=True, exist_ok=False)
    fields = ['row_id','east_m','north_m','up_m','latitude_deg','longitude_deg','ellipsoid_height_m',
              'semantic','class_name','confidence','active','flags','observation_count',
              'first_ns','last_ns','last_valid_ns','harvest_confirmed',
              'source_camera_stamp_ns','source_lidar_stamp_ns','last_source_point_index',
              'last_source_point_time_ns','last_source_u','last_source_v']
    with (out/'semantic_positions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f, fieldnames=fields);writer.writeheader()
        for i, p in enumerate(xyz):
            row=dict(row_id=i,east_m=p[0],north_m=p[1],up_m=p[2],latitude_deg=lla[i,0],
                     longitude_deg=lla[i,1],ellipsoid_height_m=lla[i,2],
                     class_name=LABELS[int(data['semantic'][i])])
            for key in fields[7:]:
                if key!='class_name':row[key]=data[key][i].item()
            writer.writerow(row)
    reference=viewer['map_reference']
    assert reference['frame_id']==cfg['navigation']['frame_id']
    points=[]
    for name,p in reference['points'].items():
        ll=enu_to_lla(*p,origin)
        points.append(dict(reference=name,name=reference['labels'][name],
                           source_stamp_ns=reference['stamp_ns_text'],source_time_s=reference['source_time_s'],
                           east_m=p[0],north_m=p[1],up_m=p[2],latitude_deg=ll[0],longitude_deg=ll[1],
                           ellipsoid_height_m=ll[2],position_kind='recorded_map_time_estimate'))
    with (out/'vehicle_reference_positions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    counts={str(k):int((data['semantic']==k).sum()) for k in LABELS}
    summary=dict(source=str(source),source_measurement_sha256=cfg['vehicle_measurement_sha256'],
                 latest_uploaded_measurements_verified=reuse is not None,
                 coordinate_reuse_check=reuse,
                 parameter_status=('Latest uploaded measurement verified; body rear changed only; recorded coordinates reused'
                                   if reuse else 'Recorded measurement only; no newer measurement compatibility check'),
                 frame_id=cfg['navigation']['frame_id'],origin_lat_lon_ellipsoid_height=origin,
                 model_id=cfg['model_id'],semantic_records=len(xyz),class_counts=counts,
                 active_semantic_records=int(data['active'].sum()),
                 source_span_s=playback['source_record_span_s'],
                 full_recording_processed=result['full_bag_reached_end'],
                 map_pose_stamp_ns=reference['stamp_ns_text'],
                 map_pose_time_s=reference['source_time_s'],
                 current_live_pose_available=False,
                 saved_final_pose_quality=viewer.get('pose_quality'),
                 enu_geodetic_roundtrip_max_m=error,independent_position_accuracy_verified=False,
                 regions_polygonized=False,driving_permission_generated=False,vehicle_actions=False,
                 source_hashes=before,classes={str(k):v for k,v in LABELS.items()})
    after={str(p):digest(p) for p in paths}
    assert before==after
    summary['source_files_unchanged']=True
    if current:
        from position_compatibility import refreshed_world_footprint
        geometry=refreshed_world_footprint(reference,current)
        (out/'vehicle_world_geometry.json').write_text(json.dumps(geometry,ensure_ascii=False,indent=2)+'\n')
        features=[]
        for name,points in geometry['polygons_enu_m'].items():
            coordinates=[]
            for p in points:
                lat,lon,_=enu_to_lla(*p,origin);coordinates.append([lon,lat])
            if name=='cutting_line':shape=dict(type='LineString',coordinates=coordinates)
            else:shape=dict(type='Polygon',coordinates=[coordinates+[coordinates[0]]])
            features.append(dict(type='Feature',geometry=shape,properties=dict(
                name=name,stamp_ns=reference['stamp_ns_text'],frame_id=reference['frame_id'],
                measurement_sha256=current['vehicle_measurement_sha256'],
                kind='vehicle footprint at recorded map time; not a field boundary or driving permission')))
        (out/'vehicle_footprint.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),ensure_ascii=False)+'\n')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (out/'说明.txt').write_text(('已核对新版实测参数的位置提取\n新版只改车尾外形，传感器、车辆参考点、刀刃和建图参数相同，故复用保存地图坐标并更新车尾世界坐标轮廓。\n'
                             if reuse else '按录制时配置提取位置；未核对其他新版参数。\n')+
        '录包仅回放约 531.526 秒，非完整 37 分钟。\n'
        'semantic_positions.csv：全部保存体素的几何代表点、语义类别、置信度、活动标记和来源。\n'
        '包括历史和未知记录；active=false 的点不能当作当前障碍；未知编号 65535，类别 0 有效。\n'
        'class 0 未收获水稻，1 道路，2 已收获区域，3 不可通行区域。\n'
        'vehicle_reference_positions.csv：最后接受地图帧对应的 IMU、雷达、融合推算天线、车辆中心和刀刃中心位置。\n'
        '这是历史帧的估计坐标，不能当作车辆此刻的实时位置。\n'
        'east/north/up 为相对固定原点的米制 ENU；经纬度由原工程 WGS-84 转换函数生成，高度按该录包椭球高约定。\n'
        '坐标往返检查只核对换算一致性，不是独立定位精度。未进行区域边界拟合、规划或车辆控制。\n'
        '若后续修改 GNSS/IMU 安装位置，应重新核对并定位建图；本次提取不修改运行程序或原始数据。\n'
        'flags：1 未知，2 不确定，4 冲突，8 等待确认，16 年龄提示，64 射线清除；各位可组合。\n')
    print(json.dumps({k:summary[k] for k in ['semantic_records','class_counts','enu_geodetic_roundtrip_max_m','source_files_unchanged']},ensure_ascii=False))

if __name__=='__main__':main()
