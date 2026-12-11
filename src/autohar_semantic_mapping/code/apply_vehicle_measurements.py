"""Apply the uploaded measurement to this isolated replay version only."""
from bindings import *
import copy, math
import numpy as np
from vehicle_geometry import from_measurements

def main():
    selection=read(ROOT/'config/measurement_source.json')
    input_path=(ROOT/selection['path']).resolve()
    if input_path.parent != (ROOT/'inputs').resolve() or sha(input_path)!=selection['sha256']:
        raise ValueError('Selected measurement must be an unchanged file in this version inputs directory')
    data=read(input_path)
    base=Path(read(ROOT/'evidence/base_snapshot.json')['base'])
    cfg=json.loads((base/'config/run.json').read_text().replace(str(base),str(ROOT)))
    before=copy.deepcopy(cfg)
    vehicle=from_measurements(data,cfg['navigation'],sha(input_path))
    nav=cfg['navigation']
    nav['imu_to_left_antenna_m']=vehicle['imu_to_left_antenna_m']
    nav['fusion']['lever_arm_imu_to_left_antenna_m']=vehicle['imu_to_left_antenna_m']
    nav['imu_to_track_contact_midpoint_m']=vehicle['imu_to_track_contact_midpoint_m']
    nav['imu_to_cutter_m']=vehicle['imu_to_cutter_m']
    nav['vehicle_geometry']=vehicle
    cfg['vehicle']=vehicle
    cfg['display_pose_reference']='vehicle'
    cfg['vehicle_measurement_file']=str(input_path)
    cfg['vehicle_measurement_sha256']=sha(input_path)
    cfg['parameter_application_schema']='autohar.measured_vehicle_application.v1'
    endpoints=read(ROOT/'config/replay_endpoint.json')
    cfg.update({k:endpoints[k] for k in ['domain_id','viewer_port']})
    # Preserve the original recording frame, projection, masks, semantic rules,
    # motion quality gates, resource guard and model bytes.
    write(ROOT/'config/run.json',cfg)
    write(ROOT/'config/vehicle_geometry.json',vehicle)
    write(ROOT/'config/planning_parameters.json',vehicle['planning'])
    write(ROOT/'evidence/parameter_application.json',dict(
        input=str(input_path),input_sha256=sha(input_path),schema=vehicle['schema'],
        old_imu_to_left_antenna_m=before['navigation']['imu_to_left_antenna_m'],
        new_imu_to_left_antenna_m=vehicle['imu_to_left_antenna_m'],
        antenna_delta_C_m=(np.array(vehicle['positions_C_m']['antenna'])-vehicle['positions_C_m']['imu']).tolist(),
        new_imu_to_track_contact_midpoint_m=vehicle['imu_to_track_contact_midpoint_m'],
        sensor_mount_pitch_deg=nav['mount_pitch_deg'],
        active_on_next_launch=True,running_processes_reloaded=False,
        localization_reference='imu_origin',display_reference='vehicle: track contact midpoint C',
        planning_interface_generated=True,vehicle_control_enabled=False,
        unchanged={k:before[k]==cfg[k] for k in ['projection','semantic_update','model_id','domain_id','viewer_port']},
        self_filter_unchanged=before['navigation']['self_filter']==nav['self_filter'],
        inference_run=False))
    print(json.dumps(dict(root=str(ROOT),imu_to_antenna=vehicle['imu_to_left_antenna_m'],imu_to_C=vehicle['imu_to_track_contact_midpoint_m']),ensure_ascii=False))
if __name__=='__main__':main()
