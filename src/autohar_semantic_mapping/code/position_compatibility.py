"""Verify this rear-body-only revision before reusing recorded world coordinates."""
import copy
import numpy as np
from vehicle_geometry import from_measurements, world_geometry


def validate_coordinate_reuse(recorded, current, measurement, measurement_sha256):
    if measurement_sha256 != current.get('vehicle_measurement_sha256'):
        raise ValueError('Current measurement hash mismatch')
    new = from_measurements(measurement, current['navigation'], measurement_sha256)
    if new != current['vehicle'] or new != current['navigation']['vehicle_geometry']:
        raise ValueError('Current geometry was not generated from the supplied measurement')
    for key in ['projection', 'semantic_update', 'model_id']:
        if recorded[key] != current[key]:
            raise ValueError('Recorded map contract changed: '+key)
    old_nav=copy.deepcopy(recorded['navigation']);new_nav=copy.deepcopy(current['navigation'])
    old_nav.pop('vehicle_geometry',None);new_nav.pop('vehicle_geometry',None)
    if old_nav != new_nav:
        raise ValueError('Navigation, sensor transform, origin or filtering changed; rebuild required')
    old=recorded['vehicle']
    if old['source_measurement'] != new['source_measurement']:
        raise ValueError('Measurement applicability changed; reuse needs a new review')
    changes={k:dict(before=old['measured_values_m'][k],after=v)
             for k,v in new['measured_values_m'].items() if old['measured_values_m'][k]!=v}
    if not set(changes).issubset({'body_rear'}):
        raise ValueError('Only the reviewed body_rear revision may reuse this map')
    for key in ['positions_C_m','rotation_C_from_IMU','imu_to_left_antenna_m',
                'imu_to_track_contact_midpoint_m','imu_to_cutter_m']:
        if old[key] != new[key]:raise ValueError('Reference point or rotation changed: '+key)
    return dict(passed=True,changed_measurements=changes,
                recorded_measurement_sha256=recorded['vehicle_measurement_sha256'],
                validated_current_measurement_sha256=measurement_sha256,
                pose_and_map_coordinates_reusable=True,body_footprint_requires_refresh=True,
                mapping_parameters_unchanged=True,independent_position_accuracy_verified=False)


def refreshed_world_footprint(recorded_reference, current):
    """Use the saved full pose at its original timestamp; never fabricate a live pose."""
    v=current['vehicle']
    old=recorded_reference['vehicle_geometry']
    rwc=np.asarray(old['rotation_world_from_C'],dtype=float)
    rwi=rwc@np.asarray(v['rotation_C_from_IMU'])
    geometry=world_geometry(recorded_reference['points']['imu'],rwi,v)
    np.testing.assert_allclose(geometry['center_enu_m'],recorded_reference['points']['vehicle'],atol=1e-12,rtol=0)
    geometry.update(stamp_ns_text=recorded_reference['stamp_ns_text'],
                    frame_id=recorded_reference['frame_id'],source_time_s=recorded_reference['source_time_s'],
                    pose_kind='recorded accepted map-frame estimate, not current live vehicle position')
    return geometry
