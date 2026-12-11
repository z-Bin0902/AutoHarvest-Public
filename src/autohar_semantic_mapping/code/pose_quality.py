"""Versioned, fail-closed pose quality for camera AND every raw LiDAR time.

The covariance is the filter's estimate, not an independently measured accuracy.
Missing IMU intervals never provide mapping support, even if bounded prediction
keeps the navigation state alive. Old map cells are not changed on rejection.
"""
import numpy as np
from pkg_harvester_localization.harvest_geometry import PoseSupportError

SCHEMA = 'autohar.pose_quality.v1'

DEFAULTS = dict(
    short_imu_gap_max_s=0.020,
    missing_acceleration_std_mps2=3.0,
    missing_angular_rate_std_radps=0.5,
    recovery_good_fixes=2,
    initial_good_fixes=3,
    recovery_continuous_imu_s=0.05,
    gnss_max_age_s=0.45,
    heading_max_age_s=0.45,
    max_horizontal_std_m=0.20,
    max_vertical_std_m=0.35,
    max_attitude_std_deg=5.0,
    max_yaw_std_deg=2.0,
    max_rejoin_elapsed_s=2.5,
    rejoin_position_base_m=0.20,
    rejoin_acceleration_bound_mps2=1.0,
    rejoin_tilt_limit_deg=5.0,
    rejoin_yaw_base_deg=3.0,
    rejoin_yaw_rate_limit_deg_s=45.0,
    max_single_position_correction_m=0.25,
    max_single_heading_correction_deg=2.0,
    # 'strict' (replay validation) or 'gnss_priority' (live vehicle: GNSS-only pose while the IMU is missing).
    continuity='strict',
    gnss_only_map_eligible=False,
    imu_stall_s=0.5,
    gnss_only_output_s=0.05,
    gnss_only_bridge_max_s=1.0,
    # gnss_priority: GNSS lost -> the IMU keeps the pose for at most this long (drive only, no mapping); 0 = off
    imu_bridge_max_s=0.0,
    gnss_stall_s=0.5,
    independent_observations=False,
    gnss_fallback_on_rejection=False,
    gnss_fallback_speed_bound_mps=2.5,
    gnss_fallback_position_slack_m=0.15,
    gnss_rejoin_good_fixes=5,
)

def require_mapping_support(poses, qualities, blocked_intervals, start_ns, end_ns):
    """Check *all* supporting pose samples, not just camera-time quality."""
    if len(poses)<2:
        raise PoseSupportError('pose_quality: waiting for initialized support')
    ts=np.asarray([r[0] for r in poses],np.int64)
    lo=int(start_ns);hi=int(end_ns)
    if lo<ts[0] or hi>ts[-1]:
        raise PoseSupportError('pose_quality: outside available support')
    left=max(0,int(np.searchsorted(ts,lo,side='right'))-1)
    right=min(len(ts)-1,int(np.searchsorted(ts,hi,side='left')))
    support_lo=int(ts[left]);support_hi=int(ts[right])
    for gap in blocked_intervals:
        stop=gap['end_ns']
        if gap['start_ns']<=support_hi and (stop is None or stop>=support_lo):
            raise PoseSupportError('pose_quality: unsupported IMU interval')
    for row in poses[left:right+1]:
        quality=qualities.get(int(row[0]))
        if quality is None or quality.get('schema')!=SCHEMA or int(quality['chain'])!=int(row[1]):
            raise PoseSupportError('pose_quality: missing or mismatched quality')
        if not quality['map_eligible']:
            raise PoseSupportError('pose_quality: '+quality['reason'])
    return dict(schema=SCHEMA,accepted=True,support_start_ns=support_lo,
                support_end_ns=support_hi,checked_pose_samples=right-left+1,
                chain=int(poses[left][1]))

def quality_payload(core, minimum_ns):
    return dict(pose_quality_schema=SCHEMA,
                pose_quality=[q for t,q in core.pose_quality.items() if t>=minimum_ns],
                unsupported_intervals=[dict(g) for g in core.unsupported_intervals
                    if g['end_ns'] is None or g['end_ns']>=minimum_ns])

def receive_quality(nav, data):
    """Called under the same lock as pose reception; legacy missing data fails closed."""
    if data.get('pose_quality_schema')!=SCHEMA:
        raise ValueError('Required pose quality contract is missing')
    if not hasattr(nav,'pose_quality'):nav.pose_quality={}
    for q in data['pose_quality']:
        nav.pose_quality[int(q['stamp_ns'])]=q
    cutoff=nav.poses[-1][0]-10_000_000_000 if nav.poses else 0
    nav.pose_quality={t:q for t,q in nav.pose_quality.items() if t>=cutoff-110_000_000}
    # The publisher sends its full retained interval window, including updates
    # closing a gap. Replacing avoids leaving an old open-ended interval behind.
    nav.unsupported_intervals=data['unsupported_intervals']
