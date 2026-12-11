"""Build harvest maps from the existing audited session without changing source data."""
import argparse
import json
import sqlite3
import time
from pathlib import Path
import numpy as np
from . import gnss_installation
from .harvest_map import load_config, HarvestMap
from .harvest_geometry import PoseTimeline, PoseSupportError, select_points, read_points

DEFAULT_REFERENCE = '/home/router/Data/ws_AutoHar_v2.0/data/analysis/full_mapping_trial_20260911/gnss_imu_reference'
DEFAULT_BAG = '/media/router/Store/Lidar_Camera_Data/20260905T054704Z_field_all_unlimited/rosbag2'
START = 1788587302996517828


def main():
    from ament_index_python.packages import get_package_share_directory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', default=DEFAULT_REFERENCE)
    parser.add_argument('--bag', default=DEFAULT_BAG)
    parser.add_argument('--session-start-ns', type=int, default=START)
    parser.add_argument('--config', default=str(Path(get_package_share_directory('pkg_harvester_localization'))/'config/harvest_mapping.yaml'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--start-seconds', type=float, default=0.)
    parser.add_argument('--max-scans', type=int, default=0)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    reference, out = Path(args.reference), Path(args.output)
    if (out/'result.json').exists():
        raise SystemExit('Output already contains a completed map; use a new output directory.')
    out.mkdir(parents=True, exist_ok=True)
    (out/'COLCON_IGNORE').touch()
    config = load_config(args.config, installation=gnss_installation.for_recording(args.session_start_ns))
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    rows = [r for r in json.loads((reference/'cloud_audit.json').read_text()) if r['accepted']]
    dbs = {}
    def message(row):
        name = row['file']
        if name not in dbs:
            dbs[name] = sqlite3.connect(f'file:{Path(args.bag)/name}?mode=ro', uri=True)
        raw = dbs[name].execute('select data from messages where id=?', (row['id'],)).fetchone()[0]
        return deserialize_message(raw, PointCloud2)
    if args.prepare_only:
        points, offsets, stamps = [], [0], []
        row_times = np.array([(r['stamp_ns']-args.session_start_ns)/1e9 for r in rows])
        for t in [0., 1200., 1800., 3000., 6000.]:
            row = rows[int(np.argmin(abs(row_times-t)))]; msg = message(row)
            cloud, _ = read_points(msg)
            cloud = cloud[np.isfinite(cloud).all(1)]
            cloud = cloud[np.arange(0, len(cloud), max(1, int(np.ceil(len(cloud)/30000))))]
            points.append(cloud); offsets.append(offsets[-1]+len(cloud)); stamps.append((row['stamp_ns']-args.session_start_ns)/1e9)
            print('Preview sample', stamps[-1], 'frame', msg.header.frame_id, 'points', len(cloud), flush=True)
        np.savez_compressed(out/'self_filter_samples.npz', xyzi=np.concatenate(points), offsets=offsets, time_s=stamps)
    else:
        with np.load(reference.parent/'imu_index.npz') as imu:
            poses = PoseTimeline(imu['stamps_ns'], imu['quat'], json.loads((reference.parent/'gnss_samples.json').read_text()), config)
        mapper = HarvestMap(config)
        started = time.monotonic(); audit = []
        rows = [r for r in rows if (r['stamp_ns']-args.session_start_ns)/1e9 >= args.start_seconds]
        if args.max_scans:
            rows = rows[:args.max_scans]
        for j, row in enumerate(rows):
            t = (row['stamp_ns']-args.session_start_ns)/1e9
            points, times, removed = select_points(message(row), config)
            record = {'stamp_ns': row['stamp_ns'], 'time_s': t, 'self_removed': removed}
            try:
                if len(points):
                    world, origins = poses.transform(points, times)
                else:
                    world, origins = np.empty((0, 4)), np.empty((0, 3))
                mapper.observe(world, origins, t)
                mapper.stats['self_removed_points'] += removed
                record.update(accepted=True, points=len(world))
            except PoseSupportError as exc:
                record.update(accepted=False, reason=str(exc))
            audit.append(record)
            if j % 200 == 0 or j+1 == len(rows):
                progress = {'processed': j+1, 'total': len(rows), 'time_s': t, 'current_points': len(mapper.current),
                            'history_points': len(mapper.history), 'wall_s': time.monotonic()-started}
                (out/'progress.json').write_text(json.dumps(progress, indent=2)); print(progress, flush=True)
        if not mapper.stats['scans']:
            raise SystemExit('No supported scans processed')
        report = mapper.save(out)
        report.update(source_reference=str(reference), source_validity=json.loads((reference/'result.json').read_text())['source_validity'],
                      selected_scans=len(rows), accepted_scans=mapper.stats['scans'], wall_s=time.monotonic()-started,
                      filtering_scope='selected source scans; original bag and reference PCD unchanged')
        (out/'result.json').write_text(json.dumps(report, indent=2))
        (out/'audit.json').write_text(json.dumps(audit))
        print(json.dumps(report, indent=2))
    for db in dbs.values():
        db.close()


if __name__ == '__main__':
    main()
