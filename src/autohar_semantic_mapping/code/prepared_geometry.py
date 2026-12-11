"""Bounded, reversible preparation of a single geometrically eligible observation."""
from copy import copy
from types import SimpleNamespace
import threading

from pose_quality import require_mapping_support
from pkg_harvester_localization.harvest_geometry import PoseSupportError


def prepare_geometry(node, stamp_ns, geometry_for):
    """Use only already delivered inputs. Work on a private camera/source-index state."""
    with node.cache_lock:
        clouds = dict(node.clouds)
    with node.camera.lock:
        camera = copy(node.camera)
        camera.images = list(node.camera.images)
    camera.lock = threading.Lock()
    camera.clouds = {}
    sequence = camera.cloud_sequence
    prefetch_used = camera.prefetch_used
    with node.nav_lock:
        poses = list(node.nav.poses)
        nav = SimpleNamespace(poses=poses, pose_quality=dict(node.nav.pose_quality),
                              unsupported_intervals=list(node.nav.unsupported_intervals))
    if not poses or poses[-1][0] < stamp_ns + 150_000_000:
        raise PoseSupportError('Waiting for confirmed pose frontier')
    snapshot = SimpleNamespace(camera=camera, nav=nav, navcfg=node.navcfg, nav_lock=threading.Lock(),
                               clouds=clouds, cache_lock=threading.Lock())
    geometry = geometry_for(snapshot, stamp_ns)
    if not geometry['pose_quality'].get('accepted'):
        raise PoseSupportError('Prepared geometry lacks pose quality')
    ct = geometry['cloud_stamp']
    lo = geometry['pose_quality']['support_start_ns']
    hi = geometry['pose_quality']['support_end_ns']
    support = tuple(row for row in poses if lo <= row[0] <= hi)
    image_row = camera.pair(ct)
    return SimpleNamespace(stamp=stamp_ns, cloud=clouds[ct], image_row=image_row, support=support,
                           sequence=sequence, report=camera.last_report, geometry=geometry,
                           prefetched_scan=camera.prefetch_used > prefetch_used)


def reuse_geometry(node, stamp_ns, prepared):
    """Recheck current source identity, full interpolation support and quality before committing."""
    if prepared is None or prepared.stamp != stamp_ns or node.camera.cloud_sequence != prepared.sequence:
        return None
    g = prepared.geometry
    ct = g['cloud_stamp']
    with node.cache_lock:
        if (not node.clouds or max(node.clouds) < stamp_ns or
                min(node.clouds, key=lambda s:abs(s-stamp_ns)) != ct or
                node.clouds.get(ct) is not prepared.cloud):
            return None
    try:
        it, idx, image = node.camera.pair(ct)
    except PoseSupportError:
        return None
    if it != stamp_ns or idx != prepared.image_row[1] or image is not prepared.image_row[2]:
        return None
    t0, t1 = g['geometry_query_ns']
    with node.nav_lock:
        poses = list(node.nav.poses)
        if not poses or poses[-1][0] < stamp_ns + 150_000_000:
            return None
        try:
            quality = require_mapping_support(poses, node.nav.pose_quality, node.nav.unsupported_intervals, t0, t1)
        except PoseSupportError:
            return None
    if quality != g['pose_quality']:
        return None
    lo, hi = quality['support_start_ns'], quality['support_end_ns']
    current = tuple(row for row in poses if lo <= row[0] <= hi)
    if len(current) != len(prepared.support) or any(a is not b for a,b in zip(current, prepared.support)):
        return None
    if any(row[1] != g['chain'] for row in poses if t0-110_000_000 <= row[0] <= t1+110_000_000):
        return None
    node.camera.cloud_sequence += 1
    node.camera.last_report = prepared.report
    node.camera.prefetch_used += int(prepared.prefetched_scan)
    node.camera.prepared_cloud = node.camera.prepared_scan = None
    return g
