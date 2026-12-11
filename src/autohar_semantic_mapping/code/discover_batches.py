"""Navigation-only selection across eight acquisition dates; no test imagery read."""
from bindings import *
import sqlite3,collections
import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from autohar_data_capture_interfaces.msg import GnssNav
from pkg_harvester_localization.harvest_geometry import enu_positions


def connect(path):
    con=sqlite3.connect(Path(path).as_uri()+'?mode=ro&immutable=1',uri=True)
    con.execute('PRAGMA query_only=ON');return con


def messages(bag,meta,topic,start,end):
    for fm in meta['files']:
        lo=fm['starting_time']['nanoseconds_since_epoch'];hi=lo+fm['duration']['nanoseconds']
        if hi<start or lo>end:continue
        path=bag/fm['path'];con=connect(path)
        tid=con.execute('SELECT id FROM topics WHERE name=?',(topic,)).fetchone()
        if tid:
            for mid,t,payload in con.execute('SELECT id,timestamp,data FROM messages WHERE topic_id=? AND timestamp>=? AND timestamp<=? ORDER BY timestamp,id',(tid[0],start,end)):
                yield path,mid,t,payload
        con.close()


def nav_record(msg):
    return {n:getattr(msg,n) for n in ['latitude_deg','longitude_deg','ellipsoid_height_m','position_type',
        'heading_flag_raw','source_time_valid','satellites_used','heading_deg']}


def main():
    inventory=read(ROOT/'evidence/data_inventory.json')['recordings'];manifest=read(SPLIT/'split_manifest.json')
    anchor=read(DATA/'samples/0001_20261004_orig_0001_f000000/provenance.json')['gnss_source']
    con=connect(Path(anchor['source_bag'])/anchor['source_db'])
    payload=con.execute('SELECT data FROM messages WHERE id=?',(anchor['message_id'],)).fetchone()[0];con.close()
    assert hashlib.sha256(payload).hexdigest()==anchor['payload_sha256']
    origin_msg=deserialize_message(payload,GnssNav);origin=[origin_msg.latitude_deg,origin_msg.longitude_deg,origin_msg.ellipsoid_height_m]
    boxes=[c for c in manifest['components'] if c['split']=='test']
    dates=['20261005','20261006','20261007','20261009','20261010','20261011','20261012','20261013']
    results=[]
    for date in dates:
        sessions=[s for s in inventory if s['has_four_sensor_topics'] and s['session'].startswith(date)]
        day=[]
        for session in sessions:
            bag=Path(session['metadata']).parent;meta=yaml.safe_load(Path(session['metadata']).read_text())['rosbag2_bagfile_information']
            start=meta['starting_time']['nanoseconds_since_epoch'];duration=meta['duration']['nanoseconds']/1e9
            offsets=sorted(set([min(duration-12,max(25,duration*f)) for f in [.12,.3,.5,.7,.88]]))
            for offset in offsets:
                begin=start+round((offset-14)*1e9);end=begin+19_000_000_000
                rows=[]
                for path,mid,t,payload in messages(bag,meta,'/gnss/nav',begin-3_000_000_000,end+1_000_000_000):
                    msg=deserialize_message(payload,GnssNav);r=nav_record(msg);r.update(stamp_ns=stamp(msg),record_ns=t)
                    rows.append(r)
                reason=None;minimum=None;displacement=None;gap=None
                if len(rows)<50:reason='insufficient GNSS messages'
                else:
                    xy=enu_positions(rows,origin)[:,:2]
                    distances=[]
                    for box in boxes:
                        low=np.array(box['xy_min']);high=np.array(box['xy_max'])
                        distances.append(np.linalg.norm(np.maximum(np.maximum(low-xy,xy-high),0),axis=1))
                    minimum=float(np.min(distances));displacement=float(np.linalg.norm(xy[-1]-xy[0]))
                    good=[r for r in rows if r['source_time_valid'] and r['position_type']==4 and r['heading_flag_raw']==4 and r['satellites_used']>0]
                    gap=float(np.max(np.diff([r['stamp_ns'] for r in rows]))/1e9)
                    if minimum<=70:reason='within 70 m of held-out component rectangle'
                    elif len(good)<.95*len(rows):reason='GNSS fix or heading quality'
                    elif gap>.45:reason='GNSS source gap'
                    elif displacement<1:reason='stationary demonstration window'
                candidate=dict(session=session['session'],metadata=session['metadata'],offset_s=offset,
                    start_ns=begin,end_ns=end,duration_s=19.,bag_start_ns=start,
                    gnss_count=len(rows),test_rectangle_distance_min_m=minimum,displacement_m=displacement,
                    max_gnss_gap_s=gap,rejection=reason,original_session_has_invalid_marker=(bag.parent/'INVALID').exists())
                day.append(candidate)
                print(json.dumps(candidate,ensure_ascii=False),flush=True)
            # Keep one main recording per date if it offers usable candidates.
            if any(c['rejection'] is None for c in day):break
        results.extend(day);write(ROOT/'evidence/navigation_candidates.json',dict(origin=origin,
            test_components=boxes,exclusion_margin_m=70,dates=dates,candidates=results,
            imagery_or_cloud_read=False,split_manifest_sha256=sha(SPLIT/'split_manifest.json')))
    print('navigation-only discovery completed',flush=True)


if __name__=='__main__':main()
