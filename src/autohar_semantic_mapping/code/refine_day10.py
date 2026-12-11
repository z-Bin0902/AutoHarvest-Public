"""Find a four-topic Oct 10 window using headers and GNSS only."""
from discover_batches import *
from bag_index import TOPICS

def main():
    audit=read(ROOT/'evidence/navigation_candidates.json');origin=audit['origin'];boxes=audit['test_components']
    session=next(r for r in read(ROOT/'evidence/data_inventory.json')['recordings']
                 if r['session']=='20261010T052701Z_field_all_unlimited')
    bag=Path(session['metadata']).parent;meta=yaml.safe_load(Path(session['metadata']).read_text())['rosbag2_bagfile_information']
    start=meta['starting_time']['nanoseconds_since_epoch'];duration=meta['duration']['nanoseconds']/1e9;results=[]
    for fraction in [.12,.3,.5,.7,.88]:
        offset=duration*fraction;begin=start+round((offset-14)*1e9);end=begin+19_000_000_000
        counts={k:0 for k in TOPICS}
        for fm in meta['files']:
            lo=fm['starting_time']['nanoseconds_since_epoch'];hi=lo+fm['duration']['nanoseconds']
            if hi<begin or lo>end:continue
            con=connect(bag/fm['path']);topics={name:tid for tid,name in con.execute('SELECT id,name FROM topics')}
            for kind,topic in TOPICS.items():
                if topic in topics:
                    counts[kind]+=con.execute('SELECT count(*) FROM messages WHERE topic_id=? AND timestamp>=? AND timestamp<=?',(topics[topic],begin,end)).fetchone()[0]
            con.close()
        rows=[]
        for path,mid,t,payload in messages(bag,meta,'/gnss/nav',begin-3_000_000_000,end+1_000_000_000):
            msg=deserialize_message(payload,GnssNav);r=nav_record(msg);r.update(stamp_ns=stamp(msg),record_ns=t);rows.append(r)
        reason=None;minimum=None;displacement=None;gap=None
        if counts['image']<150 or counts['cloud']<150 or len(rows)<50:reason='insufficient camera, cloud or GNSS coverage'
        else:
            xy=enu_positions(rows,origin)[:,:2]
            distances=[np.linalg.norm(np.maximum(np.maximum(np.array(b['xy_min'])-xy,xy-np.array(b['xy_max'])),0),axis=1) for b in boxes]
            minimum=float(np.min(distances));displacement=float(np.linalg.norm(xy[-1]-xy[0]));gap=float(np.max(np.diff([r['stamp_ns'] for r in rows]))/1e9)
            good=[r for r in rows if r['source_time_valid'] and r['position_type']==4 and r['heading_flag_raw']==4 and r['satellites_used']>0]
            if minimum<=70:reason='within 70 m of held-out component rectangle'
            elif len(good)<.95*len(rows):reason='GNSS fix or heading quality'
            elif gap>.45:reason='GNSS source gap'
            elif displacement<1:reason='stationary demonstration window'
        c=dict(session=session['session'],metadata=session['metadata'],offset_s=offset,start_ns=begin,end_ns=end,duration_s=19.,bag_start_ns=start,
               topic_counts=counts,gnss_count=len(rows),test_rectangle_distance_min_m=minimum,displacement_m=displacement,max_gnss_gap_s=gap,rejection=reason,
               original_session_has_invalid_marker=(bag.parent/'INVALID').exists())
        results.append(c);write(ROOT/'evidence/day10_candidate_windows.json',results);print(json.dumps(c),flush=True)
    valid=[c for c in results if c['rejection'] is None];assert valid
    write(ROOT/'evidence/candidate_overrides.json',{'20261010':max(valid,key=lambda c:c['displacement_m'])})

if __name__=='__main__':main()
