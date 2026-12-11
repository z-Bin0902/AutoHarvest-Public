from discover_batches import *

def main():
    source=next(x for x in read(ROOT/'evidence/data_inventory.json')['recordings'] if x['session'].startswith('20261005'))
    bag=Path(source['metadata']).parent;meta=yaml.safe_load(Path(source['metadata']).read_text())['rosbag2_bagfile_information']
    audit=read(ROOT/'evidence/navigation_candidates.json');origin=audit['origin'];out=[]
    for offset in [3280,3290,3300,3310,3320,3330]:
        base=meta['starting_time']['nanoseconds_since_epoch'];start=base+round((offset-14)*1e9);end=start+19_000_000_000;rows=[]
        for path,mid,t,payload in messages(bag,meta,'/gnss/nav',start-3_000_000_000,end+1_000_000_000):
            m=deserialize_message(payload,GnssNav);r=nav_record(m);r['stamp_ns']=stamp(m);rows.append(r)
        xy=enu_positions(rows,origin)[:,:2]
        minimum=min(float(np.linalg.norm(np.maximum(np.maximum(np.array(b['xy_min'])-xy,xy-np.array(b['xy_max'])),0),axis=1).min()) for b in audit['test_components'])
        good=all(r['source_time_valid'] and r['position_type']==4 and r['heading_flag_raw']==4 for r in rows)
        gap=float(np.max(np.diff([r['stamp_ns'] for r in rows]))/1e9)
        c=dict(session=source['session'],metadata=source['metadata'],offset_s=offset,start_ns=start,end_ns=end,
            duration_s=19.,bag_start_ns=base,gnss_count=len(rows),test_rectangle_distance_min_m=minimum,
            displacement_m=float(np.linalg.norm(xy[-1]-xy[0])),max_gnss_gap_s=gap,
            rejection=None if good and gap<=.45 and minimum>70 else 'quality or exclusion',
            original_session_has_invalid_marker=False)
        out.append(c);print(json.dumps(c),flush=True)
    write(ROOT/'evidence/day5_candidate_windows.json',out)

if __name__=='__main__':main()
