from discover_batches import *

def main():
    source=next(x for x in read(ROOT/'evidence/data_inventory.json')['recordings'] if x['session'].startswith('20261005'))
    bag=Path(source['metadata']).parent;meta=yaml.safe_load(Path(source['metadata']).read_text())['rosbag2_bagfile_information']
    root=read(ROOT/'evidence/navigation_candidates.json');origin=root['origin'];rows=[]
    for fm in meta['files']:
        con=connect(bag/fm['path']);tid=con.execute("SELECT id FROM topics WHERE name='/gnss/nav'").fetchone()[0]
        row=con.execute('SELECT id,timestamp,data FROM messages WHERE topic_id=? ORDER BY id LIMIT 1',(tid,)).fetchone();con.close()
        if not row:continue
        msg=deserialize_message(row[2],GnssNav);r=nav_record(msg);r.update(record_ns=row[1],file=fm['path']);rows.append(r)
    xy=enu_positions(rows,origin)[:,:2];start=meta['starting_time']['nanoseconds_since_epoch']
    data=[dict(offset_s=(r['record_ns']-start)/1e9,xy=p.tolist(),file=r['file']) for r,p in zip(rows,xy)]
    write(ROOT/'evidence/day5_coarse_gnss.json',dict(origin=origin,rows=data,images_or_clouds_read=False))
    for a,b in zip(data,data[1:]):
        distance=float(np.linalg.norm(np.array(b['xy'])-a['xy']))
        if distance>5:print(json.dumps(dict(start_s=a['offset_s'],end_s=b['offset_s'],distance_m=distance,xy0=a['xy'],xy1=b['xy'])),flush=True)

if __name__=='__main__':main()
