"""Summarize actual measured, locally estimated, and historical input positions."""
import csv
import numpy as np
from paths import HERE,read,save

def main():
    inputs=read(HERE/"几何输入核验.json")["splits"]
    out=[]; summary={}
    columns=("measured","scan_neighbors","local_ground_valid","multi_line_height","roughness_valid","local_filled","history_filled","final_depth")
    for role,group in inputs.items():
        rows=[]
        for r in group["rows"]:
            meta=read(HERE/"几何缓存"/(r["sample_id"]+".json"))
            counts={k:meta[k] for k in columns[:-1]}
            counts["final_depth"]=sum(counts[k] for k in ("measured","local_filled","history_filled"))
            assert counts["final_depth"]<=416*318
            entry=dict(role=role,sample_id=r["sample_id"],motion=meta["motion"],**counts)
            out.append(entry);rows.append(entry)
        stats={}
        for k in columns:
            v=np.asarray([r[k] for r in rows])
            stats[k]=dict(total=int(v.sum()),frames_with_value=int((v>0).sum()),min=int(v.min()),p05=float(np.percentile(v,5)),
                          median=float(np.median(v)),p95=float(np.percentile(v,95)),max=int(v.max()))
            if k!="final_depth":assert v.sum()==group["totals"][k]
        summary[role]=stats
    with (HERE/"逐帧实测与补深度位置.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    save(HERE/"实测与补深度范围.json",summary)
if __name__=="__main__":main()

