"""Locate road-related prediction changes inside annotated regions or close to label edges."""
from collections import defaultdict
import cv2
import numpy as np

from probe import HERE, read, role_inputs, save


def measure(t,c,j):
    return np.array([len(t),int((c==1).sum()),int((j==1).sum()),
                     int(((c==1)&(j!=1)).sum()),int(((c!=1)&(j==1)).sum())],np.int64)


def main():
    rows,masks=role_inputs("validation")
    results=defaultdict(lambda:np.zeros(5,np.int64))
    kernel=np.ones((7,7),np.uint8)
    for i,r in enumerate(rows):
        sid=r["sample_id"]
        with np.load(HERE/"preds"/(sid+".npz")) as saved:
            flat=saved["flat"]
            target,c,j=saved["target"],saved["camera"],saved["joint"]
        np.testing.assert_array_equal(target,masks[i].ravel()[flat])
        mask=masks[i]
        for cls,opposite in [(1,3),(3,1)]:
            interior=cv2.erode((mask==cls).astype(np.uint8),kernel,
                               borderType=cv2.BORDER_CONSTANT,borderValue=0).ravel()[flat]>0
            adjacent=cv2.dilate((mask==opposite).astype(np.uint8),kernel).ravel()[flat]>0
            for name,k in [("class_interior",interior),("near_opposite",adjacent),
                           ("other_or_unlabelled_edge",~interior&~adjacent)]:
                eligible=(target==cls)&k
                obs=measure(target[eligible],c[eligible],j[eligible])
                for session in ["all",r["session"]]:
                    results[session,cls,name]+=obs
    scores=read(HERE/"scores.json")["runs"]["2411"]
    out={}
    for (session,cls,k),v in results.items():
        out.setdefault(session,{}).setdefault(str(cls),{})[k]=v.tolist()
    for session,groups in out.items():
        key="all" if session=="all" else "session/"+session
        for cid,group in groups.items():
            cls=int(cid)
            total=np.asarray(list(group.values())).sum(0)
            assert total[0]==scores["camera"][key]["support"][cls]
            assert total[1]==scores["camera"][key]["confusion"][cls][1]
            assert total[2]==scores["joint"][key]["confusion"][cls][1]
    save(HERE/"boundary_review.json",dict(seed=2411,frames=len(rows),
         columns=["真值像素","相机判道路","联合判道路","相机判道路而联合改为其他","相机判其他而联合改为道路"],
         rule="416×320人工标注。真道路和真不可通行区分别统计。7×7工作像素邻域全为本类记为内部；存在对方类记为相邻；余下为其他类别、未标注或画幅边界。仅实际支持且有效的中心像素计分。",
         by_session=out))


if __name__=="__main__":
    main()
