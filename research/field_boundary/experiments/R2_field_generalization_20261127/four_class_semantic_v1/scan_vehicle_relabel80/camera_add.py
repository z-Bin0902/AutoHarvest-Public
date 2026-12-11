"""Read the 28 supplemental camera exposures and select their predecessors by arrival time."""
from pathlib import Path
import sys
import numpy as np
from paths import HERE, DS, CLEAN, H, W, SEEDS, digest, frame, jobs, pixel_sha, read, save
sys.path.insert(0,str(DS/"encoder_middle_fusion80"))
import config
from study import canvas,select_previous
from prepare_camera import archive_image,camera_message,candidates
from prepare_posterior import checked_teacher
from paired_model import teacher_logits

def main():
    extra=jobs()["train"][-28:]
    current_pixels=[];earlier_pixels=[];available=[];proof=[]
    for row in extra:
        directory=frame(row); meta=read(directory/"record.json")
        ref=meta["source"]["camera"]; db=Path(ref["db"])
        current,rgb=camera_message(db,ref["id"])
        assert all(current[k]==v for k,v in ref.items())
        assert current["stamp_ns"]==row["camera_stamp_ns"] and db.parent.parent.name==row["session"]
        np.testing.assert_array_equal(rgb,archive_image(directory/"image.png"))
        previous=select_previous(current,candidates(db.parent,current)); earlier=np.zeros((H,W,3),np.uint8)
        if previous is not None:
            previous_ref,raw=camera_message(Path(previous["db"]),previous["id"])
            assert all(previous_ref[k]==v for k,v in previous.items())
            assert previous_ref["frame_id"]==current["frame_id"] and previous_ref["stamp_ns"]<current["stamp_ns"]
            assert previous_ref["receipt_ns"]<=current["receipt_ns"]
            previous=previous_ref
            earlier=canvas(raw)
        current_pixels.append(canvas(rgb));earlier_pixels.append(earlier);available.append(previous is not None)
        proof.append(dict(sample_id=row["sample_id"],session=row["session"],current=current,previous=previous))
    assets=dict(rgb=np.stack(current_pixels),has_history=np.array(available))
    teachers={}
    for seed in SEEDS:
        model,weight=checked_teacher(seed); result=[]
        for img,valid in zip(earlier_pixels,available):
            value=teacher_logits(model,img[None]).cpu().numpy()[0] if valid else np.zeros((4,80,104),np.float16)
            assert value.dtype==np.float16 and np.isfinite(value).all()
            result.append(value)
        assets[f"history_logits_{seed}"]=np.stack(result);teachers[str(seed)]=weight
        del model
    # The reprocessed S21 must match all the original camera tensors bit for bit.
    with np.load(CLEAN/"S21_inputs.npz") as f:
        for name,value in assets.items():np.testing.assert_array_equal(value[:1],f[name])
    p=HERE/"extra_camera.npz";tmp=p.with_suffix(".tmp.npz");np.savez_compressed(tmp,**assets);tmp.replace(p)
    save(HERE/"补样相机核验.json",dict(frames=proof,teachers=teachers,archive_sha256=digest(p),
         tensors={k:pixel_sha(v) for k,v in assets.items()}))
    print("补样相机缓存已核验",len(extra),sum(available),flush=True)
if __name__=="__main__":main()

