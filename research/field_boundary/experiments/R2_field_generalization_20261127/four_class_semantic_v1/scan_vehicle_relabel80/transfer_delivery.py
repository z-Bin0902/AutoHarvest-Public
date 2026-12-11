"""Copy the selected weights and final report directly from Jetson and verify their hashes on macOS."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from paths import HERE, digest, read

def members():
    proof=read(HERE/"交付核验.json")
    assert proof["total_updates"]==82080
    paths=set(proof["results"])
    paths.update(["交付核验.json","参数配平核验.json","返标核验.json","返标复核.html","补样相机核验.json","几何输入核验.json",
                  "三维点云逐帧清单.jsonl","训练输入核验.json","实测与补深度范围.json","训练实况.html"])
    paths.update(str(p.relative_to(HERE)) for p in (HERE/"返标叠图").glob("*.jpg") if not p.name.startswith("."))
    for e in read(HERE/"评测权重锁定.json")["models"]:
        weight=Path(e["file"])
        assert digest(HERE/weight)==e["sha256"]
        paths.add(str(weight))
        paths.update(str(weight.parent/n) for n in ("complete.json","run.json","雷达逐通道梯度.json","整网首轮参数核验.json","steps.csv","epochs.csv"))
    return sorted(paths)

def pack():
    with tarfile.open(fileobj=sys.stdout.buffer,mode="w|") as bundle:
        for name in members():bundle.add(HERE/name,arcname=name,recursive=False)

def receive(root):
    root=root.resolve();dest=root/"报告与权重"
    remote=Path("/home/router")/HERE.relative_to("/Volumes/router-home")/Path(__file__).name
    command=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","autohar-jetson","python3 "+shlex.quote(str(remote))+" --pack"]
    with tempfile.TemporaryDirectory(dir=root,prefix=".deliver-") as tmp:
        stage=Path(tmp)/"bundle";stage.mkdir()
        with subprocess.Popen(command,stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode="r|") as bundle:
                for entry in bundle:
                    path=stage/entry.name
                    if not entry.isfile() or not path.resolve().is_relative_to(stage):
                        raise ValueError(entry.name)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with bundle.extractfile(entry) as fr,path.open("wb") as fw:shutil.copyfileobj(fr,fw)
            if proc.wait():raise RuntimeError("Jetson result transfer failed")
        checks=read(stage/"交付核验.json")
        for name,sha in checks["results"].items():assert digest(stage/name)==sha,name
        for row in read(stage/"评测权重锁定.json")["models"]:
            w=stage/row["file"]
            assert digest(w)==row["sha256"]
            for file,key in (("steps.csv","steps_sha256"),("epochs.csv","epochs_sha256")):
                assert digest(w.parent/file)==row[key]
        (stage/"三维点云").symlink_to(HERE/"三维点云",target_is_directory=True)
        view=stage/"实时记录";view.mkdir()
        (view/"训练实况.html").write_text((stage/"训练实况.html").read_text().replace('href="runs/','href="../runs/'))
        if dest.exists():
            for name,sha in checks["results"].items():assert digest(dest/name)==sha,name
        else:stage.rename(dest)
        print("Mac verified",len(checks["results"]),"results, six selected weights",dest)
if __name__=="__main__":
    p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--pack",action="store_true");m.add_argument("--mac",type=Path);args=p.parse_args()
    if args.pack:pack()
    else:receive(args.mac)

