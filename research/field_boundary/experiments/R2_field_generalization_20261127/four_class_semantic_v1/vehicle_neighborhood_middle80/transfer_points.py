"""Transfer the verified selected weights and deliverables to the local result viewer."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_bytes())

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()

def files():
    proof=read(ROOT/"交付核验.json")
    assert proof["total_updates"]==41040
    names=dict(proof["files"])
    names["交付核验.json"]=digest(ROOT/"交付核验.json")
    for row in read(ROOT/"评测权重锁定.json")["models"]:
        weight=Path(row["file"]);names[str(weight)]=row["sha256"]
        for file in ("epochs.csv","steps.csv","complete.json","run.json","整网首轮参数核验.json","雷达逐通道梯度.json"):
            path=weight.parent/file
            names[str(path)]=digest(ROOT/path)
        assert names[str(weight.parent/"steps.csv")]==row["steps_sha256"]
        assert names[str(weight.parent/"epochs.csv")]==row["epochs_sha256"]
    return names

def send():
    expected=files()
    with tarfile.open(fileobj=sys.stdout.buffer,mode="w|") as archive:
        for name,check in sorted(expected.items()):
            assert digest(ROOT/name)==check
            archive.add(ROOT/name,arcname=name,recursive=False)

def receive(target):
    target=target.resolve();target.mkdir(exist_ok=True,parents=True)
    remote=Path("/home/router")/ROOT.relative_to("/Volumes/router-home")/"transfer_points.py"
    cmd=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","autohar-jetson","python3 "+shlex.quote(str(remote))+" --send"]
    with tempfile.TemporaryDirectory(dir=target) as temp:
        stage=Path(temp)
        with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode="r|") as archive:
                for item in archive:
                    dest=(stage/item.name).resolve()
                    if not item.isfile() or stage not in dest.parents:raise ValueError(item.name)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with archive.extractfile(item) as src,dest.open("wb") as out:shutil.copyfileobj(src,out)
            if proc.wait():raise RuntimeError("远端结果读取失败")
        proof=read(stage/"交付核验.json")
        lock=read(stage/"评测权重锁定.json")
        expected=dict(proof["files"])
        for row in lock["models"]:
            weight=Path(row["file"])
            expected[str(weight)]=row["sha256"]
            expected[str(weight.parent/"steps.csv")]=row["steps_sha256"]
            expected[str(weight.parent/"epochs.csv")]=row["epochs_sha256"]
        assert all(digest(stage/name)==v for name,v in expected.items())
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                dest=target/p.relative_to(stage);dest.parent.mkdir(parents=True,exist_ok=True);p.replace(dest)
    for row in lock["models"]:
        seed=row["seed"];folder=(target/row["file"]).parent
        public=target/"实时记录"/f"seed_{seed}";public.mkdir(exist_ok=True,parents=True)
        for original,local in (("steps.csv","逐批.csv"),("epochs.csv","逐轮.csv")):
            src=folder/original;dest=public/local
            if not dest.exists() or digest(dest)!=digest(src):
                temp=dest.with_suffix(".part.csv");shutil.copyfile(src,temp);temp.replace(dest)
    print("verified",len(expected),"files",proof["total_updates"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    q=p.add_mutually_exclusive_group(required=True)
    q.add_argument("--send",action="store_true");q.add_argument("--mac",type=Path)
    args=p.parse_args()
    if args.send:send()
    else:receive(args.mac)
