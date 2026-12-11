"""Mirror native complete CSV rows to macOS without relying on SMB file caching."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
SEEDS=(2411,7351,9817)
FINISHED=("已完成","等待恢复")

def send():
    sent={}
    while True:
        state=json.loads((ROOT/"queue_state.json").read_bytes())
        changes=[];live={}
        for seed in SEEDS:
            directory=ROOT/"runs"/f"seed_{seed}"
            if (directory/"live.json").exists():live[str(seed)]=json.loads((directory/"live.json").read_bytes())
            for name,target in (("steps.csv","逐批.csv"),("epochs.csv","逐轮.csv")):
                source=directory/name
                if not source.exists():continue
                payload=source.read_bytes()
                payload=payload[:payload.rfind(b"\n")+1]
                assert b"\0" not in payload
                relative=f"seed_{seed}/{target}"
                size,tail=sent.get(relative,(0,b""))
                if len(payload)<size or payload[max(0,size-len(tail)):size]!=tail:size=0
                if len(payload)==size:continue
                delta=payload[size:]
                changes.append(dict(file=relative,offset=size,size=len(payload),data=base64.b64encode(delta).decode(),
                        sha256=hashlib.sha256(delta).hexdigest()))
                sent[relative]=len(payload),payload[-128:]
        page=(ROOT/"实时记录/训练实况.html").read_bytes()
        print(json.dumps(dict(state=state,live=live,page=base64.b64encode(page).decode(),changes=changes)),flush=True)
        if state["phase"] in FINISHED:return
        time.sleep(12)

def receive(directory):
    directory=directory.resolve()
    directory.mkdir(exist_ok=True,parents=True)
    permitted={f"seed_{s}/{n}.csv" for s in SEEDS for n in ("逐批","逐轮")}
    remote=Path("/home/router")/ROOT.relative_to("/Volumes/router-home")/"mirror_view.py"
    cmd=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","-o","ServerAliveInterval=25","autohar-jetson",
         "python3 -u "+shlex.quote(str(remote))+" --send"]
    while True:
        last=None
        with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
            for line in proc.stdout:
                msg=json.loads(line);last=msg["state"]["phase"]
                for change in msg["changes"]:
                    assert change["file"] in permitted
                    p=directory/change["file"];p.parent.mkdir(exist_ok=True)
                    data=base64.b64decode(change["data"],validate=True)
                    assert hashlib.sha256(data).hexdigest()==change["sha256"] and b"\0" not in data
                    with p.open("r+b" if p.exists() else "wb") as target:
                        target.seek(change["offset"]);target.truncate();target.write(data)
                    assert p.stat().st_size==change["size"]
                raw=base64.b64decode(msg["page"],validate=True)
                assert raw.startswith(b"<!doctype html") and b"\0" not in raw
                p=directory/"训练实况.html";tmp=directory/"page.tmp";tmp.write_bytes(raw);tmp.replace(p)
                p=directory/"状态.json";tmp=directory/"state.tmp"
                tmp.write_text(json.dumps(dict(state=msg["state"],live=msg["live"]),ensure_ascii=False));tmp.replace(p)
            code=proc.wait()
        if code==0 and last in FINISHED:return
        time.sleep(6)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--send",action="store_true")
    mode.add_argument("--mac",type=Path)
    args=parser.parse_args()
    if args.send:send()
    else:receive(args.mac)
