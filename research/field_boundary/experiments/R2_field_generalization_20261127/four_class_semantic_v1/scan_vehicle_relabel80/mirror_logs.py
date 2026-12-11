"""Stream native step/epoch journals and their dashboard to a local macOS file viewer."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
def send():
    sent={}
    while True:
        page=HERE/"训练实况.html"
        state=json.loads((HERE/"queue_state.json").read_bytes())
        changes=[]
        for a in ("F","M"):
            for seed in (2411,7351,9817):
                for fname in ("steps.csv","epochs.csv"):
                    rel=Path("runs")/a/f"seed_{seed}"/fname;p=HERE/rel
                    if not p.is_file():continue
                    contents=p.read_bytes();contents=contents[:contents.rfind(b"\n")+1]
                    if not contents:continue
                    prev,tail=sent.get(str(rel),(0,b""))
                    if len(contents)<prev or contents[max(0,prev-len(tail)):prev]!=tail:prev=0
                    if len(contents)==prev:continue
                    data=contents[prev:]; changes.append(dict(file=str(rel),offset=prev,size=len(contents),
                        sha256=hashlib.sha256(data).hexdigest(),data=base64.b64encode(data).decode()))
                    sent[str(rel)]=(len(contents),contents[-128:])
        raw=page.read_bytes();assert raw.startswith(b"<!doctype html")
        print(json.dumps(dict(phase=state["phase"],page=base64.b64encode(raw).decode(),changes=changes)),flush=True)
        if state["phase"] in ("complete","stopped"):break
        time.sleep(12)

def receive(root):
    root=root.resolve();root.mkdir(parents=True,exist_ok=True)
    remote=Path("/home/router")/HERE.relative_to("/Volumes/router-home")/Path(__file__).name
    cmd=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","-o","ServerAliveInterval=30","autohar-jetson",
         "python3 -u "+shlex.quote(str(remote))+" --send"]
    while True:
        last=None
        with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
            for line in proc.stdout:
                msg=json.loads(line);last=msg["phase"]
                for x in msg["changes"]:
                    p=(root/x["file"]).resolve()
                    assert p.is_relative_to(root) if hasattr(p,"is_relative_to") else str(p).startswith(str(root)+os.sep)
                    assert p.name in ("steps.csv","epochs.csv")
                    p.parent.mkdir(parents=True,exist_ok=True)
                    raw=base64.b64decode(x["data"],validate=True)
                    assert hashlib.sha256(raw).hexdigest()==x["sha256"] and b"\x00" not in raw
                    if x["offset"]==0:
                        tmp=p.with_suffix(".tmp");tmp.write_bytes(raw);tmp.replace(p)
                    else:
                        assert p.stat().st_size==x["offset"]
                        with p.open("ab") as f:f.write(raw)
                    assert p.stat().st_size==x["size"]
                raw=base64.b64decode(msg["page"],validate=True)
                assert raw.startswith(b"<!doctype html") and b"\x00" not in raw
                dest=root/"训练实况.html";tmp=dest.with_suffix(".tmp");tmp.write_bytes(raw);tmp.replace(dest)
            code=proc.wait()
        if code==0 and last in ("stopped","complete"):return
        time.sleep(8)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--send",action="store_true");mode.add_argument("--mac",type=Path)
    args=parser.parse_args()
    if args.send:send()
    else:receive(args.mac)

