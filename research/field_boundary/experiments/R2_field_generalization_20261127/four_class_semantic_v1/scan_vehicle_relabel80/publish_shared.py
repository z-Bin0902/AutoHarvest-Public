"""Publish native read-consistent snapshots with stable inodes for the macOS SMB viewer."""
import fcntl
import os
import time
from pathlib import Path
from paths import HERE, NAMES, SEEDS, read

def overwrite(path, data):
    # Local file viewers on the SMB mount cache by inode. Keep the public inode stable.
    with path.open("r+b" if path.exists() else "w+b") as stream:
        stream.write(data);stream.truncate();stream.flush();os.fsync(stream.fileno())

def main():
    public=HERE/"实时记录";public.mkdir(exist_ok=True);seen={}
    with (public/".publish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            page=(HERE/"训练实况.html").read_text()
            assert page.startswith("<!doctype html")
            for a in NAMES:
                for seed in SEEDS:
                    folder=HERE/"runs"/a/f"seed_{seed}"
                    for name,which in (("steps","逐批"),("epochs","逐轮")):
                        source=folder/(name+".csv");short=f"{a}_{seed}_{which}.csv"
                        page=page.replace(str(source.relative_to(HERE)),short)
                        if not source.exists():continue
                        stat=source.stat();signature=(stat.st_size,stat.st_mtime_ns)
                        if seen.get(source)==signature:continue
                        with source.open("rb") as fp:data=fp.read()
                        data=data[:data.rfind(b"\n")+1]
                        overwrite(public/short,data);seen[source]=signature
            overwrite(public/"训练实况.html",page.encode())
            state=read(HERE/"queue_state.json")
            if state["phase"] in ("complete","stopped"):break
            time.sleep(8)
if __name__=="__main__":main()

