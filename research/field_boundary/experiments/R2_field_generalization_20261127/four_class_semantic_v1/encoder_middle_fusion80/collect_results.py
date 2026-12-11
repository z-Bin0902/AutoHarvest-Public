"""Copy the verified publication bundle and its journal links onto the viewing Mac."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

target, host, native = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
while True:
    state = json.loads((target / "queue_state.json").read_text())["phase"]
    if state == "stopped":
        raise RuntimeError("training stopped")
    if state == "all_training_complete":
        break
    time.sleep(30)
marker = "delivery_complete.json"
for attempt in range(90):
    reply = subprocess.run(["ssh","-o","BatchMode=yes",host,"test -s " + shlex.quote(native+"/docs_complete.json") + " && cat " + shlex.quote(native+"/"+marker)], capture_output=True)
    if reply.returncode == 0:
        report = json.loads(reply.stdout)
        break
    time.sleep(10)
else:
    raise RuntimeError("report has not yet been certified")
names = set(report["files"]) | set(report["publication"]["report_links"])
names.update(["实验说明.md","docs_complete.json",marker,"评分完成.json","输入核验.json","input_proof.json","分区混淆矩阵.json"])
names.update(f"runs/{arm}/seed_{seed}/{log}.csv" for arm in "FM" for seed in (2411,7351,9817) for log in ("steps","epochs"))
assert all(name and not Path(name).is_absolute() and ".." not in Path(name).parts for name in names)
subprocess.run(["rsync","-rt","--checksum","--files-from=-",host+":"+native+"/",str(target)+"/"],
               input="\n".join(sorted(names))+"\n",text=True,check=True)
for name, expected in report["files"].items():
    assert hashlib.sha256((target/name).read_bytes()).hexdigest() == expected, name
print("Verified publication bundle and locally mirrored journals.", flush=True)
