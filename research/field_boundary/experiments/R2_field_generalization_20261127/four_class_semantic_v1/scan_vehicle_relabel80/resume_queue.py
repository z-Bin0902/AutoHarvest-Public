"""Replace only this experiment's supervisor while the original front-fusion worker continues."""
import os
from pathlib import Path
import signal
import sys
import time
from paths import HERE,read

def command(pid):
    return [os.fsdecode(x) for x in (Path("/proc")/str(pid)/"cmdline").read_bytes().split(b"\x00") if x]
def main():
    assert (HERE/"参数配平核验.json").is_file()
    assert not (HERE/"runs/M/seed_2411/run.json").exists()
    candidates=[]
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():continue
        try:
            cmd=command(proc.name)
            if len(cmd)<4 or Path(cmd[-3]).name!="fit.py" or cmd[-2:]!=["F","2411"]:continue
            if (proc/"cwd").resolve()!=HERE:continue
            parent=int(next(s.split()[1] for s in (proc/"status").read_text().splitlines() if s.startswith("PPid:")))
            parentcmd=command(parent)
            if Path(parentcmd[-1]).name=="run_all.py" and (Path("/proc")/str(parent)/"cwd").resolve()==HERE:
                candidates.append((int(proc.name),parent))
        except (FileNotFoundError,PermissionError,ProcessLookupError,IndexError):
            continue
    assert len(candidates)==1,candidates
    worker,supervisor=candidates[0]
    steps=HERE/"runs/F/seed_2411/steps.csv"; old=steps.stat().st_size
    print("Preserving active worker",worker,"replacing supervisor",supervisor,flush=True)
    os.kill(supervisor,signal.SIGTERM)
    for _ in range(30):
        time.sleep(.4)
        if steps.stat().st_size>old:break
    assert Path("/proc",str(worker)).exists() and steps.stat().st_size>old
    print("Same GPU worker advanced its journal",worker,flush=True)
    os.execv(sys.executable,[sys.executable,"-u",str(HERE/"run_all.py")])
if __name__=="__main__":main()

