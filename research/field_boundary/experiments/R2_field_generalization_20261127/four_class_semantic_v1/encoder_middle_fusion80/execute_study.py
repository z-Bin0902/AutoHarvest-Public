"""Run the fixed suite, then score the locked models and verify all publication artifacts."""
import fcntl
import subprocess
import sys
from config import HERE, SEEDS, digest, read, run_dir, save_json, utc

def run():
    checks = read(HERE / "输入核验.json")
    assert all(k in checks["initial"][str(s)] for s in SEEDS for k in ("shared","gate"))
    assert (HERE/"input_proof.json").is_file()
    stages = [("run_queue.py","queue.log"),("score_new.py","score.log"),("report_new.py","report.log"),("finalize_docs.py","documents.log")]
    for name, logfile in stages:
        save_json(HERE/"pipeline_state.json",dict(stage=name,utc=utc()))
        with (HERE/logfile).open("a") as stream:
            proc = subprocess.run([sys.executable,"-u",str(HERE/name)], cwd=HERE, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            save_json(HERE/"pipeline_state.json",dict(stage=name,error=proc.returncode,utc=utc()))
            raise SystemExit(proc.returncode)
    assert (HERE/"delivery_complete.json").is_file() and (HERE/"docs_complete.json").is_file()
    save_json(HERE/"pipeline_state.json",dict(stage="complete",utc=utc(),delivery_sha256=digest(HERE/"delivery_complete.json")))

if __name__=="__main__":
    with (HERE/".pipeline.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
