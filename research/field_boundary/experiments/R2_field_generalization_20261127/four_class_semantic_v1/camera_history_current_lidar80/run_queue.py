"""Run the six paired jobs to completion with live journal links and epoch-level recovery."""
import fcntl
import subprocess
import sys
import time

from live import publish
from study import HERE, SEEDS, digest, read, run_dir, save_json, utc


def main():
    assert (HERE / "输入核验.json").is_file() and read(HERE / "归档核验.json")["reusable_student_runs"] == 0
    for seed in SEEDS:
        for arm in ("A", "B"):
            folder = run_dir(arm, seed)
            folder.mkdir(parents=True, exist_ok=True)
            state = dict(arm=arm, seed=seed, phase="training", utc=utc())
            save_json(HERE / "queue_state.json", state)
            publish()
            with (folder / "train.log").open("a") as log:
                proc = subprocess.Popen([sys.executable, "-u", str(HERE / "fit.py"), arm, str(seed)],
                                        stdout=log, stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    publish()
                    time.sleep(5)
            if proc.returncode:
                state.update(phase="stopped", error=f"{arm} {seed}, exit {proc.returncode}", utc=utc())
                save_json(HERE / "queue_state.json", state)
                publish()
                raise SystemExit(proc.returncode)
            done = read(folder / "complete.json")
            assert done["epochs"] == 80 and done["updates"] == 13360
            print(utc(), arm, seed, "complete", flush=True)
    save_json(HERE / "queue_state.json", dict(phase="all_training_complete", utc=utc()))
    publish()


if __name__ == "__main__":
    with (HERE / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
