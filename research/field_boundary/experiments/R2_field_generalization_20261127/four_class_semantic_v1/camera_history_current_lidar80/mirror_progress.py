"""Mirror only the dashboard and its CSV journals from the native filesystem to the viewer's computer."""
import json
from pathlib import Path
import subprocess
import sys
import time

def main(destination, source):
    destination.mkdir(parents=True, exist_ok=True)
    args = ["rsync", "-rt", "--omit-dir-times", "--include=/训练实况.html", "--include=/queue_state.json",
            "--include=/runs/", "--include=/runs/*/", "--include=/runs/*/seed_*/",
            "--include=/runs/*/seed_*/steps.csv", "--include=/runs/*/seed_*/epochs.csv",
            "--exclude=*", source.rstrip("/")+"/", str(destination)+"/"]
    failures = 0
    while True:
        result = subprocess.run(args, timeout=90)
        if result.returncode:
            failures += 1
            if failures > 4:
                raise SystemExit(result.returncode)
        else:
            failures = 0
            state = destination/"queue_state.json"
            if state.exists() and json.loads(state.read_text())["phase"] in ("stopped","all_training_complete"):
                subprocess.run(args, check=True, timeout=90)
                return
        time.sleep(12)

if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
