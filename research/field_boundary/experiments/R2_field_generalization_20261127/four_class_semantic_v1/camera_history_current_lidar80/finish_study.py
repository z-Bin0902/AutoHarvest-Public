"""After the optimizer queue finishes, lock and score all six models, then render the report."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

p = Path(__file__).resolve().parent
with (p / ".delivery.lock").open("a") as guard:
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        state = json.loads((p / "queue_state.json").read_text())
        if state["phase"] == "stopped":
            raise RuntimeError(state)
        if state["phase"] == "all_training_complete":
            break
        time.sleep(15)
    for script in ("score.py","deliver.py"):
        with (p / (Path(script).stem + ".log")).open("a") as stream:
            subprocess.run([sys.executable, "-u", str(p/script)], cwd=p, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
