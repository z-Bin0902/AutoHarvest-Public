"""Watch local journal snapshots for group completion, queue failure or stalled synchronization."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

p = Path(sys.argv[1])
last, changed = None, time.monotonic()
last_shown = ()
while True:
    state = json.loads((p/"queue_state.json").read_text())
    if state["phase"] != "training":
        print(state, flush=True)
        break
    counts = {}
    for path in sorted(p.glob("runs/*/seed_*/epochs.csv")):
        with path.open() as f:
            epochs = list(csv.DictReader(f))
        counts[(path.parent.parent.name, path.parent.name)] = len(epochs)
    key = tuple(counts.items())
    if key != last:
        changed = time.monotonic()
        last = key
    milestone = tuple((k,n//40) for k,n in counts.items())
    if milestone != last_shown:
        print(datetime.now(timezone.utc).isoformat(), counts, flush=True)
        last_shown = milestone
    if time.monotonic() - changed > 220:
        raise RuntimeError(f"No completed epoch in local journals for 220 seconds: {state} {counts}")
    time.sleep(30)
