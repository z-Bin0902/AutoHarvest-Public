"""Run one comparison using the original 80-epoch trainer, logger and recovery code."""
import argparse
import fcntl
from functools import partial
from unittest.mock import patch

from paths import ARMS, SEEDS, run_dir, signature
from comparison import ComparisonFrames, ComparisonNet
import train_motion

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=ARMS)
    ap.add_argument('seed',type=int,choices=SEEDS)
    args=ap.parse_args()
    folder=run_dir(args.arm,args.seed)
    folder.mkdir(parents=True,exist_ok=True)
    # Bind only data, model, destination and provenance in this one-run process.
    with (folder/'.train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.multiple(train_motion, HistoryFrames=partial(ComparisonFrames,arm=args.arm),
                            TemporalNet=ComparisonNet,run_dir=run_dir,training_signature=partial(signature,arm=args.arm)):
            train_motion.run(args.arm,args.seed)

if __name__=='__main__':
    main()
