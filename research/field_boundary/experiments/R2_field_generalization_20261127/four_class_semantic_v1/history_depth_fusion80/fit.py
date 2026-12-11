"""Run a single paired, resumable 80-epoch training."""
import argparse
import fcntl
from unittest.mock import patch
from history_spec import SEEDS,contract,folder,signature
from history_model import HistoryFrames,HistoryNet
import train_semantic

if __name__=='__main__':
    options=argparse.ArgumentParser()
    options.add_argument('seed',type=int,choices=SEEDS)
    seed=options.parse_args().seed
    path=folder('history',seed)
    path.mkdir(parents=True,exist_ok=True)
    with (path/'.train.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.multiple(train_semantic,contract=contract,code_signature=signature,Frames=HistoryFrames,FourClassNet=HistoryNet):
            train_semantic.run('history',seed,path)
