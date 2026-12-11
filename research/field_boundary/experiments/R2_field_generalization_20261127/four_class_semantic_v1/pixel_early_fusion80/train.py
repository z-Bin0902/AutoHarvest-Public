"""Run the established four-class RGB trainer with pixel-fusion inputs."""
import argparse
import fcntl
from unittest.mock import patch

from pixel_spec import ARMS, SEEDS, contract, folder, signature
from pixel_model import PixelFrames, PixelNet
import train_semantic

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('method',choices=ARMS)
    parser.add_argument('seed',type=int,choices=SEEDS)
    args = parser.parse_args()
    path = folder(args.method,args.seed)
    path.mkdir(parents=True,exist_ok=True)
    with (path/'.train.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.multiple(train_semantic,contract=contract,code_signature=signature,
                            Frames=PixelFrames,FourClassNet=PixelNet):
            train_semantic.run(args.method,args.seed,path)

if __name__=='__main__':
    main()
