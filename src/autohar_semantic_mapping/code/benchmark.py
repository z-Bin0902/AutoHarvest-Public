from bindings import *
import argparse
import subprocess
import datetime
from resource_guard import check

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prefix',default=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    args=parser.parse_args();check()
    trials=[]
    for mode,duration in [('old',30),('new_seg',30),('new_map',60)]:
        name=args.prefix+'_'+mode
        write(ROOT/'results/benchmark_progress.json',dict(status='RUNNING',current=name,completed=trials))
        subprocess.run(['bash',str(ROOT/'code/run_trial.sh'),'--name',name,'--mode',mode,'--duration',str(duration)],check=True)
        trials.append(name)
    write(ROOT/'results/benchmark_progress.json',dict(status='COMPLETE',completed=trials))
    write(ROOT/'results/latest_trials.json',dict(prefix=args.prefix,trials=trials))

if __name__=='__main__':main()
