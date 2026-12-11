"""Keep a stable shared-volume view of the live native training logs."""
import fcntl
import time
from paths import OUT, read
from progress_view import render

def main():
    with (OUT/'.publish.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            render(snapshot=True)
            if read(OUT/'queue_state.json')['phase'] in ('complete','failed'):
                break
            time.sleep(15)

if __name__=='__main__':
    main()
