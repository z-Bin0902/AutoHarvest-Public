"""Launch the passive harvest recorder with the autonomous process lifetime."""
import os
from pathlib import Path
import sys

def main():
    args=sys.argv[1:]
    if '--ros-args' in args:args=args[:args.index('--ros-args')]
    ws=Path(os.environ.get('AUTOHAR_WS','/home/router/Data/ws_AutoHar_v2.0'))
    if '--field-capture' in args:
        from .field_capture import main as field_capture
        args.remove('--field-capture')
        return field_capture(args,ws)
    script=ws/'scripts/record_walk.py'
    os.execv(sys.executable,[sys.executable,str(script),*args])
