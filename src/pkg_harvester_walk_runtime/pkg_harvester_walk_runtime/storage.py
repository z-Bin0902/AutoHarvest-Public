"""Persistent AutoHarvest outputs belong to the operator's recording2 disk."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess

DISK_UUID = 'c57450b5-c89c-497b-ab78-89224be24842'
CAPTURE_ROOT = Path('/media/router/recording2/Lidar_Camera_Data')
DEFAULT_ROOT = CAPTURE_ROOT/'AutoHarvest'


def require_external(path, minimum_free_gib=5):
    """Validate before mkdir: an absent mount must never fill the system disk."""
    path = Path(path).expanduser().resolve()
    ancestor = path
    while not ancestor.exists():
        ancestor = ancestor.parent
    uuid = subprocess.check_output(['findmnt','-n','-o','UUID','-T',str(ancestor)],
                                   text=True, timeout=3).strip()
    if uuid != DISK_UUID or ancestor.stat().st_dev == Path('/').stat().st_dev:
        raise RuntimeError('AutoHarvest output must be on recording2 ('+DISK_UUID+'): '+str(path))
    if shutil.disk_usage(ancestor).free < minimum_free_gib*2**30:
        raise RuntimeError('recording2 has less than '+str(minimum_free_gib)+' GiB free: '+str(path))
    return path


def output_path(value='auto', kind='', directory=True):
    root = Path(os.environ.get('AUTOHAR_DATA_ROOT',str(DEFAULT_ROOT)))
    path = require_external(root/kind if str(value)=='auto' else value)
    (path if directory else path.parent).mkdir(parents=True,exist_ok=True)
    return path


def configure_environment():
    """Call before ROS init/child launch; persistent caches/logs follow the disk."""
    settings = {'AUTOHAR_DATA_ROOT':'', 'ROS_LOG_DIR':'ros_logs',
                'AUTOHAR_NATIVE_CACHE':'cache/planning', 'CUDA_CACHE_PATH':'cache/cuda',
                'XDG_CACHE_HOME':'cache', 'TMPDIR':'tmp'}
    for key, subdir in settings.items():
        os.environ[key] = str(output_path(os.environ.get(key,'auto'), subdir))
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    return {key:os.environ[key] for key in (*settings,'PYTHONDONTWRITEBYTECODE')}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--shell',action='store_true')
    parser.add_argument('--kind',default='')
    args = parser.parse_args()
    if args.shell:
        for key,value in configure_environment().items():
            print('export '+key+'='+shlex.quote(value))
    else:
        print(output_path(kind=args.kind))
