"""Isolated ROS/CUDA validation; existing assets are imported read-only."""
from pathlib import Path
import hashlib
import json
import os
import sys

# Source tree (git): src/autohar_semantic_mapping. Deployment root (machine-local, gitignored):
# <ws>/data/semantic_mapping with code/config symlinked to the source and models/runtime/tools to data_o;
# results/ and evidence/ of every run live there, never in src. AUTOHAR_SEMANTIC_ROOT overrides.
SRC = Path(__file__).resolve().parents[1]
WS = Path(os.environ.get('AUTOHAR_WS', str(SRC.parents[1])))
ROOT = Path(os.environ.get('AUTOHAR_SEMANTIC_ROOT', str(WS/'data/semantic_mapping')))


def _native_dir():
    """Directory of libmap_native.so / libnavigation_native.so (built by this package's CMake)."""
    env = os.environ.get('AUTOHAR_SEMANTIC_NATIVE_DIR')
    candidates = [Path(env)] if env else []
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(Path(get_package_share_directory('autohar_semantic_mapping'))/'lib')
    except Exception:
        pass
    candidates += [WS/'install/autohar_semantic_mapping/share/autohar_semantic_mapping/lib', ROOT/'lib']
    for c in candidates:
        if (c/'libmap_native.so').is_file():
            return c
    return candidates[-1]


NATIVE = _native_dir()
# Read-only research/data assets outside the code tree (frozen training outputs and earlier releases).
DATA = Path(os.environ.get('AUTOHAR_DATASET', '/home/router/Data/multimodal_release_review_20261019_j9jklvmv/full_dataset'))
SPLIT = DATA / 'split_v1_20261019_5be2wcna'
RESEARCH = Path(os.environ.get('AUTOHAR_RESEARCH', '/home/router/Data/multimodal_training_20261019_i6p36e30/comparisons_5frame_20261020'))
PREVIOUS = Path('/home/router/Data/semantic_mapping_update_20261026T140841Z')   # historical delivery (tools only)
OFFLINE = Path('/home/router/Data/semantic_mapping_offline_20261025T113238Z')   # historical delivery (tools only)
NEW_MODEL = RESEARCH / 'expanded_training_20261020/segformer_extended/training/best'
OLD_MODEL = WS / 'data/analysis/all_labels_training_20261008/checkpoint'
# semantic_core / cache_adapter / replay from the 20261026 release are part of this package now.
for p in [WS/'src/autohar_segformer', WS/'src/autohar_lidar_camera_preview',
          WS/'src/pkg_harvester_localization']:
    sys.path.insert(0, str(p))
if not sys.dont_write_bytecode:
    raise RuntimeError('Use PYTHONDONTWRITEBYTECODE=1; protected sources must stay read-only')

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.writing')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def stat(path):
    s = Path(path).stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns, inode=s.st_ino)

def stamp(msg):
    return int(msg.header.stamp.sec)*10**9 + int(msg.header.stamp.nanosec)

COLORS = [[46,160,67],[55,126,184],[230,174,45],[220,60,70],[115,125,139]]
NAMES = ['未收获水稻','道路','已收获区域','不可通行区域','未知']
