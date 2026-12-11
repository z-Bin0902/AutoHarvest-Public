"""Shared AutoHar planning/control core. One algorithm for the vehicle and every simulation."""
import json
from pathlib import Path


def config_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        path = Path(get_package_share_directory('autohar_planning_core'))/'config/planning.json'
        if path.is_file():
            return path
    except Exception:
        pass
    return Path(__file__).resolve().parents[1]/'config/planning.json'


# The C8 harvester must not travel faster than 0.6 m/s (user, 2026-11-03). Every planned speed and the tracking
# controller's command are bounded by control.v_max_mps, which itself may not exceed this.
C8_MAX_SPEED_MPS = 0.6
SPEED_KEYS = ('v_harvest', 'v_harvest_low_conf', 'v_turn_cut', 'v_reverse', 'v_transit', 'profile_start_speed')


def check_speed_limits(cfg):
    control = cfg['control']
    limit = float(control.get('v_max_mps', C8_MAX_SPEED_MPS))
    if not 0. < limit <= C8_MAX_SPEED_MPS:
        raise ValueError('control.v_max_mps must be in (0, %.1f] m/s' % C8_MAX_SPEED_MPS)
    over = {k: control[k] for k in SPEED_KEYS if k in control and float(control[k]) > limit}
    if over:
        raise ValueError('planned speeds above control.v_max_mps %.2f m/s: %s' % (limit, over))
    return cfg


def load_config(path=None):
    return check_speed_limits(json.loads(Path(path or config_path()).read_text()))
