"""Shadow-simulation paths and configuration.

Source (git): src/autohar_shadow_sim/{code,config,inputs}. Deployment root (machine-local, gitignored):
<ws>/data/shadow_sim with code/config/inputs symlinked to the source and real results/ and evidence/
directories (scripts/setup_shadow_sim_root.sh); AUTOHAR_SHADOW_ROOT overrides. The algorithm configuration
(timing, planning, control, mission, field_mission, c8_preview) is the shared one of autohar_planning_core,
exactly what the vehicle runtime loads; sim.json only adds the replay inputs and may override for studies.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = Path(os.environ.get('AUTOHAR_WS', str(HERE.parents[2])))
ROOT = Path(os.environ.get('AUTOHAR_SHADOW_ROOT', str(WS / 'data/shadow_sim')))
sys.path.insert(0, str(WS / 'src/autohar_planning_core'))     # shared core (also importable from the install)
ALGORITHM_SECTIONS = ('timing', 'planning', 'control', 'mission', 'field_mission', 'c8_preview', 'tick_hz')


def load_config(path=None):
    from autohar_planning_core import load_config as shared
    sim = json.loads(Path(path or os.environ.get('SIM_CONFIG', ROOT / 'config/sim.json')).read_text())
    cfg = shared()
    cfg.update({k: v for k, v in sim.items() if k not in ALGORITHM_SECTIONS})
    for k in ALGORITHM_SECTIONS:                   # explicit study overrides (deep-merged one level)
        if isinstance(sim.get(k), dict) and isinstance(cfg.get(k), dict):
            cfg[k] = dict(cfg[k], **sim[k])
        elif k in sim:
            cfg[k] = sim[k]
    cfg['algorithm_config'] = 'autohar_planning_core/config/planning.json (+ sim.json overrides: %s)' % (
        sorted(k for k in ALGORITHM_SECTIONS if k in sim) or 'none')
    from autohar_planning_core import check_speed_limits
    return check_speed_limits(cfg)   # study overrides may not exceed the C8 travel speed limit either
