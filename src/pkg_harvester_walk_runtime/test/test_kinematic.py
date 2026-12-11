import json
from pathlib import Path
from autohar_planning_core import load_config
from pkg_harvester_walk_runtime.simulation import simulate

PACKAGE = Path(__file__).resolve().parents[1]


def test_empty_map_command_driven_first_corner():
    cfg = load_config(PACKAGE.parent/'autohar_planning_core/config/planning.json')
    vehicle = json.loads((PACKAGE.parent/'pkg_harvester_description/config/tracked_measured.json').read_text())
    result = simulate(cfg,vehicle,550.)
    assert result['milestone_passed'],result['events']
    assert result['command_driven_pose'] and result['initial_map_empty']
    # Shipped edge-follow policy: the corner is turned by the local planner, no per-corner cut obligation.
    assert cfg['field_mission']['corner_failure'] == 'edge_follow' and result['outer_corners'] == []
    assert result['distance_m'] > 20
    states = [e['state'] for e in result['events']]
    assert states.index('ROW_END') < states.index('CORNER')
    assert states[-1] == 'EDGE_HARVEST'
    assert result['harvest_map_policy']=='executed_passage'


def test_input_drop_stops_kinematic_command():
    cfg = load_config(PACKAGE.parent/'autohar_planning_core/config/planning.json')
    vehicle = json.loads((PACKAGE.parent/'pkg_harvester_description/config/tracked_measured.json').read_text())
    result = simulate(cfg,vehicle,10.,fault='map')
    assert all(row['v']==0 and row['w']==0 for row in result['ticks'] if 5 <= row['t'] < 8)
