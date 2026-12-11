"""Aggregate the per-tick log into the reported statistics (no new measurements)."""
import json
from collections import Counter

import numpy as np


def pct(values, qs=(50, 95, 99)):
    v = np.asarray([x for x in values if x is not None], float)
    if not len(v):
        return None
    return {f'p{q}': round(float(np.percentile(v, q)), 3) for q in qs} | {'max': round(float(v.max()), 3), 'n': int(len(v))}


def summarize(path, core=None):
    rows = [json.loads(line) for line in open(path)]
    dt = 1.0 / (core.cfg['tick_hz'] if core else 10.0)
    states = Counter(r['state'] for r in rows)
    harvest = [r for r in rows if r['state'] in ('EDGE_HARVEST', 'ROW_END')]
    ov = [r['edge']['ov'] for r in harvest if r.get('edge')]
    lat = [abs(r['track']['lateral']) for r in harvest if r.get('track')]
    head = [abs(r['track']['heading']) for r in harvest if r.get('track')]
    moving = [r for r in rows if r['act'] and abs(r['act']['v'] or 0) > .1]
    dv = [abs(r['track']['dv']) for r in moving if r.get('track')]
    dw = [abs(r['track']['dw']) for r in moving if r.get('track')]
    v = np.array([r['cmd']['v'] or 0 for r in rows])
    w = np.array([r['cmd']['w'] or 0 for r in rows])
    nz = np.sign(v[np.abs(v) > 1e-3])
    gear_changes = int((np.diff(nz) != 0).sum()) if len(nz) > 1 else 0
    acc = np.diff(v) / dt if len(v) > 1 else np.zeros(1)
    no_pivot = all(r['cmd'].get('no_pivot', True) for r in rows)
    mans = {}
    for r in rows:
        if r.get('man'):
            mans[r['man']['id']] = r['man']
    kinds = Counter(m['kind'] for m in mans.values())
    transitions = sum(1 for a, b in zip(rows[:-1], rows[1:]) if a['state'] != b['state'])
    replans = sum(1 for r in rows if r.get('replan'))
    stop_reasons = Counter(r['reason'].split('：')[0].split(' ')[0] for r in rows
                           if r['state'] in ('LOCALIZATION_WAIT', 'PERCEPTION_WAIT', 'OBSTACLE_STOP', 'IDLE'))
    bnd = [r['bnd'] for r in rows if r.get('bnd')]
    moving_b = [b for b in bnd if b['moving']]
    edge_b = [r['bnd'] for r in harvest if r.get('bnd')]
    boundary = None if not bnd else dict(
        required_clearance_m=bnd[0]['req'],
        planned_entry_while_moving_ticks=sum(1 for b in moving_b if b['hit'] is not None),
        guard_hit_ticks=sum(1 for b in bnd if b['hit'] is not None),
        planned_path_clearance_when_moving_m=pct([b['pclr'] for b in moving_b if not b['esc']], (0, 1, 5, 50)),
        escape_path_clearance_when_moving_m=pct([b['pclr'] for b in moving_b if b['esc']], (0, 5, 50)),
        boundary_stop_s=round(sum(1 for r in rows if r['state'] == 'OBSTACLE_STOP' and r['reason'].startswith('边界硬约束')) * dt, 1),
        edge_shift_ticks_fraction=round(float(np.mean([abs(b['shift'] or 0) >= .05 for b in edge_b])), 4) if edge_b else None,
        edge_shift_abs_m=pct([abs(b['shift']) for b in edge_b if b['shift'] and abs(b['shift']) >= .05], (50, 95)),
        recorded_vehicle_inside_band_fraction=round(float(np.mean([b['esc'] for b in bnd])), 4),
        recorded_vehicle_clearance_m=pct([b['clr'] for b in bnd], (1, 5, 50)))
    unk = [b['unk'] for b in bnd if b.get('unk') is not None]
    unknown = None if not unk else dict(near_30m_fraction=pct(unk, (50, 95)), near_30m_mean=round(float(np.mean(unk)), 4),
                                        carved_cells_label_kept=bnd[-1]['kept'], carved_tall_impassable_dropped=bnd[-1]['dropped'])
    return dict(
        ticks=len(rows), tick_hz=1 / dt, duration_s=round(len(rows) * dt, 1),
        state_seconds={k: round(n * dt, 1) for k, n in states.most_common()},
        state_transitions=transitions, replans_after_deviation_or_map_change=replans,
        maneuvers=dict(kinds), maneuver_examples=list(mans.values())[:5],
        command=dict(v_max=round(float(np.abs(v).max()), 3) if len(v) else None,
                     w_max_deg_s=round(float(np.abs(w).max()), 3) if len(w) else None,
                     accel_abs=pct(np.abs(acc)), gear_changes_commanded=gear_changes,
                     no_pivot_constraint_held=bool(no_pivot),
                     moving_command_seconds=round(float((np.abs(v) > 1e-3).sum() * dt), 1)),
        harvest_alignment=dict(overlap_actual_m=pct(ov, (5, 50, 95)),
                               overlap_below_zero_fraction=round(float(np.mean(np.asarray(ov) < 0)), 4) if ov else None,
                               target_overlap_m=core.cfg['planning']['overlap_m'] if core else None,
                               actual_vs_plan_lateral_abs_m=pct(lat), actual_vs_plan_heading_abs_deg=pct(head)),
        command_vs_actual_when_moving=dict(dv_abs_mps=pct(dv), dw_abs_deg_s=pct(dw)),
        timing_ms=dict(plan=pct([r['ms']['plan'] for r in rows]), control=pct([r['ms']['ctrl'] for r in rows]),
                       regularize=pct([r['ms'].get('reg') for r in rows]),
                       segmentation=pct([r['map']['seg_ms'] for r in rows]), mapping=pct([r['map']['map_ms'] for r in rows])),
        latency_s=dict(map_available_after_image=pct([r['map']['lat'] for r in rows]),
                       pose_age=pct([r['act']['age'] for r in rows if r['act']])),
        stop_reason_ticks=dict(stop_reasons.most_common(12)), boundary=boundary, unknown=unknown)
