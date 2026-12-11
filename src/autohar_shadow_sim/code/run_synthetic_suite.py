"""Synthetic-world scenario suite for the command-driven closed loop (no recorded data).

Generates the scenarios of synthetic_world.py, runs each through run_closed_loop.py --world (missions whole_field
and perimeter) and writes one table over all runs (summary.md / summary.csv / summary.json).

  run        <out>/worlds/<scenario>/ and <out>/runs/<scenario>__<mission>/ (+ .log), then the table; runs that
             already have a summary.json are kept
  summarize  the table only, from an existing suite directory
  one        (internal) run_closed_loop.main() in this process with counters for route use and outer corners
             (suite_counters.json): the 1 s ticks miss short-lived reasons such as a corner's 'done'

Columns: end (phase: reason), sim time, harvested %, crushed m² (of it while reversing: 1 s ticks replayed with
the plant rule, as log/debug_walk_20261031/crush_by_state.py), longest standstill (1 s ticks, as
summarize_threecut.py), outer corners with three measured cuts and the turn done / released without them / registered, corner deferrals
(times / distinct corners / of them pose discontinuities, e.g. cut_pose_discontinuity), route use (route plans driven / seconds on route segments / routes found of calls;
mission and corner ROUTE plus the local planner's SEEK_ROUTE; in brackets those planned with the second, whole-footprint
inflation tier), unstick reversals / seconds a reverse-out was declined (no safe candidate; core counts per 0.1 s
tick) / avoid-place activations / exploration reroutes over observed ground (field_mission.unstick, Planner.avoid,
FieldMission.reroute), code version (hash of the shared planning core
*.py and config/*.json when the run started; another session edits that code).

Usage (data/shadow_sim, after source code/environment.sh):
  (nohup $SIM_PY code/run_synthetic_suite.py run --output results/synthetic_suite_20261101 --jobs 4 \\
     > results/synthetic_suite_20261101.log 2>&1 < /dev/null &)
  $SIM_PY code/run_synthetic_suite.py summarize results/synthetic_suite_20261101
"""
import argparse
import csv
import hashlib
import inspect
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_world as sw  # noqa: E402
import planning_core as pc  # noqa: E402   (alias of autohar_planning_core.planning_core)

MISSIONS = ('whole_field', 'perimeter')
ROUTE_KINDS = ('ROUTE', 'SEEK_ROUTE')


def core_hashes():
    """sha256 (16 hex) of the shared planning core modules and its configuration files."""
    import autohar_planning_core
    core = Path(autohar_planning_core.__file__).resolve().parent
    files = sorted(core.glob('*.py')) + sorted(core.parent.glob('config/*.json'))
    return ({str(f): hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files},
            time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(max(f.stat().st_mtime for f in files))))


def code_version(hashes):
    """One label for a set of core file hashes (only files of the autohar_planning_core package count)."""
    lines = sorted('%s:%s' % (Path(k).name, v) for k, v in hashes.items() if '/autohar_planning_core/' in k)
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()[:10]


# ------------------------------------------------------------------ one run (in-process, with counters)
def run_one(a):
    import run_closed_loop as cl
    from autohar_planning_core.field_mission import FieldMission
    hashes, latest = core_hashes()
    stats = dict(code=dict(version=code_version(hashes), latest_mtime=latest, files=hashes),
                 route_calls=0, route_found=0, route_by_kind={}, route_by_tier={}, route_plans=0, route_plans_tier2=0,
                 route_ticks=0, corners_done=[], deferrals=[], unstick=[], avoid=[], reroute=[])
    last, holder = dict(path=None), {}
    init, plan_step = cl.WalkingCore.__init__, cl.WalkingCore.plan_step
    defer_corner, drive_corner = FieldMission.defer_corner, FieldMission.drive_corner

    def init_(self, *args, **kw):
        init(self, *args, **kw)
        holder['core'] = self

    def plan_step_(self, t, *args, **kw):
        plan = plan_step(self, t, *args, **kw)
        path = plan.get('path') or []
        if any(s.get('kind') in ROUTE_KINDS for s in path):
            if path is not last['path']:
                stats['route_plans'] += 1
                stats['route_plans_tier2'] += any(s.get('suite_tier') == 2 for s in path)
            seg = (plan.get('maneuver') or {}).get('seg') or 0
            stats['route_ticks'] += seg < len(path) and path[seg].get('kind') in ROUTE_KINDS
        last['path'] = path or None
        return plan

    def counted(fn, kind_at):
        def wrapper(*args, **kw):
            kind = kw.get('kind', args[kind_at] if len(args) > kind_at else 'ROUTE')
            inflate = kw.get('inflate_m', args[kind_at + 1] if len(args) > kind_at + 1 else None)
            tier = 1 if inflate is None else 2      # core since 21:45 JST retries with the whole-footprint reach
            path = fn(*args, **kw)
            for key, group in (('route_by_kind', kind), ('route_by_tier', str(tier))):
                k = stats[key].setdefault(group, [0, 0])
                k[0] += 1
                k[1] += path is not None
            stats['route_calls'] += 1
            stats['route_found'] += path is not None
            for s in path or []:
                s['suite_tier'] = tier
            return path
        return wrapper

    unstick = getattr(FieldMission, 'unstick', None)
    counts_declines = 'unstick_declined' in inspect.getsource(FieldMission)

    def unstick_(self, t, plan):
        before = getattr(self.local, 'avoid', None)
        out = unstick(self, t, plan)
        if out is not plan and (out.get('path') or [{}])[0].get('kind') == 'UNSTICK':
            stats['unstick'].append(dict(t=round(t, 1), xy=np.round(self.pose[:2], 2).tolist()))
        av = getattr(self.local, 'avoid', None)
        if av is not None and av is not before:     # core since 2026-11-01 23:48 JST
            stats['avoid'].append(dict(t=round(t, 1), xy=np.round(av['xy'], 2).tolist(), radius=av.get('radius')))
        return out

    reroute = getattr(FieldMission, 'reroute', None)

    def reroute_(self, plan):
        out = reroute(self, plan)
        if out is not None:
            stats['reroute'].append(dict(t=round(self.t, 1), xy=np.round(self.pose[:2], 2).tolist()))
        return out

    def defer_corner_(self, c):
        stats['deferrals'].append(dict(t=round(self.t, 1), vertex=np.round(c.xy, 2).tolist(), cuts=c.count, reason=c.error))
        return defer_corner(self, c)

    def drive_corner_(self):
        c = self.corner
        out = drive_corner(self)
        # a corner released by the mission (core since 2026-11-01 21:28 JST) is 'done' without its three cuts
        if c is not None and c.stage == 'done' and c.count == 3 and not getattr(c, 'released', None) and not getattr(c, 'suite_done', False):
            c.suite_done = True
            stats['corners_done'].append(dict(t=round(self.t, 1), vertex=np.round(c.xy, 2).tolist(), cuts=c.count))
        return out

    cl.WalkingCore.__init__, cl.WalkingCore.plan_step = init_, plan_step_
    FieldMission.defer_corner, FieldMission.drive_corner = defer_corner_, drive_corner_
    if unstick is not None:
        FieldMission.unstick = unstick_
    if reroute is not None:
        FieldMission.reroute = reroute_
    if hasattr(pc, 'route_hops'):     # since 2026-11-01 21:20 JST: mission, corner and local-seek routes
        pc.route_hops = counted(pc.route_hops, 6)
    else:                             # earlier core: mission and corner routes only
        FieldMission.route_path = counted(FieldMission.route_path, 3)
    sys.argv = ['run_closed_loop.py', '--output', a.output, '--world', a.world, '--mission', a.mission,
                '--duration', str(a.duration), '--video-every', str(a.video_every)]
    try:
        cl.main()
    finally:
        core = holder.get('core')
        if core is not None:
            stats['corners'] = [c.report() for c in core.outer_policy.corners]
            if counts_declines:     # core since 2026-11-02 01:42 JST (attribute exists only after the first decline)
                stats['unstick_declined_ticks'] = int(getattr(core.outer_policy, 'unstick_declined', 0))
        stats['route_s'] = round(stats['route_ticks'] * .1, 1)
        Path(a.output, 'suite_counters.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1))


# ------------------------------------------------------------------ summary of one run
def standstill_s(T):
    still = run = 0
    for p, q in zip(T[:-1], T[1:]):
        run = run + 1 if abs(q['x'] - p['x']) + abs(q['y'] - p['y']) < .02 else 0
        still = max(still, run)
    return still


def crush_by_motion(world_dir, T, vehicle):
    """Crushed crop by motion (1 s ticks interpolated to 0.05 s, plant rule of run_closed_loop: the cut line
    harvests RICE while moving, the body over RICE is crushed). The synthetic worlds have no unobserved holes and no
    specks < 1 m², so run_closed_loop's fill_unobserved/drop_noise_specks leave them unchanged (unit test)."""
    truth = np.load(Path(world_dir) / 'world.npz')['truth'].copy()
    info = json.loads((Path(world_dir) / 'world.json').read_text())
    g, grid = pc.Geometry(vehicle), pc.PlanningGrid(info['bounds'])
    crushed = np.zeros(truth.shape, bool)
    by = defaultdict(float)
    for a, b in zip(T[:-1], T[1:]):
        if abs(a['v']) < 1e-3:
            motion = 'stand'
        elif (a.get('gear') or 0) < 0 or a['v'] < 0:
            motion = 'reverse'
        elif abs(a['w']) > .03:
            motion = 'fwd_turn'
        else:
            motion = 'fwd_straight'
        yaw = np.unwrap([a['yaw'], b['yaw']])
        if abs(b['x'] - a['x']) + abs(b['y'] - a['y']) + abs(yaw[1] - yaw[0]) < 1e-4:
            continue
        n0 = crushed.sum()
        for u in np.arange(.05, 1.0001, .05):
            p = (a['x'] + u * (b['x'] - a['x']), a['y'] + u * (b['y'] - a['y']), yaw[0] + u * (yaw[1] - yaw[0]))
            cw = pc.to_world(p, g.cut_line)
            cx, cy, ok = grid.index(cw[:, 0], cw[:, 1])
            hit = truth[cy[ok], cx[ok]] == pc.RICE
            truth[cy[ok][hit], cx[ok][hit]] = pc.HARVESTED
            bw = pc.to_world(p, g.body_pts)
            bx, byy, okb = grid.index(bw[:, 0], bw[:, 1])
            r = truth[byy[okb], bx[okb]] == pc.RICE
            crushed[byy[okb][r], bx[okb][r]] = True
        by[motion] += (crushed.sum() - n0) * grid.cell ** 2
    by['total'] = float(crushed.sum() * grid.cell ** 2)
    return {k: round(v, 1) for k, v in by.items()}


def end_of(S, mission, duration):
    ev, fin = S.get('events') or [], S.get('final') or {}
    if ev and ev[-1].get('phase') == 'END':
        return 'END：' + str(ev[-1].get('reason'))[:120]
    if mission == 'whole_field':
        if fin.get('complete') or fin.get('blocked'):
            return '%s：%s' % (fin.get('phase'), fin.get('reason'))
        return '时限 %d s（%s：%s）' % (duration, fin.get('phase'), fin.get('reason'))
    last = ev[-1] if ev else dict(t=0., phase=fin.get('state'), reason=fin.get('reason'))
    return '时限 %d s（局部 %s 自 %.0f s：%s）' % (duration, last['phase'], last['t'], str(last['reason'])[:60])


def summarize_run(run_dir, world_dir, scenario, mission, vehicle):
    row = dict(scenario=scenario, mission=mission, run=run_dir.name)
    if not (run_dir / 'summary.json').exists():
        row['end'] = '未完成（无 summary.json）'
        return row
    S = json.loads((run_dir / 'summary.json').read_text())
    T = [json.loads(line) for line in (run_dir / 'ticks.jsonl').open()]
    C = json.loads((run_dir / 'suite_counters.json').read_text()) if (run_dir / 'suite_counters.json').exists() else {}
    w = S['world']
    duration = w.get('suggested_duration_s')
    log = run_dir.with_suffix('.log')
    if log.exists():
        first = log.open().readline().split()
        if first[:1] == ['duration']:
            duration = int(float(first[1]))
    crush = crush_by_motion(world_dir, T, vehicle)
    deferred = {tuple(d['vertex']) for d in C.get('deferrals', [])}
    code = C.get('code') or launch_code(run_dir.parent.parent)
    row.update(end=end_of(S, mission, duration or S['sim_time_s']), sim_s=S['sim_time_s'], wall_s=S['wall_s'],
               harvested_pct=round(100 * S['harvested_fraction'], 1), harvested_m2=round(w['harvested_m2'], 1),
               mission_rice_m2=round(w['mission_rice_m2'], 1), crushed_m2=round(w['crushed_m2'], 1),
               crushed_reverse_m2=crush.get('reverse', 0.), crushed_turn_m2=crush.get('fwd_turn', 0.),
               crushed_replay_m2=crush['total'], distance_m=S['distance_m'], standstill_s=standstill_s(T),
               corners_done=len(C.get('corners_done', [])), corners_registered=len(C.get('corners', [])),
               corners_released=sum(1 for c in C.get('corners', []) if c.get('released')),
               deferrals=len(C.get('deferrals', [])), deferred_corners=len(deferred),
               pose_gaps=sum('pose_discontinuity' in (d.get('reason') or '') for d in C.get('deferrals', [])),
               route_plans=C.get('route_plans'), route_plans_tier2=C.get('route_plans_tier2'), route_s=C.get('route_s'),
               route_found=C.get('route_found'), route_by_tier=json.dumps(C.get('route_by_tier', {})),
               unstick=None if 'unstick' not in C else len(C['unstick']),
               avoid=None if 'avoid' not in C else len(C['avoid']),
               declined_s=None if 'unstick_declined_ticks' not in C else round(C['unstick_declined_ticks'] * .1),
               reroute=None if 'reroute' not in C else len(C['reroute']),
               route_calls=C.get('route_calls'), route_by_kind=json.dumps(C.get('route_by_kind', {})),
               code=code['version'], code_mtime=code['latest_mtime'], code_source='run' if C.get('code') else 'suite launch',
               plan_p95_ms=S['plan_ms']['p95'],
               phases=' → '.join(e['phase'] for e in S.get('events', []) if e.get('phase')
                                 in ('ACQUIRE', 'PREPARE', 'HEADLAND_LAPS', 'PERIMETER', 'COVERAGE', 'CLEANUP', 'AUDIT', 'COMPLETE', 'BLOCKED', 'END')))
    return row


COLUMNS = [('场景', lambda r: r['scenario']), ('任务', lambda r: r['mission']), ('结束（阶段：原因）', lambda r: r['end']),
           ('仿真 s', lambda r: '%.0f' % r['sim_s']), ('收获 %', lambda r: '%.1f' % r['harvested_pct']),
           ('碾压 m²（倒车）', lambda r: '%.0f（%.0f）' % (r['crushed_m2'], r['crushed_reverse_m2'])),
           ('最长静止 s', lambda r: '%d' % r['standstill_s']),
           ('三刀完成角 / 释放角 / 登记角', lambda r: '%d / %d / %d' % (r['corners_done'], r['corners_released'], r['corners_registered'])),
           ('推迟 次 / 角 / 位姿断续', lambda r: '%d / %d / %d' % (r['deferrals'], r['deferred_corners'], r['pose_gaps'])),
           ('路线 条（二档）/ 行驶 s / 找到/调用', lambda r: '%s%s / %s / %s/%s' % (
               r['route_plans'], '' if r.get('route_plans_tier2') is None else '（%d）' % r['route_plans_tier2'],
               r['route_s'], r['route_found'], r['route_calls'])),
           ('脱困 次 / 拒绝 s / 避让 次 / 改道 次', lambda r: ' / '.join('—' if r.get(k) is None else '%d' % r[k]
                                                              for k in ('unstick', 'declined_s', 'avoid', 'reroute'))),
           ('代码版本', lambda r: '%s（%s）' % (r['code'], r['code_mtime'][5:16].replace('T', ' ')))]


def launch_code(out):
    """Code version of a run without its own record (runs before the per-run record): the suite's first launch."""
    first = sorted(out.glob('provenance_*.json'))[0]
    doc = json.loads(first.read_text())
    core = {k: v for k, v in doc['files'].items() if '/autohar_planning_core/' in k}
    return dict(version=code_version({k: v['sha256'] for k, v in core.items()}),
                latest_mtime=max(v['mtime'] for v in core.values()))


def summarize(out):
    out = Path(out)
    cfg = sw.load_config()
    vehicle = sw.vehicle_geometry(cfg)
    rows = []
    for run_dir in sorted(p for p in (out / 'runs').iterdir() if p.is_dir() and '__' in p.name):
        scenario, mission = run_dir.name.rsplit('__', 1)
        rows.append(summarize_run(run_dir, out / 'worlds' / scenario, scenario, mission, vehicle))
    worlds = []
    for wd in sorted(p for p in (out / 'worlds').iterdir() if (p / 'world.json').exists()):
        i = json.loads((wd / 'world.json').read_text())
        worlds.append(dict(scenario=wd.name, description=i['description'], crop_m2=i['mission_rice_m2'],
                           impassable_m2=i['impassable_m2'], duration_s=i['suggested_duration_s'], noise=i['noise']))
    md = ['| 场景 | 说明 | 任务作物 m² | 不可通行 m² | 时长 s |', '|---|---|---|---|---|']
    md += ['| %s | %s | %.0f | %.0f | %d |' % (w['scenario'], w['description'], w['crop_m2'], w['impassable_m2'], w['duration_s'])
           for w in worlds]
    md += ['', '| ' + ' | '.join(c for c, _ in COLUMNS) + ' |', '|' + '---|' * len(COLUMNS)]
    for r in rows:
        md.append('| ' + ' | '.join(f(r) if 'sim_s' in r or c in ('场景', '任务', '结束（阶段：原因）') else '—'
                                    for c, f in COLUMNS) + ' |')
    (out / 'summary.md').write_text('\n'.join(md) + '\n')
    (out / 'summary.json').write_text(json.dumps(dict(worlds=worlds, runs=rows), ensure_ascii=False, indent=1))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / 'summary.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)
    print('\n'.join(md))


# ------------------------------------------------------------------ batch
def write_provenance(out, cfg):
    """sha256/mtime of the shared planning core and its configuration at launch (another session may be editing it)."""
    import autohar_planning_core
    core = Path(autohar_planning_core.__file__).resolve().parent
    files = sorted(core.glob('*.py')) + sorted(core.parent.glob('config/*.json')) + [HERE / 'run_closed_loop.py', HERE / 'synthetic_world.py']
    doc = dict(t=time.strftime('%Y-%m-%dT%H:%M:%S%z'), algorithm=cfg.get('algorithm_config'), code=code_version(core_hashes()[0]),
               files={str(f): dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest()[:16],
                                   mtime=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(f.stat().st_mtime))) for f in files})
    (out / ('provenance_%s.json' % time.strftime('%Y%m%dT%H%M%S'))).write_text(json.dumps(doc, indent=1))


def run_suite(a):
    out = Path(a.output).resolve()
    (out / 'worlds').mkdir(parents=True, exist_ok=True)
    (out / 'runs').mkdir(exist_ok=True)
    cfg = sw.load_config()
    write_provenance(out, cfg)
    names = a.scenarios.split(',') if a.scenarios else sorted(sw.scenarios())
    suffix = ''.join(['+jagged' if a.jagged else '', '+specks%d' % a.specks if a.specks else '',
                      '+mislabel%d' % a.mislabel if a.mislabel else ''])
    jobs = []
    for n in names:
        wd = out / 'worlds' / (n + suffix)
        if not (wd / 'world.json').exists():
            truth, info = sw.build(n, jagged=a.jagged, specks=a.specks, mislabel=a.mislabel, seed=a.seed, cfg=cfg)
            sw.write_world(wd, truth, info)
        info = json.loads((wd / 'world.json').read_text())
        for m in a.missions.split(','):
            jobs.append((wd, m, a.duration or info['suggested_duration_s']))
    pending = []
    for wd, m, d in jobs:
        rd = out / 'runs' / ('%s__%s' % (wd.name, m))
        if (rd / 'summary.json').exists():
            print('keep   %s' % rd.name, flush=True)
        elif rd.exists():
            print('skip   %s (exists without summary.json; remove it to rerun)' % rd.name, flush=True)
        else:
            pending.append((wd, m, d, rd))
    running = []
    while pending or running:
        while pending and len(running) < a.jobs:
            wd, m, d, rd = pending.pop(0)
            log = rd.with_suffix('.log').open('w')
            log.write('duration %d\n' % d)
            log.flush()
            cmd = [sys.executable, str(Path(__file__).resolve()), 'one', '--world', str(wd), '--output', str(rd),
                   '--mission', m, '--duration', str(d), '--video-every', str(a.video_every)]
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL), rd, time.time(), log))
            print('start  %s (%d s)' % (rd.name, d), flush=True)
        time.sleep(5)
        for job in list(running):
            if job[0].poll() is not None:
                running.remove(job)
                job[3].close()
                print('done   %s rc=%d %.0f s wall' % (job[1].name, job[0].returncode, time.time() - job[2]), flush=True)
    summarize(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--output', required=True)
    r.add_argument('--scenarios', default=None, help='comma list (default: all of synthetic_world.py)')
    r.add_argument('--missions', default=','.join(MISSIONS))
    r.add_argument('--jobs', type=int, default=4, help='parallel runs')
    r.add_argument('--duration', type=float, default=None, help='sim seconds (default: the world\'s suggested_duration_s)')
    r.add_argument('--video-every', type=float, default=1.0)
    r.add_argument('--jagged', action='store_true')
    r.add_argument('--specks', type=int, default=0)
    r.add_argument('--mislabel', type=int, default=0)
    r.add_argument('--seed', type=int, default=0)
    s = sub.add_parser('summarize')
    s.add_argument('output')
    o = sub.add_parser('one')
    o.add_argument('--world', required=True)
    o.add_argument('--output', required=True)
    o.add_argument('--mission', choices=MISSIONS, required=True)
    o.add_argument('--duration', type=float, required=True)
    o.add_argument('--video-every', type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == 'run':
        run_suite(a)
    elif a.cmd == 'summarize':
        summarize(a.output)
    else:
        run_one(a)


if __name__ == '__main__':
    main()
