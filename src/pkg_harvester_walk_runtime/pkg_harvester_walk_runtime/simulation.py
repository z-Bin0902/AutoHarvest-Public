"""Command-driven planar plant with locally revealed semantic observations.

The world is available only to the sensor model. Planning starts with an empty
map. This is a walking benchmark with an entrance/headland, not a virgin-field
harvest completion claim. No recorded poses drive the vehicle.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from autohar_planning_core import planning_core as pc
from .core import WalkingCore, assets


class KinematicPlant:
    def __init__(self, geometry, model='ideal_tracks'):
        self.geom, self.model = geometry, model
        self.pose = np.array([0., 0., 0.])
        self.v, self.w = 0., 0.
        self.walk = np.zeros(8, dtype=np.uint8)
        self.steer = 0
        self.reference = (0., 0.)
        self.distance = 0.

    def advance(self, left, right, dt):
        v = (left+right)/2
        w = (right-left)/self.geom.gauge
        v = float(np.clip(v, -2.5, 2.5))
        if self.model == 'c8_directional':
            # Assumed fixed radius: sensitivity model only, not measured C8 dynamics.
            w = math.copysign(abs(v)/4., w) if abs(w) > .01 else 0.
        self.v, self.w = v, w
        mid = self.pose[2]+w*dt/2
        self.pose += [v*dt*math.cos(mid), v*dt*math.sin(mid), w*dt]
        self.pose[2] = pc.wrap(self.pose[2])
        self.distance += abs(v)*dt


class LocalWorld:
    def __init__(self, grid, scenario='first_corner'):
        self.scenario = scenario
        iy, ix = np.indices(grid.shape)
        self.xy = np.stack(((ix+grid.k0[0]+.5)*grid.cell,
                            (iy+grid.k0[1]+.5)*grid.cell), -1)
        x, y = self.xy[..., 0], self.xy[..., 1]
        # Known only to the simulated environment. No field polygon goes to planner.
        self.truth = np.where((x > 4)&(x < 24)&(y > -1.2)&(y < 34), pc.RICE,
                              pc.HARVESTED).astype(np.uint8)
        if scenario == 'whole_field':
            self.truth = np.where((x>4)&(x<14)&(y>-1.2)&(y<9), pc.RICE, pc.HARVESTED).astype(np.uint8)
        self.truth[(abs(x) > 55)|(abs(y) > 55)] = pc.BLOCKED
        self.observed = np.zeros(grid.shape, bool)
        self.visited_strip = np.zeros(grid.shape, bool)
        self.previous = None

    def observe(self, core, pose, t):
        relative = pc.to_vehicle(pose, self.xy)
        # Ideal local semantic sensor, not a new RGB/point-cloud renderer.
        visible = ((relative[..., 0] > (-18 if self.scenario != 'first_corner' else -5))&(relative[..., 0] < 28)&
                   (abs(relative[..., 1]) < 18))
        self.observed |= visible
        core.grid.cls[visible] = self.truth[visible]
        core.grid.conf[visible] = 1.
        core.grid.t_obs[visible] = t
        core.grid.last_delta_s = t
        core.grid.refresh()
        return visible

    def traverse(self, core, pose):
        if self.previous is not None:
            d = np.asarray(pose[:2])-np.asarray(self.previous[:2])
            if d @ np.array([math.cos(pose[2]), math.sin(pose[2])]) > 0:
                for a in np.linspace(0, 1, max(2, math.ceil(np.linalg.norm(d)/.1)+1)):
                    p = (self.previous[0]+a*d[0], self.previous[1]+a*d[1],
                         self.previous[2]+a*pc.wrap(pose[2]-self.previous[2]))
                    points = pc.to_world(p, core.geom.cut_line)
                    ix, iy, ok = core.grid.index(points[:, 0], points[:, 1])
                    crop = self.truth[iy[ok], ix[ok]] == pc.RICE
                    self.visited_strip[iy[ok][crop], ix[ok][crop]] = True
                    # Assumed work strip for walking planning, NOT real harvest confirmation.
                    self.truth[iy[ok][crop], ix[ok][crop]] = pc.HARVESTED
        self.previous = tuple(pose)


def simulate(config, vehicle, duration=None, model='ideal_tracks', fault=None, mission='first_corner', scenario=None):
    core = WalkingCore(config, vehicle, (-40, -40, 40, 40), mission=mission)
    plant, world = KinematicPlant(core.geom, model), LocalWorld(core.grid, scenario or mission)
    duration = duration if duration is not None else (2400. if mission=='whole_field' else 600.)
    rows, events = [], []
    last = None
    seen_corner = False
    next_edge_count = 0
    for step in range(round(duration*10)):
        t = step*.1
        pose_ok = not (fault == 'localization' and 5 <= t < 7)
        map_ok = not (fault == 'map' and 5 <= t < 8)
        world.traverse(core, plant.pose)
        if map_ok:
            world.observe(core, plant.pose, t)
        command, plan = core.step(t, plant.pose, plant.v, pose_ok, map_ok)
        state = core.field.phase if core.field else core.planner.state
        if state != last:
            events.append({'t': t, 'state': state, 'reason': core.field.reason if core.field else core.planner.reason})
            last = state
        seen_corner |= state == 'CORNER'
        if seen_corner and state == 'EDGE_HARVEST' and abs(pc.wrap(plant.pose[2]-math.pi/2)) < .3:
            next_edge_count += 1
        else:
            next_edge_count = 0
        rows.append({'t': t, 'x': float(plant.pose[0]), 'y': float(plant.pose[1]),
                     'yaw': float(plant.pose[2]), 'v': command['v'], 'w': command['w'],
                     'state': state, 'outer_corner': core.outer_policy.corner.report() if core.outer_policy.corner else None,
                     'observed_cells': int(world.observed.sum())})
        plant.advance(command['v_left'], command['v_right'], .1)
        if (not core.field and core.outer_policy.phase=='BLOCKED') or next_edge_count >= 30 or (core.field and core.field.phase in ('COMPLETE','BLOCKED')):
            break
    return {'milestone_passed': core.field.phase == 'COMPLETE' if core.field else next_edge_count >= 30, 'model': model,
            'command_driven_pose': True, 'initial_map_empty': True,
            'sensor_model': 'ideal locally observed semantic cells',
            'harvest_map_policy':'executed_passage',
            'mission':core.field.report if core.field else {}, 'outer_corners':[c.report() for c in core.outer_policy.corners], 'duration_s': rows[-1]['t']+.1,
            'distance_m': plant.distance, 'events': events,
            'final_pose': plant.pose.tolist(), 'ticks': rows}


def main():
    from .storage import configure_environment, output_path
    configure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='auto')
    parser.add_argument('--duration', type=float, help='simulated seconds (600 single corner, 2400 whole field)')
    parser.add_argument('--model', choices=['ideal_tracks', 'c8_directional'], default='ideal_tracks')
    parser.add_argument('--mission',choices=['first_corner','whole_field'],default='first_corner')
    parser.add_argument('--scenario',choices=['first_corner','whole_field','unknown_field'])
    args = parser.parse_args()
    from datetime import datetime, timezone
    out = output_path(kind='simulation')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') if args.output=='auto' else output_path(args.output,directory=False)
    config, vehicle = assets()
    result = simulate(config, vehicle, args.duration, args.model, mission=args.mission, scenario=args.scenario)
    out.mkdir(parents=True, exist_ok=False)
    (out/'summary.json').write_text(json.dumps({k: v for k, v in result.items() if k != 'ticks'},
                                               ensure_ascii=False, indent=2))
    (out/'ticks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result['ticks']))
    print(json.dumps({k: v for k, v in result.items() if k != 'ticks'}, ensure_ascii=False))
    return 0 if result['milestone_passed'] else 1
