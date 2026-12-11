"""Pack the per-tick log into the viewer data file (derived view of saved results only)."""
import argparse
import json
import shutil
from pathlib import Path

import planning_core as pc

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    src = Path(args.input)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((src / 'summary.json').read_text())
    states, reasons, rtab = [], [], {}
    series = dict(v=[], w=[], va=[], wa=[], ov=[], lat=[])
    for line in (src / 'ticks.jsonl').open():
        r = json.loads(line)
        states.append(pc.STATES.index(r['state']))
        reasons.append(rtab.setdefault(r['reason'], len(rtab)))
        a = r['act'] or {}
        series['v'].append(r['cmd']['v'])
        series['w'].append(r['cmd']['w'])
        series['va'].append(a.get('v'))
        series['wa'].append(a.get('w'))
        series['ov'].append(r['edge']['ov'] if r.get('edge') else None)
        series['lat'].append(r['track']['lateral'] if r.get('track') else None)
    segs = []
    for i, s in enumerate(states):
        if segs and segs[-1]['s'] == s:
            segs[-1]['t1'] = (i + 1) / 10
        else:
            segs.append(dict(s=s, t0=i / 10, t1=(i + 1) / 10, r=reasons[i]))
    geo = None
    if (src / 'run_config.json').exists():
        vg = json.loads((src / 'run_config.json').read_text())['navigation'].get('vehicle_geometry')
        if vg:
            cx, cy, _ = vg['positions_C_m']['cutter']
            hw = vg['effective_cutting_width_m'] / 2
            geo = dict(cutter_x=cx, right_y=round(cy - hw, 3), left_y=round(cy + hw, 3), width=vg['effective_cutting_width_m'],
                       body=vg['bounds_C_m']['body'], measured=vg['source_measurement'].get('date'))
    data = dict(meta=dict(duration_s=len(states) / 10, tick_hz=10, states=pc.STATES, geometry=geo,
                          labels=[pc.STATE_LABELS[s] for s in pc.STATES],
                          colors=['rgb(%d,%d,%d)' % pc.STATE_RGB[s] for s in pc.STATES]),
                states=''.join(chr(48 + s) for s in states), reasons=list(rtab), reason_index=reasons,
                segments=segs, series=series, summary=summary)
    (out / 'sim_data.js').write_text('window.SIM_DATA=' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n')
    for name in ['index.html', 'viewer.js']:
        shutil.copy(HERE / 'viewer' / name, out / name)
    print(out / 'index.html')


if __name__ == '__main__':
    main()
