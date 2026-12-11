"""Locate a user-supplied BEV screenshot crop in the delivered video by colour-class agreement (read-only)."""
import subprocess, sys
import cv2
import numpy as np
video, shot = sys.argv[1], sys.argv[2]
FF = '/home/router/Data/semantic_mapping_measured_vehicle_20261028T092125Z/tools/ffmpeg/usr/bin/ffmpeg'
PAL = np.array([(46, 160, 67), (230, 174, 45), (252, 224, 150), (55, 126, 184), (220, 60, 70), (96, 106, 120)], float)  # RGB


def classes(img_rgb):
    d = ((img_rgb[..., None, :].astype(float) - PAL[None, None]) ** 2).sum(-1)
    k = d.argmin(-1)
    k[d.min(-1) > 55 ** 2] = -1
    return k


u = cv2.cvtColor(cv2.imread(shot), cv2.COLOR_BGR2RGB)
uh, uw = u.shape[:2]
uc = classes(u)
# BEV panel: x 632..1272, y 92..732; vehicle C at panel (320, 457); header front 3.08 m * 640/56 px ahead
cmd = [FF, '-nostdin', '-loglevel', 'error', '-i', video, '-vf', 'fps=2,crop=640:640:632:92', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
best = []
i = 0
hf = 457 - 3.08 * 640 / 56
while True:
    buf = p.stdout.read(640 * 640 * 3)
    if len(buf) < 640 * 640 * 3:
        break
    f = np.frombuffer(buf, np.uint8).reshape(640, 640, 3)
    t = i / 2.
    i += 1
    for s in (0.55, 0.7, 0.85, 1.0, 1.2):
        for ux, uy in ((80, 230), (85, 235), (75, 225)):
            x0, y0 = 320 - ux / s, hf - uy / s
            x1, y1 = x0 + uw / s, y0 + uh / s
            if x0 < 0 or y0 < 0 or x1 > 640 or y1 > 640:
                continue
            crop = cv2.resize(f[int(y0):int(y1), int(x0):int(x1)], (uw, uh), interpolation=cv2.INTER_NEAREST)
            fc = classes(crop)
            m = (fc >= 0) & (uc >= 0)
            if m.sum() < uh * uw * .3:
                continue
            best.append((float((fc[m] == uc[m]).mean()), t, s, ux, uy))
best.sort(reverse=True)
seen = []
for b in best:
    if all(abs(b[1] - q[1]) > 3 for q in seen):
        seen.append(b)
    if len(seen) >= 10:
        break
for b in seen:
    print('agree %.3f  t=%.1f s  scale %.2f anchor %s' % (b[0], b[1], b[2], b[3:]))
