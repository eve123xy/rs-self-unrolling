"""Held-out seq6-10 comparison: base pi3 (rsvi_pi3) vs per-camera students (stu_rsvi = Kinect-trained, stu2_rsvi = RS-VI-trained).
Mean ate_rel (% of path) over clips that are present in every file."""
import os, json, sys, numpy as np
ROOT = os.environ.get('RSU_ROOT', '.')
R = ROOT + '/runs/'
held = {f'dataset-seq{i}' for i in range(6, 11)}
def load(f):
    d = {}
    for l in open(R + f):
        r = json.loads(l)
        if r['seq'] in held: d[(r['seq'], r['s0'])] = r
    return d
F = {k: load(f) for k, f in [('base', 'rsvi_pi3.jsonl'), ('kin', 'stu_rsvi.jsonl'), ('own', sys.argv[1] if len(sys.argv) > 1 else 'stu2_rsvi.jsonl')]}
keys = set.intersection(*[set(v) for v in F.values()]); print('common clips', len(keys))
m = lambda k, cam: 100 * np.mean([F[k][x][cam]['ate_rel'] for x in keys if cam in F[k][x]])
s1 = sorted(c for c in F['base'][next(iter(keys))] if c.startswith('cam1s'))[0]
print(f"base GS {m('base','cam0'):.2f} RS {m('base','cam1'):.2f} gyro {m('base','cam1c'):.2f} self {m('base',s1):.2f}")
for k in ['kin', 'own']: print(f"{k}: student RS {m(k,'cam1'):.2f} GS {m(k,'cam0'):.2f}")
