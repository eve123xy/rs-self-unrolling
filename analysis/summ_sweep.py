import json, sys, glob, numpy as np, re, collections
crit = ['conf', 'smooth_pos', 'smooth_rot', 'depth_cons']
tot = collections.defaultdict(list)
for f in sorted(sys.argv[1:]):
    R = [json.loads(l) for l in open(f) if l.startswith('{')]
    if not R: continue
    it = max(int(k.split('_it')[1]) for k in R[0] if '_it' in k)
    dls = sorted({float(k[1:].split('_it')[0]) for k in R[0] if k.startswith('d')})
    key = lambda d: f'd{d:g}_it{0 if d == 0 else it}'
    ate = {d: np.mean([r[key(d)]['ate'] for r in R]) for d in dls}
    rpe = {d: np.mean([r[key(d)]['rpe_rot'] for r in R]) for d in dls}
    best = min(dls, key=lambda d: ate[d])
    line = f"{f:28s} n={len(R):2d} base ATE {ate[0]*1000:5.1f}mm | " + ' '.join(f"{d*1e6:+.0f}:{ate[d]*1000:4.1f}" for d in dls) + f" | GTbest {best*1e6:.0f}us"
    # per-sequence criterion selection (aggregate score over clips), only over d>=0
    sel = {}
    for c in crit:
        sc = {d: np.mean([r[key(d)][c] for r in R]) for d in dls}
        sel[c] = max(dls, key=lambda d: sc[d])
        tot[c].append(ate[sel[c]] / ate[0])
    tot['oracle'].append(ate[best] / ate[0]); tot['fixed60'].append(ate[60e-6] / ate[0] if 60e-6 in ate else np.nan)
    print(line + ' | sel ' + ' '.join(f"{c}:{sel[c]*1e6:.0f}" for c in crit))
print('mean ATE ratio vs base: ' + ' '.join(f"{k}:{np.nanmean(v):.3f}" for k, v in tot.items()))
