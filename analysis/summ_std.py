import json, sys, numpy as np
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f) if l.startswith('{')]
    if not R: print(f, 'empty'); continue
    dls = sorted({float(k[1:].split('_it')[0]) for k in R[0] if k.startswith('d') and '_it' in k}); it = max(int(k.split('_it')[1]) for k in R[0] if '_it' in k)
    key = lambda d: f'd{d:g}_it{0 if d == 0 else it}'
    avg = lambda d, m: np.mean([r[key(d)][m] for r in R])
    pooled = {d: avg(d, 'depth_cons') for d in dls}; dsel = max(dls, key=lambda d: pooled[d])
    print(f'{f}  ({len(R)} seqs)  self-calibrated delay (pooled depth_cons): {dsel*1e6:.0f}us')
    for d in dls:
        tag = 'base     ' if d == 0 else f'unroll {d*1e6:3.0f}'
        print(f'   {tag}  ATE {avg(d,"ate"):.4f}  RPE-t {avg(d,"rpe_trans"):.4f}  RPE-r {avg(d,"rpe_rot"):.3f}' + ('   <= selected' if d == dsel else ''))
    for r in R:
        print(f'      {r["seq"][14:]:28s} ATE base {r[key(0)]["ate"]:.4f} -> sel {r[key(dsel)]["ate"]:.4f}')
