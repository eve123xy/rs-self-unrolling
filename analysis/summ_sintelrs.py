import json, sys, numpy as np
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f) if l.startswith('{')]
    if not R: print(f, 'empty'); continue
    ks = [k for k in R[0] if k == 'GS' or k.startswith('RS')]
    print(f'{f}: {len(R)} seqs, median ang speed {np.median([r["angspeed"] for r in R]):.0f} deg/s')
    for k in ks:
        print('   %-12s ATE %.4f RPE-r %.3f | depth AbsRel %.4f  d<1.25 %.3f' % (k, *[np.mean([r[k][m] for r in R]) for m in ['ate', 'rpe_rot', 'absrel', 'd125']]))
