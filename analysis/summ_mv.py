import json, sys, numpy as np
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f) if l.startswith('{')]
    if not R: print(f, 'empty'); continue
    ks = [k for k in R[0] if k.startswith('d')]
    print(f'{f}: {len(R)} seqs')
    for k in ks:
        print('   %-8s Acc %.4f (med %.4f)  Comp %.4f (med %.4f)  NC %.4f' % (k, *[np.mean([r[k][m] for r in R]) for m in ['acc', 'acc_med', 'comp', 'comp_med', 'nc']]))
