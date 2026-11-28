import json, sys, numpy as np, collections
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f) if l.startswith('{')]
    if not R: print(f, 'empty'); continue
    ks = [k for k in R[0] if k.startswith('cam')]
    print(f'{f}: {len(R)} clips, {len(set(r["seq"] for r in R))} seqs')
    for k in ks:
        print('   %-7s ATErel %.4f  RRE %.3f' % (k, np.mean([r[k]['ate_rel'] for r in R]), np.mean([r[k]['rre'] for r in R])))
    by = collections.defaultdict(list)
    for r in R: by[r['seq']].append(r)
    for s, rr in sorted(by.items(), key=lambda x: int(x[0].split('seq')[1])):
        last = [k for k in ks if k.startswith('cam1s')][-1]
        print('      %-14s GS %.4f RS %.4f gyro %.4f self %.4f  ang %.0f deg/s' % (s, *[np.mean([r[k]['ate_rel'] for r in rr]) for k in ['cam0', 'cam1', 'cam1c', last]], np.mean([r['cam0']['angspeed'] for r in rr])))
