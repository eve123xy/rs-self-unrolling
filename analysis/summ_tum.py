import json, sys, numpy as np, collections
R=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
ks=[k for k in R[0] if k.startswith('d')]
print(sys.argv[1],'n',len(R),'angspeed med %.0f deg/s'%np.median([r['angspeed'] for r in R]))
for k in ks: print('  %-14s ATE med %.4f mean %.4f m | RPErot %.3f'%(k,np.median([r[k]['ate'] for r in R]),np.mean([r[k]['ate'] for r in R]),np.mean([r[k]['rpe_rot'] for r in R])))
