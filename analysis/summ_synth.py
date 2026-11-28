import json, sys, numpy as np
R=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
ks=[k for k in R[0] if k=='GS' or k.startswith('RS')]
print(sys.argv[1],'n',len(R),'angspeed med %.0f deg/s'%np.median([r['angspeed'] for r in R]))
for k in ks: print('  %-14s ATErel med %.4f mean %.4f | RRE %.3f'%(k,np.median([r[k]['ate_rel'] for r in R]),np.mean([r[k]['ate_rel'] for r in R]),np.median([r[k]['rre'] for r in R])))
