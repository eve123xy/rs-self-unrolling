import json, sys, numpy as np
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f) if l.startswith('{')]
    als = sorted(float(k[1:]) for k in R[0] if k.startswith('a') and k[1:].replace('.', '').isdigit())
    E, Rr = [], []
    for r in R:
        wt = np.array(r['omega_true']); ref = np.array(r['a0'])
        for al in als:
            if al == 0: continue
            E.append(np.array(r[f'a{al:g}']) - ref); Rr.append(al * wt)
    E = np.concatenate(E); Rr = np.concatenate(Rr)
    b = float((E * Rr).sum() / (Rr * Rr).sum())
    B, *_ = np.linalg.lstsq(Rr, E, rcond=None)
    ratio = np.linalg.norm(np.concatenate([np.array(r['a0']) for r in R]) - np.concatenate([np.array(r['omega_true']) for r in R]), axis=1).mean() / np.linalg.norm(np.concatenate([np.array(r['omega_true']) for r in R]), axis=1).mean()
    gsr = np.linalg.norm(np.concatenate([np.array(r['gs']) for r in R]) - np.concatenate([np.array(r['omega_true']) for r in R]), axis=1).mean() / np.linalg.norm(np.concatenate([np.array(r['omega_true']) for r in R]), axis=1).mean()
    print(f'{f}: clips={len(R)} scalar gain b={b:+.3f}  (fixed-point error factor |b| per iter) | B^T=\n{np.round(B.T,3)}\n   rel. omega error at perfect unwarp {ratio:.3f}, on true GS {gsr:.3f}')
