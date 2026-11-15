"""Leave-one-sequence-out consensus calibration (TUM dense runs, BS-RSC). For every held-out sequence, the line delay is
chosen by multi-model consensus (mean relative depth-consistency gain vs delta=0) on the OTHER sequences only, then the
held-out sequence is evaluated at that delay. Compared with the all-sequence consensus used in the paper."""
import json, glob, numpy as np
M = ['vggt', 'pi3', 'pi3x', 'da3']
def loso(R, keys, base, metrics, it_suffix=''):
    seqs = sorted(set.intersection(*[set(R[m]) for m in M]))
    gain = lambda m, q, k: (R[m][q][k]['depth_cons'] - R[m][q][base]['depth_cons']) / abs(R[m][q][base]['depth_cons'])
    G = lambda S: {k: np.mean([np.mean([gain(m, q, k) for q in S]) for m in M]) for k in keys}
    glob_k = max(keys, key=G(seqs).get); picks = {}
    for q in seqs:
        g = G([s for s in seqs if s != q]); picks[q] = max(keys, key=g.get)
    out = {}
    for m in M:
        out[m] = {x: (np.mean([R[m][q][picks[q]][x] for q in seqs]), np.mean([R[m][q][glob_k][x] for q in seqs]), np.mean([R[m][q][base][x] for q in seqs])) for x in metrics}
    return glob_k, picks, out
for ds in ['fr1', 'dyn']:
    R = {m: {r['seq']: r for r in map(json.loads, open(f'results/stdD_{ds}_{m}.jsonl'))} for m in M}
    keys = ['d0_it0'] + [k for k in next(iter(R['pi3'].values())) if k.endswith('_it2')]
    gk, picks, out = loso(R, keys, 'd0_it0', ['ate', 'rpe_trans', 'rpe_rot'])
    print(f'TUM {ds}: all-seq consensus {gk}; LOSO picks', {q[-12:]: p for q, p in picks.items()})
    for m in M: print('  ', m, ' '.join(f"{x}: LOSO {v[0]:.4f} all {v[1]:.4f} base {v[2]:.4f}" for x, v in out[m].items()))
R = {m: {r['seq']: r for f in glob.glob(f'results/bsrsc/bsrsc_{m}_*.jsonl') for r in map(json.loads, open(f))} for m in M}
keys = [k for k in next(iter(R['pi3'].values())) if k.startswith('d') and k != 'dfrsc']
gk, picks, out = loso(R, keys, 'd0', ['ate_rel', 'absrel'])
from collections import Counter
print('BS-RSC: all-seq consensus', gk, '; LOSO picks', Counter(picks.values()))
for m in M: print('  ', m, ' '.join(f"{x}: LOSO {v[0]:.4f} all {v[1]:.4f} base {v[2]:.4f}" for x, v in out[m].items()))
# disjoint split: calibrate on val, test on test (and vice versa)
for a, b in [('val', 'test'), ('test', 'val')]:
    Sa = [q for q in R['pi3'] if q.startswith(a)]; g = {k: np.mean([np.mean([(R[m][q][k]['depth_cons'] - R[m][q]['d0']['depth_cons']) / abs(R[m][q]['d0']['depth_cons']) for q in Sa]) for m in M]) for k in keys}
    print(f'BS-RSC calibrate on {a} -> {max(keys, key=g.get)}')
