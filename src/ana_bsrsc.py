"""BS-RSC summary: consensus line delay (mean relative depth-consistency gain over models x sequences, delta=0 included),
then per model raw RS / self-unrolling @consensus / DFRSC vs the GS-input reference."""
import json, glob, os, sys, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/bsrsc'
R = {}
for f in sorted(glob.glob(f'{D}/bsrsc_*_*.jsonl')):
    m = os.path.basename(f).split('_')[1]
    for l in open(f):
        r = json.loads(l); R.setdefault(m, {})[r['seq']] = r
models = [m for m in ['vggt', 'pi3', 'pi3x', 'da3'] if m in R]
dl = [k for k in next(iter(R[models[0]].values())) if k.startswith('d') and k not in ('dfrsc',)]
gain = lambda r, k: (r[k]['depth_cons'] - r['d0']['depth_cons']) / abs(r['d0']['depth_cons'])
G = {k: np.mean([np.mean([gain(r, k) for r in R[m].values()]) for m in models]) for k in dl}
per = {m: max(dl, key=lambda k: np.mean([gain(r, k) for r in R[m].values()])) for m in models}
cons = max(dl, key=G.get)
print('n seqs', {m: len(R[m]) for m in models}); print('consensus gains', {k: f'{100*v:+.1f}%' for k, v in G.items()}, '->', cons, '| single-model picks', per)
print(f"{'model':6s} {'stream':10s} ATE%   RPEr   AbsRel  d1")
for m in models + [m for m in ['cut3r'] if m in R]:  # CUT3R (streaming) is evaluated at the consensus of the multi-view models
    keys = next(iter(R[m].values()))
    for k, lab in [('d0', 'raw RS'), (cons, 'ours'), ('dfrsc', 'DFRSC')] + [(k, 'grid ' + k) for k in dl if k not in ('d0', cons) and k in keys]:
        g = lambda x: np.mean([r[k][x] for r in R[m].values()])
        print(f"{m:6s} {lab:10s} {100*g('ate_rel'):.2f}  {g('rpe_rot'):.3f}  {g('absrel'):.4f}  {g('d1'):.3f}")
