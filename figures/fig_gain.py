"""Figure 6: bias gain of the angular velocity estimate.

Residual rolling shutter injected into the input (x axis) against the resulting change in the
model's own angular velocity estimate (y axis). Full leakage would follow the diagonal; the
slope is the bias gain b. Run from the repository root:  python figures/fig_gain.py
"""
import os
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys; sys.path.insert(0, os.path.dirname(__file__))
from make_figs import C, INK, INK2

M = [('vggt', 'VGGT', C['orange']), ('pi3', r'$\pi^3$', C['blue']), ('pi3x', 'Pi3X', C['aqua']), ('da3', 'DA3', C['yellow'])]
fig, ax = plt.subplots(figsize=(3.3, 2.05))
lim = 0
for key, lab, col in M:
    R = [json.loads(l) for l in open(f'results/gain_{key}.jsonl')]
    al = [k for k in R[0] if k.startswith('a') and k != 'a0']
    E = np.concatenate([np.concatenate([float(k[1:]) * np.array(r['omega_true']).ravel() for k in al]) for r in R])
    D = np.concatenate([np.concatenate([(np.array(r[k]) - np.array(r['a0'])).ravel() for k in al]) for r in R])
    b = (D @ E) / (E @ E)
    edges = np.quantile(E, np.linspace(0.02, 0.98, 13)); mid = 0.5 * (edges[1:] + edges[:-1])
    mean = [D[(E >= lo) & (E < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    ax.plot(mid, mean, color=col, marker='o', ms=3.5, lw=1.4, label=f'{lab} ($b$={b:.3f})', zorder=3)
    lim = max(lim, np.abs(edges).max())
ax.plot([-lim, lim], [-lim, lim], color=INK2, ls='--', lw=0.9, zorder=1)
ax.text(0.55 * lim, 0.72 * lim, 'full leakage\n($b$=1)', fontsize=6.5, color=INK2, ha='center')
ax.axhline(0, color=INK2, lw=0.6, zorder=0)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel(r'residual RS in the input, $\alpha\,\omega$ (rad/s)', fontsize=7.5)
ax.set_ylabel(r'$\Delta$ model velocity (rad/s)', fontsize=7.5)
ax.tick_params(labelsize=6.5)
ax.legend(fontsize=6.3, frameon=False, loc='lower right', handlelength=1.2)
fig.tight_layout(); os.makedirs('figures/out', exist_ok=True); fig.savefig('figures/out/gain.pdf', bbox_inches='tight'); plt.close(fig); print('ok')
