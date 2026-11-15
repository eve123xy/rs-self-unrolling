"""Method overview (single column): self-unrolling loop + consensus line-delay calibration + optional learned pre-correction."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from make_figs import C, INK, INK2

fig, ax = plt.subplots(figsize=(3.4, 1.75)); ax.set_xlim(0, 10); ax.set_ylim(0.45, 5.15); ax.axis('off')


def box(x, y, w, h, txt, fc='white', ec=INK2, ls='-', fs=5.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.15', fc=fc, ec=ec, lw=0.8, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal')


def arr(x0, y0, x1, y1, col=INK2, ls='-', cs='arc3,rad=0'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=0.8, color=col, ls=ls, connectionstyle=cs))


blue_l, orange_l = '#dbe8f8', '#fbe1d6'
box(0.05, 2.3, 1.45, 1.0, 'RS\nframes', fc=orange_l)
box(2.0, 2.3, 1.6, 1.0, 'frozen\n3DFM $f$', fc='#eeeeec', bold=True)
box(4.0, 2.3, 2.1, 1.0, r'poses $\rightarrow$' + '\n' + r'velocity $\hat{\omega}_i$ (3)', fc=blue_l, fs=5.2)
box(6.5, 2.3, 1.75, 1.0, 'row-wise\nunwarp (4)', fc=blue_l)
box(8.65, 2.3, 1.35, 1.0, 'GS-like\nframes', fc='white')
arr(1.5, 2.8, 2.0, 2.8); arr(3.6, 2.8, 4.0, 2.8); arr(6.1, 2.8, 6.5, 2.8); arr(8.25, 2.8, 8.65, 2.8)
arr(9.32, 2.3, 2.8, 2.3, col=C['blue'], cs='arc3,rad=-0.3')  # re-infer with the same frozen model
ax.text(6.05, 0.75, 're-infer with the same $f$ (one iteration suffices, Sec. 3.3)', ha='center', fontsize=5.4, color=C['blue'])
box(5.55, 4.05, 3.65, 0.95, r'line delay $\delta$ from' + '\nconsensus calibration (6)', fc='#fff4d6')
arr(7.37, 4.05, 7.37, 3.3)
box(0.05, 4.05, 3.45, 0.95, 'optional: learned RS correction\n' + r'(then residual $\hat{\delta}$)', fc='white', ls='--', fs=5.2)
arr(0.75, 4.05, 0.75, 3.3, ls='--')
fig.savefig('paper/fig/method.pdf', bbox_inches='tight'); plt.close(fig); print('ok')
