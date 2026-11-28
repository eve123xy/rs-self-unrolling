"""Fig. 2, method overview. Run from the repository root: python figures/fig_method.py.
Method overview (single column): self-unrolling loop + consensus line-delay calibration + optional learned pre-correction."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Arc
import os, sys; sys.path.insert(0, os.path.dirname(__file__))
from make_figs import C, INK, INK2

fig, ax = plt.subplots(figsize=(7.2, 1.82))
ax.set_xlim(0.0, 12.0); ax.set_ylim(0.0, 4.15); ax.axis('off')


def box(x, y, w, h, txt, fc='white', ec=INK2, ls='-', fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.10,rounding_size=0.16', fc=fc, ec=ec, lw=1.05, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal')


def arr(x0, y0, x1, y1, col=INK2, ls='-', cs='arc3,rad=0'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=10, lw=1.0, color=col, ls=ls, connectionstyle=cs))


blue_l, orange_l, gray_l = '#e6f0fa', '#fae4d8', '#f3f4f4'

def frame(x, y, color, warped):
    ax.add_patch(Rectangle((x, y), 1.22, 1.42, fc='white', ec=color, lw=1.15))
    for k in range(5):
        yy = y + 0.20 + 0.22 * k
        ax.plot([x + 0.13, x + 1.09], [yy, yy], color='#c9cdd1', lw=0.45)
    for k in range(3):
        xx = x + 0.28 + 0.28 * k
        if warped:
            ax.plot([xx - 0.12, xx + 0.12], [y + 0.16, y + 1.26],
                color=color, lw=0.85)
        else:
            ax.plot([xx, xx], [y + 0.16, y + 1.26], color=color, lw=0.85)

frame(0.50, 1.39, C['orange'], True)
frame(0.78, 1.60, C['orange'], True)
ax.text(1.22, 3.25, 'RS frames', ha='center', fontsize=8.5,
    fontweight='bold', color=C['orange'])
ax.text(1.22, 0.98, 'rows come from different poses', ha='center',
    fontsize=7.2, color=INK2)

box(3.15, 1.53, 1.55, 1.22, 'Frozen\n3DFM', fc=gray_l,
    ec=INK2, bold=True, fs=8.5)
ax.text(3.93, 3.25, 'First pass', ha='center', fontsize=8.3,
    fontweight='bold', color=INK)

ax.add_patch(Arc((6.05, 2.14), 1.05, 1.05, theta1=35, theta2=330,
    color=C['blue'], lw=1.4))
arr(6.44, 2.49, 6.52, 2.70, col=C['blue'])
ax.text(6.05, 2.12, r'$\hat{\omega}_i$', fontsize=10.0,
    color=C['blue'], ha='center', va='center')
ax.text(6.05, 3.05, 'Inter-frame\nmotion', ha='center', fontsize=8.3,
    fontweight='bold', color=INK)
ax.text(6.05, 0.98, 'nearly RS-invariant', ha='center',
    fontsize=7.2, color=C['blue'])

box(7.62, 1.57, 1.58, 1.14, 'Classical\nrow unwarp',
    fc=blue_l, ec=C['blue'], bold=True, fs=8.1)
ax.text(8.41, 3.25, r'line delay $\delta$', ha='center',
    fontsize=8.1, color=C['blue'])
ax.text(8.32, 0.98, r'calibrate $\delta$ once', ha='center',
    fontsize=7.2, color=INK2)

frame(10.06, 1.49, C['blue'], False)
ax.text(10.67, 3.25, 'GS-like frames', ha='center', fontsize=8.5,
    fontweight='bold', color=C['blue'])
ax.text(10.76, 0.98, 'one pose per frame', ha='center',
    fontsize=7.2, color=INK2)

for x0, x1 in [(2.05, 3.12), (4.75, 5.46), (6.62, 7.59), (9.24, 10.03)]:
    arr(x0, 2.14, x1, 2.14)

ax.plot([10.67, 10.67, 3.93], [1.45, 0.44, 0.44],
    color=C['blue'], lw=1.0)
arr(3.93, 0.44, 3.93, 1.49, col=C['blue'])
ax.text(7.18, 0.44, 're-infer once', ha='center', va='center', fontsize=7.4,
    color=C['blue'], bbox=dict(fc='white', ec='none', pad=1.5))

os.makedirs('figures/out', exist_ok=True); fig.savefig('figures/out/method.pdf', bbox_inches='tight', pad_inches=0.05)
plt.close(fig)
print('ok')
