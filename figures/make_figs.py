"""Figures 1, 3 and 5 of the paper (vector PDF).

Run from the repository root:  python figures/make_figs.py
Output: figures/out/*.pdf

Each model uses a fixed colour together with a distinct marker and line style,
so that all curves remain distinguishable in greyscale print."""
import json, glob, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100')
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6, 'lines.linewidth': 1.6, 'lines.markersize': 4.5, 'legend.frameon': False})


def load(f):
    return [json.loads(l) for l in open(f) if l.startswith('{')]


def fig_dose(src='results', tag=''):
    """Fig. 3: 4 models, 2x2 panels; DFRSC for pi3/vggt comes from the separate rs_synth_dfr_* runs (same clips, merged by s0)."""
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.6))
    for ax, (m, title) in zip(axs.flat, [('pi3', r'$\pi^3$'), ('pi3x', 'Pi3X'), ('vggt', 'VGGT'), ('da3', 'DA3')]):
        B = {r['s0']: r for r in load(f'{src}/rs_synth{tag}_seq1_{m}.jsonl')}
        try: D = {r['s0']: r for r in load(f'{src}/rs_synth_dfr_seq1_{m}.jsonl')} if not tag else B
        except FileNotFoundError: D = B
        if not any('RSx1_dfrsc' in r for r in D.values()): D = B
        ks = [k for k in B if k in D]; mults = [1, 2, 4, 8]
        g = lambda R, k: np.mean([R[s][k]['ate_rel'] for s in ks]) * 100
        ax.plot(mults, [g(B, f'RSx{x}') for x in mults], color=C['orange'], marker='o', ms=5, ls='-', label='rolling shutter (input)')
        ax.plot(mults, [g(D, f'RSx{x}_dfrsc') for x in mults], color=C['yellow'], marker='D', ms=4.5, ls='-', label='+ DFRSC (learned RSC)')
        ax.plot(mults, [g(B, f'RSx{x}_self2') for x in mults], color=C['blue'], marker='s', ms=5, ls='-', label='+ self-unrolling (ours, no IMU)')
        ax.plot(mults, [g(B, f'RSx{x}_oracle') for x in mults], color=C['aqua'], marker='^', ms=5, ls='--', label='+ gyroscope unrolling (oracle)')
        ax.axhline(g(B, 'GS'), color=INK2, lw=1.1, ls=':', label='global shutter (same camera)')
        ax.set_xscale('log', base=2); ax.set_xticks(mults); ax.set_xticklabels([f'×{x}' for x in mults]); ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=9); ax.set_title(title, fontsize=11, color=INK); ax.set_ylabel('ATE (% of path)', fontsize=9.5)
    fig.supxlabel('rolling-shutter strength (line delay × real sensor)', fontsize=10)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.14), fontsize=9, frameon=False)
    fig.tight_layout(); fig.savefig(f'figures/out/dose{tag}.pdf', bbox_inches='tight'); plt.close(fig)


def fig_delay():
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    for m, col, mk, lab in [('pi3', C['blue'], 'o', r'$\pi^3$'), ('vggt', C['orange'], 's', 'VGGT')]:
        ratios = {}
        for f in sorted(glob.glob(f'results/sweeps/sw_*_{m}.jsonl')):
            R = load(f); it = max(int(k.split('_it')[1]) for k in R[0] if '_it' in k)
            dls = sorted({float(k[1:].split('_it')[0]) for k in R[0] if k.startswith('d') and '_it' in k})
            base = np.mean([r['d0_it0']['ate'] for r in R])
            for d in dls:
                k = f'd{d:g}_it{0 if d == 0 else it}'; ratios.setdefault(d, []).append(np.mean([r[k]['ate'] for r in R]) / base)
        ds = sorted(ratios); y = [np.mean(ratios[d]) * 100 - 100 for d in ds]
        ax.plot(np.array(ds) * 1e6, y, color=col, marker=mk, label=lab)
    ax.axhline(0, color=INK2, lw=0.8, ls=':'); ax.axvline(0, color=GRID, lw=0.8)
    ax.set_xlabel(r'assumed line delay $\delta$ ($\mu$s / row)'); ax.set_ylabel(r'$\Delta$ATE vs. no unrolling (%)'); ax.set_ylim(-55, 38)
    ax.annotate('wrong sign hurts', xy=(-28, 31), fontsize=7, color=INK2, ha='left')
    ax.annotate('flat optimum 45–75 µs/row\n(≈22–36 ms Kinect readout)', xy=(62, -53), fontsize=7, color=INK2, ha='center')
    ax.legend(loc='upper right', fontsize=7.5, bbox_to_anchor=(1.0, 0.92))
    fig.tight_layout(); fig.savefig('figures/out/delay.pdf', bbox_inches='tight'); plt.close(fig)


def fig_speed():
    """RS penalty vs angular speed on TUM RS-VI (binned), base RS vs self-unrolled, ratio to the GS twin camera."""
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    bins = np.array([0, 40, 60, 80, 110, 200])
    for m, col, mk, lab in [('pi3', C['blue'], 'o', r'$\pi^3$'), ('vggt', C['orange'], 's', 'VGGT'), ('pi3x', C['aqua'], '^', 'Pi3X')]:
        R = load(f'rsvi_{m}.jsonl'); sp = np.array([r['cam0']['angspeed'] for r in R])
        rs = np.array([r['cam1']['ate_rel'] / r['cam0']['ate_rel'] for r in R]); us = np.array([r['cam1s2']['ate_rel'] / r['cam0']['ate_rel'] for r in R])
        cx, yr, yu = [], [], []
        for a, b in zip(bins[:-1], bins[1:]):
            k = (sp >= a) & (sp < b)
            if k.sum() < 5: continue
            cx.append(np.median(sp[k])); yr.append(np.median(rs[k])); yu.append(np.median(us[k]))
        ax.plot(cx, yr, color=col, marker=mk, ls='-', label=f'{lab} RS input')
        ax.plot(cx, yu, color=col, marker=mk, ls='--', mfc='white', label=f'{lab} + ours')
    ax.axhline(1, color=INK2, lw=0.8, ls=':')
    ax.set_xlabel(r'camera rotation speed ($^\circ$/s)'); ax.set_ylabel('ATE ratio to GS twin camera')
    ax.legend(fontsize=6.3, ncol=2, loc='upper left')
    fig.tight_layout(); fig.savefig('figures/out/speed.pdf', bbox_inches='tight'); plt.close(fig)







TEASER_GS_ATE_CM = {'teaser_seq10_870': 1.43, 'teaser_seq9_330': 1.94}  # from dump_teaser.py logs (GS cam vs its own GT)


def fig_teaser(clip='results/teaser/teaser_seq10_870'):
    """(a,b) one TUM RS-VI clip reconstructed by pi3 from RS input and after self-unrolling, coloured by distance to the GS-twin
    reconstruction; (c) ATE of all four models on all of TUM RS-VI (Tab. causal): GS camera / RS camera / RS + self-unrolling."""
    from scipy.spatial import cKDTree
    import matplotlib.gridspec as gridspec
    z = np.load(clip + '.npz'); gt = z['gt_cam']; c = gt.mean(0)
    P = z['gs_pts'] - c; U, S, Vt = np.linalg.svd(np.cov(P.T)); R = U
    tree = cKDTree(z['gs_pts'])
    ate = {k: np.sqrt(((z[k + '_cam'] - gt) ** 2).sum(1).mean()) * 100 for k in ['rs', 'ours']}
    fig = plt.figure(figsize=(7.0, 2.9)); gs_ = gridspec.GridSpec(1, 5, width_ratios=[1, 1, 0.04, 0.62, 1.25], wspace=0.12)
    axs = [fig.add_subplot(gs_[0, k]) for k in (0, 1)]
    for ax, k, t in zip(axs, ['rs', 'ours'], ['(a) RS input', '(b) + self-unrolling']):
        d = tree.query(z[k + '_pts'])[0]; p = (z[k + '_pts'] - c) @ R
        sc = ax.scatter(p[:, 0], p[:, 1], c=np.clip(d * 100, 0, 5), cmap='magma_r', s=0.15, linewidths=0, vmin=0, vmax=5, rasterized=True)
        g = (gt - c) @ R; q = (z[k + '_cam'] - c) @ R
        ax.plot(g[:, 0], g[:, 1], color=INK, ls='--', lw=0.9); ax.plot(q[:, 0], q[:, 1], color=C['blue'], lw=1.4)
        ax.set_title(f'{t}\ncamera {ate[k]:.1f} cm\ngeometry {np.median(d) * 100:.1f} cm', fontsize=9.1, color=INK)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values(): sp.set_visible(False)
    cax = fig.add_subplot(gs_[0, 2]); cb = fig.colorbar(sc, cax=cax); cax.set_title('cm', fontsize=9.1); cb.ax.tick_params(labelsize=8.4)
    ax = fig.add_subplot(gs_[0, 4]); M = ['VGGT', r'$\pi^3$', 'Pi3X', 'DA3']
    V = {'GS camera': [1.51, 1.38, 1.13, 1.51], 'RS camera': [2.61, 2.25, 2.11, 2.42], 'RS + ours': [1.83, 1.45, 1.30, 1.66]}
    col = {'GS camera': '#b9b8b3', 'RS camera': C['orange'], 'RS + ours': C['blue']}; x = np.arange(4); w = 0.26
    for o, (k, v) in zip([-w, 0, w], V.items()):
        ax.bar(x + o, v, w - 0.03, color=col[k], label=k, zorder=3)
    for xi, (a_, pct) in enumerate(zip(V['RS camera'], [73, 64, 86, 60])):  # RS penalty as in Tab. causal (unrounded ratios)
        ax.text(xi, a_ + 0.05, f'+{pct}%', ha='center', va='bottom', fontsize=8.4, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(M, fontsize=9.8); ax.set_ylabel('ATE (% of path)', fontsize=9.8); ax.tick_params(axis='y', labelsize=8.4)
    ax.set_ylim(0, 4.3); ax.grid(axis='x', visible=False)
    ax.set_title('(c) TUM RS-VI, all 10 sequences', fontsize=9.8, color=INK)
    ax.legend(fontsize=8.4, frameon=False, loc='upper center', ncol=1, handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)
    fig.savefig('figures/out/teaser.pdf', bbox_inches='tight', dpi=300); plt.close(fig)

if __name__ == '__main__':
    os.makedirs('figures/out', exist_ok=True)
    fig_dose(); fig_delay(); fig_teaser(); print('figs ok')
