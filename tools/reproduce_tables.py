"""Recompute the numbers of the paper's main tables from the released results and compare them with the printed values.

usage (from the repository root):  python tools/reproduce_tables.py

No GPU, model or dataset is needed: every number is aggregated from results/ exactly as in the paper.
Values that differ from the paper by more than the printed rounding are flagged with (!)."""
import argparse, json, os, subprocess, sys
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results')
R = ap.parse_args().results
M4 = ['vggt', 'pi3', 'pi3x', 'da3']
NAME = dict(vggt='VGGT', pi3='pi3', pi3x='Pi3X', da3='DA3', cut3r='CUT3R')
MET = ['ate', 'rpe_trans', 'rpe_rot']
TOL = [6e-5, 6e-5, 6e-4]  # half a unit of the last printed digit
BAD = []


def load(f):
    return [json.loads(l) for l in open(os.path.join(R, f)) if l.startswith('{')]


def cell(tag, got, paper, tol, fmt='{:.4f}'):
    s = fmt.format(got)
    if abs(got - paper) > tol:
        BAD.append(f'{tag}: recomputed {s}, paper {paper}'); s += '(!)'
    return s


# ------------------------------------------------------------------ Table 1
print('Table 1  TUM RS-VI twin cameras: mean ATE (% of path) over all 303 clips of the 10 sequences')
print(f'  {"":7s} {"GS":>7s} {"RS":>7s} {"+gyro":>7s} {"+DFRSC":>7s} {"+ours":>7s}  RS penalty')
T1 = dict(vggt=(1.51, 2.61, 1.80, 1.91, 1.83), pi3=(1.38, 2.25, 1.41, 1.45, 1.45), pi3x=(1.13, 2.11, 1.29, 1.38, 1.30),
          da3=(1.51, 2.42, 1.65, 1.52, 1.66), cut3r=(4.42, 5.71, 4.62, 4.69, 4.59))
for m, paper in T1.items():
    A = load(f'rsvi_{m}.jsonl')
    D = {(r['seq'], r['s0']): r for r in load(f'dfr_rsvi_{m}.jsonl')}
    v = [np.mean([r[k]['ate_rel'] for r in A]) * 100 for k in ['cam0', 'cam1', 'cam1c']]      # GS cam, RS cam, gyro unwarp
    v.append(np.mean([D[(r['seq'], r['s0'])]['cam1d']['ate_rel'] for r in A]) * 100)            # DFRSC
    v.append(np.mean([r['cam1s2']['ate_rel'] for r in A]) * 100)                                 # self-unrolling, 2 iterations
    print(f'  {NAME[m]:7s} ' + ' '.join(f'{cell(f"T1 {m} col{i}", x, p, 0.0051, "{:.2f}"):>7s}' for i, (x, p) in enumerate(zip(v, paper)))
          + f'  +{100 * (v[1] / v[0] - 1):.0f}%')

# ------------------------------------------------------------------ Table 2
print('\nTable 2  standard pose protocol (90 frames, stride 3, dense velocity, two iterations), mean over sequences')
T2 = {('fr1', 45e-6): dict(vggt=((.0283, .0176, .687), (.0240, .0143, .498)), pi3=((.0338, .0138, .586), (.0290, .0104, .429)),
                           pi3x=((.0325, .0129, .596), (.0304, .0101, .447)), da3=((.0290, .0153, .655), (.0265, .0147, .617)),
                           cut3r=((.1810, .0487, 1.439), (.1861, .0471, 1.448))),
      ('dyn', 60e-6): dict(vggt=((.0115, .0098, .309), (.0083, .0065, .272)), pi3=((.0148, .0089, .308), (.0141, .0071, .277)),
                           pi3x=((.0108, .0080, .305), (.0092, .0058, .273)), da3=((.0144, .0110, .324), (.0113, .0078, .295)),
                           cut3r=((.0545, .0141, .462), (.0563, .0120, .411)))}
STD = {}
for (ds, dl), rows in T2.items():
    print(f'  TUM {ds}, consensus line delay {dl * 1e6:.0f} us/row        ATE   RPE-t  RPE-r')
    for m, (pb, po) in rows.items():
        A = load(f'c3_{ds}.jsonl' if m == 'cut3r' else f'stdD_{ds}_{m}.jsonl')
        base = [np.mean([r['d0_it0'][k] for r in A]) for k in MET]
        ours = [np.mean([r[f'd{dl:g}_it2'][k] for r in A]) for k in MET]
        STD[(ds, m)] = (base, ours)
        print(f'    {NAME[m]:6s} base  ' + ' '.join(cell(f'T2 {ds} {m} base {k}', x, p, t) for x, p, t, k in zip(base, pb, TOL, MET)))
        print(f'    {"":6s} +ours ' + ' '.join(cell(f'T2 {ds} {m} ours {k}', x, p, t) for x, p, t, k in zip(ours, po, TOL, MET))
              + '   ' + ' '.join(f'{100 * (x / y - 1):+.0f}%' for x, y in zip(ours, base)))

# ------------------------------------------------------------------ Table 3 and bias gain (analysis scripts of the paper)
print('\nTable 3  BS-RSC (reference = same model on the GS twin), python src/ana_bsrsc.py results/bsrsc')
out = subprocess.run([sys.executable, 'src/ana_bsrsc.py', os.path.join(R, 'bsrsc')], capture_output=True, text=True).stdout
T3 = dict(vggt=(3.88, 2.89, 2.89, .054, .047, .053), pi3=(3.97, 2.32, 2.06, .062, .037, .030), pi3x=(4.50, 2.23, 2.22, .044, .027, .021),
          da3=(5.06, 4.36, 4.04, .070, .067, .052), cut3r=(4.36, 3.42, 2.85, .105, .065, .065))
rows = {}
for line in out.splitlines():
    p = line.split()
    if len(p) >= 6 and p[0] in T3 and p[1] in ('raw', 'ours', 'DFRSC'):
        k = 'raw' if p[1] == 'raw' else p[1]; vals = p[-4:]
        rows.setdefault(p[0], {})[k] = (float(vals[0]), float(vals[2]))
    if line.startswith('consensus'): print('  ' + line[:110])
for m, paper in T3.items():
    if m not in rows: print(f'  {NAME[m]:6s} (not in analysis output)'); continue
    r = rows[m]; got = [r['raw'][0], r['ours'][0], r['DFRSC'][0], r['raw'][1], r['ours'][1], r['DFRSC'][1]]
    print(f'  {NAME[m]:6s} ATE% ' + ' '.join(cell(f'T3 {m} ate', x, p, 0.0051, '{:.2f}') for x, p in zip(got[:3], paper[:3]))
          + '   AbsRel ' + ' '.join(cell(f'T3 {m} absrel', x, p, 0.0006, '{:.3f}') for x, p in zip(got[3:], paper[3:])))
print('\nBias gain b (Fig. 6, appendix B), python src/ana_gain.py results/gain_*.jsonl')
B = dict(vggt=0.046, pi3=0.026, pi3x=0.015, da3=0.054)
for m, p in B.items():
    line = subprocess.run([sys.executable, 'src/ana_gain.py', os.path.join(R, f'gain_{m}.jsonl')], capture_output=True, text=True).stdout.strip()
    b = float(line.split('b=')[1].split()[0])
    print(f'  {NAME[m]:6s} b = {cell(f"gain {m}", b, p, 0.0006, "{:+.3f}")}   ({line.split("b=")[1].split("|")[0].strip()})')

# ------------------------------------------------------------------ Table 4
print('\nTable 4  DFRSC -> self-unrolling cascade, mean of the four multi-view models')
T4 = {('fr1', 15e-6): ((.0309, .0149, .631), (.0275, .0124, .498), (.0246, .0122, .516), (.0239, .0114, .479)),
      ('dyn', 45e-6): ((.0129, .0094, .312), (.0107, .0068, .279), (.0110, .0078, .294), (.0102, .0066, .276))}
for (ds, dl), paper in T4.items():
    rows = {'base': [], 'ours': [], 'DFRSC': [], 'DFRSC+ours': []}
    for m in M4:
        base, ours = STD[(ds, m)]; C = load(f'casc_tum_{ds}_{m}.jsonl')
        it = max(int(k.split('_it')[1]) for k in C[0] if k.startswith(f'd{dl:g}_it'))
        rows['base'].append(base); rows['ours'].append(ours)
        rows['DFRSC'].append([np.mean([r['d0_it0'][k] for r in C]) for k in MET])
        rows['DFRSC+ours'].append([np.mean([r[f'd{dl:g}_it{it}'][k] for r in C]) for k in MET])
    print(f'  TUM {ds} (residual delay selected by consensus: {dl * 1e6:.0f} us/row)')
    for (name, v), p in zip(rows.items(), paper):
        print(f'    {name:11s} ' + ' '.join(cell(f'T4 {ds} {name} {k}', x, q, t) for x, q, t, k in zip(np.mean(v, 0), p, TOL, MET)))

# ------------------------------------------------------------------ Table 5
print('\nTable 5  ablations on TUM fr1 with pi3 (delay 45 us/row, two iterations)')
T5 = [('no unrolling', 'stdD_fr1_pi3', 'd0_it0', (.0338, .0138, .586)), ('ours, sparse velocity', 'std_fr1_pi3', 'd4.5e-05_it2', (.0300, .0115, .490)),
      ('ours, dense velocity', 'stdD_fr1_pi3', 'd4.5e-05_it2', (.0290, .0104, .429)), ('ours, 6-DoF, sparse', 'std6_fr1_pi3', 'd4.5e-05_it2', (.0294, .0112, .486)),
      ('dense velocity from RAFT', 'flow_fr1_pi3', 'd4.5e-05_it2', (.0293, .0105, .444))]
for name, f, k, paper in T5:
    A = load(f + '.jsonl')
    print(f'    {name:25s} ' + ' '.join(cell(f'T5 {name} {m}', np.mean([r[k][m] for r in A]), p, t) for m, p, t in zip(MET, paper, TOL)))

# ------------------------------------------------------------------ Table 6
print('\nTable 6  runtime of a 90-frame clip (results/runtime/)')
T = json.load(open(os.path.join(R, 'runtime', 'runtime_a100pcie.json')))
T2r = json.load(open(os.path.join(R, 'runtime', 'runtime2_a100sxm4.json')))
for m in ['pi3', 'vggt']:
    b = T[f'{m}_base']; f = lambda k: f'{T[f"{m}_{k}"]:.1f} s ({T[f"{m}_{k}"] / b:.1f}x)'
    print(f'  {NAME[m]:5s} base {b:.1f} s | 1 it {f("self1")} | 2 it {f("self2")} | 1 it + nbrs {f("self1_dense")}'
          f' | 2 it + nbrs ({T2r[m + "_self2_dense"] / T2r[m + "_base"]:.1f}x, separate run)')
print(f'  DFRSC {T["dfrsc_90frames"]:.1f} s; CPU unwarp {1000 * T["unwarp_per_frame_cpu"]:.0f} ms/frame; {T["gpu"]} / {T2r["gpu"]}')

print('\n' + ('All checked values match the paper.' if not BAD else f'{len(BAD)} mismatches:\n  ' + '\n  '.join(BAD)))
sys.exit(1 if BAD else 0)
