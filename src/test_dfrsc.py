"""Sanity check of the DFRSC wrapper: synthetic RS (gyro omega x mult) on GS cam0 triplets of TUM RS-VI.
PSNR to the true GS middle frame: raw RS vs DFRSC (3 ckpts) vs gyro unwarp. Also saves one example."""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np, cv2, yaml
sys.path.insert(0, ROOT + '/src')
from rs_eval import load_cam, undist_maps, load_gyro, rs_unwarp
from rs_synth import rs_synth, LD
from dfrsc_wrap import correct, DIR
seq = ROOT + '/data/tumrs/dataset-seq1'
cal = yaml.safe_load(open(ROOT + '/data/tumrs/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml'))
t0, f0 = load_cam(seq, 'cam0'); maps = undist_maps(cal, 'cam0', None); g_t, g_w = load_gyro(seq)
c = cal['cam0']; fx, fy, cx, cy = c['intrinsics']; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); R = np.array(c['T_cam_imu'])[:3, :3]
w = lambda t: R @ np.array([np.interp(t, g_t, g_w[:, k]) for k in range(3)])
psnr = lambda a, b: 10 * np.log10(255 ** 2 / max(np.mean((a.astype(float) - b.astype(float)) ** 2), 1e-9))
cks = ['bsrsc', 'fastecrs', 'carlars']
for mult in [1, 4]:
    P = {k: [] for k in ['rs', 'gyro'] + cks}
    for i in range(200, len(t0) - 1, 150):
        gs = [cv2.remap(cv2.imread(f0[j], cv2.IMREAD_GRAYSCALE), maps[0], maps[1], cv2.INTER_LINEAR) for j in (i - 1, i, i + 1)]
        rs = [rs_synth(g, K, w(t0[j]), mult * LD) for g, j in zip(gs, (i - 1, i, i + 1))]
        m = np.zeros_like(gs[1], bool); m[40:-40, 40:-40] = True  # ignore borders
        P['rs'].append(psnr(rs[1][m], gs[1][m])); P['gyro'].append(psnr(rs_unwarp(rs[1], K, w(t0[i]), mult * LD)[m], gs[1][m]))
        for k in cks:
            o = correct(*[cv2.cvtColor(x, cv2.COLOR_GRAY2RGB) for x in rs], ckpt=f'{DIR}/ckpt/dfrsc_3f_{k}.pth')[..., 0]
            P[k].append(psnr(o[m], gs[1][m]))
            if mult == 4 and i == 200 + 150 * 3: cv2.imwrite(f'{ROOT}/dfrsc_ex_{k}.png', np.hstack([rs[1], o, gs[1]]))
    print('mult', mult, 'n', len(P['rs']), {k: round(float(np.mean(v)), 2) for k, v in P.items()}, flush=True)
