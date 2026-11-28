"""Standard pose protocol (MonST3R / CUT3R / pi3 'relpose-distance'): 90 frames = first 270 associated frames at stride 3,
ATE (Sim3 rmse), RPE-trans / RPE-rot (delta=1, all_pairs, Sim3, rmse) via evo -- identical settings to pi3 eval branch.
Methods: base model and training-free self-unrolling at given line delays (+ GT-free depth_cons score).
usage: python std_eval.py --dataset tum_dyn --model pi3 --delays 0,45e-6,60e-6,75e-6 --out runs/std_tumdyn_pi3.jsonl"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, glob, json, copy, numpy as np, cv2
sys.path.insert(0, ROOT + '/src')
from unroll import self_unroll, scores
from evo.core.trajectory import PoseTrajectory3D
import evo.main_ape as main_ape, evo.main_rpe as main_rpe
from evo.core.metrics import PoseRelation, Unit
from scipy.spatial.transform import Rotation as Rot

DATA = ROOT + '/data'
K_FR = {'freiburg1': (np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]]), np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])),
        'freiburg2': (np.array([[520.9, 0, 325.1], [0, 521.0, 249.7], [0, 0, 1]]), np.array([0.2312, -0.7849, -0.0033, -0.0001, 0.9172])),
        'freiburg3': (np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]]), None),
        'bonn': (np.array([[542.822841, 0, 315.593520], [0, 542.576870, 237.756098], [0, 0, 1]]), np.array([0.039903, -0.099343, -0.000730, -0.000144, 0.0]))}
_TM = np.array([[1.0157, 0.1828, -0.2389, 0.0113], [0.0009, -0.8431, -0.6413, -0.0098], [-0.3009, 0.6147, -0.8085, 0.0111], [0, 0, 0, 1.]])
_U, _, _Vt = np.linalg.svd(_TM[:3, :3]); TM = _TM.copy(); TM[:3, :3] = _U @ _Vt  # orthonormalised marker<->sensor
BONN_TM = _os.environ.get('BONN_TM', 'right')  # 'none' | 'right' (T_marker @ TM) | 'rightinv' (T_marker @ inv(TM))


def read_file_list(fn):
    lines = open(fn).read().replace(',', ' ').replace('\t', ' ').split('\n')
    lst = [[v.strip() for v in l.split(' ') if v.strip()] for l in lines if len(l) > 0 and l[0] != '#']
    return dict([(float(l[0]), l[1:]) for l in lst if len(l) > 1])


def associate(a, b, offset=0.0, maxd=0.02):
    ka, kb = set(a), set(b)
    pm = sorted((abs(x - (y + offset)), x, y) for x in ka for y in kb if abs(x - (y + offset)) < maxd)
    m = []
    for _, x, y in pm:
        if x in ka and y in kb: ka.remove(x); kb.remove(y); m.append((x, y))
    return sorted(m)


def load_tum(seq_dir, n=90, stride=3, dense=False, pre=''):
    rgb = read_file_list(os.path.join(seq_dir, 'rgb.txt')); gt = read_file_list(os.path.join(seq_dir, 'groundtruth.txt'))
    allm = associate(rgb, gt); m = allm[:n * stride:stride]
    if dense:  # interleave each protocol frame with its next associated frame (used only for velocity estimation)
        m = [x for i in range(0, n * stride, stride) for x in (allm[i], allm[i + 1])]
    files = [os.path.join(seq_dir, rgb[x][0]) for x, _ in m]; ts = np.array([x for x, _ in m])
    g = np.array([[float(v) for v in gt[y]] for _, y in m])  # tx ty tz qx qy qz qw
    T = np.tile(np.eye(4), (len(m), 1, 1)); T[:, :3, :3] = Rot.from_quat(g[:, 3:7]).as_matrix(); T[:, :3, 3] = g[:, :3]
    fr = [k for k in K_FR if k in seq_dir][0]; K, D = K_FR[fr]
    if fr == 'bonn' and BONN_TM != 'none':
        T = T @ (TM if BONN_TM == 'right' else np.linalg.inv(TM))[None]
    ims = [cv2.imread(f)[:, :, ::-1] for f in files]
    if pre == 'dfrsc':  # learned RS correction baseline on the raw sensor rows, with the immediate video neighbours
        from dfrsc_wrap import correct
        keys = sorted(rgb); pos = {k: i for i, k in enumerate(keys)}
        rd = lambda k: np.ascontiguousarray(cv2.imread(os.path.join(seq_dir, rgb[k][0]))[:, :, ::-1])
        ims = [correct(rd(keys[max(pos[x] - 1, 0)]), np.ascontiguousarray(im), rd(keys[min(pos[x] + 1, len(keys) - 1)])) for (x, _), im in zip(m, ims)]
    if D is not None:
        newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (640, 480), 0); ims = [cv2.undistort(x, K, D, None, newK) for x in ims]; K = newK
    return ims, ts, T, K


def _clean(p):
    p = np.asarray(p, dtype=np.float64).copy(); U, _, Vt = np.linalg.svd(p[:3, :3]); R = U @ Vt
    if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
    p[:3, :3] = R; p[3] = [0, 0, 0, 1]; return p


SINTEL_SEQS = ['alley_2', 'ambush_4', 'ambush_5', 'ambush_6', 'cave_2', 'cave_4', 'market_2', 'market_5', 'market_6',
               'shaman_3', 'sleeping_1', 'sleeping_2', 'temple_2', 'temple_3']


def load_sintel(seq_dir):
    """seq_dir = .../sintel/training/final/<seq>; returns images, times (24 fps), c2w, K (first frame)"""
    root = os.path.dirname(os.path.dirname(seq_dir)); seq = os.path.basename(seq_dir)
    files = sorted(glob.glob(os.path.join(seq_dir, '*.png'))); cams = sorted(glob.glob(os.path.join(root, 'camdata_left', seq, '*.cam')))
    T = []; Ks = []
    for c in cams:
        with open(c, 'rb') as f:
            np.fromfile(f, dtype=np.float32, count=1); M = np.fromfile(f, dtype='float64', count=9).reshape(3, 3); N = np.fromfile(f, dtype='float64', count=12).reshape(3, 4)
        w2c = np.eye(4); w2c[:3] = N; T.append(np.linalg.inv(w2c)); Ks.append(M)
    ims = [cv2.imread(f)[:, :, ::-1] for f in files]
    return ims, np.arange(len(files)) / 24.0, np.array(T), Ks[0]


def load_tum_depth(seq_dir, ts):
    """GT depth (m) for given rgb timestamps (fr3 depth is registered to RGB); None where missing"""
    f = os.path.join(seq_dir, 'depth.txt')
    if not os.path.exists(f): return None
    dl = read_file_list(f); keys = np.array(sorted(dl)); out = []
    for t in ts:
        k = keys[np.argmin(np.abs(keys - t))]; p = os.path.join(seq_dir, dl[k][0])
        out.append(cv2.imread(p, cv2.IMREAD_ANYDEPTH).astype(np.float32) / 5000.0 if abs(k - t) < 0.02 and os.path.exists(p) else None)
    return out


def depth_eval(lp, gtd):
    """video-depth protocol: per-sequence median scale; AbsRel and delta<1.25 over all valid pixels"""
    P, G = [], []
    for z, g in zip(lp[..., 2], gtd):
        if g is None: continue
        z = cv2.resize(z.astype(np.float32), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
        m = (g > 0.1) & (g < 8) & (z > 1e-6); P.append(z[m]); G.append(g[m])
    if not P: return {}
    P = np.concatenate(P); G = np.concatenate(G); P = P * np.median(G) / np.median(P)
    return dict(absrel=float(np.mean(np.abs(P - G) / G)), d125=float(np.mean(np.maximum(P / G, G / P) < 1.25)))


def traj(c2w, ts):
    return PoseTrajectory3D(poses_se3=[_clean(p) for p in c2w], timestamps=np.asarray(ts, dtype=float))


def evo_metrics(pred, gt, ts):
    P, G = traj(pred, ts), traj(gt, ts)
    ate = main_ape.ape(copy.deepcopy(G), copy.deepcopy(P), est_name='t', pose_relation=PoseRelation.translation_part, align=True, correct_scale=True).stats['rmse']
    rr = main_rpe.rpe(copy.deepcopy(G), copy.deepcopy(P), est_name='r', pose_relation=PoseRelation.rotation_angle_deg, align=True, correct_scale=True,
                      delta=1, delta_unit=Unit.frames, rel_delta_tol=0.01, all_pairs=True).stats['rmse']
    rt = main_rpe.rpe(copy.deepcopy(G), copy.deepcopy(P), est_name='t', pose_relation=PoseRelation.translation_part, align=True, correct_scale=True,
                      delta=1, delta_unit=Unit.frames, rel_delta_tol=0.01, all_pairs=True).stats['rmse']
    return dict(ate=float(ate), rpe_trans=float(rt), rpe_rot=float(rr))


def seqs_for(ds):
    if ds == 'tum_dyn':
        return sorted(glob.glob(f'{DATA}/tumrgbd/rgbd_dataset_freiburg3_*'))
    if ds == 'tum_fr1':
        return sorted(glob.glob(f'{DATA}/tumrgbd/rgbd_dataset_freiburg1_*'))
    if ds == 'sintel':
        return [f'{DATA}/sintel/training/final/{q}' for q in SINTEL_SEQS]
    if ds == 'bonn':
        return sorted(glob.glob(f'{DATA}/bonn/rgbd_bonn_*'))
    raise ValueError(ds)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', default='tum_dyn'); ap.add_argument('--model', default='pi3')
    ap.add_argument('--delays', default='0,45e-6,60e-6,75e-6'); ap.add_argument('--iters', type=int, default=2); ap.add_argument('--dense', type=int, default=0); ap.add_argument('--mode', default='rot'); ap.add_argument('--omega', default='model'); ap.add_argument('--causal', type=int, default=0); ap.add_argument('--pre', default=''); ap.add_argument('--out', required=True)
    a = ap.parse_args(); delays = [float(x) for x in a.delays.split(',')]
    fo = open(a.out, 'a')
    for sd in seqs_for(a.dataset):
        if a.dataset == 'sintel':
            if not os.path.isdir(sd): continue
            ims, ts, T, K = load_sintel(sd)
        else:
            if sd.endswith('.tgz') or not os.path.exists(os.path.join(sd, 'rgb.txt')): continue
            ims, ts, T, K = load_tum(sd, dense=bool(a.dense), pre=a.pre)
        sel = np.arange(0, len(ts), 2) if a.dense else np.arange(len(ts))
        gtd = load_tum_depth(sd, ts[sel]) if a.dataset != 'sintel' else None
        rec = dict(dataset=a.dataset, seq=os.path.basename(sd), model=a.model, n=len(sel), dense=a.dense, pre=a.pre)
        for dl in delays:
            Rs = self_unroll(a.model, ims, K, ts, dl, iters=(0 if dl == 0 else a.iters), full=True, mode=a.mode, omega_src=a.omega, causal=bool(a.causal))
            for it, r in enumerate(Rs):
                rr = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(ts) else v) for k, v in r.items()}
                m = evo_metrics(rr['c2w'], T[sel], ts[sel]); m.update(scores(rr, ts[sel]))
                if gtd is not None: m.update(depth_eval(rr['local_points'], gtd))
                rec[f'd{dl:g}_it{it}'] = m
        print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
