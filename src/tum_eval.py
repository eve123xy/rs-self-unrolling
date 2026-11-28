"""Self-unrolling on TUM RGB-D (Kinect v1 RGB = rolling shutter, line delay unknown -> sweep).
Clips of --clip frames (stride --stride) -> Sim(3)-aligned ATE (m), RPE-rot (deg/frame) per line-delay & iteration.
usage: python tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_desk --model pi3 --delays 0,20e-6,40e-6,60e-6,80e-6 --out ..."""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, json, numpy as np, cv2
sys.path.insert(0, ROOT + '/src')
from unroll import self_unroll, scores
from rs_eval import umeyama
from scipy.spatial.transform import Rotation as Rot, Slerp

K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]]); D = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])


def read_list(p):
    rows = [l.split() for l in open(p) if not l.startswith('#') and l.strip()]
    return np.array([float(r[0]) for r in rows]), rows


def metrics(C, Tc):
    s, R, t = umeyama(C[:, :3, 3], Tc[:, :3, 3]); Ca = (s * (R @ C[:, :3, 3].T)).T + t
    ate = float(np.sqrt(((Ca - Tc[:, :3, 3]) ** 2).sum(1).mean()))
    rpe = [np.degrees(np.arccos(np.clip((np.trace((C[i, :3, :3].T @ C[i + 1, :3, :3]).T @ (Tc[i, :3, :3].T @ Tc[i + 1, :3, :3])) - 1) / 2, -1, 1))) for i in range(len(C) - 1)]
    return dict(ate=ate, rpe_rot=float(np.mean(rpe)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seq', required=True); ap.add_argument('--model', default='pi3')
    ap.add_argument('--clip', type=int, default=24); ap.add_argument('--stride', type=int, default=3); ap.add_argument('--hop', type=int, default=60)
    ap.add_argument('--delays', default='0,20e-6,40e-6,60e-6,80e-6'); ap.add_argument('--iters', type=int, default=2); ap.add_argument('--dense', type=int, default=0); ap.add_argument('--out', required=True)
    a = ap.parse_args(); delays = [float(x) for x in a.delays.split(',')]
    t_rgb, rows = read_list(os.path.join(a.seq, 'rgb.txt')); files = [os.path.join(a.seq, r[1]) for r in rows]
    g = np.loadtxt(os.path.join(a.seq, 'groundtruth.txt'))  # t tx ty tz qx qy qz qw
    sl = Slerp(g[:, 0], Rot.from_quat(g[:, 4:8]))
    newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (640, 480), 0)
    fo = open(a.out, 'a'); span = a.clip * a.stride
    for s0 in range(0, len(files) - span, a.hop):
        idx = np.arange(s0, s0 + span, a.stride)
        if a.dense: idx = np.sort(np.concatenate([idx, idx + 1]))  # add immediate neighbour of each clip frame
        ts = t_rgb[idx]
        if ts[0] < g[0, 0] or ts[-1] > g[-1, 0]: continue
        Tc = np.tile(np.eye(4), (len(ts), 1, 1)); Tc[:, :3, :3] = sl(ts).as_matrix()
        Tc[:, :3, 3] = np.stack([np.interp(ts, g[:, 0], g[:, i]) for i in (1, 2, 3)], 1)
        ims = [cv2.undistort(cv2.imread(files[i])[:, :, ::-1], K, D, None, newK) for i in idx]
        rec = dict(seq=os.path.basename(a.seq), s0=int(s0), model=a.model,
                   angspeed=float(np.degrees(np.mean([np.linalg.norm(Rot.from_matrix(Tc[i, :3, :3].T @ Tc[i + 1, :3, :3]).as_rotvec()) / (ts[i + 1] - ts[i]) for i in range(len(ts) - 1)]))))
        for dl in delays:
            Rs = self_unroll(a.model, ims, newK, ts, dl, iters=(0 if dl == 0 else a.iters), full=True)
            sel = np.arange(0, len(ts), 2) if a.dense else np.arange(len(ts))
            for it, r in enumerate(Rs):
                rr = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(ts) else v) for k, v in r.items()}
                m = metrics(rr['c2w'], Tc[sel]); m.update(scores(rr, ts[sel])); rec[f'd{dl:g}_it{it}'] = m
        print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
