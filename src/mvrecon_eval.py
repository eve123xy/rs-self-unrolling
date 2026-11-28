"""Multi-view point-map reconstruction on 7-Scenes (pi3 / CUT3R mv_recon protocol: kf every 40; Umeyama Sim3 + ICP(0.1);
Acc / Comp / NC). Keyframes are evaluated; each keyframe's +1 neighbour is fed to the model only for velocity estimation
(dense self-unrolling). Base run uses the SAME frames (keyframes + neighbours) for a fair comparison, and also keyframes-only.
usage: python mvrecon_eval.py --npzdir data/7scenes_npz --model pi3 --delays 0,45e-6,60e-6 --out runs/mv7_pi3.jsonl"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, glob, json, numpy as np, cv2
sys.path.insert(0, ROOT + '/src')
import open3d as o3d
from scipy.spatial import cKDTree as KDTree
from unroll import self_unroll


def umeyama(X, Y):
    mx, my = X.mean(1, keepdims=True), Y.mean(1, keepdims=True); vx = np.square(X - mx).sum(0).mean()
    U, D, VH = np.linalg.svd(((Y - my) @ (X - mx).T) / X.shape[1]); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(VH) < 0: S[-1, -1] = -1
    c = np.trace(np.diag(D) @ S) / vx; R = U @ S @ VH; return c, R, my - c * R @ mx


def acc_comp(gt, rec, gn, rn):
    d, i = KDTree(gt).query(rec, workers=-1); acc, accm = d.mean(), np.median(d); nc1 = np.abs((gn[i] * rn).sum(-1))
    d2, i2 = KDTree(rec).query(gt, workers=-1); comp, compm = d2.mean(), np.median(d2); nc2 = np.abs((gn * rn[i2]).sum(-1))
    return dict(acc=float(acc), acc_med=float(accm), comp=float(comp), comp_med=float(compm), nc=float((nc1.mean() + nc2.mean()) / 2))


def evaluate(pred_world, gt_world, valid):
    P = pred_world[valid].reshape(-1, 3); G = gt_world[valid].reshape(-1, 3)
    c, R, t = umeyama(P.T, G.T); P = (c * (R @ P.T) + t).T
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); pg = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(G))
    reg = o3d.pipelines.registration.registration_icp(pc, pg, 0.1, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPoint())
    pc = pc.transform(reg.transformation); pc.estimate_normals(); pg.estimate_normals()
    return acc_comp(np.asarray(pg.points), np.asarray(pc.points), np.asarray(pg.normals), np.asarray(pc.normals))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--npzdir', required=True); ap.add_argument('--model', default='pi3')
    ap.add_argument('--delays', default='0,45e-6,60e-6'); ap.add_argument('--iters', type=int, default=1); ap.add_argument('--out', required=True)
    a = ap.parse_args(); delays = [float(x) for x in a.delays.split(',')]
    fo = open(a.out, 'a')
    for f in sorted(glob.glob(os.path.join(a.npzdir, '*.npz'))):
        d = np.load(f); rgb, dep, c2w_gt, ids, kf, K = d['rgb'], d['depth'], d['c2w'], list(d['ids']), list(d['kf']), d['K']
        times = np.array(ids, dtype=float) / 30.0
        sel = np.array([ids.index(k) for k in kf if k in ids])
        rec = dict(seq=os.path.basename(f)[:-4], model=a.model, nkf=len(sel))
        for dl in delays:
            Rs = self_unroll(a.model, list(rgb), K, times, dl, iters=(0 if dl == 0 else a.iters), full=True)
            r = Rs[-1]; lp = r['local_points']; C = r['c2w']; n, h, w, _ = lp.shape
            pw = np.einsum('nij,nhwj->nhwi', C[:, :3, :3], lp) + C[:, None, None, :3, 3]
            # GT world points at the model output resolution
            Kg = K.copy(); Kg[0] *= w / rgb.shape[2]; Kg[1] *= h / rgb.shape[1]
            dg = np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST) for x in dep])
            u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
            Xc = np.stack([(u - Kg[0, 2]) / Kg[0, 0] * dg, (v - Kg[1, 2]) / Kg[1, 1] * dg, dg], -1)
            gw = np.einsum('nij,nhwj->nhwi', c2w_gt[:, :3, :3], Xc) + c2w_gt[:, None, None, :3, 3]
            valid = (dg > 1e-3) & (dg < 10)
            rec[f'd{dl:g}'] = evaluate(pw[sel], gw[sel], valid[sel])
        print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
