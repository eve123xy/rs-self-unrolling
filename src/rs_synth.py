"""Synthetic rolling-shutter stress test on TUM RS-VI GLOBAL-shutter cam0 (same camera -> no camera confound).
RS images are synthesised (rotation-only, gyro-driven) with line delay = m * 29.47us. For each m we evaluate
GS, RS, RS+self-unroll (iters), RS+oracle(gyro) unroll.
usage: python rs_synth.py --seq data/tumrs/dataset-seq1 --model pi3 --mults 1,2,4,8 --out runs/rs_synth_seq1_pi3.jsonl"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, json, numpy as np, cv2, torch, yaml
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from rs_eval import load_cam, load_gt, interp_pose, umeyama, undist_maps, load_gyro, rs_unwarp
from scipy.spatial.transform import Rotation as Rot

LD = 29.4737e-6
BORDER = cv2.BORDER_REPLICATE if os.environ.get('RS_BORDER') == 'replicate' else cv2.BORDER_CONSTANT


def rs_synth(im, K, w_cam, line_delay):
    """GS image -> RS image (rotation-only). RS row v captured at t_mid+(v-H/2)*delay."""
    H, W = im.shape[:2]; Ki = np.linalg.inv(K)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d = np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T  # ray in row camera
    rv = w_cam[None, None, :] * ((vv - H / 2) * line_delay)[..., None]
    dm = d + np.cross(rv, d)  # ray in mid (GS) camera
    p = dm @ K.T
    return cv2.remap(im, (p[..., 0] / p[..., 2]).astype(np.float32), (p[..., 1] / p[..., 2]).astype(np.float32), cv2.INTER_LINEAR, borderMode=BORDER)


def to_t(im, ls=518):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB); h, w = im.shape[:2]; s = ls / max(h, w)
    H = int(round(h * s / 14)) * 14; W = int(round(w * s / 14)) * 14
    return torch.from_numpy(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.).permute(2, 0, 1)


def metrics(C, Tc, ts):
    s, R, t = umeyama(C[:, :3, 3], Tc[:, :3, 3]); Ca = (s * (R @ C[:, :3, 3].T)).T + t
    L = np.linalg.norm(np.diff(Tc[:, :3, 3], axis=0), axis=1).sum()
    rre = [np.degrees(np.arccos(np.clip((np.trace((C[i, :3, :3].T @ C[i + 1, :3, :3]).T @ (Tc[i, :3, :3].T @ Tc[i + 1, :3, :3])) - 1) / 2, -1, 1))) for i in range(len(ts) - 1)]
    return dict(ate_rel=float(np.sqrt(((Ca - Tc[:, :3, 3]) ** 2).sum(1).mean()) / max(L, 1e-6)), rre=float(np.mean(rre)))


def self_omega(C, dt):
    W = []
    for i in range(len(C)):
        ws = [Rot.from_matrix(C[j0, :3, :3].T @ C[j1, :3, :3]).as_rotvec() / dt for j0, j1 in [(i - 1, i), (i, i + 1)] if 0 <= j0 and j1 < len(C)]
        W.append(np.mean(ws, 0))
    return W


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seq', required=True); ap.add_argument('--model', default='pi3')
    ap.add_argument('--clip', type=int, default=16); ap.add_argument('--stride', type=int, default=2); ap.add_argument('--hop', type=int, default=30)
    ap.add_argument('--mults', default='1,2,4,8'); ap.add_argument('--self_iters', type=int, default=2); ap.add_argument('--out', required=True)
    ap.add_argument('--dfrsc', type=int, default=0); ap.add_argument('--base', type=int, default=1)
    ap.add_argument('--calib', default=ROOT + '/data/tumrs/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml')
    a = ap.parse_args(); mults = [float(m) for m in a.mults.split(',')]
    cal = yaml.safe_load(open(a.calib)); gt_t, gt_p, gt_q = load_gt(a.seq); g_t, g_w = load_gyro(a.seq)
    t0, f0 = load_cam(a.seq, 'cam0'); maps = undist_maps(cal, 'cam0', None)
    c = cal['cam0']; fx, fy, cx, cy = c['intrinsics']; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    T_ci = np.array(c['T_cam_imu']); R_ci = T_ci[:3, :3]
    fo = open(a.out, 'a'); span = a.clip * a.stride
    for s0 in range(0, len(t0) - span, a.hop):
        idx = np.arange(s0, s0 + span, a.stride); ts = t0[idx]
        ok, Rg, pg = interp_pose(gt_t, gt_p, gt_q, ts)
        if not ok.all(): continue
        Ti = np.tile(np.eye(4), (len(ts), 1, 1)); Ti[:, :3, :3] = Rg; Ti[:, :3, 3] = pg; Tc = Ti @ np.linalg.inv(T_ci)
        gs = [cv2.remap(cv2.imread(f0[i], cv2.IMREAD_GRAYSCALE), maps[0], maps[1], cv2.INTER_LINEAR) for i in idx]
        wg = [R_ci @ np.array([np.interp(t, g_t, g_w[:, k]) for k in range(3)]) for t in ts]
        dt = (ts[1] - ts[0]) * 1e-9
        rec = dict(seq=os.path.basename(a.seq), s0=int(s0), model=a.model,
                   angspeed=float(np.degrees(np.mean([np.linalg.norm(w) for w in wg]))))
        if a.base: rec['GS'] = metrics(run(a.model, torch.stack([to_t(x) for x in gs]))['c2w'], Tc, ts)
        for m in mults:
            ld = m * LD
            rs = [rs_synth(x, K, w, ld) for x, w in zip(gs, wg)]
            if a.dfrsc:  # learned RSC baseline: needs the synthetic-RS video neighbours of every clip frame
                from dfrsc_wrap import correct
                def nb(j):
                    g = cv2.remap(cv2.imread(f0[j], cv2.IMREAD_GRAYSCALE), maps[0], maps[1], cv2.INTER_LINEAR)
                    w = R_ci @ np.array([np.interp(t0[j], g_t, g_w[:, k]) for k in range(3)])
                    return cv2.cvtColor(rs_synth(g, K, w, ld), cv2.COLOR_GRAY2RGB)
                cor = [correct(nb(max(i - 1, 0)), cv2.cvtColor(x, cv2.COLOR_GRAY2RGB), nb(min(i + 1, len(f0) - 1)))[..., 0] for i, x in zip(idx, rs)]  # back to gray (to_t expects 1 channel)
                rec[f'RSx{m:g}_dfrsc'] = metrics(run(a.model, torch.stack([to_t(x) for x in cor]))['c2w'], Tc, ts)
            if not a.base: continue
            C = run(a.model, torch.stack([to_t(x) for x in rs]))['c2w']; rec[f'RSx{m:g}'] = metrics(C, Tc, ts)
            Co = run(a.model, torch.stack([to_t(rs_unwarp(x, K, w, ld, 'mid')) for x, w in zip(rs, wg)]))['c2w']
            rec[f'RSx{m:g}_oracle'] = metrics(Co, Tc, ts)
            for it in range(1, a.self_iters + 1):
                W = self_omega(C, dt)
                C = run(a.model, torch.stack([to_t(rs_unwarp(x, K, w, ld, 'mid')) for x, w in zip(rs, W)]))['c2w']
                rec[f'RSx{m:g}_self{it}'] = metrics(C, Tc, ts)
        print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
