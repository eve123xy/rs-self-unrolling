"""Rolling-shutter vs global-shutter impact on feed-forward 3D models (TUM RS-VI, EuRoC export).
For matched clips (same timestamps) from cam0 / cam1, run model, Sim(3)-align predicted camera centres to GT,
report ATE (rel. to trajectory length) and mean relative rotation error. Also reports angular speed of each clip.
usage: python rs_eval.py --seq data/tumrs/dataset-seq1 --model pi3 --clip 16 --stride 2 --out runs/rs_seq1_pi3.jsonl"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, json, glob, numpy as np, cv2, torch, yaml
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from scipy.spatial.transform import Rotation as Rot, Slerp


def load_cam(seq, cam):
    d = os.path.join(seq, 'mav0', cam)
    rows = [l.strip().split(',') for l in open(os.path.join(d, 'data.csv')) if not l.startswith('#')]
    ts = np.array([int(r[0]) for r in rows]); fs = [os.path.join(d, 'data', r[1].strip()) for r in rows]
    return ts, fs


def load_gt(seq):
    cand = [os.path.join(seq, 'dso', 'gt_imu.csv')]
    rows = [l.strip().split(',') for l in open(cand[0]) if not l.startswith('#')]
    a = np.array([[float(x) for x in r[:8]] for r in rows])  # t, px,py,pz, qw,qx,qy,qz
    return a[:, 0].astype(np.int64), a[:, 1:4], a[:, [5, 6, 7, 4]]  # quat xyzw


def interp_pose(gt_t, gt_p, gt_q, ts):
    ok = (ts >= gt_t[0]) & (ts <= gt_t[-1])
    sl = Slerp(gt_t.astype(float), Rot.from_quat(gt_q))
    R = sl(ts[ok].astype(float)).as_matrix(); p = np.stack([np.interp(ts[ok], gt_t, gt_p[:, i]) for i in range(3)], 1)
    return ok, R, p


def umeyama(X, Y):  # find s,R,t: Y ~ s R X + t
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (Xc ** 2).sum(1).mean(); t = my - s * R @ mx
    return s, R, t


def undist_maps(cal, cam, size_out):
    c = cal[cam]; fx, fy, cx, cy = c['intrinsics']; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); D = np.array(c['distortion_coeffs'])
    W, H = c['resolution']; Kn = K.copy()
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Kn, (W, H), cv2.CV_32FC1)
    return m1, m2


def load_gyro(seq):
    rows = [l.strip().split(',') for l in open(os.path.join(seq, 'mav0', 'imu0', 'data.csv')) if not l.startswith('#')]
    a = np.array([[float(x) for x in r[:4]] for r in rows]); return a[:, 0].astype(np.int64), a[:, 1:4]


def rs_unwarp(im, K, w_cam, line_delay, ref='mid', iters=3):
    """Undo rolling shutter (rotation only): output = global-shutter image at reference row time.
    w_cam: angular velocity (rad/s) in camera frame (assumed constant over the frame)."""
    H, W = im.shape[:2]; r0 = H / 2 if ref == 'mid' else 0.
    Ki = np.linalg.inv(K); uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d = np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T  # rays in reference (GS) frame
    v = vv.copy()
    for _ in range(iters):
        th = (v - r0) * line_delay  # time offset of the source row
        rv = w_cam[None, None, :] * th[..., None]  # rotation vector (cam_ref -> cam_row), small angle
        # rotate ray into row camera: d_row = R^T d,  R ~ I + [rv]x  => d_row ~ d - rv x d
        dr = d - np.cross(rv, d)
        p = dr @ K.T; u_s = p[..., 0] / p[..., 2]; v = p[..., 1] / p[..., 2]
    return cv2.remap(im, u_s.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def prep(f, maps, ls=518, rs=None):
    im = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    im = cv2.remap(im, maps[0], maps[1], cv2.INTER_LINEAR)
    if rs is not None: im = rs_unwarp(im, *rs)
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    h, w = im.shape[:2]; s = ls / max(h, w); H = int(round(h * s / 14)) * 14; W = int(round(w * s / 14)) * 14
    return torch.from_numpy(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.).permute(2, 0, 1)


def prep_rgb(im, ls=518):
    h, w = im.shape[:2]; s = ls / max(h, w); H = int(round(h * s / 14)) * 14; W = int(round(w * s / 14)) * 14
    return torch.from_numpy(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seq', required=True); ap.add_argument('--model', default='pi3')
    ap.add_argument('--clip', type=int, default=16); ap.add_argument('--stride', type=int, default=2); ap.add_argument('--hop', type=int, default=40)
    ap.add_argument('--out', required=True); ap.add_argument('--line_delay', type=float, default=29.4737e-6); ap.add_argument('--rs_ref', default='mid'); ap.add_argument('--self_iters', type=int, default=2); ap.add_argument('--streams', default=''); ap.add_argument('--resid', default=''); ap.add_argument('--calib', default=ROOT + '/data/tumrs/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml')
    a = ap.parse_args()
    cal = yaml.safe_load(open(a.calib))
    gt_t, gt_p, gt_q = load_gt(a.seq)
    cams = {c: load_cam(a.seq, c) for c in ['cam0', 'cam1']}
    maps = {c: undist_maps(cal, c, None) for c in cams}
    T_ci = {c: np.array(cal[c]['T_cam_imu']) for c in cams}
    # match timestamps (cam0 and cam1 are hardware synced)
    t0, f0 = cams['cam0']; t1, f1 = cams['cam1']
    common = np.intersect1d(t0, t1)
    idx0 = {t: i for i, t in enumerate(t0)}; idx1 = {t: i for i, t in enumerate(t1)}
    g_t, g_w = load_gyro(a.seq)
    c1 = cal['cam1']; fx, fy, cx, cy = c1['intrinsics']; K1 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    R_ci1 = T_ci['cam1'][:3, :3]
    def rs_params(t):
        w = np.array([np.interp(t, g_t, g_w[:, i]) for i in range(3)]); return (K1, R_ci1 @ w, a.line_delay, a.rs_ref)
    fo = open(a.out, 'a'); span = a.clip * a.stride
    for s0 in range(0, len(common) - span, a.hop):
        ts = common[s0:s0 + span:a.stride]
        ok, Rg, pg = interp_pose(gt_t, gt_p, gt_q, ts)
        if not ok.all(): continue
        rec = dict(seq=os.path.basename(a.seq), s0=int(s0), model=a.model)
        streams = {'cam0': (t0, f0, idx0), 'cam1': (t1, f1, idx1), 'cam1c': (t1, f1, idx1)}
        streams.update({f'cam1s{k}': (t1, f1, idx1) for k in range(1, a.self_iters + 1)})
        if 'cam1d' in a.streams.split(','): streams['cam1d'] = (t1, f1, idx1)  # learned RS correction (DFRSC) in front of the model
        if 'cam1d' in streams and a.resid:  # cascade: self-unrolling on DFRSC output with a residual line delay (us)
            for d in a.resid.split(','): streams[f'cam1dr{d}'] = (t1, f1, idx1)
        if a.streams: streams = {k: v for k, v in streams.items() if k in a.streams.split(',') or k.startswith('cam1dr')}
        prevC = None
        for c, (tt, ff, ix) in streams.items():
            # GT camera poses: T_w_c = T_w_imu @ inv(T_c_imu)
            Ti = np.tile(np.eye(4), (len(ts), 1, 1)); Ti[:, :3, :3] = Rg; Ti[:, :3, 3] = pg
            cc = 'cam1' if c.startswith('cam1') else c
            Tc = Ti @ np.linalg.inv(T_ci[cc])
            if c.startswith('cam1s'):  # self-unrolling: angular velocity from the model's own previous estimate
                dt = (ts[1] - ts[0]) * 1e-9; W = []
                for i in range(len(ts)):
                    ws = []
                    for j0, j1 in [(i - 1, i), (i, i + 1)]:
                        if 0 <= j0 and j1 < len(ts):
                            ws.append(Rot.from_matrix(prevC[j0, :3, :3].T @ prevC[j1, :3, :3]).as_rotvec() / dt)
                    W.append(np.mean(ws, 0))
                imgs = torch.stack([prep(ff[ix[t]], maps[cc], rs=(K1, W[i], a.line_delay, a.rs_ref)) for i, t in enumerate(ts)])
            elif c == 'cam1d':
                from dfrsc_wrap import correct
                und = lambda j: cv2.cvtColor(cv2.remap(cv2.imread(ff[j], cv2.IMREAD_GRAYSCALE), maps[cc][0], maps[cc][1], cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
                cor = [correct(und(max(ix[t] - 1, 0)), und(ix[t]), und(min(ix[t] + 1, len(ff) - 1))) for t in ts]
                imgs = torch.stack([prep_rgb(x) for x in cor])
            elif c.startswith('cam1dr'):
                dl = float(c[6:]) * 1e-6; dt = (ts[1] - ts[0]) * 1e-9; W = []
                for i in range(len(ts)):
                    ws = [Rot.from_matrix(prevD[j0, :3, :3].T @ prevD[j1, :3, :3]).as_rotvec() / dt for j0, j1 in [(i - 1, i), (i, i + 1)] if 0 <= j0 and j1 < len(ts)]
                    W.append(np.mean(ws, 0))
                imgs = torch.stack([prep_rgb(rs_unwarp(x, K1, W[i], dl, a.rs_ref)) for i, x in enumerate(cor)])
            else:
                imgs = torch.stack([prep(ff[ix[t]], maps[cc], rs=rs_params(t) if c == 'cam1c' else None) for t in ts])
            r = run(a.model, imgs); C = r['c2w']
            if c == 'cam1' or c.startswith('cam1s'): prevC = C
            if c == 'cam1d': prevD = C
            s, R, t = umeyama(C[:, :3, 3], Tc[:, :3, 3])
            Ca = (s * (R @ C[:, :3, 3].T)).T + t
            L = np.linalg.norm(np.diff(Tc[:, :3, 3], axis=0), axis=1).sum()
            ate = float(np.sqrt(((Ca - Tc[:, :3, 3]) ** 2).sum(1).mean()))
            rre = []
            for i in range(len(ts) - 1):
                Rp = C[i, :3, :3].T @ C[i + 1, :3, :3]; Rt = Tc[i, :3, :3].T @ Tc[i + 1, :3, :3]
                rre.append(np.degrees(np.arccos(np.clip((np.trace(Rp.T @ Rt) - 1) / 2, -1, 1))))
            ang = [np.degrees(np.arccos(np.clip((np.trace((Tc[i, :3, :3].T @ Tc[i + 1, :3, :3])) - 1) / 2, -1, 1))) for i in range(len(ts) - 1)]
            dt = (ts[1] - ts[0]) * 1e-9
            rec[c] = dict(ate=ate, ate_rel=ate / max(L, 1e-6), rre=float(np.mean(rre)), path=float(L), angspeed=float(np.mean(ang) / dt),
                          linspeed=float(L / (dt * (len(ts) - 1))))
            if c.startswith('cam1d') or (a.resid and c == 'cam1'):
                from unroll import scores
                rec[c].update(scores(r, ts * 1e-9))
        print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
