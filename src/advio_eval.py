"""Phone rolling shutter: ADVIO (iPhone 6s, 60 fps, 720x1280 portrait, H.264). Unknown readout axis/direction/time.
Clips of --clip frames at --stride (plus each frame's +1 neighbour for velocity). Metrics vs GT camera poses (Sim3 ATE, RPE-rot).
Streams: base; self-unroll for readout configs (axis in {row,col}, total readout T in ms, sign) ; gyro-oracle for each config.
usage: python advio_eval.py --zip data/advio/advio-01.zip --model pi3 --out runs/advio_pi3.jsonl"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, io, json, zipfile, tempfile, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from unroll import to_t, unwarp_rot, omega_from_poses, scores
from rs_eval import umeyama
from scipy.spatial.transform import Rotation as Rot, Slerp

CAL = {(1, 12): ([1077.2, 1079.3, 362.14, 636.39], [0.0478, 0.0339, -0.0003, -0.0009], [-0.0067, 0.0070, -0.0065]),
       (13, 17): ([1082.4, 1084.4, 364.68, 643.31], [0.0366, 0.0803, 0.0007, -0.0002], [-0.0065, 0.0055, -0.0064]),
       (18, 19): ([1076.9, 1078.5, 360.96, 639.31], [0.0510, -0.0354, -0.0054, 0.0473], [-0.0069, 0.0062, -0.0067]),
       (20, 23): ([1081.1, 1082.1, 359.59, 640.79], [0.0556, -0.0454, 0.0009, -0.0018], [-0.0066, 0.0065, -0.0063])}
R_CI = np.array([[0.99998, -0.00408, -0.00554], [-0.00407, -0.99999, 0.00232], [-0.00555, -0.00230, -0.99998]])  # cam<-imu (Kalibr)
P_SWAP = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.]])


def unwarp_axis(im, K, w, readout_s, axis):
    """readout_s: total readout time (signed); axis 'row' (top->bottom) or 'col' (left->right in the given image)."""
    if axis == 'row':
        return unwarp_rot(im, K, w, readout_s / im.shape[0])
    imT = np.ascontiguousarray(np.swapaxes(im, 0, 1)); KT = P_SWAP @ K @ P_SWAP; wT = -P_SWAP @ w  # axis swap = reflection
    out = unwarp_rot(imT, KT, wT, readout_s / imT.shape[0])
    return np.ascontiguousarray(np.swapaxes(out, 0, 1))


def metrics(C, Tg):
    s, R, t = umeyama(C[:, :3, 3], Tg[:, :3, 3]); Ca = (s * (R @ C[:, :3, 3].T)).T + t
    L = np.linalg.norm(np.diff(Tg[:, :3, 3], axis=0), axis=1).sum() + 1e-9
    rre = [np.degrees(np.arccos(np.clip((np.trace((C[i, :3, :3].T @ C[i + 1, :3, :3]).T @ (Tg[i, :3, :3].T @ Tg[i + 1, :3, :3])) - 1) / 2, -1, 1))) for i in range(len(C) - 1)]
    return dict(ate_rel=float(np.sqrt(((Ca - Tg[:, :3, 3]) ** 2).sum(1).mean()) / L), rre=float(np.mean(rre)))


def gyro_rel(gy, gb, t0, t1):
    """relative rotation cam(t0)->cam(t1) as c2w R_0^T R_1, integrating bias-corrected gyro (rotated to cam) at its native rate"""
    m = (gy[:, 0] > t0) & (gy[:, 0] < t1); ts = np.concatenate([[t0], gy[m, 0], [t1]])
    R = np.eye(3)
    for a, b in zip(ts[:-1], ts[1:]):
        tm = 0.5 * (a + b); w = R_CI @ (np.array([np.interp(tm, gy[:, 0], gy[:, k]) for k in (1, 2, 3)]) - np.array(gb))
        R = R @ Rot.from_rotvec(w * (b - a)).as_matrix()
    return R


def rre_gyro(C, Rrefs):
    return float(np.mean([np.degrees(np.arccos(np.clip((np.trace((C[i, :3, :3].T @ C[i + 1, :3, :3]).T @ Rrefs[i]) - 1) / 2, -1, 1))) for i in range(len(C) - 1)]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--zip', required=True); ap.add_argument('--model', default='pi3')
    ap.add_argument('--clip', type=int, default=16); ap.add_argument('--stride', type=int, default=6); ap.add_argument('--hop', type=int, default=300)
    ap.add_argument('--readouts', default='10,20,30,40'); ap.add_argument('--gtconv', default='opencv'); ap.add_argument('--maxclips', type=int, default=12)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(); seqn = int(os.path.basename(a.zip)[6:8]); z = zipfile.ZipFile(a.zip); pre = f'advio-{seqn:02d}/'
    (fx, fy, cx, cy), D, gb = next(v for (lo, hi), v in CAL.items() if lo <= seqn <= hi)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]); D = np.array(D)
    fr = np.loadtxt(io.BytesIO(z.read(pre + 'iphone/frames.csv')), delimiter=',')  # t, idx
    gt = np.loadtxt(io.BytesIO(z.read(pre + 'ground-truth/pose.csv')), delimiter=',')  # t, x y z, qw qx qy qz (assumed)
    gy = np.loadtxt(io.BytesIO(z.read(pre + 'iphone/gyro.csv')), delimiter=',')
    sl = Slerp(gt[:, 0], Rot.from_quat(gt[:, [5, 6, 7, 4]]))
    conv = np.eye(3) if a.gtconv == 'opencv' else np.diag([1., -1., -1.])
    with tempfile.NamedTemporaryFile(suffix='.mov', dir=os.environ.get('TMPDIR', '/tmp')) as tf:
        tf.write(z.read(pre + 'iphone/frames.mov')); tf.flush()
        cap = cv2.VideoCapture(tf.name); frames = []
        while True:
            ok, f = cap.read()
            if not ok: break
            frames.append(cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA)[:, :, ::-1])  # half res 360x640
    Kh = K.copy(); Kh[:2] *= 0.5
    n = min(len(frames), len(fr)); times = fr[:n, 0]
    fo = open(a.out, 'a'); span = a.clip * a.stride; nclip = 0
    for s0 in range(a.stride * 10, n - span - 2, a.hop):
        idx = np.arange(s0, s0 + span, a.stride); idx = np.sort(np.concatenate([idx, idx + 1])); ts = times[idx]
        if ts[0] < gt[0, 0] or ts[-1] > gt[-1, 0]: continue
        Tg = np.tile(np.eye(4), (len(ts), 1, 1)); Tg[:, :3, :3] = sl(ts).as_matrix() @ conv
        Tg[:, :3, 3] = np.stack([np.interp(ts, gt[:, 0], gt[:, i]) for i in (1, 2, 3)], 1)
        ims = [cv2.undistort(frames[i], Kh, D) for i in idx]
        wg = [R_CI @ (np.array([np.interp(t, gy[:, 0], gy[:, k]) for k in (1, 2, 3)]) - np.array(gb)) for t in ts]
        sel = np.arange(0, len(ts), 2)
        Rrefs = [gyro_rel(gy, gb, ts[sel[i]], ts[sel[i + 1]]) for i in range(len(sel) - 1)]
        rec = dict(seq=seqn, s0=int(s0), model=a.model, angspeed=float(np.degrees(np.median([np.linalg.norm(w) for w in wg]))))
        r0 = run(a.model, torch.stack([to_t(x) for x in ims])); C0 = r0['c2w']
        sub = lambda r: {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(ts) else v) for k, v in r.items()}
        m = metrics(C0[sel], Tg[sel]); m.update(scores(sub(r0), ts[sel])); m['rre_gyro'] = rre_gyro(C0[sel], Rrefs); rec['base'] = m
        W = omega_from_poses(C0, ts)
        for axis in ['row', 'col']:
            for T in [float(x) for x in a.readouts.split(',')]:
                for sg in [1, -1]:
                    ro = sg * T * 1e-3
                    r = run(a.model, torch.stack([to_t(unwarp_axis(x, Kh, w, ro, axis)) for x, w in zip(ims, W)]))
                    m = metrics(r['c2w'][sel], Tg[sel]); m.update(scores(sub(r), ts[sel])); m['rre_gyro'] = rre_gyro(r['c2w'][sel], Rrefs); rec[f'{axis}_{sg * T:+g}'] = m
                    r = run(a.model, torch.stack([to_t(unwarp_axis(x, Kh, w, ro, axis)) for x, w in zip(ims, wg)]))
                    mm = metrics(r['c2w'][sel], Tg[sel]); mm['rre_gyro'] = rre_gyro(r['c2w'][sel], Rrefs); rec[f'{axis}_{sg * T:+g}_gyro'] = mm
        print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()
        nclip += 1
        if nclip >= a.maxclips: break


if __name__ == '__main__':
    main()
