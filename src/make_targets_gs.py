"""Teacher targets for line-delay-randomised self-distillation. Source = GLOBAL-SHUTTER video only. The frozen model runs on
clean GS frames at the working (model-input) resolution; we store its point maps (half res), poses and its own angular velocity.
RS inputs are synthesised on the fly at train time with a random readout (distill_rs.py), so input/target pairs are exactly
consistent for any velocity estimate.
usage: python make_targets_gs.py --source rsvi --seqs seq1,seq2 --out data/distill_gs/rsvi.npz
       python make_targets_gs.py --source bsrsc --root data/bsrsc --split train --out data/distill_gs/bsrsc.npz"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, glob, numpy as np, cv2, torch, yaml
sys.path.insert(0, ROOT + '/src')
from fm_models import run, focal_from_local
from unroll import omega_from_poses


def work_size(h, w, ls=518):
    s = ls / max(h, w); return int(round(h * s / 14)) * 14, int(round(w * s / 14)) * 14


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--seqs', default='')
    ap.add_argument('--root', default=ROOT + '/data/bsrsc'); ap.add_argument('--split', default='train'); ap.add_argument('--model', default='pi3')
    ap.add_argument('--clip', type=int, default=16); ap.add_argument('--stride', type=int, default=2); ap.add_argument('--hop', type=int, default=10)
    ap.add_argument('--maxclips', type=int, default=150); ap.add_argument('--out', required=True)
    ap.add_argument('--calib', default=ROOT + '/data/tumrs/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml')
    a = ap.parse_args()
    seqs = []  # (name, frame paths, times[s], K_native or None, loader-id)
    if a.source == 'rsvi':
        from rs_eval import load_cam
        cal = yaml.safe_load(open(a.calib)); c = cal['cam0']; fx, fy, cx, cy = c['intrinsics']
        Kn = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]); D = np.array(c['distortion_coeffs'])
        for s in a.seqs.split(','):
            t0, f0 = load_cam(f'{ROOT}/data/tumrs/dataset-{s}', 'cam0'); seqs.append((s, f0, t0 * 1e-9, Kn))
        und = 2
    else:
        D = np.zeros(4); und = 0
        for d in sorted(glob.glob(f'{a.root}/**/{a.split}/*/GS', recursive=True)):
            fr = sorted(glob.glob(d + '/*')); seqs.append((os.path.basename(os.path.dirname(d)), fr, np.arange(len(fr)) / 25.0, None))
    maps = None
    def load(f, Kn, size):
        nonlocal maps
        if und == 2:
            g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if maps is None: maps = cv2.fisheye.initUndistortRectifyMap(Kn, D, np.eye(3), Kn, (g.shape[1], g.shape[0]), cv2.CV_32FC1)
            im = cv2.cvtColor(cv2.remap(g, maps[0], maps[1], cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
        else:
            im = cv2.imread(f)[:, :, ::-1]
        H, W = size; return np.ascontiguousarray(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
    C = []
    for name, fr, ts, Kn in seqs:
        h0, w0 = cv2.imread(fr[0], cv2.IMREAD_UNCHANGED).shape[:2]; H, W = work_size(h0, w0); span = a.clip * a.stride; nseq = 0
        for s0 in range(0, len(fr) - span + 1, a.hop):
            idx = np.arange(s0, s0 + span, a.stride); ims = [load(fr[i], Kn, (H, W)) for i in idx]
            r = run(a.model, torch.stack([torch.from_numpy(x.astype(np.float32) / 255.).permute(2, 0, 1) for x in ims]))
            lp = r['local_points']
            if Kn is not None: K = Kn.copy(); K[0] *= W / w0; K[1] *= H / h0
            else:
                f_x, f_y = focal_from_local(lp); sx = W / lp.shape[2]; K = np.array([[f_x * sx, 0, (W - 1) / 2], [0, f_y * sx, (H - 1) / 2], [0, 0, 1.]])
            Wv = np.array(omega_from_poses(r['c2w'], ts[idx]))
            half = np.stack([cv2.resize(x.astype(np.float32), (lp.shape[2] // 2, lp.shape[1] // 2), interpolation=cv2.INTER_AREA) for x in lp])
            C.append(dict(frames=[fr[i] for i in idx], times=ts[idx], tgt_lp=half.astype(np.float16), tgt_c2w=r['c2w'].astype(np.float32),
                          omega=Wv.astype(np.float32), K=K.astype(np.float32), seq=name))
            nseq += 1
            if nseq >= a.maxclips: break
        print(name, 'clips', nseq, 'size', (H, W), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, frames=np.array([c['frames'] for c in C]), times=np.stack([c['times'] for c in C]),
                        tgt_lp=np.stack([c['tgt_lp'] for c in C]), tgt_c2w=np.stack([c['tgt_c2w'] for c in C]), omega=np.stack([c['omega'] for c in C]),
                        Kw=np.stack([c['K'] for c in C]), seq=np.array([c['seq'] for c in C]), size=np.array([H, W]), undistort=und,
                        Kraw=(seqs[0][3] if seqs[0][3] is not None else np.eye(3)), D=D)
    print('saved', a.out, len(C), flush=True)


if __name__ == '__main__':
    main()
