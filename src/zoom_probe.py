"""Zoom (center-crop) equivariance probe. Crop by k == same camera with focal*k: ideal model gives
focal ratio k, identical depth in the crop region, identical relative rotations.
usage: python zoom_probe.py --videos a.mp4,b_dir --models pi3,pi3x,vggt --maxf 16 --out res.jsonl"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', '.')
import argparse, sys, json, numpy as np, torch, cv2
sys.path.insert(0, ROOT + '/src')
from gfit import load_frames, to_tensor
from fm_models import run, focal_from_local


def rel_rot_err(c2w_a, c2w_b):
    """mean angle (deg) between relative rotations R_0^T R_i of two pose sets"""
    errs = []
    for i in range(1, len(c2w_a)):
        Ra = c2w_a[0, :3, :3].T @ c2w_a[i, :3, :3]; Rb = c2w_b[0, :3, :3].T @ c2w_b[i, :3, :3]
        c = (np.trace(Ra.T @ Rb) - 1) / 2; errs.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return float(np.mean(errs))


def rot_mag(c2w):
    return float(np.mean([np.degrees(np.arccos(np.clip((np.trace(c2w[0, :3, :3].T @ c2w[i, :3, :3]) - 1) / 2, -1, 1))) for i in range(1, len(c2w))]))


def absrel(a, b):
    m = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
    s = np.median(a[m]) / np.median(b[m]); return float(np.mean(np.abs(b[m] * s - a[m]) / a[m]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--videos', required=True); ap.add_argument('--models', default='pi3,pi3x,vggt')
    ap.add_argument('--maxf', type=int, default=16); ap.add_argument('--ks', default='1.25,1.5,2,3,4'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); ks = [float(k) for k in a.ks.split(',')]
    fo = open(a.out, 'a')
    for vid in a.videos.split(','):
        ims, times, fps = load_frames(vid, 0, None, a.maxf)
        imgs, (H, W) = to_tensor(ims)
        for mn in a.models.split(','):
            b = run(mn, imgs); fb = focal_from_local(b['local_points'])[0] if b['K'] is None else float(np.median(b['K'][:, 0, 0]))
            zb = b['local_points'][..., 2]
            rec = dict(video=vid, model=mn, N=len(ims), H=H, W=W, f_base=fb, base_rot=rot_mag(b['c2w']), zoom={})
            for k in ks:
                ch, cw = int(round(H / k / 2)), int(round(W / k / 2)); yc, xc = H // 2, W // 2
                crop = imgs[:, :, yc - ch:yc + ch, xc - cw:xc + cw]
                crop = torch.nn.functional.interpolate(crop, size=(H, W), mode='bilinear', align_corners=False).contiguous()
                r = run(mn, crop)
                f = focal_from_local(r['local_points'])[0] if r['K'] is None else float(np.median(r['K'][:, 0, 0]))
                zr = zb[:, yc - ch:yc + ch, xc - cw:xc + cw]
                zz = np.stack([cv2.resize(zi, (zr.shape[2], zr.shape[1]), interpolation=cv2.INTER_AREA) for zi in r['local_points'][..., 2]])
                rec['zoom'][str(k)] = dict(focal_ratio=f / fb, depth_absrel=absrel(zr, zz), relrot_err=rel_rot_err(b['c2w'], r['c2w']),
                                           rot_mag=rot_mag(r['c2w']))
            print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
