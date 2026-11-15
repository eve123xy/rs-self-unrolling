"""Prepare 7-Scenes test sequences (pi3/CUT3R mv_recon protocol, kf every 40) as ONE npz per sequence (inode-frugal).
For each keyframe k we also store frame k+1 (used only for motion/velocity estimation by self-unrolling).
Depth is the raw Kinect depth re-projected into the RGB frame (SimpleRecon / visloc_pseudo_gt_limitations procedure).
usage: python prep_7scenes.py --zipdir data/7scenes_zip --seqmap 7scenes_mv-recon_seq-id-map-kf40.json --out data/7scenes_npz"""
import argparse, os, io, json, zipfile, numpy as np
from PIL import Image

F_RGB, F_D, W, H = 525.0, 585.0, 640, 480
D2RGB = np.array([[9.9996518012567637e-01, 2.6765126468950343e-03, -7.9041012313000904e-03, -2.5558943178152542e-02],
                  [-2.7409311281316700e-03, 9.9996302803027592e-01, -8.1504520778013286e-03, 1.0109636268061706e-04],
                  [7.8819942130445332e-03, 8.1718328771890631e-03, 9.9993554558014031e-01, 2.0318321729487039e-03], [0, 0, 0, 1]])


def proj_depth(d):
    d = d.astype(np.float32) / 1000.; m = (d > 0) & (d < 100)
    v, u = np.nonzero(m); z = d[m]
    X = np.stack([(u + 0.5 - W / 2) / F_D * z, (v + 0.5 - H / 2) / F_D * z, z, np.ones_like(z)])
    Y = D2RGB @ X; zz = Y[2]
    uu = np.round(Y[0] / zz * F_RGB + W / 2 - 0.5).astype(int); vv = np.round(Y[1] / zz * F_RGB + H / 2 - 0.5).astype(int)
    ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H) & (zz > 0)
    out = np.full((H, W), np.inf, np.float32)
    np.minimum.at(out, (vv[ok], uu[ok]), zz[ok]); out[np.isinf(out)] = 0
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--zipdir', required=True); ap.add_argument('--seqmap', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    smap = json.load(open(a.seqmap))
    by_scene = {}
    for k, ids in smap.items(): by_scene.setdefault(k.split('/')[0], []).append((k.split('/')[1], ids))
    for scene, seqs in by_scene.items():
        zp = os.path.join(a.zipdir, scene + '.zip')
        if not os.path.exists(zp): print('missing', zp, flush=True); continue
        outer = zipfile.ZipFile(zp)
        for seq, ids in seqs:
            of = os.path.join(a.out, f'{scene}_{seq}.npz')
            if os.path.exists(of): continue
            inner = zipfile.ZipFile(io.BytesIO(outer.read(f'{scene}/{seq}.zip')))
            fids = sorted({i for k in ids for i in (k, k + 1)})
            names = set(inner.namelist())
            fids = [i for i in fids if f'{seq}/frame-{i:06d}.color.png' in names]
            rgb = np.stack([np.array(Image.open(io.BytesIO(inner.read(f'{seq}/frame-{i:06d}.color.png'))).convert('RGB')) for i in fids])
            dep = np.stack([proj_depth(np.array(Image.open(io.BytesIO(inner.read(f'{seq}/frame-{i:06d}.depth.png'))))) for i in fids])
            pose = np.stack([np.loadtxt(io.BytesIO(inner.read(f'{seq}/frame-{i:06d}.pose.txt'))) for i in fids])
            np.savez_compressed(of, rgb=rgb, depth=dep, c2w=pose, ids=np.array(fids), kf=np.array(ids), K=np.array([[F_RGB, 0, W / 2], [0, F_RGB, H / 2], [0, 0, 1]]))
            print('saved', of, rgb.shape, flush=True)


if __name__ == '__main__':
    main()
