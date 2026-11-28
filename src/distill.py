"""Self-distillation: make a 3DFM natively RS-robust (single pass, no temporal neighbours) using its own self-unrolled
predictions on unlabeled RS video as targets. LoRA on attention qkv/proj of encoder + decoder.
usage: python distill.py --targets data/distill --model pi3 --steps 3000 --out ckpt/pi3_rsdistill"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, glob, time, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, ROOT + '/src'); sys.path.insert(0, ROOT + '/repos/Pi3')
from unroll import to_t, downscale


def load_clips(d):
    C = []
    for f in sorted(glob.glob(os.path.join(d, '*.npz'))):
        z = np.load(f, allow_pickle=True)
        fr, tl, tc = z['frames'], z['tgt_lp'], z['tgt_c2w']  # decompress each array ONCE (indexing z[...] re-reads it)
        K, und, Kraw, D = z['K'], int(z['undistort']), z['Kraw'], z['D']
        import re
        remap = lambda p: re.sub(r'^/dev/shm/xl_\d+', ROOT, str(p))  # targets made inside another job's /dev/shm workspace
        for i in range(len(fr)):
            C.append(dict(frames=[remap(p) for p in fr[i]], tgt_lp=tl[i], tgt_c2w=tc[i], K=K, undistort=und, Kraw=Kraw, D=D, src=os.path.basename(f)))
        print('loaded', os.path.basename(f), len(fr), flush=True)
    return C


_FMAPS = {}


def load_imgs(c, idx):
    ims = []
    for i in idx:
        if c['undistort'] == 2:  # TUM RS-VI: grayscale fisheye (equidistant), undistorted with new K = K
            g = cv2.imread(c['frames'][i], cv2.IMREAD_GRAYSCALE); key = (g.shape, c['K'].tobytes())
            if key not in _FMAPS:
                _FMAPS[key] = cv2.fisheye.initUndistortRectifyMap(c['K'], c['D'], np.eye(3), c['K'], (g.shape[1], g.shape[0]), cv2.CV_32FC1)
            m1, m2 = _FMAPS[key]; im = cv2.cvtColor(cv2.remap(g, m1, m2, cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
        else:
            im = cv2.imread(c['frames'][i])[:, :, ::-1]
            if c['undistort']: im = cv2.undistort(im, c['Kraw'], c['D'], None, c['K'])
        ims.append(im)
    ims, _, _ = downscale(ims, c['K'], 0.0)
    return torch.stack([to_t(x) for x in ims])


def rot_geodesic(Ra, Rb):
    c = ((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.arccos(c.clamp(-1 + 1e-6, 1 - 1e-6))


def losses(lp, c2w, tgt_lp, tgt_c2w):
    """lp: (N,H,W,3) student; tgt_lp: (N,h,w,3); c2w (N,4,4)"""
    N, H, W, _ = lp.shape; h, w = tgt_lp.shape[1:3]
    p = F.interpolate(lp.permute(0, 3, 1, 2), size=(h, w), mode='area').permute(0, 2, 3, 1)
    tz = tgt_lp[..., 2]; m = torch.isfinite(tgt_lp).all(-1) & (tz > 1e-4)
    s = (tgt_lp[m].norm(dim=-1).median() / p[m].norm(dim=-1).median().clamp_min(1e-6)).detach()
    l_pts = ((s * p - tgt_lp).abs().sum(-1)[m]).mean() / tgt_lp[m].norm(dim=-1).median()
    Rp = c2w[:-1, :3, :3].transpose(-1, -2) @ c2w[1:, :3, :3]; Rt = tgt_c2w[:-1, :3, :3].transpose(-1, -2) @ tgt_c2w[1:, :3, :3]
    l_rot = rot_geodesic(Rp, Rt).mean()
    tp = (c2w[:-1, :3, :3].transpose(-1, -2) @ (c2w[1:, :3, 3] - c2w[:-1, :3, 3])[..., None])[..., 0] * s
    tt = (tgt_c2w[:-1, :3, :3].transpose(-1, -2) @ (tgt_c2w[1:, :3, 3] - tgt_c2w[:-1, :3, 3])[..., None])[..., 0]
    l_tr = (tp - tt).norm(dim=-1).mean() / tgt_lp[m].norm(dim=-1).median()
    return l_pts, l_rot, l_tr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--targets', required=True); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--nframes', type=int, default=8); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--accum', type=int, default=2); ap.add_argument('--holdout', default=''); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from pi3.models.pi3 import Pi3
    from peft import LoraConfig, get_peft_model
    model = Pi3.from_pretrained('yyfz233/Pi3').cuda()
    for p in model.parameters(): p.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=['qkv', 'proj'], lora_dropout=0.0))
    model.print_trainable_parameters()
    clips = [c for c in load_clips(a.targets) if not (a.holdout and a.holdout in c['src'])]
    print('clips', len(clips), flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    rng = np.random.default_rng(0); t0 = time.time(); hist = []; skipped = 0; best = 1e9
    model.train()
    for step in range(a.steps):
        for _ in range(a.accum):
            c = clips[rng.integers(len(clips))]; n = len(c['frames'])
            st = rng.integers(0, n - a.nframes + 1); idx = np.arange(st, st + a.nframes)
            imgs = load_imgs(c, idx).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                r = model(imgs[None])
            lp = r['local_points'][0].float(); c2w = r['camera_poses'][0].float()
            tl = torch.from_numpy(c['tgt_lp'][idx].astype(np.float32)).cuda(); tc = torch.from_numpy(c['tgt_c2w'][idx]).cuda()
            l_pts, l_rot, l_tr = losses(lp, c2w, tl, tc)
            tot = (l_pts + 10.0 * l_rot + l_tr)
            # spike guard: skip degenerate clips (e.g. near-static camera -> unstable scale normalisation)
            med = np.median([h[0] + 10 * h[1] + h[2] for h in hist[-200:]]) if len(hist) > 20 else None
            if (med is not None and tot.item() > 5 * med) or not torch.isfinite(tot):
                skipped += 1; continue
            (tot / a.accum).backward(); hist.append([l_pts.item(), l_rot.item(), l_tr.item()])
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        if step % 50 == 0 and hist:
            h = np.mean(hist[-50 * a.accum:], 0); print(f'step {step} pts {h[0]:.4f} rot {np.degrees(h[1]):.3f}deg tr {h[2]:.4f} skipped {skipped} {time.time() - t0:.0f}s', flush=True)
            run_loss = h[0] + 10 * h[1] + h[2]
            if step >= 200 and run_loss < best:  # keep the best (lowest running loss) adapter, not just the last
                best = run_loss; model.save_pretrained(a.out + '_best'); print(f'best {best:.4f} at step {step}', flush=True)
        if (step + 1) % 1000 == 0 or step + 1 == a.steps:
            model.save_pretrained(a.out); print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
