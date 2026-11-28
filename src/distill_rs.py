"""Line-delay-randomised self-distillation (sensor-agnostic RS robustness). Targets: frozen model on GS frames (make_targets_gs.py).
Each training sample synthesises RS from the GS frames with a random readout time T_r (rotation-only model, angular velocity =
teacher's own), and the target of every RS pixel is the teacher point at the GS location it was sampled from. A fraction of
samples uses T_r = 0 (plain GS) so the student stays unchanged on global-shutter input.
usage: python distill_rs.py --targets data/distill_gs --steps 3000 --out ckpt/pi3_rsd_rand"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, glob, re, time, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src'); sys.path.insert(0, ROOT + '/repos/Pi3')
from distill import losses


def synth_map(H, W, K, w, delay):
    """RS pixel (u,v) -> GS (mid-row) source pixel, rotation-only, first order (same model as rs_synth.rs_synth)."""
    Ki = np.linalg.inv(K); uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d = np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T
    rv = w[None, None, :] * ((vv - H / 2) * delay)[..., None]
    p = (d + np.cross(rv, d)) @ K.T
    return (p[..., 0] / p[..., 2]).astype(np.float32), (p[..., 1] / p[..., 2]).astype(np.float32)


def load_sources(d):
    S = []
    remap = lambda p: re.sub(r'^/dev/shm/xl_\d+', ROOT, str(p))
    for f in sorted(glob.glob(os.path.join(d, '*.npz'))):
        z = np.load(f, allow_pickle=True); n = len(z['frames'])
        src = dict(name=os.path.basename(f), size=tuple(int(x) for x in z['size']), und=int(z['undistort']), Kraw=z['Kraw'], D=z['D'], maps=None,
                   frames=[[remap(p) for p in fr] for fr in z['frames']], tgt_lp=z['tgt_lp'], tgt_c2w=z['tgt_c2w'], omega=z['omega'], Kw=z['Kw'])
        S.append(src); print('loaded', src['name'], n, src['size'], flush=True)
    return S


def load_gs(src, path):
    H, W = src['size']
    if src['und'] == 2:
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if src['maps'] is None:
            src['maps'] = cv2.fisheye.initUndistortRectifyMap(src['Kraw'], src['D'], np.eye(3), src['Kraw'], (g.shape[1], g.shape[0]), cv2.CV_32FC1)
        im = cv2.cvtColor(cv2.remap(g, src['maps'][0], src['maps'][1], cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
    else:
        im = cv2.imread(path)[:, :, ::-1]
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def sample(src, ci, idx, Tr):
    """returns student input (N,3,H,W) float, target lp (N,h,w,3), target c2w (N,4,4)"""
    H, W = src['size']; K = src['Kw'][ci].astype(np.float64); delay = Tr / H
    tl_all = src['tgt_lp'][ci].astype(np.float32); h, w = tl_all.shape[1:3]
    ims, tl = [], []
    for i in idx:
        gs = load_gs(src, src['frames'][ci][i])
        if Tr > 0:
            mx, my = synth_map(H, W, K, src['omega'][ci][i].astype(np.float64), delay)
            ims.append(cv2.remap(gs, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            mxs = cv2.resize(mx, (w, h), interpolation=cv2.INTER_LINEAR) * (w / W); mys = cv2.resize(my, (w, h), interpolation=cv2.INTER_LINEAR) * (h / H)
            t = np.stack([cv2.remap(tl_all[i][..., c], mxs, mys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan) for c in range(3)], -1)
        else:
            ims.append(gs); t = tl_all[i]
        tl.append(t)
    x = torch.from_numpy(np.stack(ims).astype(np.float32) / 255.).permute(0, 3, 1, 2)
    return x, torch.from_numpy(np.stack(tl)), torch.from_numpy(src['tgt_c2w'][ci][idx])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--targets', required=True); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--nframes', type=int, default=8); ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--accum', type=int, default=2); ap.add_argument('--tr_max', type=float, default=0.040); ap.add_argument('--p_gs', type=float, default=0.2)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from pi3.models.pi3 import Pi3
    from peft import LoraConfig, get_peft_model
    model = Pi3.from_pretrained('yyfz233/Pi3').cuda()
    for p in model.parameters(): p.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=['qkv', 'proj'], lora_dropout=0.0))
    model.print_trainable_parameters()
    S = load_sources(a.targets); wts = np.array([len(s['frames']) for s in S], float); wts /= wts.sum()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    rng = np.random.default_rng(0); t0 = time.time(); hist = []; skipped = 0; best = 1e9; trs = []
    model.train()
    for step in range(a.steps):
        for _ in range(a.accum):
            src = S[rng.choice(len(S), p=wts)]; ci = rng.integers(len(src['frames'])); n = len(src['frames'][ci])
            st = rng.integers(0, n - a.nframes + 1); idx = np.arange(st, st + a.nframes)
            Tr = 0.0 if rng.random() < a.p_gs else float(rng.uniform(0.005, a.tr_max)); trs.append(Tr)
            x, tl, tc = sample(src, ci, idx, Tr)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                r = model(x.cuda()[None])
            lp = r['local_points'][0].float(); c2w = r['camera_poses'][0].float()
            l_pts, l_rot, l_tr = losses(lp, c2w, tl.cuda(), tc.cuda())
            tot = l_pts + 10.0 * l_rot + l_tr
            med = np.median([h[0] + 10 * h[1] + h[2] for h in hist[-200:]]) if len(hist) > 20 else None
            if (med is not None and tot.item() > 5 * med) or not torch.isfinite(tot):
                skipped += 1; continue
            (tot / a.accum).backward(); hist.append([l_pts.item(), l_rot.item(), l_tr.item()])
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        if step % 50 == 0 and hist:
            h = np.mean(hist[-50 * a.accum:], 0); run_loss = h[0] + 10 * h[1] + h[2]
            print(f'step {step} pts {h[0]:.4f} rot {np.degrees(h[1]):.3f}deg tr {h[2]:.4f} skipped {skipped} meanTr {1e3*np.mean(trs[-100:]):.1f}ms {time.time() - t0:.0f}s', flush=True)
            if step >= 300 and run_loss < best:
                best = run_loss; model.save_pretrained(a.out + '_best'); print(f'best {best:.4f} at step {step}', flush=True)
        if (step + 1) % 1000 == 0 or step + 1 == a.steps:
            model.save_pretrained(a.out); print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
