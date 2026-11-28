"""Unified wrapper for feed-forward 3D models. run(name, imgs(N,3,H,W) in [0,1]) ->
dict(local_points (N,H,W,3) camera frame, conf (N,H,W), c2w (N,4,4), K (N,3,3) or None)"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np, torch
sys.path.insert(0, ROOT + '/repos/Pi3')
sys.path.insert(0, ROOT + '/repos/vggt')
_M = {}


_C3 = next((d for d in [ROOT + '/repos/CUT3R', ROOT + '/repos/CUT3R'] if _os.path.isdir(d)), ROOT + '/repos/CUT3R')


def _load(name, dev):
    if name in _M: return _M[name]
    if name == 'pi3':
        from pi3.models.pi3 import Pi3; m = Pi3.from_pretrained('yyfz233/Pi3')
    elif name.startswith('pi3_rsd'):  # pi3 + self-distilled RS LoRA; ckpt dir from env RSD_CKPT
        from pi3.models.pi3 import Pi3; from peft import PeftModel
        m = PeftModel.from_pretrained(Pi3.from_pretrained('yyfz233/Pi3'), _os.environ.get('RSD_CKPT', ROOT + '/ckpt/pi3_rsdistill')).merge_and_unload()
    elif name == 'pi3x':
        from pi3.models.pi3x import Pi3X; m = Pi3X.from_pretrained('yyfz233/Pi3X')
    elif name == 'vggt':
        from vggt.models.vggt import VGGT; m = VGGT.from_pretrained('facebook/VGGT-1B')
    elif name == 'mapanything':
        from mapanything.models import MapAnything; m = MapAnything.from_pretrained('facebook/map-anything')
    elif name == 'da3':
        from depth_anything_3.api import DepthAnything3; m = DepthAnything3.from_pretrained('depth-anything/DA3-LARGE-1.1')
    elif name == 'cut3r':
        sys.path.insert(0, _C3); sys.path.insert(0, _C3 + '/src')
        from dust3r.model import ARCroco3DStereo
        m = ARCroco3DStereo.from_pretrained(_os.environ.get('CUT3R_CKPT', next(p for p in [ROOT + '/ckpt/cut3r_512_dpt_4_64.pth', ROOT + '/ckpt/cut3r_512_dpt_4_64.pth'] if _os.path.exists(p))))
        # CUT3R gives its pose token position -1. The compiled cuRoPE kernel computes angle = pos * inv_freq directly, which is
        # valid for negative positions, but the pure-PyTorch fallback looks angles up with embedding() and indexes out of range.
        # Compute the angles directly, exactly like the CUDA kernel.
        def _apply_rope1d(self, tokens, pos1d, cos, sin):
            D = tokens.shape[-1]
            inv = 1.0 / (self.base ** (torch.arange(0, D, 2, device=tokens.device).float() / D))
            f = pos1d.float()[..., None] * inv; f = torch.cat((f, f), -1).to(tokens.dtype)[:, None]
            return tokens * f.cos() + self.rotate_half(tokens) * f.sin()
        # CUT3R imports RoPE2D as 'models.pos_embed' (croco dir on sys.path), so patch every loaded copy of the module
        for _mn, _mod in list(sys.modules.items()):
            _R = getattr(_mod, 'RoPE2D', None) if _mn.endswith('pos_embed') else None
            if _R is not None and hasattr(_R, 'apply_rope1d'): _R.apply_rope1d = _apply_rope1d
    else:
        raise ValueError(name)
    _M[name] = m.to(dev).eval(); return _M[name]


def _lp_from_depth(d, K):
    N, H, W = d.shape; u, v = np.meshgrid(np.arange(W), np.arange(H))
    return np.stack([(u[None] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * d,
                     (v[None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * d, d], -1)


def _w2c_to_c2w(E):
    N = len(E); c2w = np.tile(np.eye(4), (N, 1, 1)); R = E[:, :3, :3]; t = E[:, :3, 3]
    c2w[:, :3, :3] = R.transpose(0, 2, 1); c2w[:, :3, 3] = -np.einsum('nji,nj->ni', R, t); return c2w


def focal_from_local(lp):
    N, H, W, _ = lp.shape
    u = np.arange(W)[None, None, :] - (W - 1) / 2; v = np.arange(H)[None, :, None] - (H - 1) / 2
    z = lp[..., 2]
    fx = np.median((u * z / lp[..., 0])[(z > 1e-6) & (np.abs(u) > W * 0.15)])
    fy = np.median((v * z / lp[..., 1])[(z > 1e-6) & (np.abs(v) > H * 0.15)])
    return float(fx), float(fy)


@torch.no_grad()
def run(name, imgs, dev='cuda'):
    m = _load(name, dev)
    if name == 'da3':
        ims = [(x.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8) for x in imgs]
        pr = m.inference(image=ims, process_res=imgs.shape[-1])
        d = np.asarray(pr.depth, dtype=np.float64); K = np.asarray(pr.intrinsics, dtype=np.float64); E = np.asarray(pr.extrinsics, dtype=np.float64)
        if E.shape[-2] == 3: E = np.concatenate([E, np.tile(np.array([[[0, 0, 0, 1.]]]), (len(E), 1, 1))], 1)
        conf = np.asarray(pr.conf) if pr.conf is not None else np.ones_like(d)
        return dict(local_points=_lp_from_depth(d, K), conf=conf, c2w=_w2c_to_c2w(E), K=K)
    if name == 'cut3r':
        import tempfile, cv2 as _cv2
        sys.path.insert(0, _C3); sys.path.insert(0, _C3 + '/src')
        from dust3r.inference import inference as c3_inference
        from dust3r.utils.camera import pose_encoding_to_camera
        from dust3r.utils.image import load_images as c3_load
        with tempfile.TemporaryDirectory(dir=_os.environ.get('TMPDIR', '/tmp')) as td:
            paths = []
            for i, x in enumerate(imgs):
                f = _os.path.join(td, f'{i:04d}.png'); _cv2.imwrite(f, (x.permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).round().astype(np.uint8)); paths.append(f)
            ims = c3_load(paths, size=512, verbose=False)
            views = [dict(img=im['img'], ray_map=torch.full((im['img'].shape[0], 6, im['img'].shape[-2], im['img'].shape[-1]), torch.nan),
                          true_shape=torch.from_numpy(im['true_shape']), idx=i, instance=str(i), camera_pose=torch.eye(4)[None],
                          img_mask=torch.tensor(True)[None], ray_mask=torch.tensor(False)[None], update=torch.tensor(True)[None],
                          reset=torch.tensor(False)[None]) for i, im in enumerate(ims)]
            outputs, _ = c3_inference(views, m, dev)
        lp = np.concatenate([o['pts3d_in_self_view'].float().cpu().numpy() for o in outputs['pred']])
        conf = np.concatenate([o['conf_self'].float().cpu().numpy() for o in outputs['pred']])
        c2w = np.concatenate([pose_encoding_to_camera(o['camera_pose'].clone()).float().cpu().numpy() for o in outputs['pred']])
        return dict(local_points=lp, conf=conf, c2w=c2w, K=None)
    if name == 'mapanything':
        import tempfile, os, cv2 as _cv2
        from mapanything.utils.image import load_images
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR', '/tmp')) as td:
            paths = []
            for i, x in enumerate(imgs):
                f = os.path.join(td, f'{i:04d}.png'); _cv2.imwrite(f, (x.permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).round().astype(np.uint8)); paths.append(f)
            views = load_images(paths)
            preds = m.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype='bf16', apply_mask=False, mask_edges=False)
        lp = np.concatenate([p['pts3d_cam'].float().cpu().numpy() for p in preds]); conf = np.concatenate([p['conf'].float().cpu().numpy() for p in preds])
        c2w = np.concatenate([p['camera_poses'].float().cpu().numpy() for p in preds]); K = np.concatenate([p['intrinsics'].float().cpu().numpy() for p in preds])
        return dict(local_points=lp, conf=conf, c2w=c2w, K=K)
    dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    x = imgs.to(dev)
    N, _, H, W = x.shape
    with torch.amp.autocast('cuda', dtype=dt):
        if name.startswith('pi3'):
            r = m(x[None])
            lp = r['local_points'][0].float().cpu().numpy()
            conf = torch.sigmoid(r['conf'][0, ..., 0]).float().cpu().numpy()
            c2w = r['camera_poses'][0].float().cpu().numpy()
            return dict(local_points=lp, conf=conf, c2w=c2w, K=None)
        if name == 'vggt':
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
            r = m(x)
            ext, K = pose_encoding_to_extri_intri(r['pose_enc'], (H, W))
            ext = ext[0].float().cpu().numpy(); K = K[0].float().cpu().numpy()
            d = r['depth'][0, ..., 0].float().cpu().numpy()
            conf = r['depth_conf'][0].float().cpu().numpy()
            u, v = np.meshgrid(np.arange(W), np.arange(H))
            lp = np.stack([(u[None] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * d,
                           (v[None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * d, d], -1)
            c2w = np.tile(np.eye(4), (N, 1, 1)); R = ext[:, :3, :3]; t = ext[:, :3, 3]
            c2w[:, :3, :3] = R.transpose(0, 2, 1); c2w[:, :3, 3] = -np.einsum('nji,nj->ni', R, t)
            return dict(local_points=lp, conf=conf, c2w=c2w, K=K)
