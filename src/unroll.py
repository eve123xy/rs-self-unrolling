"""Training-free rolling-shutter self-unrolling for any feed-forward 3D model.
images: list of HxW(x3) uint8 (undistorted pinhole, intrinsics K), times: seconds per frame,
line_delay: seconds per row (sign convention verified on TUM RS-VI: row v captured at t_mid + (v - H/2)*line_delay).
Returns per-iteration c2w (iteration 0 = plain model)."""
import numpy as np, cv2, torch
from scipy.spatial.transform import Rotation as Rot
from fm_models import run


def to_t(im, ls=518):
    if im.ndim == 2: im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    h, w = im.shape[:2]; s = ls / max(h, w)
    H = int(round(h * s / 14)) * 14; W = int(round(w * s / 14)) * 14
    return torch.from_numpy(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.).permute(2, 0, 1)


def unwarp_rot(im, K, w_cam, line_delay, iters=3):
    """rotation-only RS removal -> GS image at mid-exposure"""
    H, W = im.shape[:2]; r0 = H / 2; Ki = np.linalg.inv(K)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d = np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T; v = vv.copy()
    for _ in range(iters):
        rv = w_cam[None, None, :] * ((v - r0) * line_delay)[..., None]
        p = (d - np.cross(rv, d)) @ K.T; u_s = p[..., 0] / p[..., 2]; v = p[..., 1] / p[..., 2]
    return cv2.remap(im, u_s.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def unwarp_6dof(im, K, w_cam, v_cam, depth, line_delay, iters=3):
    """RS removal with rotation AND translation: output = GS image at mid-row time.
    depth: (H,W) z-depth of the target (mid-time) view in the SAME units as v_cam (model units; no metric scale needed)."""
    H, W = im.shape[:2]; r0 = H / 2; Ki = np.linalg.inv(K)
    if depth.shape != (H, W): depth = cv2.resize(depth.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    X = (np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T) * np.maximum(depth, 1e-6)[..., None]
    v = vv.copy()
    for _ in range(iters):
        dt = ((v - r0) * line_delay)[..., None]
        Y = X - v_cam[None, None, :] * dt          # translate into row camera position
        Y = Y - np.cross(w_cam[None, None, :] * dt, Y)  # rotate into row camera (small angle)
        p = Y @ K.T; u_s = p[..., 0] / p[..., 2]; v = p[..., 1] / p[..., 2]
    return cv2.remap(im, u_s.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def vel_from_poses(C, times):
    """linear velocity in camera frame (model units / s), 1/dt-weighted central differences"""
    V = []
    for i in range(len(C)):
        vs, wt = [], []
        for j0, j1 in [(i - 1, i), (i, i + 1)]:
            if 0 <= j0 and j1 < len(C):
                dt = times[j1] - times[j0]; vs.append(C[i, :3, :3].T @ (C[j1, :3, 3] - C[j0, :3, 3]) / dt); wt.append(1.0 / dt)
        V.append(np.average(vs, axis=0, weights=wt))
    return V


def omega_from_poses(C, times, causal=False):
    """angular velocity (rad/s, camera frame) per frame from c2w rotations; neighbours weighted by 1/dt
    (so densely sampled neighbours dominate when present)"""
    W = []
    for i in range(len(C)):
        ws, wt = [], []
        pairs = [(i - 1, i)] if (causal and i > 0) else [(i - 1, i), (i, i + 1)]
        for j0, j1 in pairs:
            if 0 <= j0 and j1 < len(C):
                dt = times[j1] - times[j0]
                ws.append(Rot.from_matrix(C[j0, :3, :3].T @ C[j1, :3, :3]).as_rotvec() / dt); wt.append(1.0 / dt)
        W.append(np.average(ws, axis=0, weights=wt))
    return W


_RAFT = None


def omega_from_flow(images, K, times):
    """classical baseline: angular velocity from RAFT flow between consecutive frames, rotation-only homography
    H = K R K^-1 fitted with RANSAC (OpenCV), R from H, omega = log(R)/dt; per-frame value = 1/dt-weighted average."""
    global _RAFT
    import torchvision
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    if _RAFT is None: _RAFT = raft_large(weights=Raft_Large_Weights.DEFAULT).cuda().eval()
    def prep(x):
        if x.ndim == 2: x = cv2.cvtColor(x, cv2.COLOR_GRAY2RGB)
        h, w = x.shape[:2]; H8, W8 = h // 8 * 8, w // 8 * 8
        return torch.from_numpy(x[:H8, :W8].astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].cuda()
    Ki = np.linalg.inv(K); pair_w = []
    with torch.no_grad():
        for i in range(len(images) - 1):
            fl = _RAFT(prep(images[i]), prep(images[i + 1]))[-1][0].permute(1, 2, 0).cpu().numpy()
            h, w = fl.shape[:2]; ys, xs = np.mgrid[4:h:8, 4:w:8]
            p0 = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32); p1 = p0 + fl[ys.ravel(), xs.ravel()]
            Hm, _ = cv2.findHomography(p0, p1, cv2.RANSAC, 1.0)
            if Hm is None: pair_w.append(np.zeros(3)); continue
            R = Ki @ Hm @ K; U, _, Vt = np.linalg.svd(R); R = U @ Vt
            if np.linalg.det(R) < 0: R = -R
            # H maps frame i pixels -> frame i+1 pixels for a pure rotation: x1 = K R_10 K^-1 x0, R_10 = R_i+1^T R_i (c2w)
            pair_w.append(Rot.from_matrix(R.T).as_rotvec() / (times[i + 1] - times[i]))
    W = []
    for i in range(len(images)):
        ws, wt = [], []
        for j in (i - 1, i):
            if 0 <= j < len(pair_w): ws.append(pair_w[j]); wt.append(1.0 / (times[j + 1] - times[j]))
        W.append(np.average(ws, axis=0, weights=wt))
    return W


def downscale(images, K, line_delay, ls=518):
    """work at model resolution: resize images, scale K; line delay per (new) row grows by the row ratio"""
    h, w = images[0].shape[:2]; s = ls / max(h, w)
    ims = [cv2.resize(x, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) for x in images]
    K2 = K.copy(); K2[:2] *= s
    return ims, K2, line_delay / s


def self_unroll(model, images, K, times, line_delay, iters=2, ls=518, full=False, mode='rot', omega_src='model', gate_px=0.0, causal=False):
    """returns list over iterations of c2w (or of full model outputs if full=True; each gets 'omega' used).
    mode: 'rot' (rotation-only unwarp) or '6dof' (rotation + translation using the model's own depth & velocity)."""
    images, K, line_delay = downscale(images, K, line_delay, ls)
    out = []
    r = run(model, torch.stack([to_t(x, ls) for x in images])); C = r['c2w']; r['omega'] = None; out.append(r if full else C)
    Wflow = omega_from_flow(images, K, times) if omega_src == 'flow' and iters > 0 else None
    if omega_src.split(':')[0] in ('models', 'modelsf') and iters > 0:  # consensus motion: camera velocity averaged over models
        from fm_models import focal_from_local
        x = torch.stack([to_t(im, ls) for im in images]); Ws = []
        for n in omega_src.split(':')[1].split(','):
            rn = r if n == model else run(n, x)
            # 'modelsf': each model's rotation is tied to its own focal estimate f_m, so f_m*omega_m is its estimate of the image-space
            # rotational motion; convert it to the focal K[0,0] used for unwarping before averaging
            f_m = focal_from_local(rn['local_points'])[0] * images[0].shape[1] / rn['local_points'].shape[2]
            sc = f_m / K[0, 0] if omega_src.startswith('modelsf') else 1.0
            Ws.append(sc * np.array(omega_from_poses(rn['c2w'], times, causal=causal)))
        Wflow = list(np.mean(Ws, axis=0))
    for _ in range(iters):
        W = Wflow if Wflow is not None else omega_from_poses(C, times, causal=causal)
        if mode == '6dof':
            V = vel_from_poses(C, times); Dp = r['local_points'][..., 2]
            ims = [unwarp_6dof(x, K, w, vv, d, line_delay) for x, w, vv, d in zip(images, W, V, Dp)]
        else:
            # speed gating: frames whose predicted RS skew (|omega| * readout * f) is below gate_px are left untouched
            Hh = images[0].shape[0]
            ims = [x if np.linalg.norm(w) * abs(line_delay) * Hh * K[0, 0] < gate_px else unwarp_rot(x, K, w, line_delay) for x, w in zip(images, W)]
        r = run(model, torch.stack([to_t(x, ls) for x in ims])); C = r['c2w']
        r['omega'] = np.array(W); out.append(r if full else C)
    return out


def scores(r, times):
    """GT-free criteria for selecting the line delay. Higher = better for all."""
    from fm_models import focal_from_local
    C = r['c2w']; lp = r['local_points']; N, H, W, _ = lp.shape
    conf = float(np.mean(r['conf']))
    # trajectory smoothness: negative mean norm of 2nd differences (pos normalised by path length; rot in deg)
    p = C[:, :3, 3]; L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum() + 1e-9
    acc = np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=1).mean() / L
    rv = np.array([Rot.from_matrix(C[i, :3, :3].T @ C[i + 1, :3, :3]).as_rotvec() for i in range(N - 1)])
    racc = np.degrees(np.linalg.norm(np.diff(rv, axis=0), axis=1).mean())
    # cross-frame depth consistency between neighbours
    if r.get('K') is not None: Ks = r['K']
    else:
        fx, fy = focal_from_local(lp); Ks = np.tile(np.array([[fx, 0, (W - 1) / 2], [0, fy, (H - 1) / 2], [0, 0, 1]]), (N, 1, 1))
    cons = []
    for a in range(N - 1):
        b = a + 1; T = np.linalg.inv(C[b]) @ C[a]
        P = lp[a, ::4, ::4].reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]; z = P[:, 2]; ok = z > 1e-6
        u = Ks[b][0, 0] * P[:, 0] / np.maximum(z, 1e-6) + Ks[b][0, 2]; v = Ks[b][1, 1] * P[:, 1] / np.maximum(z, 1e-6) + Ks[b][1, 2]
        ok &= (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        if ok.sum() < 20: continue
        zb = lp[b][np.round(v[ok]).astype(int), np.round(u[ok]).astype(int), 2]
        cons.append(float(np.median(np.abs(z[ok] - zb) / np.maximum(zb, 1e-6))))
    return dict(conf=conf, smooth_pos=-float(acc), smooth_rot=-float(racc), depth_cons=-float(np.mean(cons)) if cons else 0.)
