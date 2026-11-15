"""MOVi (Kubric) TFRecord reader without TensorFlow."""
import io, numpy as np
from PIL import Image
from tfrecord.reader import tfrecord_loader


def _png(b):
    return np.array(Image.open(io.BytesIO(b)))


def quat_to_R(q):  # kubric (w,x,y,z)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read(path, max_n=None):
    out = []
    for ex in tfrecord_loader(path, None):
        T = int(ex['metadata/num_frames'][0]); H = int(ex['metadata/height'][0]); W = int(ex['metadata/width'][0])
        n = int(ex['metadata/num_instances'][0])
        video = np.stack([_png(b) for b in ex['video']])[..., :3]
        dr = ex['metadata/depth_range']
        depth = np.stack([_png(b) for b in ex['depth']]).astype(np.float32)
        if depth.ndim == 4: depth = depth[..., 0]
        depth = dr[0] + depth / 65535.0 * (dr[1] - dr[0])
        seg = np.stack([_png(b) for b in ex['segmentations']])
        if seg.ndim == 4: seg = seg[..., 0]
        f_px = float(ex['camera/focal_length'][0] / ex['camera/sensor_width'][0] * W)
        K = np.array([[f_px, 0, W / 2], [0, f_px, H / 2], [0, 0, 1]])
        cpos = ex['camera/positions'].reshape(T, 3); cq = ex['camera/quaternions'].reshape(T, 4)
        # blender cam: looks -Z, up +Y  -> convert to OpenCV (looks +Z, y down): flip y,z axes
        c2w = np.tile(np.eye(4), (T, 1, 1))
        for t in range(T):
            c2w[t, :3, :3] = quat_to_R(cq[t]) @ np.diag([1, -1, -1]); c2w[t, :3, 3] = cpos[t]
        inst = dict(pos=ex['instances/positions'].reshape(n, T, 3), vel=ex['instances/velocities'].reshape(n, T, 3),
                    dyn=ex['instances/is_dynamic'].astype(bool), scale=ex['instances/scale'],
                    vis=ex['instances/visibility'].reshape(n, T))
        cf = ex['events/collisions/frame']; ci = ex['events/collisions/instances'].reshape(-1, 2)
        cforce = ex['events/collisions/force']
        out.append(dict(video=video, depth=depth, seg=seg, K=K, c2w=c2w, inst=inst, T=T, H=H, W=W,
                        coll=dict(frame=cf, inst=ci, force=cforce)))
        if max_n and len(out) >= max_n: break
    return out


def unproject(depth, K, c2w, ray_depth=False):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    if ray_depth: d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    Xc = d * depth[..., None]
    return Xc @ c2w[:3, :3].T + c2w[:3, 3]
