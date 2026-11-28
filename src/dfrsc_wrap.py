"""Learned RS-correction baseline: DFRSC-3F (Cao et al., CVPR 2024), official weights. Three consecutive RS frames
(t-1, t, t+1) -> GS image of frame t at its middle row. Used as a pre-processing step in front of a frozen 3DFM.
basicsr is only needed for its registry decorator, so it is stubbed."""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, types, importlib.util, numpy as np, torch, torch.nn.functional as F

_M = {}
DIR = next(d for d in [_os.environ.get('DFRSC_DIR', ''), ROOT + '/repos/DFRSC', ROOT + '/repos/DFRSC'] if d and _os.path.isdir(d))


def _stub():
    if 'basicsr.utils.registry' in sys.modules: return
    class _R:
        def register(self, *a, **k): return lambda c: c
    for n in ['basicsr', 'basicsr.utils', 'basicsr.utils.registry']: sys.modules.setdefault(n, types.ModuleType(n))
    sys.modules['basicsr.utils.registry'].ARCH_REGISTRY = _R()


def load(ckpt=None):
    ckpt = ckpt or _os.environ.get('DFRSC_CKPT', DIR + '/ckpt/dfrsc_3f_bsrsc.pth')
    if ckpt in _M: return _M[ckpt]
    _stub()
    spec = importlib.util.spec_from_file_location('dfrsc_arch', DIR + '/model/dfrsc.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    m = mod.DFRSC(in_channels=3, inner_channels=[16, 28, 40, 64, 96], out_channels=3, num_frames=3, num_flows=4, num_blocks=3)
    sd = torch.load(ckpt, map_location='cpu'); m.load_state_dict(sd['params_ema'], strict=True)
    _M[ckpt] = m.cuda().eval(); return _M[ckpt]


def time_map(H, W):  # same as DFRSC dataset/augment.py distortion_map(ref_row=(H-1)/2)
    r = torch.arange(H, dtype=torch.float32) / (H - 1)
    return (r - (H - 1) / 2 / (H - 1)).view(1, 1, H, 1).expand(1, 1, H, W)


@torch.no_grad()
def correct(prev, cur, nxt, ckpt=None):
    """uint8 HxWx3 RGB frames -> corrected uint8 HxWx3 RGB of `cur`."""
    m = load(ckpt); H, W = cur.shape[:2]
    x = torch.from_numpy(np.stack([prev, cur, nxt]).astype(np.float32) / 255.).permute(0, 3, 1, 2)  # (3,3,H,W)
    ph, pw = (-H) % 16, (-W) % 16
    if ph or pw: x = F.pad(x, (0, pw, 0, ph), mode='replicate')
    Hp, Wp = x.shape[-2:]
    tm = time_map(H, W); tm = F.pad(tm, (0, pw, 0, ph), mode='replicate') if (ph or pw) else tm
    x = torch.cat([x, tm.expand(3, 1, Hp, Wp)], 1)[None].cuda()  # (1,3,4,Hp,Wp)
    out = m(x)[0][0, :, :H, :W].clamp(0, 1)
    return (out.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
