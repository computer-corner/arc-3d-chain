"""Pure-PyTorch stand-in for FlexGEMM / o-voxel CUDA 3D hashmaps (device-agnostic: xpu/cpu/cuda).
The caller-allocated (keys, vals) buffers are kept for API compatibility; the real index is a sorted
int64 key array stashed on the keys tensor, queried with searchsorted. Missing -> 0xffffffff."""
import torch
MISS = 0xffffffff

def _lin(c, W, H, D):
    c = c.long()
    return ((c[:, 0] * W + c[:, 1]) * H + c[:, 2]) * D + c[:, 3]

def insert_3d_idx_as_val(keys, vals, coords, W, H, D):
    k = _lin(coords, W, H, D)
    sk, order = torch.sort(k)
    keys._xk, keys._xv = sk, order            # val = row index in coords

def lookup_3d(keys, vals, coords, W, H, D):
    c = coords.long()
    inb = (c[:, 1] >= 0) & (c[:, 1] < W) & (c[:, 2] >= 0) & (c[:, 2] < H) & (c[:, 3] >= 0) & (c[:, 3] < D)
    q = _lin(c, W, H, D)
    sk, sv = keys._xk, keys._xv
    pos = torch.searchsorted(sk, q).clamp_(0, sk.numel() - 1)
    hit = inb & (sk[pos] == q)
    out = torch.full_like(q, MISS)
    out[hit] = sv[pos[hit]]
    return out
