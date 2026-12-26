"""UV-space triangle rasteriser in plain PyTorch. Runs on any torch device (xpu / cuda / cpu).

Stands in for nvdiffrast in the texture bake: for every texel of a T x T atlas it finds the triangle that
covers the texel centre and the barycentric weights of that centre. There is no depth test and no
perspective, because the charts of a UV atlas do not overlap.

Texel (row r, column c) has its centre at uv = ((c + 0.5) / T, (r + 0.5) / T).
"""
import torch


def _edge(ax, ay, bx, by, px, py):
    """Twice the signed area of triangle (a, b, p)."""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def rasterize_uv(uv, faces, size, budget=1 << 24, eps=1e-4):
    """uv [V,2] in [0,1], faces [F,3] -> (face_id [T,T] int64, -1 where empty; bary [T,T,3] float32)."""
    dev, T = uv.device, int(size)
    faces = faces.long()
    p = uv.float() * T                                   # texel units
    tri = p[faces]                                       # [F,3,2]
    lo = torch.floor(tri.min(1).values - 0.5).clamp_(0, T - 1).long()
    hi = torch.ceil(tri.max(1).values - 0.5).clamp_(0, T - 1).long()
    side = (hi - lo + 1).max(1).values                   # square window that holds the triangle's bbox
    area2 = _edge(tri[:, 0, 0], tri[:, 0, 1], tri[:, 1, 0], tri[:, 1, 1], tri[:, 2, 0], tri[:, 2, 1])
    order = torch.argsort(side)
    order = order[area2[order].abs() > 1e-12]            # drop zero-area triangles
    sides = side[order].cpu().tolist()
    face_id = torch.full((T * T,), -1, dtype=torch.int64, device=dev)

    # pass 1: which triangle owns each texel. Triangles are taken smallest window first, in batches that
    # keep (batch * window * window) under `budget` elements.
    i, n = 0, len(sides)
    while i < n:
        j = min(n, i + max(1, budget // (sides[i] * sides[i])))
        while j > i + 1 and (j - i) * sides[j - 1] * sides[j - 1] > budget:
            j = i + (j - i) // 2
        sel = order[i:j]
        s = sides[j - 1]
        off = torch.arange(s, device=dev)
        cx = lo[sel, 0].view(-1, 1, 1) + off.view(1, 1, s)          # column index, [n,1,s]
        cy = lo[sel, 1].view(-1, 1, 1) + off.view(1, s, 1)          # row index,    [n,s,1]
        ok = (cx <= hi[sel, 0].view(-1, 1, 1)) & (cy <= hi[sel, 1].view(-1, 1, 1))
        qx, qy = cx.float() + 0.5, cy.float() + 0.5
        t = tri[sel]
        ax, ay, bx, by, kx, ky = (t[:, 0, 0].view(-1, 1, 1), t[:, 0, 1].view(-1, 1, 1), t[:, 1, 0].view(-1, 1, 1),
                                  t[:, 1, 1].view(-1, 1, 1), t[:, 2, 0].view(-1, 1, 1), t[:, 2, 1].view(-1, 1, 1))
        d = area2[sel].view(-1, 1, 1)
        wa = _edge(bx, by, kx, ky, qx, qy) / d
        wb = _edge(kx, ky, ax, ay, qx, qy) / d
        wc = _edge(ax, ay, bx, by, qx, qy) / d
        inside = ok & (wa >= -eps) & (wb >= -eps) & (wc >= -eps)
        flat = (cy * T + cx).expand_as(inside)[inside]
        fid = sel.view(-1, 1, 1).expand_as(inside)[inside]
        face_id.scatter_reduce_(0, flat, fid, reduce="amax", include_self=True)   # deterministic on shared edges
        i = j

    # pass 2: barycentrics of each covered texel centre in its owning triangle
    bary = torch.zeros((T * T, 3), dtype=torch.float32, device=dev)
    hit = torch.nonzero(face_id >= 0).squeeze(1)
    if hit.numel():
        t = tri[face_id[hit]]
        qx = (hit % T).float() + 0.5
        qy = torch.div(hit, T, rounding_mode="floor").float() + 0.5
        d = area2[face_id[hit]]
        w = torch.stack([_edge(t[:, 1, 0], t[:, 1, 1], t[:, 2, 0], t[:, 2, 1], qx, qy),
                         _edge(t[:, 2, 0], t[:, 2, 1], t[:, 0, 0], t[:, 0, 1], qx, qy),
                         _edge(t[:, 0, 0], t[:, 0, 1], t[:, 1, 0], t[:, 1, 1], qx, qy)], 1) / d[:, None]
        w = w.clamp_(min=0)
        bary[hit] = w / w.sum(1, keepdim=True).clamp_(min=1e-12)
    return face_id.view(T, T), bary.view(T, T, 3)


def interpolate(attr, faces, face_id, bary):
    """attr [V,C] per-vertex values -> [T,T,C] per-texel values (zeros where face_id < 0)."""
    covered = face_id >= 0
    out = torch.zeros(face_id.shape + (attr.shape[1],), dtype=attr.dtype, device=attr.device)
    corners = attr[faces.long()[face_id[covered]]]                    # [M,3,C]
    out[covered] = (corners * bary[covered].to(attr.dtype).unsqueeze(-1)).sum(1)
    return out
