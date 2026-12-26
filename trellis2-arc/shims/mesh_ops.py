"""CPU/numpy stand-ins for the CuMesh calls inside TRELLIS.2's Mesh class (fill_holes / simplify / remove_faces)."""
import numpy as np, torch

def fill_holes_np(v, f, max_perimeter=3e-2):
    """Close boundary loops whose perimeter <= max_perimeter with a centroid fan (CuMesh fill_holes equivalent).
    Only clean manifold loops (one outgoing boundary edge per vertex) are traced; anything ambiguous is left open."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])             # directed half-edges
    key = np.minimum(e[:, 0], e[:, 1]).astype(np.int64) * (len(v) + 1) + np.maximum(e[:, 0], e[:, 1])
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    b = e[cnt[inv] == 1]                                                         # boundary half-edges a->b
    if len(b) == 0: return v, f, 0
    # boundary runs opposite to the hole: walk b->a so the fan matches face winding.
    # Edge-based tracing: a vertex shared by two holes just has two exits; take any unused one.
    from collections import defaultdict
    out = defaultdict(list)
    for a, c in b: out[int(c)].append(int(a))
    nv = [v]; nf = [f]; base = len(v); filled = 0
    for s0 in list(out):
        while out[s0]:
            loop = [s0]; cur = out[s0].pop(); ok = True
            while cur != s0:
                if not out[cur] or len(loop) > 100000: ok = False; break
                loop.append(cur); cur = out[cur].pop()
            if not ok or len(loop) < 3: continue
            L = np.array(loop); P = v[L]
            per = np.linalg.norm(P - np.roll(P, -1, 0), axis=1).sum()
            if per > max_perimeter: continue
            cidx = base; base += 1; nv.append(P.mean(0, keepdims=True))
            nf.append(np.stack([L, np.roll(L, -1), np.full(len(L), cidx)], 1)); filled += 1
    return np.concatenate(nv).astype(v.dtype), np.concatenate(nf).astype(f.dtype), filled

def install(Mesh):
    def fill_holes(self, max_hole_perimeter=3e-2):
        v = self.vertices.detach().float().cpu().numpy(); f = self.faces.cpu().numpy()
        v2, f2, n = fill_holes_np(v, f, max_hole_perimeter)
        print(f"[mesh_ops] fill_holes: closed {n} loops", flush=True)
        self.vertices = torch.from_numpy(v2).to(self.vertices.device, self.vertices.dtype)
        self.faces = torch.from_numpy(f2).to(self.faces.device, self.faces.dtype)
    def remove_faces(self, face_mask):
        self.faces = self.faces[~face_mask.to(self.faces.device)]
    def simplify(self, target=1000000, verbose=False, options={}):
        if self.faces.shape[0] <= target: return
        import fast_simplification
        v, f = fast_simplification.simplify(self.vertices.float().cpu().numpy(), self.faces.cpu().numpy().astype(np.int64),
                                            target_reduction=1 - target / self.faces.shape[0])
        self.vertices = torch.from_numpy(v).to(self.vertices.device, self.vertices.dtype)
        self.faces = torch.from_numpy(f).to(self.faces.device, self.faces.dtype)
    Mesh.fill_holes, Mesh.remove_faces, Mesh.simplify = fill_holes, remove_faces, simplify
