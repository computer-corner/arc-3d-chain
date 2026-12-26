"""Narrow-band remesh (stand-in for CuMesh remesh_narrow_band_dc, band=1, project_back=0), numpy/scipy/scikit-image.
Unsigned distance to the dense surface on the voxel-grid corners near the surface, marching cubes at iso=band voxels,
keep the outer sheet (largest component). Removes interior shells, closes small holes, yields a closed manifold."""
import time, numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy import ndimage
from skimage.measure import marching_cubes

def remesh(v, f, res=1024, band=1.0, pts_per_voxel_area=6.0, log=print):
    t = time.time()
    m = trimesh.Trimesh(v, f, process=False)
    h = 1.0 / res                                        # voxel size; mesh lives in [-0.5,0.5]^3
    n = int(m.area / (h * h) * pts_per_voxel_area)
    P = np.concatenate([m.sample(n), v])                 # dense surface samples (spacing ~0.4 voxel)
    tree = cKDTree(P)
    g = np.floor((P + 0.5) * res).astype(np.int64)
    lo = g.min(0) - 4; hi = g.max(0) + 5; shp = tuple(hi - lo)
    occ = np.zeros(shp, bool); gg = g - lo; occ[gg[:, 0], gg[:, 1], gg[:, 2]] = True
    bandmask = ndimage.binary_dilation(occ, iterations=3)
    idx = np.argwhere(bandmask)
    d, _ = tree.query((idx + lo) * h - 0.5, workers=-1)
    vol = np.full(shp, 4.0 * h, np.float32); vol[idx[:, 0], idx[:, 1], idx[:, 2]] = d
    log(f"udf {len(idx)} corners, grid {shp}, {time.time()-t:.1f}s")
    t = time.time()
    vv, ff, _, _ = marching_cubes(vol, level=band * h)
    vv = (vv + lo) * h - 0.5
    out = trimesh.Trimesh(vv, ff, process=True)
    parts = out.split(only_watertight=False)
    # outer offset sheet = the one with the largest bounding volume (inner sheets are nested inside it)
    big = max(parts, key=lambda p: (np.prod(p.extents), len(p.faces)))
    keep = [p for p in parts if p is big or not _inside_bbox(p, big)]
    out = trimesh.util.concatenate(keep) if len(keep) > 1 else big
    if out.volume < 0: out.invert()                      # normals outward
    log(f"marching cubes -> {len(ff)} faces, {len(parts)} sheets, kept {len(keep)} ({len(out.faces)} faces) {time.time()-t:.1f}s")
    return out.vertices.astype(np.float32), out.faces.astype(np.int64)

def _inside_bbox(p, big):
    return bool(np.all(p.bounds[0] >= big.bounds[0]) and np.all(p.bounds[1] <= big.bounds[1]))
