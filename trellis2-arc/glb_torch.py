"""TRELLIS.2 mesh -> textured GLB without CuMesh or nvdiffrast (both CUDA-only).

Follows the same steps as upstream's o_voxel.postprocess.to_glb:
  remesh (or clean) -> decimate -> UV unwrap -> rasterise UV space -> project texels onto the dense original
  surface -> trilinear-sample the PBR attribute volume -> inpaint -> trimesh GLB.
Pieces: fast-simplification for decimation, xatlas for UVs, a scipy KD-tree for the closest-surface step
(stands in for cuBVH), shims/uv_raster.py for the UV raster (stands in for nvdiffrast), shims/remesh_udf.py
for the narrow-band remesh (stands in for CuMesh). Runs on any torch device.

Environment switches:
  REMESH=0        skip the remesh and use the clean + two-stage decimation path (worse on thin interior shells)
  REMESH_RES=N    cap the remesh grid (default: the model's own grid size)
  XA_MAX_FACES=N  decimate further before xatlas if the mesh has more than N faces (xatlas gets very slow on
                  meshes that break into many charts, such as hair)
  XA_ITERS, XA_PAD  xatlas chart iterations (default 1) and packing padding (default 4)
  SNAP=normal|nn|none  how texels are snapped to the dense surface (default normal)
  GLB_VERBOSE=0   quiet
"""
import os, sys, time
import numpy as np, torch, trimesh, trimesh.visual, cv2
from PIL import Image
from scipy.spatial import cKDTree
import fast_simplification, xatlas
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shims"))
import uv_raster
from flex_gemm.ops.grid_sample import grid_sample_3d


def _log(*a):
    if os.environ.get("GLB_VERBOSE", "1") == "1": print("[glb]", *a, flush=True)


def _clean(v, f, min_comp_frac=1e-5):
    m = trimesh.Trimesh(v, f, process=True)              # merges duplicate verts, drops degenerate faces
    m.update_faces(m.unique_faces()); m.remove_unreferenced_vertices()
    comps = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1)
    area = m.area_faces; tot = area.sum(); keep = np.zeros(len(m.faces), bool)
    for c in comps:                                      # drop tiny connected components, by area
        if area[c].sum() >= min_comp_frac * tot: keep[c] = True
    m.update_faces(keep); m.remove_unreferenced_vertices()
    return m


def _simplify(m, target, clean):
    t = time.time()
    v, f = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int64),
                                        target_reduction=1 - target / len(m.faces))
    m = _clean(v, f) if clean else trimesh.Trimesh(v, f, process=True)
    _log(f"simplify -> {len(m.faces)} faces {time.time()-t:.1f}s")
    return m


def to_glb(mesh, decimation_target=300000, texture_size=2048, aabb=((-.5, -.5, -.5), (.5, .5, .5))):
    """mesh: the MeshWithVoxel that Trellis2ImageTo3DPipeline.run() returns (or a namespace with the same
    fields: vertices, faces, attrs, coords, layout, voxel_size). Returns a trimesh.Trimesh with PBR textures."""
    dev = mesh.vertices.device
    attr_volume, coords, layout = mesh.attrs, mesh.coords, mesh.layout
    aabb = torch.tensor(aabb, dtype=torch.float32, device=dev)
    vs = mesh.voxel_size
    vs = vs.float().to(dev) if torch.is_tensor(vs) else torch.tensor([vs] * 3 if isinstance(vs, float) else vs, dtype=torch.float32, device=dev)
    if vs.numel() == 1: vs = vs.repeat(3)
    grid_size = ((aabb[1] - aabb[0]) / vs).round().int()
    v0 = mesh.vertices.float().cpu().numpy(); f0 = mesh.faces.long().cpu().numpy()

    # 1. remesh (default) or clean, then decimate
    t = time.time()
    remesh = os.environ.get("REMESH", "1") == "1"
    if remesh:      # same setting as upstream's remesh=True, remesh_band=1, remesh_project=0
        import remesh_udf
        rv, rf = remesh_udf.remesh(v0, f0, res=int(os.environ.get("REMESH_RES", int(grid_size.max()))), band=1.0, log=_log)
        m = trimesh.Trimesh(rv, rf, process=True); stages = (decimation_target,)
    else:           # upstream's remesh=False path: clean, 3x target, clean, target
        m = _clean(v0, f0); stages = (decimation_target * 3, decimation_target)
    _log(f"prep {len(f0)} -> {len(m.faces)} faces {time.time()-t:.1f}s")
    for tgt in stages:
        if len(m.faces) > tgt: m = _simplify(m, tgt, clean=not remesh)
    if not remesh: m.fix_normals()
    xa_max = int(os.environ.get("XA_MAX_FACES", "0"))
    if xa_max and len(m.faces) > xa_max: m = _simplify(m, xa_max, clean=False)

    # 2. UV unwrap
    t = time.time()
    atlas = xatlas.Atlas(); atlas.add_mesh(m.vertices.astype(np.float32), m.faces.astype(np.uint32))
    co = xatlas.ChartOptions(); co.max_iterations = int(os.environ.get("XA_ITERS", "1"))
    po = xatlas.PackOptions(); po.resolution = texture_size; po.padding = int(os.environ.get("XA_PAD", "4")); po.bilinear = True
    atlas.generate(co, po)
    vmap, out_f, uvs = atlas[0]
    _log(f"xatlas {len(uvs)} uv-verts {time.time()-t:.1f}s")
    out_v = m.vertices[vmap].astype(np.float32); normals = m.vertex_normals[vmap].astype(np.float32)

    # 3. rasterise UV space, get each texel's 3D position on the decimated mesh
    t = time.time(); T = texture_size
    uv_t = torch.from_numpy(np.ascontiguousarray(uvs)).float().to(dev)
    F_t = torch.from_numpy(out_f.astype(np.int64)).to(dev)
    face_id, bary = uv_raster.rasterize_uv(uv_t, F_t, T)
    mask = face_id >= 0
    pos = uv_raster.interpolate(torch.from_numpy(out_v).to(dev), F_t, face_id, bary)
    valid_pos = pos[mask].cpu().numpy(); _log(f"uv raster {int(mask.sum())} texels {time.time()-t:.1f}s")

    # 4. snap texels onto the dense original surface
    #   normal: nearest of 8 dense vertices whose normal agrees with the texel normal (skips interior shells)
    #   nn:     plain nearest dense vertex        none: sample at the texel's own position
    mode = os.environ.get("SNAP", "normal"); t = time.time()
    if mode == "none":
        snapped = torch.from_numpy(valid_pos).float().to(dev)
    else:
        tree = cKDTree(v0)
        if mode == "nn":
            _, nn = tree.query(valid_pos, workers=-1)
        else:
            dn = trimesh.Trimesh(v0, f0, process=False).vertex_normals
            tn = uv_raster.interpolate(torch.from_numpy(normals).to(dev), F_t, face_id, bary)[mask].cpu().numpy()
            tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12
            _, kk = tree.query(valid_pos, k=8, workers=-1)
            agree = (dn[kk] * tn[:, None, :]).sum(-1) > 0.2
            first = np.where(agree.any(1), agree.argmax(1), 0)
            nn = kk[np.arange(len(kk)), first]
        snapped = torch.from_numpy(v0[nn]).float().to(dev)
    _log(f"snap[{mode}] {time.time()-t:.1f}s")

    # 5. sample the PBR attribute volume, inpaint the gaps between charts
    t = time.time()
    attrs = torch.zeros(T, T, attr_volume.shape[1], device=dev)
    attrs[mask] = grid_sample_3d(attr_volume.float(), torch.cat([torch.zeros_like(coords[:, :1]), coords], -1).int(),
                                 shape=torch.Size([1, attr_volume.shape[1], *grid_size.tolist()]),
                                 grid=((snapped - aabb[0]) / vs).reshape(1, -1, 3), mode="trilinear").reshape(-1, attr_volume.shape[1])
    _log(f"sample attrs {time.time()-t:.1f}s")
    mk = mask.cpu().numpy(); A = attrs.cpu().numpy(); hole = (~mk).astype(np.uint8)
    u8 = lambda x: np.clip(x * 255, 0, 255).astype(np.uint8)
    base = cv2.inpaint(u8(A[..., layout["base_color"]]), hole, 3, cv2.INPAINT_TELEA)
    met = cv2.inpaint(u8(A[..., layout["metallic"]]), hole, 1, cv2.INPAINT_TELEA)[..., None]
    rough = cv2.inpaint(u8(A[..., layout["roughness"]]), hole, 1, cv2.INPAINT_TELEA)[..., None]
    alpha = cv2.inpaint(u8(A[..., layout["alpha"]]), hole, 1, cv2.INPAINT_TELEA)[..., None]
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base, alpha], -1)), baseColorFactor=np.array([255, 255, 255, 255], np.uint8),
        metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(met), rough, met], -1)),
        metallicFactor=1.0, roughnessFactor=1.0, alphaMode="OPAQUE", doubleSided=not remesh)

    # 6. to glTF axes (Y up), flip V
    out_v = out_v.copy(); out_v[:, 1], out_v[:, 2] = out_v[:, 2].copy(), -out_v[:, 1].copy()
    normals[:, 1], normals[:, 2] = normals[:, 2].copy(), -normals[:, 1].copy()
    uvs = uvs.copy(); uvs[:, 1] = 1 - uvs[:, 1]
    return trimesh.Trimesh(out_v, out_f, vertex_normals=normals, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uvs, material=mat))
