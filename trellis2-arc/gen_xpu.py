"""TRELLIS.2-4B image -> textured GLB on an Intel Arc GPU through PyTorch XPU. No CUDA anywhere.

usage:  python gen_xpu.py IMAGE OUTDIR [N_SEEDS=1] [FIRST_SEED=1]

Writes OUTDIR/pre.png (input after background removal), OUTDIR/seed{S}.glb and OUTDIR/results.json.

Folder layout it expects (override with the environment variables in brackets):
  third_party/TRELLIS.2   upstream checkout with patches/trellis2-xpu.patch applied   [T2_SRC]
  third_party/FlexGEMM    upstream checkout with patches/flexgemm-xpu.patch applied   [FLEXGEMM_SRC]
  models/TRELLIS.2-4B                        weights from Hugging Face               [T2_MODELS = the models folder]
  models/TRELLIS-image-large                 (only ckpts/ss_dec_conv3d_16l8_fp16.*)
  models/dinov3-vitl16-pretrain-lvd1689m     (gated download, Meta DINOv3 licence)
  models/BiRefNet                            (background removal, MIT)

Other switches:
  T2_DEVICE=xpu|cpu      device (default xpu)
  T2_MAX_TOKENS=24000    token cap of the 1024 cascade. Lower = less memory; the cascade then steps the
                         resolution down instead of running out of memory. Upstream's default is 49152.
  T2_HR_FLOOR=1024       lowest resolution the cascade may step down to
  T2_LOW_VRAM=1          move idle stage models off the GPU (upstream's low_vram mode)
  GLB=0                  stop after generation, write only the raw mesh (.ply)
  SAVE_RAW=1             also write seed{S}_raw.ply      SAVE_MESH=1  also write seed{S}_mesh.pt for glb_only.py
  DECIM=300000  TEX=2048 decimation target and texture size of the GLB
  MEMLOG=1               print time and peak GPU memory per pipeline stage
  LOW_PRIORITY=1         run at below-normal process priority (needs psutil)
  SPILL_LIMIT_GB=1.0     Windows only: stop if the process spills more than this into shared system memory
"""
import os, sys, time, json, traceback, functools

HERE = os.path.dirname(os.path.abspath(__file__))
T2_SRC = os.environ.get("T2_SRC", os.path.join(HERE, "third_party", "TRELLIS.2"))
FG_SRC = os.environ.get("FLEXGEMM_SRC", os.path.join(HERE, "third_party", "FlexGEMM"))
MODELS = os.environ.get("T2_MODELS", os.path.join(HERE, "models"))
for p in (HERE, os.path.join(T2_SRC, "o-voxel"), FG_SRC, T2_SRC, os.path.join(HERE, "shims")):
    sys.path.insert(0, p)

if len(sys.argv) < 3:
    sys.exit(__doc__)
IMG, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 1
S0 = int(sys.argv[4]) if len(sys.argv) > 4 else 1

os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "flash_attn")          # resolves to shims/flash_attn (plain SDPA)
os.environ.setdefault("SPARSE_CONV_BACKEND", "flex_gemm")
os.environ.setdefault("FLEX_GEMM_USE_AUTOTUNE_CACHE", "0")
os.environ.setdefault("T2_MAX_TOKENS", "24000")
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import torch, numpy as np, trimesh
DEV = os.environ.get("T2_DEVICE", "xpu")
XPU = DEV.startswith("xpu")
if XPU and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
    sys.exit("torch.xpu is not available. Install the XPU build of PyTorch and a current Intel GPU driver.")

# The upstream code calls .cuda() in many places. Send those calls to our device instead of editing each one.
torch.Tensor.cuda = lambda self, *a, **k: self.to(DEV)
torch.nn.Module.cuda = lambda self, *a, **k: self.to(DEV)
_sync = torch.xpu.synchronize if XPU else (lambda *a, **k: None)
_empty = torch.xpu.empty_cache if XPU else (lambda *a, **k: None)
_peak = (lambda: torch.xpu.max_memory_allocated() / 2**30) if XPU else (lambda: 0.0)
_reset_peak = torch.xpu.reset_peak_memory_stats if XPU else (lambda *a, **k: None)
torch.cuda.empty_cache = _empty
torch.cuda.synchronize = _sync
torch.cuda.get_device_name = lambda *a, **k: (torch.xpu.get_device_name(0) if XPU else "cpu")

if os.environ.get("LOW_PRIORITY") == "1":
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)

from PIL import Image
from trellis2.pipelines import Trellis2ImageTo3DPipeline
import trellis2.modules.sparse.conv.config as conv_config
conv_config.FLEX_GEMM_ALGO = "explicit_gemm"                         # FlexGEMM's pure-torch path
from trellis2.representations.mesh.base import Mesh as _Mesh
import mesh_ops; mesh_ops.install(_Mesh)                             # CuMesh calls inside the pipeline -> numpy

_STAGE = "load"
def _spill_gb():
    """Windows: GB of this process's GPU memory that sits in shared system RAM. -1 if it cannot be read."""
    import subprocess
    cmd = "(Get-Counter '\\GPU Process Memory(pid_%d*)\\Shared Usage').CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object Sum" % os.getpid()
    try:
        return float(subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=20).stdout.strip() or 0) / 2**30
    except Exception:
        return -1.0

if os.name == "nt" and os.environ.get("SPILL_LIMIT_GB"):
    import threading
    def _guard(limit=float(os.environ["SPILL_LIMIT_GB"])):
        while True:
            time.sleep(10); g = _spill_gb()
            if g > limit:
                print(f"SPILL_GUARD stop: {g:.1f} GB in shared memory during stage {_STAGE} (limit {limit} GB)", flush=True); os._exit(3)
    threading.Thread(target=_guard, daemon=True).start()

def _stagewrap(name, fn):
    @functools.wraps(fn)
    def w(*a, **k):
        global _STAGE; _STAGE = name
        _sync(); _reset_peak(); t = time.time()
        out = fn(*a, **k); _sync()
        if os.environ.get("MEMLOG") == "1":
            print(f"MEMLOG {name:28s} {time.time()-t:7.1f}s peak {_peak():6.2f} GB", flush=True)
        return out
    return w
for _n in ("sample_sparse_structure", "sample_shape_slat", "sample_shape_slat_cascade", "decode_shape_slat", "sample_tex_slat", "decode_tex_slat"):
    setattr(Trellis2ImageTo3DPipeline, _n, _stagewrap(_n, getattr(Trellis2ImageTo3DPipeline, _n)))

# Build a pipeline config that points at local folders where they exist, and that uses BiRefNet (MIT) for
# background removal. Upstream's pipeline.json names briaai/RMBG-2.0 there, which is gated and non-commercial.
# The original pipeline.json is not changed; the result is written next to it as pipeline.arc.json.
T2_DIR = os.path.join(MODELS, "TRELLIS.2-4B")
cfg = json.load(open(os.path.join(T2_DIR, "pipeline.json")))
def _local(name, fallback):
    d = os.path.join(MODELS, name).replace("\\", "/")
    return d if os.path.exists(d) else fallback
a = cfg["args"]
ss = os.path.join(MODELS, "TRELLIS-image-large", "ckpts", "ss_dec_conv3d_16l8_fp16").replace("\\", "/")
if os.path.exists(ss + ".safetensors"): a["models"]["sparse_structure_decoder"] = ss
a["image_cond_model"]["args"]["model_name"] = _local("dinov3-vitl16-pretrain-lvd1689m", "facebook/dinov3-vitl16-pretrain-lvd1689m")
a["rembg_model"] = {"name": "BiRefNet", "args": {"model_name": _local("BiRefNet", "ZhengPeng7/BiRefNet")}}
json.dump(cfg, open(os.path.join(T2_DIR, "pipeline.arc.json"), "w"), indent=2)

os.makedirs(OUT, exist_ok=True)
t0 = time.time()
p = Trellis2ImageTo3DPipeline.from_pretrained(T2_DIR, "pipeline.arc.json")
for k, m in p.models.items():                                        # the bf16 checkpoints run as fp16
    if hasattr(m, "convert_to") and getattr(m, "dtype", None) == torch.bfloat16: m.convert_to(torch.float16)
p.rembg_model.model.float()
p.low_vram = os.environ.get("T2_LOW_VRAM", "1") == "1"
p.to(torch.device(DEV)); p._device = torch.device(DEV)
print(f"device {torch.cuda.get_device_name()}  torch {torch.__version__}  load_s {time.time()-t0:.1f}", flush=True)

pre = p.preprocess_image(Image.open(IMG)); pre.save(os.path.join(OUT, "pre.png"))
DO_GLB = os.environ.get("GLB", "1") == "1"
res_path = os.path.join(OUT, "results.json")
for seed in range(S0, S0 + N):
    r = {}
    try:
        _sync(); _reset_peak(); t = time.time()
        m = p.run(pre, seed=seed, pipeline_type="1024_cascade", preprocess_image=False,
                  max_num_tokens=int(os.environ["T2_MAX_TOKENS"]))[0]
        _sync()
        r["gen_s"] = round(time.time() - t, 1); r["peak_gb"] = round(_peak(), 2)
        v = m.vertices.float().cpu().numpy(); f = m.faces.cpu().numpy()
        r.update(verts=len(v), faces=len(f), nan=bool(np.isnan(v).any()))
        if not DO_GLB or os.environ.get("SAVE_RAW") == "1":
            trimesh.Trimesh(v, f, process=False).export(os.path.join(OUT, f"seed{seed}_raw.ply"))
        if os.environ.get("SAVE_MESH") == "1":                       # decoded state, for glb_only.py
            torch.save(dict(vertices=m.vertices.cpu(), faces=m.faces.cpu(), attrs=m.attrs.cpu(), coords=m.coords.cpu(),
                            layout=m.layout, voxel_size=m.voxel_size), os.path.join(OUT, f"seed{seed}_mesh.pt"))
        if DO_GLB:
            import glb_torch; t = time.time(); _STAGE = "glb"
            g = glb_torch.to_glb(m, decimation_target=int(os.environ.get("DECIM", "300000")),
                                 texture_size=int(os.environ.get("TEX", "2048")))
            g.export(os.path.join(OUT, f"seed{seed}.glb")); r["glb_s"] = round(time.time() - t, 1)
            r["glb_faces"] = int(len(g.faces))
        del m
    except Exception as e:
        r["err"] = repr(e)[:300]; traceback.print_exc()
    print("seed", seed, r, flush=True); _empty()
    allr = json.load(open(res_path)) if os.path.exists(res_path) else {}
    allr[str(seed)] = r; json.dump(allr, open(res_path, "w"), indent=1)
print("GEN_DONE", flush=True)
