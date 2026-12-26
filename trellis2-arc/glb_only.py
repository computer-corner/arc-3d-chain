"""Re-export a decoded mesh saved by gen_xpu.py (SAVE_MESH=1) to a GLB, without generating again.

usage:  python glb_only.py seedN_mesh.pt out.glb

T2_DEVICE=cpu runs the whole export on the CPU, so the GPU is free for the next seed.
DECIM and TEX set the decimation target and texture size (defaults 300000 and 2048).
"""
import os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
FG_SRC = os.environ.get("FLEXGEMM_SRC", os.path.join(HERE, "third_party", "FlexGEMM"))
for p in (HERE, FG_SRC, os.path.join(HERE, "shims")):
    sys.path.insert(0, p)
os.environ.setdefault("FLEX_GEMM_USE_AUTOTUNE_CACHE", "0")
if len(sys.argv) < 3:
    sys.exit(__doc__)

import torch
import glb_torch

dev = os.environ.get("T2_DEVICE", "xpu")
d = torch.load(sys.argv[1], weights_only=False)      # a file you wrote yourself with SAVE_MESH=1
m = types.SimpleNamespace(**{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()})
t = time.time()
g = glb_torch.to_glb(m, decimation_target=int(os.environ.get("DECIM", "300000")), texture_size=int(os.environ.get("TEX", "2048")))
g.export(sys.argv[2])
print("glb_s", round(time.time() - t, 1), flush=True)
