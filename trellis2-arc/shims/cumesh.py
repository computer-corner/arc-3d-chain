# [xpu port] import-only stub: TRELLIS.2 imports cumesh at module load; the XPU path never calls it (glb_torch.py replaces it).
class _Missing:
    def __init__(self, *a, **k): raise NotImplementedError("cumesh is CUDA-only; use glb_torch.py on XPU")
CuMesh = cuBVH = _Missing
class remeshing:
    @staticmethod
    def remesh_narrow_band_dc(*a, **k): raise NotImplementedError("cumesh remesh is CUDA-only")
