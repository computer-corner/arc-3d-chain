# [xpu port] import-only stub: raises if anything actually rasterizes through nvdiffrast
def __getattr__(n):
    raise NotImplementedError(f"nvdiffrast.torch.{n}: CUDA-only; the XPU path uses glb_torch.py + uv_raster.py")
