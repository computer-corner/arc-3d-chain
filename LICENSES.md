# Licences

Read from the primary sources on 2026-12-25 (the repository LICENSE file, the Hugging Face model
metadata and licence file, or PyPI metadata). This is a reading of licence texts by engineers, not legal
advice. Check anything you plan to sell against the licence text itself.

This repository holds only patch files, small scripts and documents. It contains no upstream source
tree, no model weights and no binaries.

## Read this first: things that are not plain permissive

| # | What | Why it matters |
|---|---|---|
| 1 | **Background removal in upstream TRELLIS.2 defaults to `briaai/RMBG-2.0`** | Gated download, CC BY-NC 4.0 (non-commercial). `gen_xpu.py` does not use it: it switches the pipeline to `ZhengPeng7/BiRefNet` (MIT). If you run upstream's own scripts you get RMBG-2.0 unless you change `pipeline.json`. |
| 2 | **DINOv3 image encoder** (`facebook/dinov3-vitl16-pretrain-lvd1689m`), required by TRELLIS.2 | Custom "DINOv3 License" from Meta. Download is gated (manual approval). Commercial use is not barred, but you may only pass the weights on under the same licence, and it bars military, weapons, nuclear and ITAR-controlled uses. Meta may amend it. |
| 3 | **`facebook/opt-350m`**, referenced by UniRig's skeleton model | Meta's OPT licence is **non-commercial research only**. UniRig loads only the *configuration file* of that model (`AutoConfig.from_pretrained`) to build an empty transformer, then loads its own MIT weights. Whether a config file alone carries the restriction is a legal question we have not answered. Unclear: treat as open before any commercial use. |
| 4 | **UniRig contains GPL-3.0 code** (`src/model/michelangelo/`, derived from NeuralCarver/Michelangelo) | Two hunks of our UniRig change touch those files. They are in a separate patch file, `unirig-arc/patches/unirig-xpu-michelangelo-gpl3.patch`, and that file is under GPL-3.0-or-later whatever licence the rest of this repository takes. A product that ships UniRig ships GPL code. |
| 5 | **`bpy` (Blender as a Python module)**, required by UniRig | GPL-3.0. Blender's licence page says scripts that use its Python API, if published, are shared under a GPL-compatible licence. Our UniRig patch edits `run.py`, which imports `bpy`. |
| 6 | **Intel runtime wheels** pulled in by the XPU build of PyTorch (`intel-sycl-rt`, `intel-cmplr-lib-rt`, `dpcpp-cpp-rt`, `intel-opencl-rt`, `mkl`, ...) | Proprietary Intel licences (Intel EULA for Developer Tools, Intel Simplified Software License). Free to use, including commercially. Do not copy the wheels into a repository; let `pip` fetch them. |
| 7 | **nvdiffrast and nvdiffrec** (named in upstream TRELLIS.2's README) | Nvidia Source Code License, non-commercial (research or evaluation only). **Not used on this path**: `glb_torch.py` and `shims/uv_raster.py` replace it, and `shims/nvdiffrast/` is an empty stub that raises if anything calls it. nvdiffrec's licence was not read. |
| 8 | **Hunyuan3D-2 `custom_rasterizer`** | Not in this repository. Our first working version used a rasteriser ported from that code. The Hunyuan3D-2 licence excludes the EU, UK and South Korea, and two files in that folder carry a non-commercial header. We wrote `shims/uv_raster.py` from scratch instead and left the port out. |
| 9 | `easydict` | LGPL-3.0-only. Importing it is fine; changes to easydict itself stay LGPL. |
| 10 | Standalone `Pointcept/PointTransformerV3` repository | Now CC BY-NC 4.0 with a commercial-licence notice. The copy inside UniRig (`src/model/pointcept/`) carries an MIT licence file (Pointcept, 2024), and that copy is what our patch touches. |

Could not be read directly on the day: the DINOv3 Hugging Face card (gated; the licence was read from
the `facebookresearch/dinov3` GitHub repository instead), the live Blender licence page (read from a web
archive copy dated 2026-12-24), Intel's licence pages (read through a text summary, so clause wording
is not checked character by character), and the licence of the VRoid part of UniRig's training data.

## Upstream code that the patches apply to

| Project | Commit the patch is against | Licence | Patches may be redistributed | Commercial use |
|---|---|---|---|---|
| [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (includes `o-voxel`) | `75fbf0183001ed9876c8dbb35de6b68552ee08bd` | MIT | Yes | Yes |
| [JeffreyXiang/FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) | `6dd94a859c26ee8246888502eada3dd8ad85532e` | MIT | Yes | Yes |
| [VAST-AI-Research/UniRig](https://github.com/VAST-AI-Research/UniRig), all but the next row | `6793c6640ff01c8fb389f3993434124bb43d2933` | MIT | Yes | Yes |
| UniRig `src/model/michelangelo/` | same commit | GPL-3.0-or-later (file headers) | Yes, under GPL-3.0-or-later | Yes, with the GPL's source-sharing duty |
| UniRig `src/model/pointcept/` | same commit | MIT (licence file in that folder) | Yes | Yes |

## Model weights (none are in this repository)

| Weights | Licence | Gated | Commercial use | Notes |
|---|---|---|---|---|
| `microsoft/TRELLIS.2-4B` | MIT | No | Yes | The model card says nothing about DINOv3 or background removal; see rows 1 and 2 above. |
| `microsoft/TRELLIS-image-large` (only the sparse-structure decoder is used) | MIT | No | Yes | |
| `facebook/dinov3-vitl16-pretrain-lvd1689m` | DINOv3 License (custom) | Yes | Not barred | Row 2 above. |
| `ZhengPeng7/BiRefNet` | MIT | No | Yes | The author's README notes some training sets are research-only and gives his view that this does not bind users of the weights. That is his assessment, not legal advice. |
| `VAST-AI/UniRig` (skeleton and skin checkpoints) | MIT | No | Yes | The card says the checkpoints were trained on Articulation-XL2.0 (CC BY 4.0, built on Objaverse-XL, ODC-By). The skin checkpoint is a pickle that needs `weights_only=False`; check its SHA-256 against Hugging Face before loading (README has the values). |
| `facebook/opt-350m` (config file only) | OPT licence, non-commercial research | No | **No** | Row 3 above. |

## Python packages the two halves install

| Package | Licence (PyPI metadata) | Commercial use |
|---|---|---|
| torch, torchvision (XPU build) | BSD-3-Clause and other permissive terms | Yes |
| Intel runtime wheels pulled in by torch XPU | Intel proprietary licences | Yes; do not rebundle (row 6) |
| transformers, kornia, timm, lightning, pytorch-lightning, huggingface_hub, safetensors, opencv-python-headless | Apache-2.0 | Yes |
| xatlas, fast-simplification, trimesh, open3d, python-box, einops | MIT | Yes |
| scipy, scikit-image, numpy | BSD family | Yes |
| pillow | MIT-CMU | Yes |
| easydict | LGPL-3.0-only | Yes (row 9) |
| bpy 4.2.0 | GPL-3.0 | Yes, copyleft (row 5) |

Licences of libraries bundled inside wheels (for example what ships inside the OpenCV or SciPy wheels)
were not reviewed. `addict`, `omegaconf`, `pyrender`, `plyfile`, `zstandard` and `psutil` were not
looked up on the day.

## Licence of this repository's own files

Apache License 2.0 (see `LICENSE` and `NOTICE`), with the one GPL exception below. The reasoning:

- A patch is a derivative of the file it changes. The TRELLIS.2, FlexGEMM and main UniRig patches change
  MIT files, so MIT (or any licence MIT allows) works for them.
- `unirig-arc/patches/unirig-xpu-michelangelo-gpl3.patch` must be GPL-3.0-or-later.
- `trellis2-arc/glb_torch.py` follows the steps of upstream's `o_voxel/postprocess.py` (MIT, Microsoft).
  Microsoft's MIT notice is carried in `NOTICE`.
