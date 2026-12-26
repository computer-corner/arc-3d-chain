# Picture to rigged 3D model on Intel Arc, no CUDA

This repository holds the changes that let two open-source projects run on Intel Arc graphics cards
through PyTorch's XPU backend, with nothing from NVIDIA on the path:

1. **TRELLIS.2** (Microsoft): one picture in, a textured 3D model (GLB) out.
2. **UniRig** (VAST-AI): a 3D model in, the same model with a skeleton and skin weights out.

Both projects are written for CUDA. They lean on compiled CUDA add-ons (flash-attn, spconv, FlexGEMM's
kernels, CuMesh, nvdiffrast, torch-cluster, torch-scatter). Here each of those is replaced by plain
PyTorch, NumPy or a small permissive library, so the same code runs on an Arc card, and on a CPU.

What is in here: patch files against named upstream commits, a few small scripts, and documents.
What is not: upstream source code, model weights, binaries, or upstream demo assets. You fetch those yourself
from their owners. Read `LICENSES.md` before you use any of it commercially; some pieces you will
download are gated or non-commercial.

## What it was run on

| | Half 1: TRELLIS.2 | Half 2: UniRig |
|---|---|---|
| Card | Intel Arc Pro B60 (24 GB) | Intel Arc Pro B50 (16 GB) |
| System | Windows 11 Pro, build 26200 | Linux Mint 22.3 (Ubuntu 24.04 base), kernel 6.14 |
| Intel driver | graphics driver 32.0.101.8976 | intel-opencl-icd and libze-intel-gpu1 26.40.40196.15, libze1 1.34.0 |
| Python | 3.12.6 | 3.11 (bpy 4.2.0 needs 3.11) |
| PyTorch | torch 2.16.0+xpu, torchvision 0.29.2+xpu | same |
| Intel runtime | the 2026.2.0 wheels that pip installs with torch XPU. No separate oneAPI install. | same |

Other Arc cards, other driver versions and the opposite pairing (TRELLIS.2 on Linux, UniRig on
Windows) have not been tried. Nothing here is compiled, so TRELLIS.2 on Linux should need only the
same `pip` lines, but that is a guess until someone runs it.

## Half 1: TRELLIS.2 on Windows (Arc Pro B60)

Commands are for PowerShell, run from the `trellis2-arc` folder of this repository.

1. Install a current Intel Arc graphics driver, Python 3.12 and Git.

2. Make the environment:
   ```powershell
   py -3.12 -m venv env
   env\Scripts\python -m pip install --upgrade pip
   env\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
   env\Scripts\python -m pip install -r requirements.txt
   env\Scripts\python -c "import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.get_device_name(0))"
   ```
   The last line must print `True` and the name of your card.

3. Fetch the two upstream projects at the commits the patches were made against, and apply the patches:
   ```powershell
   git clone https://github.com/microsoft/TRELLIS.2 third_party\TRELLIS.2
   git -C third_party\TRELLIS.2 checkout 75fbf0183001ed9876c8dbb35de6b68552ee08bd
   git -C third_party\TRELLIS.2 apply ..\..\patches\trellis2-xpu.patch
   git clone https://github.com/JeffreyXiang/FlexGEMM third_party\FlexGEMM
   git -C third_party\FlexGEMM checkout 6dd94a859c26ee8246888502eada3dd8ad85532e
   git -C third_party\FlexGEMM apply ..\..\patches\flexgemm-xpu.patch
   ```
   Do not run either project's `setup.py` or `setup.sh`. Nothing is built; `gen_xpu.py` puts the folders
   on the Python path.

4. Fetch the weights into `models\` (about 18 GB). `hf` comes with `huggingface_hub`.
   ```powershell
   env\Scripts\hf download microsoft/TRELLIS.2-4B --local-dir models\TRELLIS.2-4B
   env\Scripts\hf download microsoft/TRELLIS-image-large --include "ckpts/ss_dec_conv3d_16l8_fp16*" --local-dir models\TRELLIS-image-large
   env\Scripts\hf download ZhengPeng7/BiRefNet --local-dir models\BiRefNet
   env\Scripts\hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir models\dinov3-vitl16-pretrain-lvd1689m
   ```
   The DINOv3 download is gated: you must accept Meta's licence on its Hugging Face page and log in
   (`hf auth login`) first. We ran from local copies made earlier, so these four download lines are
   the one part of the instructions that was not re-run for this write-up.

5. Run it:
   ```powershell
   $env:HF_HUB_OFFLINE = "1"
   env\Scripts\python gen_xpu.py C:\path\to\picture.png out 1 1
   ```
   Arguments: picture, output folder, how many seeds, first seed. You get `out\pre.png` (the picture
   after background removal), `out\seed1.glb` and `out\results.json`. The switches are listed at the
   top of `gen_xpu.py`.

### What the TRELLIS.2 patches and scripts change

| CUDA-only piece | Replaced by | Where |
|---|---|---|
| flash-attn / xformers (sparse attention) | variable-length batches padded and run through PyTorch's own attention | `shims/flash_attn/` |
| FlexGEMM and o-voxel CUDA hash maps | sorted keys and `searchsorted` | `shims/xpu_hash.py`, two small stand-in modules in the patches |
| FlexGEMM sparse convolution kernels | FlexGEMM's own pure-PyTorch path, with the neighbour map and the im2col step done in chunks so memory stays bounded | `patches/flexgemm-xpu.patch` |
| FlexGEMM grid sample (CUDA, Triton) | FlexGEMM's own PyTorch version when not on CUDA | `patches/flexgemm-xpu.patch` |
| Triton autotune table (none for Arc) | made optional | `patches/flexgemm-xpu.patch` |
| CuMesh hole filling, simplify, face removal inside the pipeline | NumPy boundary-loop fill, fast-simplification | `shims/mesh_ops.py` |
| CuMesh narrow-band remesh | unsigned distance field from a KD-tree, marching cubes (scikit-image), keep the outer sheet | `shims/remesh_udf.py` |
| CuMesh simplify and UV unwrap | fast-simplification, xatlas | `glb_torch.py` |
| cuBVH closest point | KD-tree on the dense mesh, nearest vertex whose normal agrees | `glb_torch.py` |
| nvdiffrast (texture bake) | a UV-space rasteriser in plain PyTorch | `shims/uv_raster.py` |
| hard-coded `.cuda()` calls | redirected to the chosen device at run time; one string fixed in the BiRefNet wrapper | `gen_xpu.py`, `patches/trellis2-xpu.patch` |
| RMBG-2.0 background removal (gated, non-commercial) | BiRefNet (MIT) | `gen_xpu.py` |

`patches/trellis2-xpu.patch` also moves very large mesh extractions to the CPU, lets the token cap
lower the resolution below 1024 when asked, and frees GPU memory between the two decoders. The bf16
checkpoints are run as fp16.

## Half 2: UniRig on Linux (Arc Pro B50)

Commands are for bash, run from the `unirig-arc` folder of this repository.

1. Install Intel's GPU compute runtime for your distribution (the packages `intel-opencl-icd`,
   `libze-intel-gpu1` and `libze1`; on Ubuntu 24.04 they come from Intel's graphics PPA), Python 3.11
   and Git. Your user needs access to `/dev/dri/renderD*` (the `render` group).

2. Make the environment. We used `uv` to get Python 3.11; any Python 3.11 works.
   ```bash
   python3.11 -m venv env
   env/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
   env/bin/pip install -r requirements.txt
   env/bin/python -c "import bpy, torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.get_device_name(0), bpy.app.version_string)"
   ```
   Do not install flash-attn, spconv, torch-scatter or torch-cluster. The patch falls back to its own
   code when they are missing.

3. Fetch UniRig at the commit the patch was made against and apply both patch files:
   ```bash
   git clone https://github.com/VAST-AI-Research/UniRig
   git -C UniRig checkout 6793c6640ff01c8fb389f3993434124bb43d2933
   git -C UniRig apply ../patches/unirig-xpu.patch
   git -C UniRig apply ../patches/unirig-xpu-michelangelo-gpl3.patch
   ```

4. Fetch the weights (about 5.8 GB) and one small config file:
   ```bash
   cd UniRig
   ../env/bin/hf download VAST-AI/UniRig --include "skeleton/articulation-xl_quantization_256/*" "skin/articulation-xl/*" --local-dir experiments
   ../env/bin/hf download facebook/opt-350m config.json
   sha256sum experiments/skin/articulation-xl/model.ckpt experiments/skeleton/articulation-xl_quantization_256/model.ckpt
   ```
   Expected hashes, as listed by Hugging Face on 2026-12-25:
   - skin: `9d40cf42fb9d4c10d8b373d9f4f557c6fbbc5ebacae7ae6b3dce5a0d8a18bc33`
   - skeleton: `d8cf9b42d56e7bc316d293597ecf8c4c39a8631cdd44a261ecf388242fabd0f4`

   Check them. The skin checkpoint is a Python pickle and the patch loads it with
   `weights_only=False`, which runs code stored in the file. Only load a file whose hash matches.
   The `facebook/opt-350m` config carries a non-commercial licence; see `LICENSES.md`.
   As in half 1, we ran from copies fetched earlier, so these download lines were not re-run.

5. Run it (still inside `UniRig`):
   ```bash
   export PATH=$PWD/../env/bin:$PATH UNIRIG_XPU=1 HF_HUB_OFFLINE=1
   bash launch/inference/generate_skeleton.sh --input /path/to/model.glb --output out/skeleton.fbx
   bash launch/inference/generate_skin.sh --input out/skeleton.fbx --output out/skin.fbx
   bash launch/inference/merge.sh --source out/skin.fbx --target /path/to/model.glb --output out/rigged.glb
   ```
   `UNIRIG_XPU=1` selects the Arc card. `UNIRIG_PREC` sets the precision (default `32`).
   `UNIRIG_CPU=1` runs on the CPU instead, which gives readable errors when something goes wrong.
   Keep `HF_HUB_OFFLINE=1`: without it one run sat for more than five minutes on a network check.

### What the UniRig patches change

1. `run.py`: import `bpy` before `torch`. Loaded the other way round, it crashes at import.
2. `run.py` and the new `xpu_accel.py`: a small Lightning accelerator for XPU, because Lightning 2.6 has none.
3. `run.py`: allow the skin checkpoint's pickled `Box` object to load.
4. Two config files: skeleton model attention set to PyTorch's own (`sdpa`); flash attention off in the skin model's point encoder.
5. Michelangelo encoder (the GPL patch file): drop a CUDA-only attention context; farthest-point sampling falls back to a pure-PyTorch version when torch-cluster is missing.
6. New `src/xpu_compat.py`: pure-PyTorch stand-ins for `torch_scatter.segment_csr`, spconv's `SparseConvTensor` and submanifold 3D convolution (same weight layout, so the official weights load unchanged), and flash-attn's cross-attention module (same parameter names).
7. Imports of spconv, torch-scatter, flash-attn and the point encoder made optional, falling back to item 6.
8. `autocast` device set to `xpu` when `UNIRIG_XPU=1`.

## Measured timings

All times are wall-clock on the machines in the table above. They are single runs or small sets, not
benchmarks.

**2026-12-20, first working runs** (input: a full-body character picture of our own, not included).
The texture bake in these runs used a different rasteriser from the one shipped here; see Known limits.

| Step | Time | Notes |
|---|---|---|
| TRELLIS.2 generation, B60 | 36 s per seed (35.8 to 36.6 over 4 runs) | 1024 cascade, fp16, peak GPU memory 3.3 GB |
| TRELLIS.2 model load, B60 | 63 to 85 s, once | |
| TRELLIS.2 GLB export | about 73 s | all on CPU: remesh 20 s, decimate 4 s, xatlas 41 s, raster and bake about 3 s |
| UniRig, B50, first run | about 2.5 min | mesh extract 6 s, skeleton 90.5 s, skin 28.8 s, merge 23 s, fp32 |
| UniRig, B50, second mesh (warm) | about 72 s | skeleton 31 s, skin 20 s, merge 21 s |

**2026-12-25, check run of these instructions.** Fresh environments, fresh upstream checkouts at the
pinned commits, the patch files and scripts from this repository, weights from copies fetched earlier.
Input: one of the example pictures inside the upstream TRELLIS.2 checkout (a standing robot). The GLB
from half 1 was the input to half 2.

| Step | Time | Notes |
|---|---|---|
| TRELLIS.2 model load, B60 | 81 s, once | |
| TRELLIS.2 generation, B60 | 66 s for the whole `run()` call | sparse structure 11.0 s, shape cascade 24.1 s, texture 10.4 s, decoders 2.6 s and 3.9 s; peak GPU memory 3.9 GB; raw mesh 4.4 million faces |
| TRELLIS.2 GLB export | 432 s | all on CPU: remesh 86 s, decimate 12 s, **xatlas 320 s**, UV raster 3.5 s, snap 3.1 s. 300,000 faces, 2048 texture |
| UniRig, B50 | 89 s in total | skeleton 37 s, skin 28 s, merge 24 s (each includes model load and mesh extract), fp32 |

The rigged GLB from this run has one skin with 27 joints, 246,928 vertices, every vertex weighted,
and its textures intact. The robot is a harder export case than the character above: more than twice
the raw faces and many more UV charts, which is why xatlas took 320 s here against 41 s there.

## Known limits

- **Hands.** UniRig's public checkpoint gives a body-level skeleton (28 joints on our test
  character): one hand bone and a short chain down one finger. No per-finger bones, however clean the
  fingers in the mesh are.
- **Stand-in accuracy.** The sparse-attention stand-in was compared against per-segment attention
  (largest difference 2e-7). The sparse-convolution stand-ins in UniRig were not compared number for
  number with spconv, because no CUDA machine was in the loop; they are judged by the output (clean,
  symmetric skin weights and a clean pose test).
- **Seeds do not match CUDA.** The XPU random generator draws different noise for the same seed
  number, so seed 1 here is not seed 1 on an NVIDIA card.
- **GLB export is slow and on the CPU.** xatlas is the largest part and gets much slower on meshes that
  break into many UV charts (hair, machinery): we have seen more than 10 minutes at 300,000 faces.
  `XA_MAX_FACES=120000` trades faces for time.
- **Memory.** `gen_xpu.py` caps the cascade at 24,000 tokens (upstream: 49,152). With the upstream cap,
  a close-up subject reached about 25 GB in the shape decoder, more than a 24 GB card has. On Windows,
  running out of GPU memory does not fail: the driver spills into shared system memory and the job
  crawls. `SPILL_LIMIT_GB` stops the run instead.
- **Remesh is not CuMesh's.** The remesh stand-in keeps only the outer sheet. Running the decimator
  without the remesh (`REMESH=0`) damaged regions with thin interior shells (eyes, waistband) in our tests.
- **Only the image-to-3D inference path is ported.** Training, upstream's texturing pipeline, the
  video renderer and the Gradio apps still need CUDA.
- **Do not use `torch.compile` on XPU with this.** On our Linux machine it never finished and hung the
  system. A fused AdamW optimiser also hung on XPU; neither is needed for inference.
- **Precision.** UniRig was run in fp32 only. bf16 on XPU is untried.

## Layout

```
trellis2-arc/
  patches/trellis2-xpu.patch     against microsoft/TRELLIS.2 @ 75fbf018
  patches/flexgemm-xpu.patch     against JeffreyXiang/FlexGEMM @ 6dd94a85
  shims/                         pure-PyTorch / NumPy stand-ins
  gen_xpu.py                     picture -> GLB
  glb_torch.py                   mesh -> textured GLB
  glb_only.py                    re-export a saved mesh
  requirements.txt
unirig-arc/
  patches/unirig-xpu.patch                    against VAST-AI-Research/UniRig @ 6793c664 (MIT files)
  patches/unirig-xpu-michelangelo-gpl3.patch  same commit, the two GPL-3.0 files
  requirements.txt
demo/                            one original input picture and the script that draws it
LICENSES.md                      licence of every upstream piece
```

## Help wanted

Reports from other Arc cards, other driver versions, TRELLIS.2 on Linux and UniRig on Windows are the
most useful thing you can send. Say which card, driver, system and PyTorch build, and paste the timing
lines.

## Licence

Our own work here (patches, scripts, documentation) is under the Apache License 2.0: see `LICENSE` and `NOTICE`. One patch, `unirig-arc/patches/unirig-xpu-michelangelo-gpl3.patch`, is GPL-3.0-or-later because the two files it changes are. The upstream projects, their weights and their dependencies keep their own licences, some of which restrict commercial use: read `LICENSES.md` first.
