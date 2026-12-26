# Python inference quickstart

`pemulih-gambar-rt` runs packed `.ummodel` models through `InferenceSession` on CUDA, AMD HIP, [Apple Metal](metal.md), or [Vulkan](vulkan.md).

**Prerequisites:**
- Python 3.12+ with `pemulih-gambar-rt` installed ([setup](setup.md))
- A `.ummodel` file ([export guide](export.md))
- `Pillow` for the image examples (`python -m pip install Pillow`)

## 1. Run your first inference

Before opening a CUDA session, load CUDA 13 / cuDNN 9 libraries (either via `import torch` or [standalone `dll_dirs`](setup.md#cuda-library-loading)).

```python
from pathlib import Path

import numpy as np
import torch  # Loads PyTorch's bundled CUDA libraries.
from PIL import Image

import pemulih_gambar as pg

# Load a 128x128 RGB crop -> NCHW float32 in [0, 1].
with Image.open("samples/input/page-001.jpg") as page:
    rgb = page.convert("RGB").crop((0, 0, 128, 128))
tiles = (np.asarray(rgb, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

options = pg.SessionOptions(cache_dir=Path("output/cache/gaterv3"))

with pg.InferenceSession("output/native/gaterv3.ummodel", sess_options=options) as session:
    (restored,) = session.run(None, {"input": tiles})

rgb_out = restored[0].transpose(1, 2, 0)
png = np.rint(np.clip(rgb_out, 0, 1) * 255).astype(np.uint8)
Image.fromarray(png).save("output/restored-tile.png")
```

## 2. Inputs, outputs, and tiling

- **Layout:** Pass a single NumPy array named `"input"` in RGB **NCHW** `(N, 3, H, W)` normalized to `[0, 1]`. Output shape is `(N, 3, scale * H, scale * W)`.
- **Precision & dtype:**
  - `precision="mixed"` (default) and `"fp32"`: `np.float32` input/output.
  - `precision="fp16"`: `np.float16` input/output on CUDA and HIP; `np.float32` on Metal and Vulkan.
- **Dynamic shapes & cleanup:** Alignment padding and output cropping are automatic. Use `with pg.InferenceSession(...)` or `session.close()` to free VRAM. Call `session.prepare((N, 3, H, W))` to pre-warm a shape before the first `run()`. If a batch hits VRAM limits, `prepare()`/`run()` raises `MemoryError` and you can retry with a smaller batch.

### Full-page GPU tiling (`run_tiled`)

Pass a contiguous HWC `uint8` image directly to `session.run_tiled()` to slice, batch, and stitch tiles on the GPU:

```python
with Image.open("samples/input/page-001.jpg") as page:
    rgb_page = np.ascontiguousarray(page.convert("RGB"), dtype=np.uint8)

with pg.InferenceSession("output/native/gaterv3.ummodel", sess_options=options) as session:
    restored = session.run_tiled(
        rgb_page,
        tile_size=256,
        batch_size=8,
        overlap=16,
        tiling="even",
    )

Image.fromarray(restored).save("output/restored-page.png")
```

| Parameter | Default | What it does |
| --- | --- | --- |
| `tile_size` | *(required)* | Nominal tile edge in source pixels (`>= 1`). Caps both dimensions in `"even"` and `"fewest-even"`. |
| `batch_size` | *(required)* | Max tiles per GPU batch (`>= 1`). |
| `overlap` | `0` | Shared edge width in source pixels (`"centered"` caps at half the core; `"linear"` must be `< core`). |
| `tiling` | `"fixed"` | `"fixed"` (constant square batches), `"variable"` (adaptive edge tiles/final batch), `"even"` (equal rectangular tiles aligned to 16 px), or `"fewest-even"` (smallest equal tiles). |
| `overlap_method` | `"centered"` | `"centered"` blends up to 16 px across each seam; `"linear"` feathers across the full overlap. |
| `background` | `"white"` | Out-of-bounds pad color for `"fixed"` with `overlap=0` (`"white"` or `"black"`). |
| `output_dtype` | `np.uint8` | `np.uint8` (`[0, 255]`) or raw unclipped `np.float32`. |

- Prefer `"even"` over `"fewest-even"` on FFT models (**GFISRv2**) so tile edges stay multiples of 16.
- Use `session.fit_tile_size(height, width, default_tile=...)` and `session.estimate_tiled_memory(...)` to pick a tile size within free VRAM.

## 3. Session options (`SessionOptions`)

| Field | Default | What it does |
| --- | --- | --- |
| `precision` | `"mixed"` | `"mixed"`, `"fp16"`, or `"fp32"`. |
| `backend` | `"cuda"` when available in the build, otherwise `"auto"` | `"cuda"`, `"hip"`, `"metal"`, `"vulkan"`, or `"auto"` (tries enabled backends in that order). |
| `device_id` | `0` | GPU index for the selected backend (`hip_devices()` / `metal_devices()` / `vulkan_devices()` list indices). |
| `cache_dir` | `None` | Directory for saving tuned CUDA plans (`.umplan`) and Vulkan shader pipelines (`.umpipeline`). |
| `enable_cuda_graph` | `True` | Captures and replays CUDA Graphs to reduce launch overhead. |
| `kernel_options` | `{}` | `dict[str, int]` of backend/family tuning options (ignored on HIP). |
| `dll_dirs` | `()` | Extra directories searched for CUDA libraries. |

```python
# Fastest FP16 with persistent plan cache
fast_fp16 = pg.SessionOptions(precision="fp16", cache_dir=Path("output/cache"))

# Auto-select backend with standalone CUDA DLLs
auto_opts = pg.SessionOptions(
    backend="auto",
    cache_dir=Path("output/cache"),
    dll_dirs=[Path("path/to/nvidia/cu13/bin/x86_64"), Path("path/to/nvidia/cudnn/bin")],
)
```

## 4. Model-specific `kernel_options`

The options below apply to the **CUDA** backend (`0` or `1` unless a range is shown). Metal uses [Metal options](metal.md#options), Vulkan uses [Vulkan options](vulkan.md#options), and HIP ignores `kernel_options`.

### GateRV3
- **Scale & precisions:** 1× · `"fp32"`, `"mixed"`, `"fp16"` (`"fp32"` ignores options below; needs schema 2 package for exact FP32 weights).

| Option | Default | Effect |
| --- | ---: | --- |
| `tune_projections` | `0` | Benchmark extra 1×1 projections during `prepare()` (slower first run; may help on some GPUs, no gain on an RTX 3050). |
| `fp16_qkv` | `0` | `"mixed"` only: FP16 accumulation on QKV attention projections (faster, slightly lower precision; no effect on IDC). |
| `fp16_conv_accum` | `1` | `"fp16"` only: FP16 accumulation in fused 32-channel 3×3 convolutions. `0` is about 5% slower with slightly higher raw PSNR. |

### GateRV2
- **Scale & precisions:** 1× · `"fp32"`, `"mixed"`, `"fp16"`

| Option | Default | Effect |
| --- | ---: | --- |
| `tune_plans` | `1` | `1` benchmarks cuBLASLt/cuDNN candidates; `0` picks the first heuristic for fast cold start. |
| `workspace_mib` | `64` | Max tuning scratch workspace in MiB (`0`–`1024`). |

### MoESR
- **Scale & precisions:** 4× · `"fp32"` (needs schema 2 package for exact FP32 weights), `"mixed"`, `"fp16"` (min `2×2` input)

| Option | Default | Effect |
| --- | ---: | --- |
| `fused_gate` | `1` | `1` uses fused kernels (tensor-core in `"mixed"`/`"fp16"`, Winograd in `"fp32"` for ~40% less VRAM); `0` uses cuDNN (slightly faster in `"fp32"` with higher VRAM). |
| `workspace_mib` | `512` | Max cuDNN tuning workspace in MiB (`0`–`4096`), mainly for `fused_gate=0`. |

### GFISRv2
- **Scale & precisions:** 4× · `"fp32"`, `"mixed"`, `"fp16"` (requires cuFFT 12)

| Option | Default | Precision scope | Effect |
| --- | ---: | --- | --- |
| `fused_conv` | `1` | `"mixed"`, `"fp16"` | `1` uses fused tensor-core kernels; `0` falls back to cuDNN. |
| `fp32_project_accum` | `0` | `"fp16"` | Accumulate residual projections in FP32 for higher PSNR/SSIMULACRA2 (modest latency overhead). |
| `fp32_accum` | `0` | `"fp16"` | Accumulate both body expansion and projections in FP32 for highest `"fp16"` fidelity (slower than `fp32_project_accum=1`, faster than `"mixed"`). |
| `workspace_mib` | `512` | `"mixed"`, `"fp16"` | Max cuDNN tuning workspace in MiB (`0`–`4096`). |
| `unexact_erf` | `0` | All | `1` uses faster `erff` instead of exact PyTorch `erf` rounding (minor numeric difference). |

### SMoSR
- **Scale & precisions:** 2× · `"fp32"` (needs schema 2 package), `"mixed"`, `"fp16"` (min `3×3` input)

| Option | Default | Precision scope | Effect |
| --- | ---: | --- | --- |
| `fp16_accumulation` | `0` | `"mixed"` | Allow FP16 accumulation in body convolutions (faster, lower precision vs FP32 accumulation). |

### FiGSR
- **Scale & precisions:** 2× · `"fp32"`, `"mixed"`, `"fp16"` (requires cuFFT 12; min `6×6` input)

| Option | Default | Precision scope | Effect |
| --- | ---: | --- | --- |
| `tune_convolutions` | `0` | All | `1` benchmarks cuDNN plans and caches to `cache_dir` (adds cold setup time and may alter rounding). No effect in `"mixed"`/`"fp16"` unless a `fuse_*` option is `0`. |
| `fp32_nchw` | `0` | `"fp32"` | Use NCHW instead of NHWC for body expansion/projection. |
| `fp16_expand_accumulation` | `0` | `"mixed"` | FP16 accumulation in block expansion (faster, lower PSNR vs FP32). |
| `fuse_row_gate` | `0` | `"mixed"` | Fuse 1×17 conv and spatial gate (only with `fuse_spatial_branch=0`). |
| `fuse_expand_gate` | `1` | `"mixed"`, `"fp16"` | Fuse 3×3 expansion, identity gate, and Fourier packing. |
| `fuse_spatial_branch` | `1` | `"mixed"`, `"fp16"` | Fuse 13×13, 1×17, and 17×1 spatial branches (covers `fuse_row_gate`). |

### MoSR
- **Scale & precisions:** 1×–8× · `"fp32"`, `"mixed"`, `"fp16"`

| Option | Default | Precision scope | Effect |
| --- | ---: | --- | --- |
| `fused_gate` | `1` | `"mixed"`, `"fp16"` | Fused tensor-core gating and depthwise kernels (supported widths). |
| `dw_fp16` | `1` | `"fp16"` | Packed `half2` depthwise arithmetic when `fused_gate=1` (`0` uses FP32 depthwise accumulation). |
| `fold_gps` | `1` in `"fp16"`, `0` in `"mixed"` | `"mixed"`, `"fp16"` | Pre-average the 8× GPS tail: faster and ~44 MiB less VRAM at 512×512. |
| `workspace_mib` | `512` | All | Max cuDNN tuning workspace in MiB (`0`–`4096`). |

### ESRGAN
- **Scale & precisions:** 1×–8× · `"fp32"`, `"mixed"`, `"fp16"` (recommended: set `overlap` in `run_tiled()`, e.g. `32` for 2× or `48` for 4×, to avoid tile seams)

Options below apply to 64-filter / 32-growth checkpoints in `"mixed"` and `"fp16"`:

| Option | Default | Effect |
| --- | ---: | --- |
| `direct_rdb` | `1` (`"mixed"`), `2` (`"fp16"`) | Dense-block convs 1–4: `2` = FP16 accum, `1` = FP32 accum, `0` = cuDNN. |
| `direct_c5` | `1` (`"mixed"`), `2` (`"fp16"`) | Same for conv 5 and body conv (requires `direct_rdb > 0`). |
| `fast_tail` | `1` | `1` runs fused strip upsampling tail; `0` uses cuDNN (higher VRAM). |
| `workspace_mib` | `512` | Max cuDNN tuning workspace in MiB (`0`–`4096`). |
| `rdb_mode` | `0` | Debug cuDNN layouts (`0`–`2`; `1`/`2` disable fused trunk kernels and are slower). |
| `winograd` | `0` | Experimental `"fp16"` Winograd trunk (slower and less accurate than default). |

In `"mixed"`, setting `direct_rdb=2` and `direct_c5=2` switches trunk accumulation to FP16 (~25–30% faster for ~5 dB lower PSNR, still above `"fp16"`).

### DAT2, SPAN, and FDAT
- **DAT2** (4× · `"fp32"`, `"mixed"`, `"fp16"`): `workspace_mib` (`512`, `0`–`4096`).
- **FDAT** (2×/4× · `"fp32"`, `"mixed"`, `"fp16"`, min `2×2` for 2×): `workspace_mib` (`512`, `0`–`4096`). Channel attention spans the whole tile, so output varies slightly with tile size.
- **SPAN** (2× · `"fp32"`, `"mixed"`, `"fp16"`): No kernel options; recommended: `overlap=32` in `run_tiled()` to hide tile seams.

Family benchmark and tuning notes live in [`docs/dev/`](dev/).

## 5. Inspecting models and sessions

- `pg.peek_model(path)` validates a `.ummodel` package and inspects its metadata without initializing a GPU (see [Inspect a package](export.md#inspect-a-package)).
- On an open `InferenceSession`:
  - Properties: `session.kernel`, `session.scale_factor`, `session.context`, `session.closed`, and `session.get_backend()`.
  - `session.estimate_memory(shape)` estimates GPU bytes before allocation.
  - `session.get_session_info()` returns `backend`, `requested_backend`, `backend_fallback`, `padded_shape`, `cache_status` (`"disabled"`, `"miss"`, `"hit"`, `"rebuilt"`, `"unavailable"`), `stages_ms`, `buffer_bytes`, and `diagnostics`.
