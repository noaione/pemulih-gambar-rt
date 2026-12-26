# Vulkan backend

Every model family runs on Vulkan in `"fp32"`, `"mixed"`, and `"fp16"` without CUDA libraries (AMD, Intel, NVIDIA, and macOS via MoltenVK). On NVIDIA GPUs with CUDA installed, the CUDA backend is usually faster.

## Requirements

- **Vulkan 1.2** driver (`"fp16"` also requires `shaderFloat16` and 16-bit storage; without 16-bit storage, `"mixed"` keeps FP32 activations).
- **Matrix cores:** GPUs with `VK_KHR_cooperative_matrix` use hardware matrix cores; others fall back to a slower portable path.
- **Shared memory:** Fused kernels require 48 KiB `maxComputeSharedMemorySize` for DAT2 and FDAT-XL, 46 KiB for FDAT-M and ESRGAN, and 36 KiB for SPAN. GPUs with less use the portable path.
- **VRAM:** ESRGAN, DAT2, SPAN, and FDAT use more VRAM than CUDA (e.g. ~550 MiB vs ~100 MiB for 4× ESRGAN at 256 px tiles).
- **macOS:** Install a Vulkan loader and MoltenVK (not bundled in the wheel), or source `setup-env.sh` from the [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home):

```sh
brew install vulkan-loader molten-vk
export DYLD_LIBRARY_PATH="$(brew --prefix vulkan-loader)/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export VK_DRIVER_FILES="$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json"
```

## Usage

```python
import pemulih_gambar as pg

print(pg.vulkan_devices())  # device_id indexes this list

options = pg.SessionOptions(backend="vulkan", device_id=0, precision="fp16")
with pg.InferenceSession("model.ummodel", sess_options=options) as session:
    print(session)
```

- `backend="auto"` tries CUDA, HIP, Metal, then Vulkan (on macOS, Metal is tried before Vulkan when enabled in the build).
- `session.get_backend()` returns the active backend; `get_session_info()["backend_fallback"]` lists errors from skipped backends.
- Vulkan accepts and returns `np.float32` tensors in `run()` for every precision, including `"fp16"`. `run_tiled()` works as on CUDA.

## Precision

| Precision | Activations | Weights | Convolution accumulation |
| --- | --- | --- | --- |
| `"fp32"` | FP32 | FP32 | FP32 |
| `"mixed"` | FP16 | FP16, FP32 biases | FP32 |
| `"fp16"` | FP16 | FP16 | FP32 (`fp16_accumulation=1` for FP16) |

## Options

Pass via `SessionOptions(kernel_options={...})` with `0` or `1` (inapplicable options are ignored):

| Option | Default | Effect |
| --- | ---: | --- |
| `fp16_accumulation` | `0` | Use FP16 convolution accumulation in `"fp16"` mode (faster, slightly less precise). |
| `cooperative_matrix` | `1` | Set to `0` to force the portable path. |
| `coopmat_halo` | `1` | Use halo 3×3 cooperative-matrix tiles. |
| `reference` | `0` | Use plain reference convolutions for debugging. |
| `profile` | `0` | Record per-op GPU timestamps in session diagnostics. |

## Pipeline cache

Set `cache_dir` to cache compiled pipelines (`vulkan_<driver_uuid>_<hash>.umpipeline`) and skip shader compilation on future runs. Check `get_session_info()["cache_status"]` (`"miss"`, `"hit"`, or `"rebuilt"`).

Implementation notes and benchmarks live in [`docs/dev/`](dev/) ([GateRV3 Vulkan](dev/gaterv3-vulkan.md), [ESRGAN/SPAN/FDAT/DAT2](dev/vulkan-esrgan-span-fdat-dat2.md)).
