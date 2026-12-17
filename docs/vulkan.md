# Vulkan backend

Every model family also runs on Vulkan, in `"fp32"`, `"mixed"` and `"fp16"`. Vulkan needs no CUDA
libraries, so it covers GPUs and systems that CUDA does not: AMD, Intel, NVIDIA without the CUDA
libraries, and macOS through MoltenVK. On NVIDIA GPUs with the CUDA libraries, the CUDA backend is
usually faster.

## Requirements

- A Vulkan 1.2 driver. `"fp16"` also needs `shaderFloat16` and 16-bit storage buffers; without
  16-bit storage, `"mixed"` keeps FP32 activations.
- On macOS, install a Vulkan loader and MoltenVK; they are not bundled in the wheel. The full
  [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home) is optional.
- GPUs with `VK_KHR_cooperative_matrix` (for example NVIDIA RTX and recent AMD and Intel drivers)
  run the convolutions on matrix cores; others use a portable path.
- The fused kernels of the newer families need more shared memory than usual
  (`maxComputeSharedMemorySize`): 48 KiB for DAT2 and FDAT-XL, 46 KiB for FDAT-M and ESRGAN, and
  36 KiB for SPAN. GPUs with less take the portable path, which is about 5 times slower for DAT2 on
  an RTX 3050.
- Vulkan uses more VRAM than CUDA for ESRGAN, DAT2, SPAN and FDAT, most for 4× ESRGAN: about 550 MiB
  against 100 MiB with 256 px tiles.
- The backend is the `vulkan` Cargo feature, on by default in the wheels and `pemulih-gambar-cli`. A build
  with `--no-default-features` leaves it out: `backend="vulkan"` then raises an error and
  `vulkan_devices()` returns an empty list.

For example, install Homebrew's [Vulkan loader](https://formulae.brew.sh/formula/vulkan-loader)
and [MoltenVK](https://formulae.brew.sh/formula/molten-vk) on Apple Silicon:

```sh
brew install vulkan-loader molten-vk
export DYLD_LIBRARY_PATH="$(brew --prefix vulkan-loader)/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export VK_DRIVER_FILES="$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json"
```

Set these variables before launching Python. If using a non-system-wide Vulkan SDK instead,
source its `setup-env.sh` to configure the loader and ICD manifest.

## Choosing the backend

```python
import pemulih_gambar as pg

print(pg.vulkan_devices())  # adapters; device_id indexes this list on Vulkan

options = pg.SessionOptions(backend="vulkan", device_id=0, precision="fp16")
with pg.InferenceSession("model.ummodel", sess_options=options) as session:
    print(session)  # InferenceSession(..., backend='vulkan', precision='fp16', device_id=0)
```

`backend="auto"` tries CUDA first and opens Vulkan when CUDA cannot open the model (no NVIDIA
driver, device or CUDA libraries, or a `kernel_options` entry only Vulkan knows). On macOS it
opens Vulkan directly. `session.get_backend()` and `get_session_info()["backend"]` give the
backend that opened, and `get_session_info()["backend_fallback"]` the CUDA error when `auto`
fell back.

`run()` and `run_tiled()` work as on CUDA, with every tiling layout. Vulkan sessions take FP32
NumPy input for all precisions, including `"fp16"`.

## Precision

| Precision | Activations | Weights | Convolution accumulation |
|---|---|---|---|
| `"fp32"` | FP32 | FP32 | FP32 |
| `"mixed"` | FP16 | FP16, FP32 biases | FP32 |
| `"fp16"` | FP16 | FP16 | FP32 by default, FP16 with `fp16_accumulation=1` |

## Options

`kernel_options` take `0` or `1`. An option that cannot apply to the device or precision is
ignored.

| Option | Default | What it does |
|---|---:|---|
| `fp16_accumulation` | `0` | Faster, slightly less precise `"fp16"`: FP16 accumulation in the convolutions. |
| `cooperative_matrix` | `1` | Set to `0` to use the portable path on a GPU with cooperative matrices. |
| `coopmat_halo` | `1` | Halo 3×3 cooperative-matrix tiles. |
| `reference` | `0` | Plain reference convolutions only, for debugging. |
| `profile` | `0` | GPU timestamps per op group in the diagnostics. |

## Pipeline cache

With `cache_dir` set, Vulkan sessions save their compiled GPU pipelines to
`vulkan_<driver cache UUID>_<shader hash>.umpipeline` there, so later sessions skip shader
compilation. A new driver or GPU starts a new file. `get_session_info()["cache_status"]` is
`"miss"` on the first run, `"hit"` afterwards, and `"rebuilt"` when the saved file was rejected or
new pipelines were added to it. Most drivers also keep their own shader cache.

Benchmarks and implementation notes are in [the GateRV3 Vulkan notes](dev/gaterv3-vulkan.md) and
the model handoffs under [`dev/`](dev/). ESRGAN, SPAN, FDAT and DAT2 are compared with CUDA in
[their Vulkan port notes](dev/vulkan-esrgan-span-fdat-dat2.md).
