# pemulih-gambar-rt

Native GPU inference runtime for some image restoration and upscaling models (CUDA, AMD HIP, Apple Metal, and Vulkan). Packs checkpoints into `.ummodel` files and runs them through one Python API (`InferenceSession`) or standalone CLI.

> **serik.at image toolkit**
>
> part of the `serik.at image toolkit`:
> - [gambaran](https://github.com/noaione/gambaran-python) — image decoding, conversion, resizing, colour management, and HDR mapping
> - [goresan](https://github.com/noaione/goresan-python) — manga page analysis, filtering, and optional Vulkan acceleration
> - [pemulih-gambar-rt](https://github.com/noaione/pemulih-gambar-rt) — (*this project*) upscaling and restoration inference with CUDA/HIP/Metal/Vulkan backends
> - [lukisan](https://github.com/noaione/lukisan-python) — still-image encoding, optimization, and SSIMULACRA2 scoring
> - [prasasti-gambar](https://github.com/noaione/prasasti-gambar) — (*experimental*) exiftool-like image metadata reader and writer in pure Rust

## Supported models

| Family | Scale | CUDA precision | Notes |
| --- | ---: | --- | --- |
| **GateRV3** | 1× | `fp32`, `mixed`, `fp16` | Original (16 px alignment) and IDC (8 px alignment) |
| **GateRV2** | 1× | `fp32`, `mixed`, `fp16` | 16–64 base channels |
| **MoESR** | 4× | `fp32`, `mixed`, `fp16` | Direct pixel shuffle |
| **GFISRv2** | 4× | `fp32`, `mixed`, `fp16` | Requires cuFFT 12 (CUDA) / hipFFT (HIP) |
| **SMoSR** | 2× | `fp32`, `mixed`, `fp16` | Direct pixel shuffle |
| **FiGSR** | 2× | `fp32`, `mixed`, `fp16` | Requires cuFFT 12 (CUDA) / hipFFT (HIP) |
| **MoSR** | 2×/4× | `fp32`, `mixed`, `fp16` | `mosr`, `mosr-l`, and `mosr-t` (`gps` / `dys` tails) |
| **ESRGAN** | 1×–8× | `fp32`, `mixed`, `fp16` | RRDBNet (including 2×/4× unshuffle; no ESRGAN+) |
| **DAT2** | 4× | `fp32`, `mixed`, `fp16` | Standard DAT2 topology |
| **SPAN** | 2× | `fp32`, `mixed`, `fp16` | SPAN-S |
| **FDAT** | 2×/4× | `fp32`, `mixed`, `fp16` | FDAT-M and FDAT-XL (`transpose+conv` upsampler) |

Vulkan, HIP, and Metal run every family in `fp32`, `mixed`, and `fp16`. See [Exporting checkpoints](docs/export.md) for exact topology limits.

## Install

Requires **Python 3.12+** and one of:
- **CUDA:** NVIDIA GPU (RTX 20 series / sm_75+), CUDA 13, cuBLASLt 13, and cuDNN 9.
- **AMD HIP (Windows / Linux x64):** Compatible AMD GPU with ROCm 10.2 runtime.
- **Apple Metal (macOS 14+ arm64):** Native Apple Silicon backend with no external runtime libraries (see [Metal backend](docs/metal.md)).
- **Vulkan:** Any GPU with a Vulkan 1.2 driver (macOS needs `vulkan-loader` and `molten-vk`; see [Vulkan setup](docs/vulkan.md#requirements)).

```powershell
python -m pip install --extra-index-url https://pypi.serik.at/simple/ pemulih-gambar-rt
```

Standalone `pemulih-gambar-cli` binaries (Windows x64, Linux x64, macOS arm64) are on [GitHub Releases](https://github.com/noaione/pemulih-gambar-rt/releases). For standalone CUDA/HIP library loading or building from source (`pip install .`), see [Installation and setup](docs/setup.md).

## Quick start

### 1. Export or inspect a `.ummodel`

```python
import pemulih_gambar as pg

# Convert a checkpoint (.safetensors, .pth, .pt, .ckpt) on CPU
info = pg.export_model("checkpoint.safetensors", "model.ummodel")
print(info.family_name, info.supported)
```

Or via CLI:

```powershell
python -m pemulih_gambar export checkpoint.safetensors -o model.ummodel
python -m pemulih_gambar read model.ummodel
```

### 2. Run inference

```python
from pathlib import Path

import numpy as np
import torch  # Or load CUDA libraries via SessionOptions(dll_dirs=...) / pg.load_cuda_libraries()

import pemulih_gambar as pg

tiles = np.zeros((1, 3, 128, 128), dtype=np.float32)  # NCHW RGB in [0, 1]
options = pg.SessionOptions(precision="mixed", cache_dir=Path("cache"))

with pg.InferenceSession("model.ummodel", sess_options=options) as session:
    (restored,) = session.run(None, {"input": tiles})
```

For full-page GPU tiling (`run_tiled`), session options, and kernel options, see the [Python inference quickstart](docs/quickstart.md).

## Documentation

- [Python inference quickstart](docs/quickstart.md)
- [Exporting & inspecting `.ummodel` packages](docs/export.md)
- [Installation, library loading, and source builds](docs/setup.md)
- [Metal backend](docs/metal.md)
- [Vulkan backend](docs/vulkan.md)
- [Changelog](CHANGELOG.md)
- Internal design notes, handoffs, and benchmarks live in [`docs/dev/`](docs/dev/).

## Links

- [umzi](https://github.com/umzi2)
- [enhancr](https://github.com/enhancr)
- [the-database](https://github.com/the-database)
- [Resselt](https://github.com/rewaifu/resselt)

## License

MPL-2.0
