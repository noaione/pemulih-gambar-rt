# pemulih-gambar-rt

Native GPU inference runtime for image restoration and upscaling models: the [Umzi](https://github.com/umzi2) families, plus ESRGAN, DAT2, SPAN and FDAT. Checkpoints are packed into a single `.ummodel` file and run through one Python API (`InferenceSession`): on NVIDIA GPUs with custom CUDA kernels, tuned cuBLASLt/cuDNN plans, and CUDA Graph replay, on AMD GPUs through HIP (ROCm), or on any Vulkan GPU (AMD, Intel, NVIDIA, and macOS through MoltenVK) with the [Vulkan backend](docs/vulkan.md). Every family runs on all three backends.

> **serik.at image toolkit**
>
> part of the `serik.at image toolkit`:
> - [gambaran](https://github.com/noaione/gambaran-python) — image decoding, conversion, resizing, colour management, and HDR mapping
> - [goresan](https://github.com/noaione/goresan-python) — manga page analysis, filtering, and optional Vulkan acceleration
> - [pemulih-gambar-rt](https://github.com/noaione/pemulih-gambar-rt) — (*this project*) upscaling and restoration inference
> - [lukisan](https://github.com/noaione/lukisan-python) — still-image encoding, optimization, and SSIMULACRA2 scoring
> - [prasasti-gambar](https://github.com/noaione/prasasti-gambar) — (*experimental*) exiftool-like image metadata reader and writer in pure Rust

## Supported models

| Family | Scale | Precision modes | Notes |
| --- | ---: | --- | --- |
| **GateRV3** | 1× | `fp32`, `mixed`, `fp16` | Original (16 px alignment) and IDC (8 px alignment) variants; opt-in kernel fusions |
| **GateRV2** | 1× | `mixed`, `fp16` | Tuned cuBLASLt/cuDNN plans with optional fast cold start |
| **MoESR** | 4× | `mixed`, `fp16` | Custom fused tensor-core gate and depthwise kernels |
| **GFISRv2** | 4× | `fp32`, `mixed`, `fp16` | Requires cuFFT 12 at runtime |
| **SMoSR** | 2× | `fp32`, `mixed`, `fp16` | Direct pixel shuffle with fused Tensor Core convolutions and CUDA Graphs |
| **FiGSR** | 2× | `fp32`, `mixed`, `fp16` | Direct pixel shuffle with Fourier branch; requires cuFFT 12 at runtime |
| **MoSR** | 2×/4× | `fp32`, `mixed`, `fp16` | `mosr`, `mosr-l` and `mosr-t` with `gps` and `dys` (DySample) tails |
| **ESRGAN** | 1×–8× | `fp32`, `mixed`, `fp16` | RRDBNet, including pixel-unshuffle 2× models (2× and 4× MangaJaNai tested) |
| **DAT2** | 4× | `fp32`, `mixed`, `fp16` | Fused Tensor Core attention and linear kernels (IllustrationJaNai DAT2 tested) |
| **SPAN** | 2× | `fp32`, `mixed`, `fp16` | SPAN-S with fused Tensor Core convolutions (IllustrationJaNai SPAN-S tested) |
| **FDAT** | 2×/4× | `fp32`, `mixed`, `fp16` | FDAT-M and FDAT-XL with fused Tensor Core attention and linear kernels (IllustrationJaNai 2× unshuffle, 4× and 4× XL tested) |

Precision modes above are for CUDA. The Vulkan backend runs every family in all three modes.

See [Exporting checkpoints](docs/export.md) for the exact checkpoint topologies accepted by the exporter.

## Requirements

- **Python:** 3.12 or newer
- **GPU:** NVIDIA GPU with compute capability 7.5 or newer (Turing / RTX 20 series and later)
- **GPU runtime:** CUDA 13-compatible NVIDIA driver, cuBLASLt 13, and cuDNN 9 (plus cuFFT 12 for GFISRv2 and FiGSR)
- **Or, for the Vulkan backend:** any GPU with a Vulkan 1.2 driver; see [Vulkan backend](docs/vulkan.md)
- **Or, for the AMD HIP backend:** a compatible AMD GPU with the ROCm 10.2 runtime (`amdhip64_7.dll` on Windows, `libamdhip64.so.7` on Linux), plus hipFFT for GFISRv2 and FiGSR.

The simplest way to load the CUDA runtime libraries is to `import torch` from a CUDA-enabled PyTorch install before opening a session. You can also point `SessionOptions(dll_dirs=...)` at standalone NVIDIA library directories without PyTorch — see [CUDA library loading](docs/setup.md#cuda-library-loading).

## Install

### Prebuilt wheels

Install a release from the private package index (Windows x64, Linux `manylinux_2_34_x86_64` with glibc 2.34+ / OpenSSL 3, and macOS 11+ arm64):

```powershell
python -m pip install --extra-index-url https://pypi.serik.at/simple/ pemulih-gambar-rt
```

The Windows and Linux x64 wheels and CLI include CUDA, AMD HIP, and Vulkan. Use `SessionOptions(backend="auto")` to try them in that order, or `SessionOptions(backend="hip")` to select HIP directly. The macOS wheel needs a separately installed Vulkan loader and MoltenVK. See [setup](docs/setup.md) and [Vulkan requirements](docs/vulkan.md#requirements). To export `.safetensors` / `.pth` checkpoints into `.ummodel` files or run quick CLI tests, download the standalone `pemulih-gambar-cli` binary (Windows, Linux or macOS) from [GitHub Releases](https://github.com/noaione/pemulih-gambar-rt/releases) or build it from source.

### Building from source

Install a CI wheel from [GitHub Actions](.github/workflows/build.yml) with `python -m pip install PATH_TO_WHEEL`, or build from a checkout (requires a Rust toolchain):

```powershell
python -m pip install .
# Standalone CLI (read, export, run):
cargo build --release -p pemulih-gambar-cli
```

See [Installation and CUDA setup](docs/setup.md) for standalone library loading, development builds, HIP build options, and build instructions.

## Quick start

### 1. Export or inspect a `.ummodel`

Skip the export step if you already have a `.ummodel` file.

```powershell
# Convert a supported checkpoint to .ummodel (runs on CPU; or call pg.export_model(...) in Python)
pemulih-gambar-cli export checkpoint.safetensors -o model.ummodel
python -m pemulih_gambar export checkpoint.safetensors -o model.ummodel

# Inspect model metadata and validate the package without initializing CUDA
pemulih-gambar-cli read model.ummodel
python -m pemulih_gambar read model.ummodel
```

### 2. Run inference in Python

Pass a normalized RGB NumPy batch in **NCHW** layout `(N, 3, H, W)` with values in `[0, 1]`. Setting `cache_dir` saves tuned GPU plans on the first run so later runs skip tuning.

```python
from pathlib import Path

import numpy as np
import torch  # Makes PyTorch's bundled CUDA libraries available.

import pemulih_gambar as pg

tiles = np.zeros((1, 3, 128, 128), dtype=np.float32)
options = pg.SessionOptions(
    precision="mixed",  # Use "fp16" with np.float16 input for fastest throughput.
    cache_dir=Path("cache"),
)

with pg.InferenceSession("model.ummodel", sess_options=options) as session:
    (restored,) = session.run(None, {"input": tiles})
```

- **Full image-to-PNG walkthrough:** [Python inference quickstart](docs/quickstart.md#1-run-your-first-inference)
- **Running without CUDA (`backend="vulkan"` or `"auto"`):** [Vulkan backend](docs/vulkan.md)
- **Tuning & options (`precision`, `cache_dir`, `enable_cuda_graph`, `kernel_options`):**
  [Session options](docs/quickstart.md#3-session-options-sessionoptions) ·
  [Model-specific `kernel_options`](docs/quickstart.md#4-model-specific-kernel_options)

## Documentation

### User guide
- [Python inference quickstart & options](docs/quickstart.md)
- [Exporting & inspecting `.ummodel` packages](docs/export.md)
- [Installation, CUDA library loading, and source builds](docs/setup.md)
- [Vulkan backend](docs/vulkan.md)
- [Changelog](CHANGELOG.md)

### Development & benchmarks

Design notes, handoffs and benchmark results live in [`docs/dev/`](docs/dev/).

- [Adding new model kernels](docs/dev/adding-new-kernels.md)
- [Multi-kernel runtime and `.ummodel` format spec](docs/dev/runtime-plan.md)
- [Built-in model exporter design](docs/dev/model-exporter-plan.md)
- [GateRV2, MoESR, and GFISRv2 expansion & RTX 3050 summary](docs/dev/umzi-model-architecture-expansion.md#final-timing-and-fidelity-summary-rtx-3050-laptop)
- [Architecture baselines](docs/dev/umzi-model-architecture-baseline.md)
- Model handoffs: [GateRV2](docs/dev/handoff-gaterv2.md) · [MoESR](docs/dev/handoff-moesr.md) · [GFISRv2](docs/dev/handoff-gfisrv2.md) · [SMoSR](docs/dev/handoff-smosr.md) · [FiGSR](docs/dev/handoff-figsr.md) · [MoSR](docs/dev/handoff-mosr.md) · [ESRGAN](docs/dev/handoff-esrgan.md) · [DAT2](docs/dev/handoff-dat2.md) · [SPAN](docs/dev/handoff-span.md) · [FDAT](docs/dev/handoff-fdat.md)
- Planned work: [CUDA FP32 for GateRV2 and MoESR](docs/dev/handoff-fp32-gaterv2-moesr.md)
- Vulkan: [GateRV3 Vulkan notes & benchmarks](docs/dev/gaterv3-vulkan.md) · [First pass for the other families](docs/dev/vulkan-first-pass.md) · [ESRGAN, SPAN, FDAT and DAT2](docs/dev/vulkan-esrgan-span-fdat-dat2.md) · [macOS](docs/dev/gaterv3-macos.md)
- GateRV3 notes: [Python/IDC notes](docs/dev/gaterv3-python.md) · [Native build & verification](docs/dev/gaterv3-native.md) · [Optimization notes](docs/dev/gaterv3-native-optimization.md) · [Baseline](docs/dev/gaterv3-baseline.md) · [Manga tiling](docs/dev/gaterv3-manga-tiling.md) · [Refactor plan](docs/dev/gaterv3-native-refactor.md)

## Links

- [umzi](https://github.com/umzi2)
- [enhancr](https://github.com/enhancr)
- [Resselt](https://github.com/rewaifu/resselt)

## License

MPL-2.0
