# Installation and CUDA setup

## Requirements

- **Python:** 3.12 or newer
- **GPU:** NVIDIA GPU with compute capability 7.5 or newer (Turing / RTX 20 series and later)
- **Runtime libraries:** CUDA 13-compatible NVIDIA driver, cuBLASLt 13, and cuDNN 9 (plus cuFFT 12 for **GFISRv2** and **FiGSR**)
- **Or, for AMD HIP (Linux):** an AMD GPU and the ROCm 10.2 runtime libraries (`libamdhip64.so.7`; plus hipFFT for **GFISRv2** and **FiGSR**)

The [Vulkan backend](vulkan.md) needs none of the CUDA libraries below, only a Vulkan 1.2 GPU driver. The Linux x64 wheel and CLI are built with the `hip` feature, so they include the AMD HIP backend alongside CUDA and Vulkan. Windows and macOS wheels leave HIP disabled.

## Install

### Prebuilt wheels

Wheels are built for Windows x64, Linux `manylinux_2_34_x86_64` (glibc 2.34+, OpenSSL 3), and macOS 11+ arm64, and published to the private package index:

```powershell
python -m pip install --extra-index-url https://pypi.serik.at/simple/ pemulih-gambar-rt
```

The base Python package only depends on NumPy. To export `.safetensors` / `.pth` / `.pt` / `.ckpt` checkpoints or run quick CLI tests, download the standalone `pemulih-gambar-cli` binary from [GitHub Releases](https://github.com/noaione/pemulih-gambar-rt/releases) or [GitHub Actions](../.github/workflows/build.yml). You can also download development wheels directly from GitHub Actions and install them with `python -m pip install PATH_TO_WHEEL`.

The macOS arm64 wheel uses Vulkan and does not include CUDA kernels, the Vulkan loader, or
MoltenVK. Install the loader and MoltenVK separately; the full Vulkan SDK is optional. See
[Vulkan requirements](vulkan.md#requirements) for a Homebrew example.
The standalone CLI downloads currently cover Windows and Linux; build it from source on macOS. The Linux CLI includes the HIP backend as well.

## CUDA library loading

The runtime is built into the `pemulih_gambar._native` extension. It does not search system CUDA folders or modify `PATH` / `LD_LIBRARY_PATH`. Before opening an `InferenceSession`, cuBLASLt 13 and cuDNN 9 (and cuFFT 12 for GFISRv2 and FiGSR) must be loaded into the process using either method below.
### Option 1: Import PyTorch first

If you have CUDA-enabled PyTorch installed (built for CUDA 13 / cuDNN 9), importing it before opening a session loads the bundled libraries from `torch/lib`:

```python
import torch
import pemulih_gambar as pg
```

### Option 2: Load standalone NVIDIA libraries

If you do not want PyTorch in your inference environment, point `SessionOptions(dll_dirs=...)` at the directories containing the NVIDIA shared libraries (for example, from `nvidia-cublas`, `nvidia-cudnn-cu13`, and `nvidia-cufft` wheels):

```python
from pathlib import Path
import pemulih_gambar as pg

options = pg.SessionOptions(
    dll_dirs=[
        Path("path/to/nvidia/cu13/bin/x86_64"),  # Linux: .../cu13/lib
        Path("path/to/nvidia/cudnn/bin"),  # Linux: .../cudnn/lib
    ],
)
```

`SessionOptions(dll_dirs=...)` automatically preloads cuFFT 12 when opening a `gfisrv2` or `figsr` package. If you prefer to load libraries once upfront without passing `dll_dirs` to every session, call `load_cuda_libraries()` directly:

```python
pg.load_cuda_libraries(
    "path/to/nvidia/cu13/bin/x86_64",
    "path/to/nvidia/cudnn/bin",
    include_cufft=True,  # Needed if you will open GFISRv2 or FiGSR models
)
```

If required libraries are missing, opening a session raises `OSError` naming the missing file.

## Building from source

The package is a [maturin](https://www.maturin.rs/) mixed project: `crates/pemulih-gambar-py` builds the `pemulih_gambar._native` extension, and `src/pemulih_gambar/` holds the Python package around it (`python -m pemulih_gambar read`). The `pemulih-gambar-cuda` build script compiles the CUDA kernels in `crates/pemulih-gambar-cuda/cuda/` with NVRTC into `sm_75`, `sm_86`, `sm_89`, and `sm_120` cubins plus `compute_75` and `compute_80` PTX fallbacks, and embeds them zlib-compressed in the extension. It compiles on as many threads as Cargo uses (`cargo build -j N` limits them). Wheels are tagged `cp312-abi3`.

### Build prerequisites

- A Rust toolchain (stable).
- CUDA 13.2+ headers and CUDA 13 NVRTC, from a CUDA toolkit (`CUDA_PATH`, `CUDA_HOME`, or `CUDA_ROOT`) or from the NVIDIA wheels (`PGRT_CUDA_ROOT`). cuBLASLt, cuDNN, and cuFFT are loaded at run time and are not needed to build.

On macOS, set `PGRT_SKIP_NVRTC=1` when building a Vulkan-only wheel or CLI; CUDA headers and
NVRTC are not needed. A Vulkan loader and MoltenVK are still required at runtime.

```powershell
# CUDA from the NVIDIA wheels instead of a toolkit
python -m pip install --no-deps --target output/cuda "nvidia-cuda-runtime>=13.4,<13.5" "nvidia-cuda-nvrtc>=13.0.88,<13.1" "nvidia-cuda-crt>=13.4,<13.5" "nvidia-cuda-cccl>=13.3,<14"
$env:PGRT_CUDA_ROOT = "$PWD/output/cuda/nvidia/cu13"
```

```powershell
# Build and install from checkout
python -m pip install .

# Build a wheel without installing
python -m maturin build --release -o dist

# Development: build the extension into src/pemulih_gambar/
python -m maturin develop --release
```

The standalone CLI builds with `cargo build --release -p pemulih-gambar-cli`.

### Build environment variables

The older `UMZI_*` names still work; a `PGRT_*` variable wins when both are set.

| Variable | Effect |
| --- | --- |
| `PGRT_CUDA_ARCHES` | Space- or comma-separated cubin targets (for example `sm_86,sm_120`, or `none` to skip cubins). Defaults to `sm_75 sm_86 sm_89 sm_120`. |
| `PGRT_CUDA_PTXES` | Space- or comma-separated PTX fallback targets (for example `compute_75` or `compute_75,compute_80`). Defaults to `compute_75 compute_80`. |
| `PGRT_CUDA_ROOT` | CUDA tree to build with, checked before `CUDA_PATH`, `CUDA_HOME`, and `CUDA_ROOT`. |
| `PGRT_KERNEL_CACHE` | Absolute path of a directory that keeps compiled kernels between builds and target directories, so only changed kernels are compiled again. Old entries are not removed; delete the directory to free space. Off by default. |
| `PGRT_NVRTC_ROOT` | Use NVRTC from a separate `nvidia/cu13` tree. |
| `PGRT_CRT_INCLUDE`, `PGRT_CCCL_INCLUDE` | Override CRT and CCCL include directories. |
| `PGRT_HIP_ARCHES` | Space- or comma-separated HIP offload targets for the opt-in `hip` feature (for example `gfx11-generic,gfx12-generic`, `gfx1200`, or `none` to embed no images). Defaults to `gfx11-generic gfx12-generic gfx10-generic`; `gfx10-generic` expands to `gfx10-1-generic gfx10-3-generic`. |
| `PGRT_HIP_ARCH` | Legacy single-target HIP alias used when `PGRT_HIP_ARCHES` is unset. |
| `PGRT_HIP_ROOT` | ROCm tree to build HIP kernels with, checked before `ROCM_PATH`, `HIP_PATH`, and `ROCM_HOME`; `HIPCXX` overrides the `hipcc` path directly. |
| `PGRT_HIP_VARIANT` | `auto` (default) selects the no-matrix-core variant for `gfx10-*` targets; `no-matmul` forces that variant on other targets for testing. |
| `PGRT_SKIP_HIP` | Set to `1` to build the `hip` feature without embedding HIP code images. |
| `PGRT_HIPFFT_LIBRARY` | Override the hipFFT library path used by the FiGSR and GFISRv2 HIP paths (defaults to `libhipfft.so.0` / `libhipfft.so` in the ROCm lib directories). |

With the `hip` feature (enabled in the Linux x64 wheel and CLI), `backend="hip"` runs GateRV3, GateRV2, SPAN, SMoSR, ESRGAN, MoSR, MoESR, FiGSR, FDAT, DAT2 and GFISRv2 in FP16 or mixed precision (each family has a gfx11/gfx12 WMMA image and a gfx10 scalar fallback), plus FP32 reference paths. CI installs the ROCm 10.2 compiler SDK from `https://stable.repo.amd.com/rocm/whl-next/` (`rocm[devel]==10.2.0`) and builds the Linux wheel and CLI with `--features hip` for `gfx11-generic`, `gfx12-generic`, `gfx10-1-generic`, and `gfx10-3-generic`.

The HIP runtime is loaded dynamically when a HIP session or `hip_devices()` is opened. Set `PGRT_HIP_LIBRARY` to the full `libamdhip64.so.7` path and `PGRT_HIPFFT_LIBRARY` to `libhipfft.so.0` when they are outside `ROCM_PATH`/`HIP_PATH`/`ROCM_HOME` or the default loader path.

On a HIP build, `hip_devices()` lists the HIP adapters (`index`, name, versions, compute capability, CU count, clocks, L2/shared-memory limits and current free/total memory) and `hip_device_memory(device_id)` returns the current free/used/total bytes for one device. Rust callers have the matching `pemulih_gambar_rt::{hip_adapters, hip_device_vram_info}` and `pemulih_gambar_hip::{Device, DeviceInfo, VramInfo, Event, enumerate_devices, device_vram_info, device_used_bytes, require_device_memory}` APIs.
