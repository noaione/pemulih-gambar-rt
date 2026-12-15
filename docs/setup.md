# Installation and CUDA setup

## Requirements

- **Python:** 3.12 or newer
- **GPU:** NVIDIA GPU with compute capability 7.5 or newer (Turing / RTX 20 series and later)
- **Runtime libraries:** CUDA 13-compatible NVIDIA driver, cuBLASLt 13, and cuDNN 9 (plus cuFFT 12 for **GFISRv2** and **FiGSR**)

The [Vulkan backend](vulkan.md) needs none of the CUDA libraries below, only a Vulkan 1.2 GPU driver. It does not cover ESRGAN and DAT2.

## Install

### Prebuilt wheels

Wheels are built for Windows x64, Linux `manylinux_2_34_x86_64` (glibc 2.34+, OpenSSL 3), and macOS 11+ arm64, and published to the private package index:

```powershell
python -m pip install --extra-index-url https://pypi.serik.at/simple/ umzi-native
```

The base Python package only depends on NumPy. To export `.safetensors` / `.pth` / `.pt` / `.ckpt` checkpoints or run quick CLI tests, download the standalone `umzi-cli` binary from [GitHub Releases](https://github.com/noaione/umzi-native/releases) or [GitHub Actions](../.github/workflows/build.yml). You can also download development wheels directly from GitHub Actions and install them with `python -m pip install PATH_TO_WHEEL`.

The macOS arm64 wheel uses Vulkan and does not include CUDA kernels, the Vulkan loader, or
MoltenVK. Install the loader and MoltenVK separately; the full Vulkan SDK is optional. See
[Vulkan requirements](vulkan.md#requirements) for a Homebrew example.
The standalone CLI downloads currently cover Windows and Linux; build it from source on macOS.

## CUDA library loading

The runtime is built into the `umzi_native._native` extension. It does not search system CUDA folders or modify `PATH` / `LD_LIBRARY_PATH`. Before opening an `InferenceSession`, cuBLASLt 13 and cuDNN 9 (and cuFFT 12 for GFISRv2 and FiGSR) must be loaded into the process using either method below.
### Option 1: Import PyTorch first

If you have CUDA-enabled PyTorch installed (built for CUDA 13 / cuDNN 9), importing it before opening a session loads the bundled libraries from `torch/lib`:

```python
import torch
import umzi_native as umzi
```

### Option 2: Load standalone NVIDIA libraries

If you do not want PyTorch in your inference environment, point `SessionOptions(dll_dirs=...)` at the directories containing the NVIDIA shared libraries (for example, from `nvidia-cublas`, `nvidia-cudnn-cu13`, and `nvidia-cufft` wheels):

```python
from pathlib import Path
import umzi_native as umzi

options = umzi.SessionOptions(
    dll_dirs=[
        Path("path/to/nvidia/cu13/bin/x86_64"),  # Linux: .../cu13/lib
        Path("path/to/nvidia/cudnn/bin"),  # Linux: .../cudnn/lib
    ],
)
```

`SessionOptions(dll_dirs=...)` automatically preloads cuFFT 12 when opening a `gfisrv2` or `figsr` package. If you prefer to load libraries once upfront without passing `dll_dirs` to every session, call `load_cuda_libraries()` directly:

```python
umzi.load_cuda_libraries(
    "path/to/nvidia/cu13/bin/x86_64",
    "path/to/nvidia/cudnn/bin",
    include_cufft=True,  # Needed if you will open GFISRv2 or FiGSR models
)
```

If required libraries are missing, opening a session raises `OSError` naming the missing file.

## Building from source

The package is a [maturin](https://www.maturin.rs/) mixed project: `crates/umzi-py` builds the `umzi_native._native` extension, and `src/umzi_native/` holds the Python package around it (`python -m umzi_native read`). The `umzi-cuda` build script compiles the CUDA kernels in `crates/umzi-cuda/cuda/` with NVRTC into `sm_75`, `sm_86`, `sm_89`, and `sm_120` cubins plus `compute_75` and `compute_80` PTX fallbacks, and embeds them in the extension. Wheels are tagged `cp312-abi3`.

### Build prerequisites

- A Rust toolchain (stable).
- CUDA 13.2+ headers and CUDA 13 NVRTC, from a CUDA toolkit (`CUDA_PATH`, `CUDA_HOME`, or `CUDA_ROOT`) or from the NVIDIA wheels (`UMZI_CUDA_ROOT`). cuBLASLt, cuDNN, and cuFFT are loaded at run time and are not needed to build.

On macOS, set `UMZI_SKIP_NVRTC=1` when building a Vulkan-only wheel or CLI; CUDA headers and
NVRTC are not needed. A Vulkan loader and MoltenVK are still required at runtime.

```powershell
# CUDA from the NVIDIA wheels instead of a toolkit
python -m pip install --no-deps --target output/cuda "nvidia-cuda-runtime>=13.4,<13.5" "nvidia-cuda-nvrtc>=13.0.88,<13.1" "nvidia-cuda-crt>=13.4,<13.5" "nvidia-cuda-cccl>=13.3,<14"
$env:UMZI_CUDA_ROOT = "$PWD/output/cuda/nvidia/cu13"
```

```powershell
# Build and install from checkout
python -m pip install .

# Build a wheel without installing
python -m maturin build --release -o dist

# Development: build the extension into src/umzi_native/
python -m maturin develop --release
```

The standalone CLI builds with `cargo build --release -p umzi-cli`.

### Build environment variables

| Variable | Effect |
| --- | --- |
| `UMZI_CUDA_ARCHES` | Space- or comma-separated cubin targets (for example `sm_86,sm_120`, or `none` to skip cubins). Defaults to `sm_75 sm_86 sm_89 sm_120`. |
| `UMZI_CUDA_PTXES` | Space- or comma-separated PTX fallback targets (for example `compute_75` or `compute_75,compute_80`). Defaults to `compute_75 compute_80`. |
| `UMZI_CUDA_ROOT` | CUDA tree to build with, checked before `CUDA_PATH`, `CUDA_HOME`, and `CUDA_ROOT`. |
| `UMZI_NVRTC_ROOT` | Use NVRTC from a separate `nvidia/cu13` tree. |
| `UMZI_CRT_INCLUDE`, `UMZI_CCCL_INCLUDE` | Override CRT and CCCL include directories. |
