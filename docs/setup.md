# Installation and CUDA setup

## Requirements

- **Python:** 3.12 or newer
- **GPU:** NVIDIA GPU with compute capability 7.5 or newer (Turing / RTX 20 series and later)
- **Runtime libraries:** CUDA 13-compatible NVIDIA driver, cuBLASLt 13, and cuDNN 9 (plus cuFFT 12 for **GFISRv2** and **FiGSR**)
- **Or, for AMD HIP (Windows and Linux):** a compatible AMD GPU, the AMD graphics driver, and the ROCm 10.2 runtime libraries. **GFISRv2** and **FiGSR** also need hipFFT.

The [Vulkan backend](vulkan.md) needs none of the CUDA libraries below, only a Vulkan 1.2 GPU driver. The Windows and Linux x64 wheels and CLI include AMD HIP alongside CUDA and Vulkan. macOS uses Vulkan.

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
Standalone CLI downloads are available for Windows x64, Linux x64, and macOS arm64.

## CUDA library loading

CUDA sessions reuse libraries already loaded into the process. CUDA libraries use `CUDA_PATH`,
`CUDA_HOME`, and `CUDA_ROOT`, in that order. cuDNN is searched independently using `CUDNN_HOME` and
`CUDNN_ROOT` first, then the CUDA roots. CUDA roots use `bin/x64`, `bin/x86_64`, and `bin` on
Windows, or `lib64` and `lib` on Linux; cuDNN roots use `bin`, `bin/x64`, and `bin/x86_64` on
Windows, or `lib` and `lib64` on Linux. Finally, both use the OS loader's search path.
`preload_dll_libraries(paths=...)` gives supplied library directories priority. If you keep cuDNN
or cuFFT in separate installations, you can also use either of the following methods.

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

The standalone CLI builds with `cargo build --release -p pemulih-gambar-cli`. To include AMD HIP, install the [ROCm 10.2 development SDK](https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html), set `PGRT_HIP_ROOT` to its root, and add `--features hip` to the Maturin or Cargo command. For `pip install .`, pass the same flag through `MATURIN_PEP517_ARGS`.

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
| `HIP_DEVICE_LIB_PATH` | ROCm device bitcode directory. For the ROCm 10.2 Windows SDK, use `lib/llvm/amdgcn/bitcode` under the SDK root. |
| `PGRT_HIP_VARIANT` | `auto` (default) selects the no-matrix-core variant for `gfx10-*` targets; `no-matmul` forces that variant on other targets for testing. |
| `PGRT_SKIP_HIP` | Set to `1` to build the `hip` feature without embedding HIP code images. |
| `PGRT_HIP_LIBRARY` | Full path to the HIP runtime library. |
| `PGRT_HIPFFT_LIBRARY` | Full path to the hipFFT library used by the FiGSR and GFISRv2 HIP paths. |

With the `hip` feature, `backend="hip"` runs GateRV3, GateRV2, SPAN, SMoSR, ESRGAN, MoSR, MoESR, FiGSR, FDAT, DAT2 and GFISRv2 in FP16 or mixed precision (each family has a gfx11/gfx12 WMMA image and a gfx10 scalar fallback), plus FP32 reference paths. CI builds both x64 wheels and CLIs with the ROCm 10.2 compiler SDK and embeds `gfx11-generic`, `gfx12-generic`, `gfx10-1-generic`, and `gfx10-3-generic` images. The ROCm runtime still needs to support your GPU.

The HIP runtime is loaded dynamically when a HIP session or `hip_devices()` is opened. On Windows, the loader searches the `bin` directory under `ROCM_PATH`, `HIP_PATH`, and `ROCM_HOME` for `amdhip64_7.dll` and `hipfft.dll`, then uses the Windows DLL search path. For a custom installation, set `ROCM_PATH` to the SDK root or put its `bin` directory on `PATH`. On Linux, the same variables point to roots with a `lib` directory containing `libamdhip64.so.7` and `libhipfft.so.0` (unversioned names also work). Use the library overrides above for specific files.

On a HIP build, `hip_devices()` lists the HIP adapters (`index`, name, versions, compute capability, CU count, clocks, L2/shared-memory limits and current free/total memory) and `hip_device_memory(device_id)` returns the current free/used/total bytes for one device. Rust callers have the matching `pemulih_gambar_rt::{hip_adapters, hip_device_vram_info}` and `pemulih_gambar_hip::{Device, DeviceInfo, VramInfo, Event, enumerate_devices, device_vram_info, device_used_bytes, require_device_memory}` APIs.

To preload HIP libraries from specific directories, call `load_hip_libraries()` before opening a session.
It searches the supplied directories in order and returns a dictionary of library filenames and paths.
Pass the SDK's `bin` directory on Windows or its `lib` directory on Linux. Set `include_hipfft=True`
for FiGSR or GFISRv2. Subsequent calls reuse libraries already loaded by pemulih-gambar.

```python
pg.load_hip_libraries("C:/path/to/rocm/bin", include_hipfft=True)
```

Rust callers can use `pemulih_gambar_rt::load_hip_libraries(&directories, include_hipfft)`.

### Provider discovery and preloading

```python
import pemulih_gambar as pg

built = pg.get_providers()
libraries = pg.preload_dll_libraries(paths=["C:/path/to/rocm/bin"])
usable = pg.available_providers()
```

- `get_providers()` returns the backends enabled in the installed build in automatic selection order. The names are the same ones accepted by `SessionOptions(backend=...)`.
- `preload_dll_libraries(paths=None)` attempts to load CUDA, HIP, and Vulkan inference libraries for the enabled backends, including cuFFT and hipFFT. Supply a list of library directories to search before the default locations, or omit it to use the normal loaders. The returned dictionary maps library filenames to `None` on success or an error message on failure. One missing library does not stop the other backends from loading.
- `available_providers()` checks the runtime and at least one device without opening a model. A listed backend can still have model-specific requirements such as FFT libraries, a particular precision, or sufficient GPU memory.
