# Installation and backend setup

## Requirements

- **Python:** 3.12+
- **NVIDIA CUDA:** Compute capability 7.5+ (RTX 20 series / Turing or newer) with CUDA 13 runtime, cuBLASLt 13, and cuDNN 9 (plus cuFFT 12 for **GFISRv2** and **FiGSR**).
- **AMD HIP (Windows / Linux x64):** Compatible AMD GPU with driver and ROCm 10.2 runtime (plus hipFFT for **GFISRv2** and **FiGSR**).
- **Apple Metal (macOS 14+ arm64):** Native Apple Silicon backend; no external runtime libraries needed. See [Metal backend](metal.md).
- **Vulkan:** Any GPU with a Vulkan 1.2 driver; no CUDA/HIP libraries needed. See [Vulkan backend](vulkan.md).

## Install

Wheels are published for Windows x64, Linux `manylinux_2_34_x86_64` (glibc 2.34+, OpenSSL 3), and macOS 14+ arm64:

```powershell
python -m pip install --extra-index-url https://pypi.serik.at/simple/ pemulih-gambar-rt
```

Only NumPy is required. On macOS, install `vulkan-loader` and `molten-vk` separately (see [Vulkan requirements](vulkan.md#requirements)). Standalone `pemulih-gambar-cli` binaries are on [GitHub Releases](https://github.com/noaione/pemulih-gambar-rt/releases).

## CUDA library loading

Sessions reuse CUDA libraries already loaded in the process, or search `CUDA_PATH`, `CUDA_HOME`, `CUDA_ROOT` (and `CUDNN_HOME` / `CUDNN_ROOT` for cuDNN), followed by the OS loader path. Missing libraries raise `OSError` when opening a session.

### Option 1: Import PyTorch first

If CUDA-enabled PyTorch (CUDA 13 / cuDNN 9) is installed, import it before opening a session:

```python
import torch
import pemulih_gambar as pg
```

### Option 2: Point to standalone NVIDIA libraries

Pass library directories via `SessionOptions(dll_dirs=...)` or preload once with `load_cuda_libraries()`:

```python
import pemulih_gambar as pg

# Preload once for the process:
pg.load_cuda_libraries(
    "path/to/nvidia/cu13/bin/x86_64",  # Linux: .../cu13/lib
    "path/to/nvidia/cudnn/bin",        # Linux: .../cudnn/lib
    include_cufft=True,                # Required for GFISRv2 and FiGSR
)

# Or pass per session:
options = pg.SessionOptions(dll_dirs=["path/to/nvidia/cu13/bin/x86_64", "path/to/nvidia/cudnn/bin"])
```

## AMD HIP setup

On Windows and Linux x64, `backend="hip"` searches `ROCM_PATH`, `HIP_PATH`, and `ROCM_HOME` (`bin` on Windows for `amdhip64_7.dll` / `hipfft.dll`; `lib` on Linux for `libamdhip64.so.7` / `libhipfft.so.0`).

```python
import pemulih_gambar as pg

print(pg.hip_devices())
print(pg.hip_device_memory(0))
pg.load_hip_libraries("path/to/rocm/bin", include_hipfft=True)
```

## Provider discovery

```python
import pemulih_gambar as pg

print(pg.get_providers())             # Backends compiled into this build
print(pg.preload_dll_libraries())     # Attempt to load libraries for compiled backends
print(pg.available_providers())       # Backends with a working runtime and device
```

`preload_dll_libraries(paths=None)` returns `{filename: None | error_str}` without failing on missing optional backends. `available_providers()` performs a model-independent device probe.

## Building from source

The default build enables CUDA and Vulkan. It requires a Rust toolchain and CUDA 13.2+ headers and NVRTC (from a toolkit or NVIDIA wheels via `PGRT_CUDA_ROOT`).

```powershell
# Install or build wheel
python -m pip install .
python -m maturin build --release -o dist

# Build standalone CLI
cargo build --release -p pemulih-gambar-cli
```

For a Metal-only or Vulkan-only build on macOS (or Vulkan on any supported platform), use these commands.

```sh
python -m maturin build --release -o dist --no-default-features --features metal
cargo build --release -p pemulih-gambar-cli --no-default-features --features metal
```

Replace `metal` with any comma-separated combination of `cuda`, `hip`, `metal`, and `vulkan`. For `pip install .`, pass the same flags in `MATURIN_PEP517_ARGS`. Use `--no-default-features` by itself for inspection and export. Builds without CUDA default to `auto`.

Prebuilt Metal libraries are committed under `crates/pemulih-gambar-metal/metallib/` (no `build.rs`), so normal builds do not need Xcode. If you edit `.metal` shaders, run `python3 scripts/compile_metal_shaders.py` on macOS (see [Metal backend](metal.md#rebuilding-shaders)).

To enable AMD HIP, install the [ROCm 10.2 SDK](https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html), set `PGRT_HIP_ROOT`, and include `hip` in the feature list.

### Build and loader environment variables

`PGRT_*` variables take precedence over legacy `UMZI_*` names.

| Variable | Effect |
| --- | --- |
| `PGRT_CUDA_ARCHES` | Space/comma-separated cubin targets (`none` to skip). Default: `sm_75 sm_86 sm_89 sm_120`. |
| `PGRT_CUDA_PTXES` | Space/comma-separated PTX fallback targets. Default: `compute_75 compute_80`. |
| `PGRT_CUDA_ROOT` | CUDA root for build (checked before `CUDA_PATH`, `CUDA_HOME`, `CUDA_ROOT`). |
| `PGRT_NVRTC_ROOT` | Separate root for NVRTC. |
| `PGRT_CRT_INCLUDE`, `PGRT_CCCL_INCLUDE` | Override CRT / CCCL include paths. |
| `PGRT_SKIP_NVRTC` | Set to `1` to use stub CUDA kernels when checking a build with the `cuda` feature. |
| `PGRT_KERNEL_CACHE` | Directory for caching compiled CUDA and HIP kernels across builds. |
| `PGRT_HIP_ARCHES` | Space/comma-separated HIP targets (`none` to skip). Default: `gfx11-generic gfx12-generic gfx10-generic`. |
| `PGRT_HIP_ROOT` | ROCm root for build (checked before `ROCM_PATH`, `HIP_PATH`, `ROCM_HOME`; `HIPCXX` overrides `hipcc`). |
| `HIP_DEVICE_LIB_PATH` | ROCm device bitcode directory (e.g. `lib/llvm/amdgcn/bitcode` on Windows). |
| `PGRT_HIP_VARIANT` | `auto` (default) or `no-matmul` to force the scalar fallback for testing. |
| `PGRT_SKIP_HIP` | Set to `1` to build `hip` feature without embedded HIP images. |
| `PGRT_HIP_LIBRARY`, `PGRT_HIPFFT_LIBRARY` | Full paths to `amdhip64` / `hipfft` runtime libraries. |
