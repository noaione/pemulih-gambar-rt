# Rust Port & Workspace Plan

Planning notes for porting the host C++ layer in `native/` to a Rust Cargo workspace while keeping CUDA kernels in `.cu`/`.cuh` and preserving `pemulih_gambar` as the Python import name.

## Goals & Decisions

- **Keep CUDA kernels in CUDA:** All device `.cu`/`.cuh` sources (7,841 lines across the 7 model families, `native/tiling/kernels.cu`, and `native/common/*.cuh`) remain CUDA C++, compiled to cubins (`sm_86`, `sm_89`, `sm_120`) and PTX (`compute_86`) via NVRTC at build time.
- **Target consumers:**
  1. **Python (`pemulih_gambar`)** via `PyO3` + `rust-numpy` + `maturin` (`abi3-py312` so one wheel covers Python 3.12+), keeping the `pemulih_gambar` package/import name as a drop-in swap.
  2. **Rust crates** directly (`pemulih-gambar-rt`, `pemulih-gambar-common`, etc.).
  3. **Standalone CLI (`pemulih-gambar-cli`)** replacing `native/runtime/cli.cpp`.
- **Keep the Python exporter for now:** `src/umzi_native/exporter/` stays in Python (`[exporter]` extra with `torch` and `resselt`). Resselt handles `.pth`/`.pt` unpickling, architecture detection, structural reparameterization (`eval_conv` on `DOConv2d`, `ConvNXC`, and GateRV3 span blocks), and projection folding (`_gaterv3.py`), which would otherwise all have to be reimplemented in Rust.
- **Minimum CUDA baseline:** Pin minimum CUDA to **13.2** (matching Ampere+ `compute_86` PTX fallback and CUDA 13 drivers).

---

## Current `native/` Inventory

| Component | Files | Host C++ / Header Lines | CUDA `.cu`/`.cuh` Lines | Notes |
| --- | --- | ---: | ---: | --- |
| Public ABI & tests | `native/include/umzi_native.h`, `native/tests/test_kernel.h`, `native/tiling/grid.h` | 235 | — | `umzi_abi_version() == 4`, 20 C exports |
| Shared common | `native/common/*.h` | 1,214 | 101 | `cudnn_conv_plan.h`, `cuda_helpers.h`, `cuda_plan_cache.h`, `platform.h`, `cufft_api.h`, `cuda_module.h` |
| Runtime & tiling | `native/runtime/*`, `native/tiling/kernels.cu` | 1,404 | 240 | `api.cpp`, `tiling.cpp`, `tile_plan.h`, `model_package.cpp`, `plan_cache_file.cpp`, `cli.cpp` |
| Kernel runners & headers | `native/kernels/*/{runner.cpp,*.h}` | 8,769 | — | `gaterv3` (2,054), `gaterv2` (1,403), `gfisrv2` (1,360), `mosr` (1,279), `moesr` (983), `figsr` (913), `smosr` (777) |
| Kernel CUDA sources | `native/kernels/*/{kernels.cu,*.cuh}` | — | 7,500 | Compiled by NVRTC at build time |
| **Total** | | **11,622** | **7,841** | |

---

## Proposed Cargo Workspace

```text
crates/
├── pemulih-gambar-common          # .ummodel & .umplan formats, SHA-256, family/schema metadata, TilePlan geometry
├── pemulih-gambar-cuda            # CUDA 13.2+ / cuBLASLt 13 / cuDNN 9 / cuFFT 12 / NVML bindings + libloading,
│                        # ContextScope, RAII GPU resources, build.rs NVRTC cubin/PTX embedder
├── pemulih-gambar-rt           # Main Rust inference crate: 7 model runners, PageTiler, InferenceSession
├── pemulih-gambar-cli             # Standalone CLI binary (replaces native/runtime/cli.cpp)
├── pemulih-gambar-py              # PyO3 + rust-numpy cdylib built by maturin (exposes Python module `pemulih_gambar`)
└── umzi-capi (optional) # Thin C-ABI cdylib only if shipping umzi_native.h + native SDK remains required
```

### Crate Responsibilities

1. **`pemulih-gambar-common`**
   - Single source of truth for `UMZINPKG` (`.ummodel`) and `UMZIPLAN` (`.umplan`) binary formats, replacing the duplicated definitions across `native/runtime/model_package.cpp`, `native/runtime/plan_cache_file.cpp`, `native/common/cuda_plan_cache.h`, and `src/umzi_native/_model.py`.
   - Family IDs, schema versions, architecture metadata structs, and `TilePlan` / `tile_count` / `even_tile_size` geometry (`native/runtime/tile_plan.h`).
   - Pure-Rust `sha2` replaces the `#ifdef _WIN32` Win32 BCrypt vs. Linux OpenSSL (`libcrypto.so.3` / `openssl-devel`) split in `native/common/platform.h`, removing the OpenSSL system dependency.
   - Python's `peek_model` (and optionally package writing from the Python exporter) can delegate to `pemulih-gambar-common` through `pemulih-gambar-py`.

2. **`pemulih-gambar-cuda`**
   - **Bindings strategy (`cudarc` + custom `sys`):**
     - `cudarc` (with `dynamic-loading`) can cover CUDA Driver and/or NVRTC calls where its CUDA 13 surface matches what is needed (verify CUDA Graph capture/instantiate/upload and `cublasLtMatmulDescSetAttribute` / `CUBLASLT_EPILOGUE_BIAS` / heuristic attributes).
     - Custom internal FFI bindings (`sys`) are required for **cuDNN 9** (especially the Backend Graph API: `cudnnBackendCreateDescriptor`, `cudnnBackendSetAttribute`, `cudnnBackendGetAttribute`, `CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION`, plus legacy conv forward APIs), **cuFFT 12** (`cufftMakePlanMany`, `cufftEstimateMany`, `cufftSetWorkArea`, etc.), **NVML** (`nvmlDeviceGetHandleByUUID`, `nvmlDeviceGetMemoryInfo`), and any CUDA 13 / cuBLASLt 13 symbols `cudarc` lacks.
     - Commit pre-generated/minimal `#[repr(C)]` FFI definitions (matching `cublasLtMatmulAlgo_t` layout for `.umplan` binary compatibility) rather than running `bindgen` inside `build.rs`, so downstream Cargo builds do not require `libclang`/LLVM.
   - **Dynamic loading (`libloading`):**
     - Load `nvcuda.dll`/`libcuda.so.1`, `cublasLt`, `cudnn` (+ `cudnn_*` components with `cudnn_graph*` loaded first), `cufft` (lazy, only for `gfisrv2`/`figsr`), and `nvml` at runtime.
     - Check already-loaded process modules first (`GetModuleHandleW` on Windows / `dlopen(..., RTLD_NOLOAD)` on Linux) so PyTorch-loaded or Python-preloaded libraries are reused automatically without modifying `PATH` or `LD_LIBRARY_PATH`.
     - Explicit directory loading mirrors `pemulih_gambar.load_cuda_libraries` / `SessionOptions::dll_dirs`.
   - **No `.lib` files needed:**
     - PyPI `nvidia-*` packages (`nvidia-cudnn-cu13`, `nvidia-cublas`, `nvidia-cufft` inspected in `C:\Python314\Lib\site-packages\nvidia\`) ship runtime DLLs and headers (`cuda.h` `CUDA_VERSION 13040`, `cudnn*.h`), with `.lib` files only for `cuda.lib`, `cudart.lib`, `cudadevrt.lib`, `cudart_static.lib`, and `nvJitLink.lib` under `nvidia\cu13\lib\x64\`, and **no `.lib` files for cuDNN, cuBLASLt, or cuFFT**.
     - Runtime `libloading` completely removes the need for cuDNN/cuBLASLt/cuFFT `.lib` files, MSVC `lib.exe` `.def` generation, and Linux `libcuda.so.1` link stubs from `hatch_build.py`.
   - **Safe wrappers:** `ContextScope` (RAII `cuCtxPushCurrent`/`cuCtxPopCurrent`), `Arc<Shared>` device context/weight sharing (`clone_shared()`), `Drop` guards for `CUdeviceptr`, `CUstream`, `CUevent`, `CUmodule`, `CUgraphExec`, and `CudnnDescriptor`.

3. **`pemulih-gambar-rt`**
   - Ports `PageTiler` (`native/runtime/tiling.cpp`) and the 7 kernel runners (`smosr`, `figsr`, `moesr`, `mosr`, `gfisrv2`, `gaterv2`, `gaterv3`), exposing an idiomatic Rust `InferenceSession` API.
   - Preserves `hash_driver_version` (`GetFileVersionInfoW` on `nvcuda.dll` / `dladdr` on `cuDriverGetVersion`) via minimal `windows-sys` / `libc` calls so `.umplan` cache keys remain safe across driver updates.

4. **`pemulih-gambar-py` (`maturin` + `PyO3`)**
   - Replaces `hatchling` + `hatch_build.py` + `src/pemulih_gambar/_abi.py` (`ctypes` bindings).
   - Configures `pyproject.toml` with `maturin` (`module-name = "pemulih_gambar._native"` or top-level `pemulih_gambar`, `abi3-py312`) so Python callers keep `import pemulih_gambar` and the same `InferenceSession` / `SessionOptions` / `peek_model` / `load_cuda_libraries` API.
   - Keeps `src/umzi_native/exporter/` as pure Python under `[project.optional-dependencies] exporter = ["resselt>=1.4.1"]`.

---

## Build-Time NVRTC & CUDA 13.2 Minimum Notes

- **NVRTC PTX version vs. minimum CUDA 13.2 driver baseline:**
  - Precompiled cubins (`sm_86`, `sm_89`, `sm_120`) run on any driver `>= 13.2` that supports those SM targets.
  - However, NVRTC emits a PTX ISA version tied to the NVRTC version used at build time (which is why `hatch_build.py` currently checks `nvrtcVersion == (13, 0)` against `[build-system]` `nvidia-cuda-nvrtc>=13.0.88,<13.1`).
  - If the embedded `compute_86` PTX fallback must JIT on a **CUDA 13.2** driver, build-time `nvidia-cuda-nvrtc` must be pinned to **`13.2.*`** (compiling with `nvidia-cuda-nvrtc 13.4.x`, as currently installed in `C:\Python314`, would emit PTX requiring a 13.4+ driver for JIT fallback).
  - Keep the NVRTC sibling `nvrtc-builtins` preload behavior (`PATH` prepend on Windows; `RTLD_GLOBAL` preload on Linux) inside `build.rs`.
- **Toolchain discovery in `build.rs`:**
  1. Explicit overrides: `UMZI_CUDA_ROOT`, `UMZI_NVRTC_ROOT`, `UMZI_CRT_INCLUDE`, `UMZI_CCCL_INCLUDE`.
  2. Python `nvidia.cu13` package (querying `PYTHON_SYS_EXECUTABLE` / `python` on `PATH` for `nvidia.cu13.__path__` when building wheels or developing alongside `C:\Python314`).
  3. System CUDA Toolkit (`CUDA_PATH` on Windows, `/usr/local/cuda*` on Linux) so pure-Rust Cargo consumers do not require a Python environment.
- **Embedding compiled images:** `build.rs` writes `.cubin` / `.ptx` files to `OUT_DIR` and embeds them with `include_bytes!()` instead of generating large C++ hex-array headers.
- **Source-build prerequisite:** Any environment building wheels from source (`pip install .`) will require `rustc` + `cargo` in addition to CUDA 13.2+ headers/NVRTC and a C linker.

---

## Migration Checklist

- [x] **Phase 1 — Workspace & `pemulih-gambar-common`:** Cargo workspace at repo root (`Cargo.toml`, `crates/`), `UMZINPKG` / `UMZIPLAN` container & checksum logic (`sha2`), family/schema specs, and `TilePlan` geometry; unit tests passing.
- [x] **Phase 2 — `pemulih-gambar-cuda` & `build.rs` NVRTC:** `build.rs` NVRTC compilation (`cubin` + `compute_86` PTX) with env/Python/system CUDA discovery; `libloading`-based FFI for CUDA Driver, cuBLASLt 13, cuDNN 9 (legacy + Backend Graph API), cuFFT 12, and NVML, plus `ContextScope`, `DeviceBuffer`/`PinnedBuffer`, `CudaStream`/`CudaEvent`/`CudaGraphExec`, `CudnnConvGraph`, `CufftPlan`, and `CudaPlanCache` (`cuBLASLt` and legacy `cuDNN` safe wrappers remaining for `gaterv2`/`gaterv3`).
- [~] **Phase 3 — `pemulih-gambar-rt` runtime, `PageTiler`, and initial kernels (`smosr`, `figsr`):** `InferenceSession`, `PageTiler` (`tiling.cpp`), `smosr`, and `figsr` runners ported 1:1 and compiling cleanly; live GPU parity check pending (see [handoff-rust-port.md](handoff-rust-port.md)).
- [x] **Phase 4 — Remaining kernel runners:** `moesr`, `mosr`, `gfisrv2`, `gaterv2`, and `gaterv3` ported 1:1 and compiling cleanly (all 7 kernel families dispatched in `crates/pemulih-gambar-rt/src/kernels/mod.rs`); live GPU benchmark and PSNR/SSIMULACRA2 parity checks per [adding-new-kernels.md](adding-new-kernels.md) remain to be run in a full CUDA shell.
- [x] **Phase 5 — `pemulih-gambar-py`, `pemulih-gambar-cli`, and CI:** `pemulih-gambar-cli` (`read`/`run`), `pemulih-gambar-common::inspect_model`, `pemulih-gambar-py` (`umzi_native_rs` side-by-side extension exposing `SessionOptions`, `TensorInfo`, `InferenceSession`, `ModelInfo`, `ModelSection`, all 7 model metadata classes, `peek_model`, `whole_page_tile`, `load_cuda_libraries`), `maturin` (`abi3-py312`) `pyproject.toml` wiring preserving C++ `src/pemulih_gambar/` + `umzi_native.exporter`, `umzi_native_rs.pyi` type stubs, and `.github/workflows/build.yml` Rust/Maturin CI updates completed (`ruff` and `pyrefly` passing cleanly; wheel build and GPU comparison remain for a full CUDA shell).
