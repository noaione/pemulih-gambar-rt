# Rust Port Handoff

Branch: `crabby`
Plan: [rust-port-plan.md](rust-port-plan.md)

## Current State

The Cargo workspace is scaffolded at the repository root (`Cargo.toml`, `crates/`), keeping all CUDA `.cu`/`.cuh` sources in `native/` and keeping the Python checkpoint exporter (`src/umzi_native/exporter/`) in Python.

### What is implemented

1. **`crates/pemulih-gambar-common`** (complete for current scope)
   - `package.rs`: `UMZINPKG` (`.ummodel`) reader & SHA-256 checksum verifier (`sha2`), retaining opened package `path` for fallback repacking.
   - `inspect.rs`: Streaming `.ummodel` validator & metadata inspector (`inspect_model`, `PackageModelInfo`, `ModelSectionInfo`, and payload validators for all 7 families).
   - `plan_cache.rs`: `UMZIPLAN` (`.umplan`) reader/writer using `tempfile` atomic persist.
   - `model.rs`: `ModelFamily` (1–7), `Precision`, `Dtype`, `Shape`, `TensorDesc`, `IoDesc`, `ModelInfo`, `GateRV3Op`.
   - `tiling.rs`: `TilingOptions`, `TilingConstraints`, `TileGroup`, `TilePlan`, `tile_count`, `align_tile`, `even_tile_size`, `plan_tiles`.
   - `binary.rs` & `error.rs`: `BinaryReader`, `CommonError`.

2. **`crates/pemulih-gambar-cuda`** (NVRTC + Driver + cuBLASLt 13 + cuDNN 9 Backend Graph + legacy cuDNN + cuFFT 12 + plan cache complete)
   - `build.rs`: Discovers CUDA 13 (`UMZI_CUDA_ROOT` → `python` `nvidia.cu13` → `CUDA_PATH` / `/usr/local/cuda*`) and NVRTC (`UMZI_NVRTC_ROOT` → same roots), compiles `native/kernels/*/kernels.cu` + `native/tiling/kernels.cu` via NVRTC into `$OUT_DIR/kernels/*.cubin` + `compute_86.ptx`, and emits `$OUT_DIR/embedded_kernels.rs` using `include_bytes!()`. Supports `UMZI_CUDA_ARCHES` and `UMZI_SKIP_NVRTC=1`.
   - `sys/`: Raw FFI definitions and constants for CUDA Driver (`cuda.rs`), cuBLASLt 13 (`cublaslt.rs`), cuDNN 9 legacy + Backend Graph API (`cudnn.rs`), cuFFT 12 (`cufft.rs`), and NVML (`nvml.rs`).
   - `loader.rs`: `libloading`-based dynamic loader (`CudaRuntime`, `load_cuda_libraries`) checking already-loaded modules (`GetModuleHandleW` / `dlopen(..., RTLD_NOLOAD)`) before loading explicit directories (with `cudnn_graph*` loaded first).
   - `context.rs` & `memory.rs`: `PrimaryContext`, `ContextScope`, `CudaModule`, `CudaStream`, `CudaEvent`, `CudaGraphExec`, `launch_kernel`, `func_num_regs`, `set_func_max_dynamic_shared_size`, `set_func_max_shared_carveout`, `drain_failure`, `hash_driver_version`, `hash_plan_environment`, `DeviceBuffer`, `PinnedBuffer`, `device_used_bytes`, `device_vram_info`, `require_device_memory`, `float_to_half`, async `memcpy`/`memset` helpers.
   - `cublaslt.rs`: `CublasLtHandleGuard`, `CublasLtPreferenceGuard`, `CublasLtGemmPlan` (`matmul_status_with_accum`), `check_cublas`, `cublaslt_version` (EPILOGUE_BIAS, FP16/FP32 compute, algo check & heuristics).
   - `cudnn_graph.rs`: `CudnnHandleGuard`, `CudnnDescriptor`, `CudnnConvGraph`, `CudnnBackendPlan`, `CudnnLegacyConv`, `CudnnSiluPlan`, `bind_conv_variant`, `run_cudnn_backend_plan`, `time_cudnn_backend_plan`, `finalize_cudnn_plan_json`, `restore_cudnn_plan_json`, `select_fastest_cudnn_plan`.
   - `cufft.rs`: `CufftPlan` (RAII 2D R2C/C2R plans with external work area & stream binding), `cufft_version`, and `estimate_many_2d`.
   - `plan_cache.rs`: `CudaPlanCache` (`PlanShape`, `GemmChoice`, `ConvChoice`, `JsonPlanChoice` `.umplan` serialization).

3. **`crates/pemulih-gambar-rt`** (All 7 kernel runners plus `InferenceSession` and `PageTiler` ported)
   - `session.rs` & `kernel.rs`: `InferenceSession`, `SessionOptions`, `SessionInfo`, `MemoryInfo`, `CacheStatus`, `KernelSession` trait.
   - `tiler.rs`: Full port of `PageTiler` and `run_tiled` (`native/runtime/tiling.cpp`), including fixed/variable/even/fewest-even layouts, centered & linear overlap blending, ring-strip finalization, and LRU edge runner cache (`clone_shared` + package reload fallback).
   - `kernels/smosr.rs`: Full 1:1 port of `native/kernels/smosr/runner.cpp`.
   - `kernels/figsr.rs`: Full 1:1 port of `native/kernels/figsr/runner.cpp` (schema 1, FP32/mixed/FP16, `fp32_nchw`, `fp16_expand_accumulation`, `fuse_row_gate`, `fuse_expand_gate`, cuFFT 12 R2C/C2R, `CudaPlanCache` JSON plan tuning, fallback, `clone_shared`).
   - `kernels/moesr.rs`: Full 1:1 port of `native/kernels/moesr/runner.cpp` (mixed/FP16, `fused_gate` swizzle32/swizzle16 packing + dynamic shared memory + unfused fallback, `workspace_mib`, `CudaPlanCache` JSON tuning, `clone_shared`).
   - `kernels/mosr.rs`: Full 1:1 port of `native/kernels/mosr/runner.cpp` (FP32/mixed/FP16, `fused_gate`, `dw_fp16`, `fold_gps`, PS/GPS/DySample upsamplers, carveout hints, FP16 compute fallback, `CudaPlanCache`, `clone_shared`).
   - `kernels/gfisrv2.rs`: Full 1:1 port of `native/kernels/gfisrv2/runner.cpp` (FP32 legacy cuDNN + cuFFT, mixed/FP16 backend graph + swizzle16 + compact expand/project + unfused fallback, `unexact_erf`, `fp32_accum`, `fp32_project_accum`, `CudaPlanCache`, `clone_shared`).
   - `kernels/gaterv2.rs`: Full 1:1 port of `native/kernels/gaterv2/runner.cpp` (mixed/FP16 with FP32 linear attention, cuBLASLt 1x1 BIAS GEMMs, legacy cuDNN NHWC 3x3 convs, `tune_plans`, `workspace_mib`, CUDA Graph, `clone_shared`).
   - `kernels/gaterv3.rs`: Full 1:1 port of `native/kernels/gaterv3/{model_file.h, silu_plan.h, runner.cpp}` (schedule/arena layout & tensor aliasing, `CudnnSiluPlan` fusion, cuBLASLt replay tuning & `fp16_qkv`, `gate_pool` fusion, legacy cuDNN NHWC 3x3 convs, CUDA Graph, `clone_shared`).
   - `kernels/mod.rs`: Dispatches all 7 `ModelFamily` variants (`SMoSR`, `FiGSR`, `MoESR`, `MoSR`, `GFISRv2`, `GateRV2`, `GateRV3`).

4. **`crates/pemulih-gambar-cli`**
   - `main.rs`: `pemulih_gambar` CLI with `read` and `run` subcommands.

5. **`crates/pemulih-gambar-py` & Python Packaging (`maturin`)**
   - `Cargo.toml`: Currently builds standalone `umzi_native_rs` (`umzi-native-rs` distribution, `cdylib`, `PyO3` `0.30.1` `abi3-py312` + `numpy` `0.30.0` with `half`) so it can be installed and tested side-by-side against the C++ `pemulih_gambar` build.
   - `lib.rs` & `model_info.rs`: Exposes `SessionOptions` (including backward-compatible optional `dll_path`), `TensorInfo`, `InferenceSession`, `ModelSection`, `ModelInfo`, `GateRV3Model`, `GateRV2Model`, `MoESRModel`, `GFISRv2Model`, `SMoSRModel`, `FiGSRModel`, `MoSRModel`, `peek_model`, `whole_page_tile`, and `load_cuda_libraries` (`dict[str, Path]`).
   - `src/umzi_native_rs.pyi`: Type stub for `umzi_native_rs`, while `src/pemulih_gambar/` stays intact for side-by-side C++ testing and `umzi_native.exporter`.
   - `pyproject.toml` & `.github/workflows/build.yml`: Configured for `maturin` (`module-name = "umzi_native_rs"`) building `cp312-abi3` wheels + standalone `pemulih-gambar-cli`.

---

## Verification Status

### Verified
- **`cargo test -p pemulih-gambar-common --target-dir target/cli`** (with `TEMP`/`TMP` set to writable `target\tmp`): **5/5 passed** (`roundtrip_valid_package`, `rejects_checksum_mismatch`, `write_and_read_plan_cache`, `inspect_matches_written_moesr_package`, `inspect_reports_unknown_family_as_problem`).
- **`UMZI_SKIP_NVRTC=1 cargo check -p pemulih-gambar-common -p pemulih-gambar-cuda -p pemulih-gambar-rt -p pemulih-gambar-cli --target-dir target/cli`**: **passed** with zero warnings after fixing CUDA driver `_v2` / `cuGraphInstantiateWithFlags` symbol lookups, Windows `LOAD_WITH_ALTERED_SEARCH_PATH`, GateRV2 `inspect` size (`64` bytes), `tiler.rs` ring-strip `committed_y` borrowing, and `time_cudnn_backend_plan` warmup + median-of-3 bursts.
- **Rust cleanup (`7ec74c6`, `bdefd6b`, `e5a4dd5`):** see [rust-cleanup-plan.md](rust-cleanup-plan.md#status-done).
  - **`cargo clippy --workspace --all-targets`** is clean, and the workspace denies clippy lints.
  - **Model outputs are bitwise identical** to the pre-cleanup build with a warm plan cache.
  - **`maturin build --release` and `build.rs` NVRTC** now build inside the agent shell too.
- **`ruff format scripts src`**, **`ruff check scripts src`**, and **`pyrefly check`**: **0 errors** across 53 Python/stub files.
- **Built `umzi_native_rs` wheel (`cp312-abi3-win_amd64`) tested in scratch on RTX 3050 Laptop GPU:**
  - `load_cuda_libraries`: loaded 18 CUDA/cuDNN/cuFFT DLLs cleanly.
  - `peek_model`: matched C++ `pemulih_gambar` across all 7 families (`figsr`, `gfisrv2`, `gaterv2`, `gaterv3`, `moesr`, `smosr`, `mosr`).
  - **Direct `run()` & `run_tiled()` parity/speed across all 7 families** (`fp32`, `mixed`, `fp16`): `0.97x–1.65x` vs C++ (tiled `0.97x–1.08x`), equal/higher PSNR vs Torch FP32, and `inf` dB / `0–1` FP16 ULP parity in uncached runs; cold `.umplan` tuning (`5abf2c0`) confirmed `1.00x` (`14.70 ms`) on `mosr mixed` and `inf` dB on `moesr fp16` / `figsr fp16`.

---

## Pick Up Next

1. **Rust cleanup:** finished; see Phase 4 of [rust-cleanup-plan.md](rust-cleanup-plan.md).
   [rust-vs-cpp-benchmark.md](rust-vs-cpp-benchmark.md) compares the runtime with the C++ build.
2. **Done:** the package is `pemulih_gambar` again, with the Rust extension as `pemulih_gambar._native`, and the C++ build is removed.
