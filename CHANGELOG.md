# Changelog

## Unreleased

### Added

- **AMD HIP backend on Windows and Linux x64.** Wheels and standalone CLIs include HIP kernels for all 11 model families. CI builds with ROCm 10.2 for `gfx11-generic`, `gfx12-generic`, `gfx10-1-generic`, and `gfx10-3-generic`. See [setup](docs/setup.md) for runtime dependencies.
- **`load_hip_libraries()`** in Python and Rust preloads the HIP runtime and optionally hipFFT from supplied directories.
- **`get_providers()`, `available_providers()`, and `preload_dll_libraries()`** list compiled backends, probe usable backends, and preload inference libraries across backends.
- CUDA runtime library discovery searches `CUDA_PATH`, `CUDA_HOME`, and `CUDA_ROOT` before the OS loader's default locations.
- **ESRGAN, DAT2, SPAN and FDAT on Vulkan** in `fp32`, `mixed` and `fp16`, so every model family now runs on both backends. Existing `.ummodel` files work as they are.
  - On an RTX 3050 Laptop, whole pages take between 2% less and 22% more time than on CUDA at equal accumulation precision (`fp16` with `fp16_accumulation=1`). They need more VRAM than on CUDA, most for 4× ESRGAN. AMD RADV Mesa 26.0.8 has also been validated for these four families; see [Vulkan RADV validation](docs/dev/vulkan-esrgan-span-fdat-dat2.md). Intel and MoltenVK are untested for these four families.
  - The fast kernels need cooperative matrices and 36–48 KiB of shared memory. Other GPUs use a slower portable path; see [Vulkan requirements](docs/vulkan.md#requirements).

### Changed

- `backend="auto"` tries CUDA, AMD HIP, and Vulkan in order. It skips disabled backends, and `backend_fallback` reports the errors from earlier attempts. Vulkan fallback now covers all model families.
- HIP accepts and ignores `kernel_options`, so CUDA or Vulkan options can stay in a shared configuration when `backend="auto"` selects HIP.
- `run_tiled()` on Vulkan blends pages faster.
- The embedded CUDA kernels are compressed: the Windows CLI shrinks from 91 MB to 27 MB. The wheel download stays about the same size, but takes less space once installed. Session start time and results are unchanged. Existing CUDA plan caches are rebuilt once.
- Building from source compiles the CUDA kernels on several threads, and `PGRT_KERNEL_CACHE` keeps them between builds.
- HIP DAT2 and FDAT linear mega-kernels run vectorized register epilogues, and DAT2 uses a WMMA interaction gate; FP16 batch-1 tile latency improves DAT2 4× from 139.7 to 119.3 ms, FDAT-M 2× from 12.68 to 10.69 ms, FDAT-M 4× from 61.4 to 54.3 ms, and FDAT-XL 4× from 279.8 to 243.8 ms. FDAT's Pass 7 window-fused depthwise/fc2 and all-heads spatial-attention/channel-apply workgroups take FDAT-M 4× to 42.4 ms/tile and FDAT-XL 4× to 197.8 ms/tile, now faster than Vulkan on both.

### Fixed

- Vulkan no longer corrupts portable (`cooperative_matrix=0`) SPAN/ESRGAN output on RADV: the shared CONCAT shader now uses explicit slot selection. On RADV, FP16-accumulating cooperative matrices are also disabled in favor of FP32 accumulation while keeping the fast cooperative-matrix kernels, avoiding the large numerical errors reported by Mesa on gfx12.

## [0.1.0] - 2026-12-16

### Added

- **ESRGAN** (RRDBNet) on CUDA in `fp32`, `mixed` and `fp16`, including pixel-unshuffle 2× models, with `pemulih-gambar-cli export --kernel esrgan` and `EsrganModel` inspection. `fp16` is faster than TensorRT-RTX FP16 on the tested 2× and 4× MangaJaNai checkpoints.
- **DAT2** 4× on CUDA in `fp32`, `mixed` and `fp16`, with `pemulih-gambar-cli export --kernel dat2` and `Dat2Model` inspection.
- **SPAN** 2× (SPAN-S, 48 channels) on CUDA in `fp32`, `mixed` and `fp16`, with `pemulih-gambar-cli export --kernel span` and `SpanModel` inspection.
- **FDAT** 2× and 4× (FDAT-M and FDAT-XL, 120 and 180 channels, `transpose+conv` upsampler) on CUDA in `fp32`, `mixed` and `fp16`, with `pemulih-gambar-cli export --kernel fdat` and `FdatModel` inspection.
- ESRGAN, DAT2, SPAN and FDAT have no Vulkan kernels yet: `backend="vulkan"` raises an error for them.
- **Vulkan backend** (`SessionOptions(backend="vulkan")`) for GateRV3, GateRV2, MoESR, GFISRv2, SMoSR, FiGSR and MoSR, in `fp32`, `mixed` and `fp16`.
  - Runs on any Vulkan 1.2+ GPU with FP16 storage (NVIDIA, AMD, Intel, and macOS through MoltenVK) using only cross-vendor extensions.
  - Uses cooperative-matrix (tensor core) convolutions where the GPU supports them, with a portable fallback elsewhere.
  - `run_tiled()` works on Vulkan with every tiling layout.
  - `vulkan_devices()` lists the available adapters.
  - The `vulkan` Cargo feature (on by default) can be turned off to build without it.
- `backend="auto"` tries CUDA first and falls back to Vulkan when CUDA cannot open the model; on macOS it uses Vulkan directly.
- `InferenceSession.get_backend()`, plus `backend`, `requested_backend` and `backend_fallback` in `get_session_info()` and a `repr()` for sessions, to see which backend opened and why `auto` fell back.
- Vulkan sessions keep compiled pipelines in `cache_dir` (`vulkan_*.umpipeline`), so later sessions skip shader compilation.
- **GateRV3** `fp32` precision on CUDA and Vulkan.

### Changed

- `run_tiled()` on CUDA spends less time outside the model: pages with overlap blend faster, and 8-bit results download while later tiles render. Output is unchanged.
- **The project is now `pemulih-gambar-rt`** (was `umzi-native`). Uninstall `umzi-native` and install `pemulih-gambar-rt`; existing `.ummodel` files keep working.
  - Python: `import umzi_native` is now `import pemulih_gambar`, and `python -m umzi_native` is now `python -m pemulih_gambar`.
  - CLI: `umzi-cli` is now `pemulih-gambar-cli`.
  - Rust crates: `umzi-infer` is now `pemulih-gambar-rt`; the others change from `umzi-*` to `pemulih-gambar-*`.
  - Environment variables: `UMZI_*` is now `PGRT_*`. The old names still work when the new one is not set.
- **SMoSR** `mixed` and `fp16` on CUDA run fused Tensor Core convolutions instead of cuDNN, about 1.5x faster, with no plan tuning or workspace. The `tune_convolutions` and `fuse_silu` options no longer have an effect.
- GateRV3 packages are now schema 2 and store FP32 weights. Schema 1 packages still load in every precision, but re-export the checkpoint for exact `fp32` output.

### Fixed

- Closing a CUDA session no longer crashes the process when nothing else, such as PyTorch, is using CUDA.
- Wheels now include the type stubs (`_native.pyi`), so editors and type checkers see the API.

## [0.0.10] - 2026-12-10

### Changed

- RIIR, replace the host code, exporter, and some other code with Rust code.
  - The python bridge is now implemented in Rust using PyO3.
- Lower the minimum GPU requirement to `sm_75` (Turing/RTX-20 series) for all models

### Removed

- `SessionOptions(dll_path=...)` - use `SessionOptions(dll_dirs=...)` instead.

## [0.0.9] - 2026-11-28

### Added

- **MoSR** native CUDA support (`fp32`, `mixed`, `fp16`) for `mosr`, `mosr-l`, and `mosr-t` (`gps` and `dys` DySample tails), including `MoSRModel` inspection, plan caching (`mosr_*.umplan`), and `fused_gate`, `dw_fp16`, `fold_gps`, and `workspace_mib` kernel options.
- **SMoSR** and **FiGSR** disk plan caching for tuned convolutions (`smosr-conv_*.umplan` alongside `smosr-silu_*.umplan`, and `figsr_*.umplan` when `tune_convolutions=1`).
- Pre-allocation shape memory estimation (ABI 4): `umzi_session_estimate_memory()` / `UmziMemoryInfo` in the C ABI and `InferenceSession.estimate_memory()` in Python, reporting weights, activations, workspace upper bound, staging I/O, and available device VRAM without allocating GPU buffers or tuning plans (using `cufftEstimateMany` for cuFFT models).
- VRAM-budgeted tiling helpers in Python: `whole_page_tile()`, `InferenceSession.estimate_tiled_memory()`, and `InferenceSession.fit_tile_size()`.

### Changed

- Eliminated cold and warm cuDNN tuning bottlenecks across **MoSR**, **GFISRv2**, **MoESR**, **SMoSR**, and **FiGSR** (`native/common/cuda_plan_cache.h`, `native/common/cudnn_conv_plan.h`):
  - Stored serialized cuDNN execution plan JSON in `CudaPlanCache` (`StoreJson=true`) so warm `cache_dir` hits finalize and verify the cached plan directly instead of enumerating/finalizing up to 128 heuristic candidates (`mosr` `2491.5 → 18.4 ms`, `gfisrv2` `2198.1 → 145.8 ms`, `moesr` `1614.8 → 11.8 ms`, `figsr` `2645.8 → 155.2 ms`, `smosr` `1600×2176` `34.5s → 92–107 ms` warm `plans`).
  - Stopped before `CUDNN_HEUR_MODE_FALLBACK` when heuristic A yields valid plans (plus `48→96` top-4 cap in **SMoSR**), cutting cold setup by `2.2×–8.5×` with full warm throughput intact.
- Optimized **MoSR** (`native/kernels/mosr/`): Tensor Core fused gating (`dim=64/hidden=96` and `dim=48/hidden=72`), `16×32` planar depthwise gating with packed `half2` math (`dw_fp16=1`), and shrunken activation scratch—running `1.8×–2.6×` faster than TensorRT-RTX FP16 across `mosr`, `mosr-l`, and `mosr-t` with higher PSNR and `137–296 MiB` lower peak VRAM (`docs/dev/handoff-mosr.md`).
- Consistent pre-allocation free-VRAM checks (`require_device_memory` / `allocate_device_checked`) across all kernel families, `PageTiler` arena allocations, and `ensure_device_scratch()` during cuDNN plan tuning, raising `AllocationError` (`MemoryError`) cleanly instead of spilling into shared system RAM.
- NVML-aware device free-VRAM reporting (`device_vram_info` dynamically loading `nvml.dll` / `libnvidia-ml.so.1` and matching the CUDA device by UUID) so Windows WDDM cross-process VRAM usage is accounted for when available, falling back to `cuMemGetInfo` otherwise.

## [0.0.8] - 2026-11-27

### Added

- Add GPU `tiling="even"` and `tiling="fewest-even"` for equal rectangular tiles under a size cap (ABI 3), plus GFISRv2 `fp32_project_accum`, `fp32_accum`, and `even` vs. `fewest-even` guidance in `docs/quickstart.md`.

### Changed

- Improved **GFISRv2** FP16 throughput and fidelity across 512px (`fixed`, `even`, `fewest-even`) tiling (`native/kernels/gfisrv2/`):
  - Switched `expand_gate_f16`/`expand_gate_f32` to 16×16 tiles (4 blocks/tile, `N=64`, `expand_gate_f16` at 3 blocks/SM) and upgraded `spectral_dw_res_nhwc_f16` to 16×16 `cp.async` tiles.
  - Raised `project_res_norm_f16_acc32`/`project_res_f16_acc32` occupancy (`(128, 3)`), added `__ldg` weight/offset reads in `scale_post_rms_gate_compact`, and requested `CU_SHAREDMEM_CARVEOUT_MAX_SHARED` for the high-smem custom kernels.
  - Kept FP32 Tensor Core accumulation on non-residual FP16 bookend convolutions (`first`, `tail_expand`, `tail_project`, `last`) with `plan_schema` bumped to `5`, improving both latency (`3.734s -> 3.647s` at `512x512`, `3.930s -> 3.820s` at `496x496`) and raw PSNR (`+1.1–1.4 dB` on `samples/mscale`).

## [0.0.7] - 2026-11-26

- GPU tiling defaults to centered overlap. Use `overlap_method="linear"` for full-width blending.

## [0.0.6] - 2026-11-25

### Added

- GPU page tiling (`tiling="fixed"` and `tiling="variable"`) via
  `InferenceSession.run_tiled()`, `umzi_session_run_tiled()`, and
  `umzi_session_run_tiled_variable()`, with overlap feathering, a consolidated
  device arena, ring-buffered strip blending (`blend_tiles` / `finish_strip`),
  and shared immutable session state (`clone_shared()`) across variable-tiling
  edge shapes.
- Expanded GateRV3 tile-size support (including non-128 and dynamic spatial
  shapes) plus a `workspace_mib` kernel option (default `64` MiB).

### Changed

- Reduced VRAM usage and improved kernel throughput across native runners:
  - **GateRV3:** bounded activation arena packing, Level-0 in-place
    `Inception`, fused `Concat+Conv1x1`, and Tensor Core FP32-accumulated
    `Conv3x3+SiLU` / `Conv3x3+Span` kernels.
  - **GFISRv2 & MoESR:** aliased `freq_a`/`freq_b` inside `fft_buf` for reduced
    GFISRv2 precisions, and lean package-backed weight repacking on `fused_conv`
    / `fused_gate` fallback instead of retaining dual weight buffers.
  - **FiGSR:** compacted `Expanded`/`Values` staging with `fuse_expand_gate`.
  - **All kernels:** lazy host/device I/O staging and non-graph direct device
    execution.
- Unsupported precision/option combinations in **FiGSR** and **SMoSR** (e.g.,
  `fp32` with `fuse_silu`, `tune_convolutions`, or `fuse_expand_gate`) now log
  a warning via `kernel_message` and disable the option instead of throwing.

### Fixed

- Resolved native runtime and kernel audit issues covering CUDA context/handle
  lifetimes and per-clone cuDNN/cuBLASLt isolation, GPU tiler stream
  synchronization and single-runner OOM eviction, C ABI / diagnostic thread
  safety, Windows cache path handling, and edge-case shape/buffer bounds.

## [0.0.5] - 2026-11-25

### Added

- Native CUDA support (exporter, `peek_model()`, CUDA Graph and direct
  sessions) for two new 2× upscaling model families:
  - **SMoSR** (`fp32`/`mixed`/`fp16`): 2× direct pixel-shuffle network with
    internal reflection padding, schema 2 FP32 weight storage (preserving
    schema 1 compatibility for `mixed` and `fp16`), and `tune_convolutions`,
    `fp16_accumulation`, and `fuse_silu` (with `smosr-silu_*.umplan` caching)
    options.
  - **FiGSR** (`fp32`/`mixed`/`fp16`): 2× direct pixel-shuffle network using
    dynamic cuFFT 12 for FP32 Fourier transforms, fused tensor-core
    expansion/gate (`fuse_expand_gate`) and row gate (`fuse_row_gate`) kernels,
    plus `tune_convolutions`, `fp32_nchw`, and `fp16_expand_accumulation`
    options.

### Changed

- Shared `native/common/cufft_api.h` dynamic cuFFT 12 loader across GFISRv2 and
  FiGSR, and updated `SessionOptions(dll_dirs=...)` to preload cuFFT 12
  automatically for FiGSR packages as well.
- Extended `native/common/cudnn_conv_plan.h` with NCHW layout, grouped and
  rectangular convolutions, strict FP32 numerical filtering, and fused bias +
  SiLU graph support.

## [0.0.4] - 2026-11-23

### Changed

- Improved GateRV3 attention kernel fidelity scores while keeping the same
  throughput and memory usage.

## [0.0.3] - 2026-11-22

### Added

- Native CUDA support (exporter, `peek_model()`, CUDA Graph session, and
  `.umplan` plan cache) for three new model families:
  - **GateRV2** (`mixed`/`fp16`): fused NHWC kernels, FP32 linear
    attention, shared activation arena, `tune_plans` / `workspace_mib` options.
  - **MoESR** (`mixed`/`fp16`): custom tensor-core fused expand/project and
    tiled depthwise kernels with 0 B retained cuDNN workspace, `fused_gate` /
    `workspace_mib` options.
  - **GFISRv2** (`fp32`/`mixed`/`fp16`): dynamic cuFFT 12 loading (no cuFFT
    dependency for other families), bit-exact FP32 path, fused NHWC
    tensor-core/spectral reduced-precision path with 0 B retained cuDNN
    workspace, `fused_conv` / `workspace_mib` / `unexact_erf` options.
- Linux x64 (`manylinux_2_34_x86_64`) wheel and native SDK CI builds with ELF
  ABI/dependency verification, GPU-less `libcuda.so.1` stub linking in
  `hatch_build.py`, and multi-platform tag publishing.
- Quickstart, export guide, and consolidated final timing/fidelity tables in
  `docs/`.

### Changed

- Consolidated shared CUDA/cuDNN helpers, backend conv plans, and Ampere+ PTX
  tensor-core primitives into `native/common/`.
- Moved the `umzi_native` CLI into standalone `native/runtime/cli.cpp` (linked
  into the CLI binary only) with generic `--option name=value` kernel options.
- Aligned `startup_device_used_bytes`, common plan diagnostics (`timed_plans`,
  `plan_workspace_bytes`, `peak_plan_workspace_bytes`), and `kernel_message()`
  reporting across all four kernel families.

### Removed

- Removed `native/kernels/gaterv3/runner.h`, all 20 legacy `gt_*` DLL exports
  (leaving only the 17 base `umzi_*` ABI exports), the legacy fixed-bundle
  loader, and `legacy_cli`.

### Fixed

- Fixed missing/incomplete `startup_device_used_bytes` reporting in GateRV2,
  MoESR, and GFISRv2, and missing index bounds checking in MoESR's
  `umzi_session_diagnostic()`.
- Fixed GFISRv2 `mixed` TF32 drift on the spectral 1×1 projection by using a
  deterministic FP32 FMA kernel.

## [0.0.2] - 2026-11-22

- Extended the opt-in GateRV3 `fuse_gate_pool` and `fuse_silu` paths to
  eligible 32-channel feature maps at other padded tile sizes, including
  rectangles. Conv/SiLU uses a split fallback when cuDNN cannot fuse the shape.
- Reuse cached GateRV3 convolution and projection algorithms when toggling
  gate/pool or Conv/SiLU fusion.

## [0.0.1] - 2026-11-22

Initial release targeting `0.0.1`.

### Added

- Native CUDA inference for the original GateRV3 Digital Decompression model
  and the IDC fine-tune. The Python API accepts NumPy batches with variable
  batch size and tile dimensions in mixed or FP16 precision.
- `InferenceSession` and `SessionOptions` with CUDA Graph replay, explicit
  CUDA dependency loading, optional `.umplan` disk caching, and diagnostics.
- Version 1 `.ummodel` packages with the `UMZINPKG` magic bytes, per-kernel
  dispatch, and model inspection through `peek_model()` and
  `python -m umzi_native read`.
- Optional `exporter` extra with Resselt for CPU export from SafeTensors and
  PyTorch weight files. Export through `python -m umzi_native export` or
  `umzi_native.exporter.export_model()`.
- Windows x64 wheels with the native DLL, a separate native SDK artifact, and
  tag-triggered publishing to the private Python package index. Source builds
  use Python 3.12 or newer and CUDA 13.

### Fixed

- GateRV3 packages preserve the checkpoint's required padding alignment.
  The original model uses 16 pixels and IDC uses 8.
- The runtime falls back to embedded PTX when it cannot use a compatible cubin.
