# Changelog

## [Unreleased]

### Added

- **`get_session_info()["diagnostics"]["tiler_page_device_used_bytes"]`** reports the device memory in use at the last CUDA `run_tiled()` page's peak.

### Changed

- **FDAT CUDA FP16 and mixed** batches of several tiles are faster and use less VRAM: the channel attention splits its sums by batch size. FDAT-M batch 16 at 128 px uses 28 MiB less and runs 12–18% faster; batch-1 output and speed are unchanged.
- **GFISRv2 CUDA** uses one cuFFT work area for its forward and inverse FFTs: half the cuFFT VRAM on tile sizes that need one (91 to 46 MiB at 512×389). Output is unchanged.
- **DAT2 and FDAT CUDA** `run_tiled(tiling="variable")` shares the model weights with its edge-tile sessions instead of loading the model again: 32 MiB (FDAT-M 2×) to 80 MiB (DAT2 4×) less VRAM.
- **CUDA `run_tiled()`** keeps only two strips of the 8-bit output page in VRAM and pinned memory, downloading finished strips while later tiles run, with or without `overlap`. A 4× upscale to 6932×10400 uses 166 MiB less VRAM and pinned RAM; output and speed are unchanged. `estimate_tiled_memory()` counts the smaller buffer.
- **CUDA `run_tiled()`** writes tiles straight into the model's CUDA graph buffers instead of copying them in and out each batch. Peak VRAM during a page drops by the two tile buffers (3 MiB for 1× batch-16 128 px tiles, about 25 MiB for 4×); output is unchanged.
- **ESRGAN CUDA FP16** output is closer to FP32: the first convolution accumulates in FP32. Page PSNR against FP32 rises by 0.7 dB (4×) and 0.9 dB (2×) at no measurable cost; old plan caches are rebuilt.
- **GateRV2 CUDA FP16** output is closer to FP32: the full-resolution skip-fusion projection accumulates in FP32. Page PSNR against FP32 rises from 73.8 to 74.5 dB for under 1% more batch time; old plan caches are rebuilt.
- **MoSR CUDA FP16** is faster, uses less VRAM and is closer to FP32: `fold_gps` now defaults to `1` in FP16, and the folded tail accumulates in FP32. Page PSNR against FP32 rises from 64.6 to 65.3 dB, tile time drops about 3% and peak VRAM about 40 MiB at 512×512. Set `fold_gps=0` for the previous output; old plan caches are rebuilt.
- **FiGSR CUDA FP16** output is closer to FP32: the RGB head and tail convolutions accumulate in FP32. Page PSNR against FP32 rises from 62.9 to 63.4 dB at no measurable cost; old tuned plan caches are rebuilt.
- **MoESR CUDA FP16** output is closer to FP32: the first and last convolutions accumulate in FP32. Page PSNR against FP32 rises from 60.3 to 64.9 dB (SSIMULACRA2 +1.0) for about 0.3% more time; old plan caches are rebuilt.
- **FDAT CUDA FP16** output is closer to FP32: the first convolution accumulates in FP32. Page PSNR against FP32 rises by 1.6 dB (FDAT-M 2×) and 0.8 dB (FDAT-M 4×) at no measurable cost; old plan caches are rebuilt.
- **DAT2 CUDA FP16** output is closer to FP32: the upsampling and output convolutions accumulate in FP32. Page PSNR against FP32 rises from 62.8 to 69.2 dB for about 2% more time per tile; old plan caches are rebuilt.
- **GateRV3 CUDA FP16** output is closer to FP32: the output scale is applied in FP32 and the RGB input and output convolutions accumulate in FP32. Page PSNR against FP32 rises by 2.3 to 6.7 dB; mixed and FP32 output is unchanged.
- **GateRV3 CUDA** runs its four level-0 48→32 1×1 convolutions with the dedicated strided kernel again (dropped in the Rust port) instead of cuBLASLt. Output is unchanged; FP16 batch-1 tile latency is about 1.5% lower on an RTX 3050.

### Fixed

- **FiGSR CUDA** `tune_convolutions=1` now searches the full tuning workspace limit instead of only plans that fit the untuned workspace. FiGSR-2× mixed 512×512 runs about 1.3% faster for 16.5 MiB more workspace; untuned sessions are unchanged.
- **GateRV2 CUDA** sessions no longer fail every run with `cuLaunchKernel: invalid argument` (broken since 0.2.0).

### Build

- Make each `pemulih-gambar-rt` backend a separate Cargo feature (`cuda`, `vulkan`, `hip`) so that the Python wheel can be built with only the desired backends. The `pemulih-gambar-cli` binary still builds all three backends by default.

## [0.2.1] - 2026-12-18

### Added

- **Python bindings**: Added the `export_model()` function to export checkpoints to `.ummodel` packages directly from Python.

### Build

- Bump `ash` (`262b731dca440eba411f2abd70cbfc3c7edec0d2`) and `zip` (9.10.0)

## [0.2.0] - 2026-12-18

### Added

- **AMD HIP backend** (`backend="hip"`) on Windows and Linux x64 for all 11 model families in `fp32`, `mixed` and `fp16`. Wheels and CLIs embed `gfx11-generic` and `gfx12-generic` WMMA kernels plus a scalar fallback for `gfx10-1-generic` and `gfx10-3-generic`, built with ROCm 10.2. `run_tiled()` tiles pages on the GPU. `load_hip_libraries()`, `hip_devices()` and `hip_device_memory()` load the runtime and list devices; see [setup](docs/setup.md).
  - On an RX 9060 XT with FP16, HIP beats RADV Vulkan on FDAT tile latency and GateRV3 throughput. The latest GateRV3 pass raised batch-16 throughput about 40% (to 11.7 MPx/s, 14.7 MPx/s for IDC) and cut batch-1 latency about 13%. See [HIP versus Vulkan](docs/dev/hip-vs-vulkan.md).
- **ESRGAN, DAT2, SPAN and FDAT on Vulkan** in `fp32`, `mixed` and `fp16`, so every family now runs on CUDA, HIP and Vulkan. Existing `.ummodel` files work as they are.
  - On an RTX 3050 Laptop, whole pages take between 2% less and 22% more time than on CUDA at equal accumulation precision, with more VRAM (most for 4× ESRGAN). Validated on NVIDIA and AMD RADV (Mesa 26.0.8); Intel and MoltenVK are untested for these four families.
  - The fast kernels need cooperative matrices and 36–48 KiB of shared memory; other GPUs use a slower portable path. See [Vulkan requirements](docs/vulkan.md#requirements).
- **`get_providers()`, `available_providers()` and `preload_dll_libraries()`** list compiled backends, probe which are usable, and preload their libraries. `pemulih-gambar-cli backends` prints the same.
- **`pemulih-gambar-cli run`** benchmarks the cross product of repeated `--backend` and `--precision`, with `--kernel-option` (scoped as `cuda:`, `vulkan:` or `hip:`) and GPU page tiling (`--tile-size`, `--batch-size`, `--overlap`, `--tiling`, `--overlap-method`). See [export](docs/export.md).
- New opt-in CUDA kernel options, both off by default because they change rounding:
  - GateRV3 `fp16_conv_accum=1` (`fp16` only): FP16 accumulation in the fused 32-channel 3×3 convolutions. About 10% lower batch-1 tile latency and 4% faster batch-16 pages on an RTX 3050; raw PSNR and SSIMULACRA2 against Torch FP32 are unchanged.
  - FiGSR `fuse_spatial_branch=1` (`mixed`, `fp16`): one tensor-core kernel per 13×13, 1×17 and 17×1 branch, replacing their cuDNN convolutions and `fuse_row_gate`. Pages are 13–16% faster in `mixed` and 3–5% in `fp16` on an RTX 3050, with page quality against Torch FP32 unchanged.

### Changed

- `backend="auto"` tries CUDA, HIP and Vulkan in order, skips disabled backends, and reports earlier failures in `backend_fallback`.
- HIP accepts and ignores `kernel_options`, so a shared configuration works whichever backend `auto` picks.
- Faster CUDA kernels, measured on an RTX 3050 Laptop:
  - GateRV3 and IDC: channel-scale projection spread over more blocks, 3–7% lower batch-1 tile latency, bit-identical output.
  - SMoSR `fp16` (and `mixed` with `fp16_accumulation=1`): approximate `tanh` in the gate, about 4.5% faster pages, unchanged quality against Torch FP32.
  - GFISRv2 `mixed`: padded shared memory in the spectral kernels, about 2.5% faster pages, bit-identical output.
  - DAT2: channel-map sigmoid computed once per tile, up to 2% faster in `fp16`. FDAT's channel-attention update is also vectorized; no change on this GPU.
- `run_tiled()` on Vulkan blends pages faster.
- CUDA runtime libraries are searched in `CUDA_PATH`, `CUDA_HOME` and `CUDA_ROOT` (cuDNN also in `CUDNN_HOME` and `CUDNN_ROOT`) before the system loader paths.
- The embedded CUDA kernels are compressed: the Windows CLI shrinks from 91 MB to 27 MB and installed wheels take less space. Existing CUDA plan caches are rebuilt once.
- Building from source compiles CUDA and HIP kernels on several threads, and `PGRT_KERNEL_CACHE` keeps compiled CUDA kernels between builds.

### Fixed

- Vulkan portable kernels (`cooperative_matrix=0`) no longer corrupt SPAN and ESRGAN output on AMD RADV. On RADV, cooperative-matrix kernels now accumulate in FP32, since its FP16 accumulation gives large errors on gfx12.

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
