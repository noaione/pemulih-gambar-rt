# Changelog

## [Unreleased]

Nothing yet!

## [0.4.0] - 2026-12-26

### Added

- **Apple Metal backend** (`backend="metal"`) on macOS 14+ Apple Silicon with no external runtime libraries (no MoltenVK required).
  - Supports all 11 model families in `fp32`, `mixed`, and `fp16` with GPU page tiling (`run_tiled()`).
  - Opt-in Metal 4 MPP TensorOps (`tensor_ops=1`) for M5+ (`apple_family >= 10`) on macOS 26+.
  - Added `metal_devices()` and `metal_device_memory()`; see [Metal backend](docs/metal.md).
- **`vulkan_device_memory()`** queries free/total VRAM for a Vulkan device, matching `hip_device_memory()` and `metal_device_memory()`.
- **CUDA `fp32` precision for GateRV2 and MoESR** (strict IEEE FP32, no TF32). Every model family now supports `fp32`, `mixed`, and `fp16` on CUDA, HIP, Metal, and Vulkan.
  - **MoESR** defaults to fused Winograd `F(2×2, 3×3)` FP32 kernels (`fused_gate=1`, ~44% lower single-session batch-2 VRAM than cuDNN); pass `fused_gate=0` for cuDNN Winograd.
  - **GateRV2** uses specialized 32-channel local-gate and vectorized aligned-inception FP32 kernels.

### Changed

- **MoESR packages are now schema 2** and store dense convolution weights in FP32 (converted to FP16 at load for `fp16`/`mixed`, no duplicate weights). Schema 1 packages still load in every precision; re-export the checkpoint for exact `fp32` output on CUDA, HIP, Metal, and Vulkan.
- `backend="auto"` now tries `cuda`, `hip`, `metal`, then `vulkan` (so macOS builds with both backends prefer native Metal over MoltenVK).

### Build

- Added `scripts/compile_metal_shaders.py` (`--check` supported) and committed prebuilt Metal libraries under `crates/pemulih-gambar-metal/metallib/` (`shaders.metallib`, `mpp.metallib`, `shaders.rs`), removing `pemulih-gambar-metal/build.rs`.
- `pemulih-gambar-cuda` and `pemulih-gambar-hip` automatically build stubs on macOS (`KERNELS_STUBBED = true`) without needing `PGRT_SKIP_NVRTC` or `PGRT_SKIP_HIP`.
- macOS arm64 CI in `.github/workflows/build.yml` now runs on `macos-26` with `MACOSX_DEPLOYMENT_TARGET=14.0` and builds both `metal` and `vulkan` backends (`cp312-abi3-macosx_14_0_arm64.whl`).
- Bump `thiserror` (`2.0.24`).

## [0.3.0] - 2026-12-23

### Added

- `get_session_info()["diagnostics"]["tiler_page_device_used_bytes"]` reports peak device memory in use during the last CUDA `run_tiled()` call.

### Changed

- **Lower CUDA `run_tiled()` VRAM usage** with unchanged output:
  - Writes tiles directly into each session's CUDA graph buffers instead of copying through separate tile buffers (-3 MiB at 1× batch-16 128 px; ~25 MiB at 4×).
  - Keeps only two strips of 8-bit output pages in VRAM and pinned memory (with or without `overlap`), downloading finished strips while later tiles render (-166 MiB VRAM and pinned RAM on a 6932×10400 4× page). `estimate_tiled_memory()` reflects the smaller ring.
  - DAT2 and FDAT `tiling="variable"` edge sessions now share model weights instead of reloading them (-32 MiB on FDAT-M 2×, -80 MiB on DAT2 4×).
  - `tiling="variable"` edge sessions share the main session's activation memory (-54 to -204 MiB with 256 px tiles, depending on the model).
- **Higher CUDA FP16 accuracy** (accumulating sensitive bookend/projection layers in FP32; existing plan caches for these families are rebuilt once):
  - **GateRV3**: FP32 output gamma and RGB input/output convolutions (+2.3 to +6.7 dB raw PSNR).
  - **DAT2**: FP32 upsampling and output convolutions (+6.4 dB, ~2% slower).
  - **MoESR**: FP32 first and last convolutions (+4.7 dB, +1.0 SSIMULACRA2, ~0.3% slower).
  - **FDAT**: FP32 first convolution (+1.6 dB on FDAT-M 2×, +0.8 dB on 4×).
  - **ESRGAN**: FP32 first convolution (+0.7 dB at 4×, +0.9 dB at 2×).
  - **GateRV2**: FP32 full-resolution skip-fusion projection (+0.6 dB).
  - **FiGSR**: FP32 RGB head and tail convolutions (+0.6 dB).
  - **MoSR**: `fold_gps` now defaults to `1` in `fp16` with FP32 tail accumulation (+0.7 dB over unfolded, ~3% faster, ~40 MiB less VRAM at 512×512). Pass `fold_gps=0` for the previous behavior.
- **Faster and leaner CUDA kernels**:
  - **FDAT** (`fp16`, `mixed`): scales channel-attention Gram splits by batch size (-28 MiB VRAM at batch 16; 12–18% faster on 2× and ~4% on 4×; batch 1 unchanged).
  - **GFISRv2**: shares one cuFFT work area between forward and inverse FFTs (halves cuFFT workspace on non-smooth sizes, e.g. 91 → 46 MiB at 512×389).
  - **MoSR** (`fp16`): the projection kernel fits two blocks per SM instead of one (~6% lower batch-1 tile latency at 512 px; output within FP16 rounding, same PSNR).
  - **MoSR-L** (`fp16`, `mixed`): faster 17×17 depthwise kernel (~10% faster in `fp16`, ~9% in `mixed` at 512 px; same output quality).
  - **MoSR-T** and other DySample MoSR models (`fp16`, `mixed`): faster DySample (8% faster in `fp16`, 5% in `mixed` at 512 px; same output quality).
  - **GFISRv2** (`mixed`): loads the spectral projection inputs with 16-byte reads and fits three projection blocks per SM instead of two (~4% faster in total, output unchanged).
  - **FiGSR** (`fp16`, `mixed`): every block now runs on fused kernels instead of cuDNN (40% faster in `fp16`, 44% in `mixed`, 24-26 MiB less VRAM at 256×256; PSNR within 0.1 dB). `fuse_expand_gate` and `fuse_spatial_branch` now default to `1`; pass `0` for those two cuDNN paths.
  - **DAT2** (`fp16`, `mixed`): vectorizes the branch interaction and projection output (6% faster in `fp16`, 4% in `mixed`; same PSNR).
  - **FDAT-M** (`fp16`, `mixed`): fits three kernel blocks per SM (8–10% faster in `fp16`, 4–6% in `mixed`; same output quality).
  - **GateRV2** (`fp16`, `mixed`): faster Mish, and one latent projection folded into the next at load (about 2% faster batches, 3–4% lower tile latency, 12 MiB less VRAM; same PSNR). The fast 32-channel kernels now run at every tile size, not only 128 px (10% faster at 192 and 256 px, output unchanged).
  - **GateRV3** (`fp16`, `mixed`): rewritten spatial gate and inception kernels (10% faster batches, 8% lower tile latency at 128 px; same PSNR), and the strided 48→32 1×1 kernel dropped in the Rust port is back (~1.5% lower `fp16` tile latency).
    - `fp16_conv_accum` is now on by default (5% faster batches, 4% lower tile latency; at most 0.011 dB lower raw PSNR on test pages). Set it to `0` for the previous output.
    - `fuse_gate_pool` and `fuse_silu` no longer have an effect, since built-in kernels already do both. The `fused_silu_count` diagnostic is removed.
  - **ESRGAN** (`fp16`): coalesced residual reads and writes in the 64-channel trunk convolution (0.5–1% faster pages, output unchanged).
  - **SMoSR** (`fp16`, `mixed`): the input kernel runs about 7x faster, and the gate reads and writes 16 bytes at a time (13% faster pages in `fp16`, 8% in `mixed` at 256 px; same PSNR).
  - **SPAN** (`fp16`): the convolutions read and write 16 bytes at a time (6% faster pages at 256 px, output unchanged).
  - **MoESR** (`fp16`, `mixed`): coalesced projection reads and writes and a faster depthwise branch (about 1% faster pages at 256 px, 3% lower `fp16` tile latency at 128 px; same PSNR).

### Fixed

- **GateRV2 CUDA** sessions no longer fail with `cuLaunchKernel: invalid argument` (broken since 0.2.0).
- **FiGSR CUDA** `tune_convolutions=1` now searches up to the full workspace cap instead of being limited to the untuned heuristic workspace (~1.3% faster on 512×512 `mixed` with the fusions off, for +16.5 MiB workspace).

### Build

- `PGRT_KERNEL_CACHE` now also keeps compiled HIP kernels between builds.
- Split `pemulih-gambar-rt` backends into separate Cargo features (`cuda`, `vulkan`, `hip`) so Python wheels can include only the desired backends; `pemulih-gambar-cli` still enables all three by default.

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
