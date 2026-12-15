# Rust Idiomatic Cleanup & Clippy Plan

Follow-up refactoring plan for the `crabby` Rust workspace (`crates/`) after parity and benchmark validation across all 7 model families (`gaterv3`, `gaterv2`, `moesr`, `mosr`, `gfisrv2`, `smosr`, `figsr`). All phases below are strictly behavior-preserving. Phase 4 is under Phase 3.

Plan context: [rust-port-plan.md](rust-port-plan.md) | [handoff-rust-port.md](handoff-rust-port.md)

## Status: Done

Phases 1–3 were completed in `7ec74c6` (Phase 1), `bdefd6b` (Phase 2) and
`e5a4dd5` (Phase 3). Phase 4 is done except for the follow-ups it lists.
`cargo clippy --workspace --all-targets` is clean, and the root `Cargo.toml` denies
every clippy lint. The only remaining `#[allow]`s are the three PyO3 keyword methods
in `crates/pemulih-gambar-py/src/lib.rs`.

Deviations from the plan below:

- The shared helpers live in `crates/pemulih-gambar-rt/src/kernels/mod.rs`:
  - `flag_option` and `mib_option` validate kernel options.
  - `ensure_staging` allocates the device staging buffers.
  - `drain_on_failure` is the shared failure path after a failed enqueue.
  - `PlanKeyBuilder` is in `pemulih-gambar-cuda` (`context.rs`).
- Only GateRV2, GFISRv2, MoESR and MoSR use the option helpers. FiGSR, SMoSR and
  GateRV3 keep their own parsers because their error text matches the C++ runners.
  Duplicate-option checks were removed: `kernel_options` is a `BTreeMap`, so a name
  can't repeat.
- No `PinnedBuffer` staging wrapper. Only GateRV3 uses pinned host memory, and each
  kernel's host-to-device and device-to-host copies stay in its own `run_host`.
- `smosr` and `gaterv3` keep their own cache-key code (raw environment hash and a
  custom key), so their `.umplan` keys don't change.
- The tiler's three dispatch branches share one `submit` helper rather than a
  separate `run_group_range` function. Phase 4 later made it a `PageRun` method.
- The `model_info.rs` macro covers the six classes with plain fields
  (`ModelSection`, `MoESRModel`, `GFISRv2Model`, `SMoSRModel`, `FiGSRModel`,
  `MoSRModel`). `GateRV3Model`, `GateRV2Model` and `ModelInfo` hold Python objects
  and keep hand-written methods.

Verification, without `UMZI_SKIP_NVRTC`, on an RTX 3050 Laptop GPU:

- `cargo test --workspace` passes, with `TEMP`/`TMP` set to `target\tmp`.
- Release wheels were built with maturin from the pre-cleanup commit (`1cc939f`) and
  from each phase. These cases were compared:
  - `run`, and `run_tiled` with fixed, variable and even tiling.
  - `estimate_tiled_memory` and `fit_tile_size`.
  - figsr, gfisrv2, gaterv2, gaterv3, moesr and smosr, each in fp32, fp16 and mixed
    precision, with and without CUDA graphs.

  Results:
  - With a shared warm plan cache, all 186 outputs are bitwise identical, and no new
    `.umplan` files were written (the cache keys are unchanged).
  - Cold-cache runs differ only by as much as two cold baseline runs differ from
    each other, because algorithm selection is timing-based.
  - `peek_model` `repr`/`to_dict` and kernel-option error messages are identical.
  - Warm FP16 `run()` time at batch 4, 128×128, is unchanged within run-to-run noise
    for all six models.

---

## Audit Baseline

Snapshot from `cargo clippy -p pemulih-gambar-common -p pemulih-gambar-cuda -p pemulih-gambar-rt -p pemulih-gambar-cli --all-targets`:

1. **`pemulih-gambar-cuda` clippy errors (`deny(clippy::not_unsafe_ptr_arg_deref)`) & warnings:**
   - **41** `not_unsafe_ptr_arg_deref` errors because raw FFI handle aliases (`CUcontext`, `CUmodule`, `CUfunction`, `CUstream`, `CUevent`, `CudnnHandle`, `CublasLtHandle`) are `pub type ... = *mut c_void` and passed into safe functions in `context.rs`, `cublaslt.rs`, `memory.rs`, etc.
   - **15** library warnings + **1** `build.rs` warning (`collapsible_if`, `missing_safety_doc` on `CudnnDescriptor::set_raw`, `neg_cmp_op_on_partial_ord` on `!(first < 2.0 * best)` in `cudnn_graph.rs`).
2. **`pemulih-gambar-common` warnings (6):**
   - `manual_is_multiple_of`, `chunks_exact_to_as_chunks`, and `unnecessary_unwrap` in `crates/pemulih-gambar-common/src/inspect.rs`.
3. **`pemulih-gambar-rt` warnings (29):**
   - `too_many_arguments`, `collapsible_if`, `needless_range_loop`, `manual_div_ceil`, `manual_is_multiple_of`, `map_entry` (`contains_key` followed by `insert`), and `unnecessary_cast`.
4. **39 explicit `#[allow(...)]` suppressions:**
   - **34×** `clippy::too_many_arguments` (`cublaslt.rs`: 4, `cudnn_graph.rs`: 7, `inspect.rs`: 1, `tiling.rs`: 1, `tiler.rs`: 3, `gaterv2.rs`: 3, `gaterv3.rs`: 3, `gfisrv2.rs`: 4, `mosr.rs`: 2, `moesr.rs`: 1, `pemulih-gambar-py/src/lib.rs`: 3; plus un-suppressed warnings in `smosr.rs` and `gfisrv2.rs`).
   - **4×** `dead_code` (`gaterv2.rs`, `gfisrv2.rs`, `mosr.rs`).
   - **1×** `clippy::type_complexity` (`gaterv2::upload_weights` 6-tuple return).
5. **Cross-crate boilerplate (~17,200 lines across the 7 kernel files):**
   - Repeated `run_host`, `enqueue_device` + `drain_failure` error tracking, `compute_plan_key`, `kernel_options` parsing, and variant-cache lookup/insert logic across `gaterv3.rs`, `gfisrv2.rs`, `mosr.rs`, `gaterv2.rs`, `moesr.rs`, `figsr.rs`, and `smosr.rs`.
   - Duplicated `if i == 0 { submit_range(kernel, ...) } else { let runner = tiler.edge_runner(...); submit_range(runner, ...) }` across 3 dispatch loops in `crates/pemulih-gambar-rt/src/tiler.rs`.
   - Repeated PyO3 getter / `to_dict()` definitions across 8 classes in `crates/pemulih-gambar-py/src/model_info.rs`.

---

## Phased Refactor Plan

### Phase 1 — `pemulih-gambar-cuda` Safe Handle Types & Clippy Cleanliness

- **Typed handle newtypes:** Replace bare `*mut c_void` public handle aliases in `crates/pemulih-gambar-cuda/src/sys/` with `#[repr(transparent)] #[derive(Clone, Copy, PartialEq, Eq, Hash)]` newtypes (or pass borrowed RAII guards such as `&CudaStream`, `&PrimaryContext`, `&CudaModule`, `&CudnnHandleGuard`, `&CublasLtHandleGuard`), keeping raw-pointer construction/FFI boundaries explicitly `unsafe` with `# Safety` doc comments.
  - Eliminates all **41** `clippy::not_unsafe_ptr_arg_deref` errors and reduces manual `unsafe impl Send` blocks in downstream kernel modules.
- **Parameter structs in `pemulih-gambar-cuda`:**
  - Group cuBLASLt arguments into `GemmDesc` / `MatmulRun` (`crates/pemulih-gambar-cuda/src/cublaslt.rs`, removing 4 allows).
  - Group cuDNN arguments into `ConvGraphSpec` / `LegacyConvSpec` / `PlanTimingTarget` (`crates/pemulih-gambar-cuda/src/cudnn_graph.rs`, removing 7 allows).
- **Remaining `pemulih-gambar-cuda` lints:** Collapse `if` + `if let` chains (including `build.rs`), add `# Safety` docs on `CudnnDescriptor::set_raw`, and replace `!(first < 2.0 * best)` with explicit NaN-safe ordering.

### Phase 2 — Remove `#[allow(...)]` & Fix Clippy Lints in `pemulih-gambar-common` / `pemulih-gambar-rt`

- **Replace multi-arg internal signatures & complex tuples with structs:**
  - `gaterv2::upload_weights` -> named `UploadedWeights` struct (removes `clippy::type_complexity`).
  - `inspect.rs` (`MosrLayoutSpec`), `tiling.rs` (`PlanTilesInput`), `tiler.rs` (`SubmitRangeArgs` / `TileStep`), and kernel ops (`ConvOp`, `MetaDispatch`, `WorkspaceSpec`) -> removes all internal `too_many_arguments` allows.
  - Keep `#[allow(clippy::too_many_arguments)]` *only* on PyO3 public Python methods in `crates/pemulih-gambar-py/src/lib.rs` (`run_tiled`, `estimate_tiled_memory`, `fit_tile_size`) to preserve keyword compatibility.
- **Prune `dead_code`:** Remove genuinely unused enum variants/fields under the 4 `#[allow(dead_code)]` annotations (`gaterv2.rs`, `gfisrv2.rs`, `mosr.rs`).
- **Idiomatic Rust fixes:**
  - Replace `contains_key` + `insert` with `map.entry(key)` (`mosr.rs`, `moesr.rs`, `gfisrv2.rs`).
  - Replace manual modulo/ceil math with `.is_multiple_of(...)` and `.div_ceil(...)`.
  - Replace fixed-size `chunks_exact(N)` with `as_chunks::<N>()` (`inspect.rs`, `gaterv2.rs`).
  - Replace `is_none()` + `unwrap()` with `if let` (`inspect.rs`).
  - Replace `needless_range_loop` index loops (`smosr.rs`, `gaterv3.rs`, `tiler.rs`) and `collapsible_if` chains (`drain_failure`, `executable` launch checks).

### Phase 3 — Cross-Kernel Deduplication & Workspace Lint Policy

- **Shared kernel utilities (`crates/pemulih-gambar-rt/src/kernels/common.rs` or `kernel.rs`):**
  - `KernelOptions` parser helper for validated `0`/`1` flags and bounded integers (e.g., `workspace_mib`).
  - Shared `HostStaging` wrapper (`PinnedBuffer` + `DeviceBuffer` grow/H2D/D2H) and `enqueue_with_failure_drain(stream, f)` across all 7 kernels.
  - Unified `PlanKeyBuilder` for `.umplan` SHA-256 cache key generation.
- **`tiler.rs` & `model_info.rs` cleanup:**
  - Extract a `run_group_range` helper in `tiler.rs` to deduplicate the 3× `group_idx == 0` vs `tiler.edge_runner(...)` branches.
  - Add a declarative macro in `crates/pemulih-gambar-py/src/model_info.rs` for the repetitive `to_dict()` / `__repr__` boilerplate across the 7 `*Model` pyclasses.
- **Workspace lint enforcement:** Add `[workspace.lints.clippy]` in root `Cargo.toml` once all crates pass `cargo clippy --all-targets -- -D warnings` with zero warnings.

### Phase 4: Keep `unsafe` in `pemulih-gambar-cuda`

Phases 1–3 cleaned up signatures and lints, but the kernels still called the
driver directly. This phase keeps FFI and thread-safety claims in the FFI crate.

**Done:**

- **Thread safety is declared once, at the handle types.**
  - `opaque_handle!` makes every handle `Send`: a handle is an opaque driver-side
    id that any thread can use once its context is current.
  - Only `CUcontext`, `CUmodule` and `CUfunction` are also `Sync`. CUDA requires
    callers to serialize access to streams, events, graphs and library handles,
    so those stay `!Sync`.
  - In `pemulih-gambar-cuda`, a manual `Send` impl stays only on the types that own raw
    descriptor or pinned-host pointers: `PinnedBuffer`, `CudnnDescriptor`,
    `CudnnLegacyConv`, `CublasLtPreferenceGuard` and `CublasLtGemmPlan`. Each has a
    `// SAFETY:` comment, and every other wrapper is now `Send` automatically.
  - A `const` block in `pemulih-gambar-cuda/src/lib.rs` asserts which public wrappers are
    `Send` and `Sync`, so a field change can't silently drop either.
  - The kernels went from 21 `unsafe impl`s to 7, one `Sync` per
    `SharedResources`. Their safety comment states the invariant: only the session
    that created the resources uses the shared cuDNN/cuBLASLt handles, and clones
    open their own (`cudnn_owned`, `clone_cudnn`).
- **The kernels have no `unsafe` blocks** (previously 43). Their raw calls now go
  through `pemulih-gambar-cuda`:
  - New functions: `memcpy_h_to_d_async`, `memcpy_d_to_h_async`,
    `CudaEvent::wait_in`, `module_function`, `cudnn_set_stream`,
    `cudnn_backend_execute` (which takes `&CudnnDescriptor`, so the descriptors
    must be alive), `cudnn_version` and `device_uuid`.
  - Existing wrappers (`DeviceBuffer::upload_async`, `CudaModule::function`,
    `CudnnHandleGuard::set_stream`) now delegate to them.
  - `memset_d8_async` was already in `pemulih-gambar-cuda`; gaterv3 now calls it instead of
    the driver directly.
  - Host copies now pass bounds-checked slices instead of a pointer and a length.
    Callers already validate buffer sizes, so nothing new can fail.
- **No more `self as *mut Self` in CUDA graph capture.** All 8 sites aliased
  `&mut self` through a raw pointer inside the capture closure. The other
  arguments are `Copy` and are evaluated before the closure borrows `self`, so
  the closure can call `self.forward(...)` directly.
- **No more closures that are called once, right where they are defined.** The 14
  such closures became named methods:
  - `round_trip(input, output)` uploads, runs, downloads and synchronizes; the
    error-path synchronize in `run_host` uses `.inspect_err(...)`.
  - `enqueue_after_pending(input, output, stream)` feeds `drain_on_failure`.
  - gaterv3 has `try_bind_silu`.

Verified the same way as Phases 1–3:
- Bitwise-identical outputs (186/186).
- No new `.umplan` files, so the cache keys are unchanged.
- Identical `peek_model` text and option error messages.
- Unchanged warm FP16 speed.

**The tiler**, done as a follow-up:

- `run_tiled` keeps validation and sizing as straight-line code. Everything after
  allocation is a `PageRun` struct: `run` uploads, dispatches and downloads, and
  `run_whole_page`, `run_sequential_strips` and `run_banded_strips` replace the
  three branches of the old 200-line immediately-called closure. Each method keeps
  its branch's logic unchanged.
  - `submit` is now a method rather than a closure.
  - `on_batch` callbacks take the `&PageLaunch` as an argument instead of
    capturing it, so they don't hold a borrow of `PageRun`.
  - `TileGrid::select` and `TileGrid::group_end` replace the `set_group` and
    `group_end` closures.
- The host page is no longer a raw pointer. `PageTiler::take_staging` lends out
  the reusable `PinnedBuffer` by value and `run_tiled` puts it back afterwards
  (float32 output still uses its own buffer). That means:
  - All copies use bounds-checked slices and `memcpy_*_async`, replacing two
    `copy_nonoverlapping` calls and two raw driver calls.
  - On failure the stream is synchronized before the buffer is reused or freed.
- `CudaError::with_operation` relabels those copy errors, so they still read
  "Upload input page" and "Download result page".
- The staging buffer is now taken after the device arena is allocated, so an arena
  allocation failure can't lose it.
- Verified bitwise against the pre-Phase-4 build:
  - The usual 186 outputs.
  - 36 extra uint8 `run_tiled` outputs from smosr, gaterv2 and moesr. These cover
    both ring-strip modes (fixed tiling gives one band, variable tiling several)
    and staging-buffer reuse across two runs. The main harness only uses float32
    output, which always takes the whole-page path.
- The only `unsafe` left in `pemulih-gambar-rt` is the 7 documented
  `Sync for SharedResources` impls.

**Not done:**

- **Kernel split (done):** each kernel is now a folder `kernels/{kind}/`. Each
  split was a pure move: item counts and code lines were checked against the old
  file, and GPU outputs are bitwise identical. No file is over 900 lines.

  | File | Holds |
  |---|---|
  | `mod.rs` | the session, shared resources, `open` and the `KernelSession` impl |
  | `network.rs` | the model description |
  | `weights.rs` | packing |
  | `plan.rs` | plan tuning and caching |
  | `memory.rs` | buffer sizing and staging |
  | `forward.rs` | launches |

  A file is left out where a kernel has little of that concern. Where one
  concern was too big for a single file, it got its own:
  - `forward_fp32.rs` and `forward_nhwc.rs` in gfisrv2, and `forward_fp32.rs` in mosr
  - `layers.rs` in gaterv2
  - `runner.rs` in gaterv3

  Option parsing stays inline in `open` except in gaterv2. Sharing
  family-independent steps through a trait is still open.
- **NumPy bindings (done):** `pemulih-gambar-py` no longer imports `numpy` from Rust.
  Inputs are borrowed through rust-numpy. Array-likes such as torch tensors go
  through NumPy's `PyArray_FromAny`, and `output_dtype` is parsed with
  `PyArrayDescr`. Results and error text match the previous build, including
  for non-contiguous, wrong-dtype, list and tensor inputs.
- **Integer casts (done):**
  - `crate::error::narrow` converts with `TryFrom` and returns
    `"{what} {value} is out of range"`. Outside values are converted once,
    where they enter:
    - request shapes, in each kernel's `checked_shape`
    - architecture metadata
    - kernel options and plan-cache records
    - the tiler, and the Python `i64` arguments
  - Kernel arguments are computed as `i32` from the start, not cast deep
    inside.
  - Plan-cache records read from disk that don't fit their type now count as a
    cache miss. Before, they could wrap and pass validation.
  - GateRV3's `GT_CREATE_*` bitmask is now a `GateFeatures` struct of named
    `bool`s. MoSR's always-zero model `flags` is checked at parse time and
    not stored.
  - Clippy's cast lints dropped from 848 to 279 warnings:

    | Kind | Left | What they are |
    |---|---|---|
    | Wrap | 0 | |
    | Truncation | 7 | 6 are deliberate `f64` to `f32` roundings; 1 is a float-to-int cast whose value is bounded first |
    | Sign loss | 272 | all on values already validated as non-negative; the validation sites say so |

  - GPU outputs are bitwise identical, and plan-cache keys are unchanged.
- **Invariant `unwrap()`s (done):** no bare `unwrap()` is left outside tests and
  `build.rs`. Where possible, the code was restructured:
  - `BinaryReader` reads fixed-size arrays with `split_first_chunk`.
  - The CUDA library loaders use `OnceLock::get_or_init`.
  - The tiler's edge-session loop moves its runner instead of re-reading an
    `Option`, and `Option::insert` fills the tiler slot and edge package.
  - Model inspection binds the validated checkpoint once.
  - Weight readers build `f32` values with `array::from_fn`.
  - Missing GateRV3 kernel names and RGB tensors now return errors.

  Invariants that can't be restructured away are now 22 `expect`s that say
  why the value is present. GateRV3 has one `op_kernel` accessor instead of 25
  `unwrap()`s, plus output-address accessors. Outputs are bitwise identical
  to the previous commit, including MoSR.
---

## Verification Gate (Run After Each Phase)

With CUDA 13 and NVRTC available:

```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
maturin build --release
```

Then compare model outputs and speed with a wheel from the previous commit, as
described under Status.
