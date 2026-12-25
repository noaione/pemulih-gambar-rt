# Native Metal inference backend — implementation handoff

Status: proposed; implementation and device validation pending.  
Development hardware: Apple M4 Mac mini (16 GB unified memory).  
Target: Rust-hosted image restoration, denoising and upscaling inference runtime with existing CUDA, Vulkan and HIP backends.

## 1. Objective

Add native Metal as a fourth backend for Apple Silicon, avoiding the dependency on MoltenVK for optimized matrix operations. Preserve the existing model format, operator semantics, public API and backend abstraction.

- Use Rust for host-side code and Metal Shading Language (MSL) for GPU kernels.
- Support M1–M4 through native SIMD-group matrices, subject to OS and dtype availability.
- Investigate Metal Performance Primitives (MPP) TensorOps on the development M4; prepare an accelerated M5 path without requiring M5 hardware initially.
- Target performance competitive with PyTorch MPS and MLX, measured on identical inputs, precision and model semantics.
- Keep CUDA, HIP and Vulkan behavior unchanged.

Non-goals: replacing the runtime with Core ML, MPSGraph or MLX; adding an ANE backend; redesigning the model format; promising an M5 speedup before physical-device validation.

The repository has not been inspected for this handoff. Identify its actual backend interfaces, kernel build system, supported operators and precision policy first; use existing conventions rather than introducing parallel abstractions.

## 2. Technology selection

| Responsibility | Preferred API |
| --- | --- |
| Rust bindings | `objc2`, `objc2-metal`, `objc2-foundation` |
| Command submission | `MTLCommandQueue`, `MTLCommandBuffer`, `MTLComputeCommandEncoder` |
| Buffers and reuse | `MTLBuffer`, optionally `MTLHeap` |
| Legacy matrix kernels | MSL SIMD-group matrix functions |
| Modern tensor kernels | MSL 4+ `mpp::tensor_ops`, `cooperative_tensor` |
| Optional library primitives / baseline | `objc2-metal-performance-shaders` (MPS) |
| Shader artifact | Metal IR library (`.metallib`) |
| Profiling | Xcode Metal debugger, Instruments / Metal System Trace, command-buffer GPU timestamps |

Prefer objc2 bindings over the older metal-rs crate for new code. Pin a compatible crate revision and enable only required features; confirm coverage for any newer Metal API before relying on it. No Swift or Objective-C++ bridge is expected for the initial path.

Start with the established command-buffer API. Metal 4 host submission APIs are a separate decision: advanced MSL kernels should not automatically require a migration of all command submission.

## 3. GPU architecture and capability selection

| GPU | Apple GPU family | Matrix execution strategy |
| --- | --- | --- |
| M1 | Apple7 | SIMD-group matrix baseline |
| M2 | Apple8 | SIMD-group matrix baseline |
| M3 / M4 | Apple9 | SIMD-group matrix baseline; probe TensorOps |
| M5 | Apple10 | SIMD-group fallback; MPP TensorOps can use GPU neural accelerators |

SIMD-group matrices expose 8×8 fragments and cooperative multiply-accumulate. MSL supports half and float fragments, with bfloat added in MSL 3.1; verify the actual combinations of types and accumulation semantics on targeted SDKs and devices.

Metal 4 support **does not imply** dedicated tensor accelerator hardware. M5-class GPU neural accelerators (also called NAX in MLX) are part of the GPU, not the separate Apple Neural Engine.

MPP exposes shader-level tensor operations including matrix multiplication, convolution and reduction. This permits custom operations before and after an MPP operation, including register-resident intermediate results through cooperative tensors.

There is independent evidence of TensorOps running on M4 Pro and M4 Max. Research on M4 Max found the tested matmul2d operation uses the existing GPU shader/SIMD-group execution path, not a dedicated matrix unit. This is encouraging but not validation of the base M4, every MPP operation, every datatype, or every OS release. [4–6]

### Runtime selection

- Inspect `MTLDevice.supportsFamily`, actual OS/toolchain support and required language version.
- Record GPU name and supported families. Use capability checks, not matching strings such as "M5".
- Keep legacy and TensorOps libraries separate so unavailable MSL features cannot prevent the base backend from loading.
- Probe library loading, pipeline creation and a small numerical test for each required TensorOps feature/dtype combination. Cache results per device and library version.
- Select the accelerated TensorOps variant on eligible hardware only after its correctness checks pass and it is approved for the release.
- For M1–M4, retain SIMD-group matrices as the default unless the TensorOps equivalent is validated and benchmarked to be preferable.
- If a variant is unavailable, fall back to a supported Metal kernel with equivalent semantics. Do not silently introduce reduced precision, CPU computation or unsupported tensor layouts.

Illustrative selection (not a proposed public Rust API):

```text
if requested variant is supported and validated:
    use requested variant
else if Apple10+ and accelerated TensorOps variant is validated:
    use accelerated TensorOps
else:
    use SIMD-group kernel (or ordinary MSL fallback as appropriate)
```

Provide a diagnostic/test override for automatic, SIMD-group and TensorOps execution using the repository's existing configuration mechanism. Explicitly forced unsupported variants should return a useful error, not silently fall back. Distinguish TensorOps API support from actual accelerator execution in diagnostics.

## 4. Host backend implementation

Reuse the existing backend contract. Implement the following mappings as needed:

| Backend responsibility | Metal implementation |
| --- | --- |
| Device discovery | `MTLCreateSystemDefaultDevice` / enumerate devices if supported by runtime |
| Allocation / ownership | Retained Metal buffers and bounded allocation reuse |
| Host–device transfer | Shared buffer access; blit for private buffers |
| Kernel dispatch | Compute pipeline state, buffer binding, dispatch and command submission |
| Completion and errors | Command-buffer status/error and completion synchronization |
| Kernel cache | Pipeline cache keyed by device, entry point and specialization parameters |
| Memory statistics | Runtime allocation counters plus Metal-reported allocation/working-set size |

On Apple Silicon, CPU and GPU share physical memory. Prefer shared storage for readable/writable staging buffers and benchmark private storage for GPU-only intermediates. Do not assume private storage is always faster or zero-copy means synchronization-free.

Ensure buffers and command resources remain alive until GPU completion. Reuse buffers only after all dependent work completes. Batch dependent dispatches into command buffers; avoid a blocking wait per operator. Begin with tracked hazards and correct synchronization; optimize fences/barriers only after profiling. Check alignment, offsets, strides, integer overflow and allocation limits before dispatching.

Use autorelease pools where appropriate for long-running Rust server threads; validate the Objective-C ownership, thread-safety and unsafe FFI boundaries.

For memory estimation:
- `currentAllocatedSize`: Metal-reported resource allocation, not necessarily the model's live tensor bytes.
- `recommendedMaxWorkingSetSize`: performance-oriented memory budget, not free VRAM or a hard limit.
- `hasUnifiedMemory`: whether CPU and GPU share memory.
- Track logical live/peak model allocations separately from pooled/reserved storage. Capture before/after model loading and peak inference usage consistently with other backends.

## 5. Kernel implementation

Inventory operators and exact tensor formats from existing model architectures. Prioritize operators by actual profiling data rather than implementing a general ML framework.

### Phase A: reference kernels

Implement allocation/copy, elementwise arithmetic and activations, tensor packing/layout operations, and a basic FP32 or FP16 convolution/matmul path sufficient for a representative model. Use these to validate host dispatch and tensor indexing.

### Phase B: SIMD-group optimized kernels

- Implement tiled GEMM using `simdgroup_load`, `simdgroup_multiply_accumulate` and `simdgroup_store`.
- Implement convolution with implicit GEMM or a direct specialized variant; avoid materializing im2col for large restoration images where possible.
- Support actual model shapes, including odd dimensions, incomplete tiles, padding, stride, dilation and groups where required.
- Benchmark existing tensor layout against alternatives (e.g. NCHW/NHWC). Account for conversions in whole-model timings.
- Optimize pixel shuffle/unshuffle, residual operations and commonly used activations where present in the model inventory.
- Prefer FP16 inputs/weights with FP32 accumulation for convolution/GEMM if consistent with the runtime's precision contract. Add BF16 only when required and validated.
- Fuse bias, activation, residual addition and other epilogues only when preserving operator ordering, output dtype and numerical semantics.

### Phase C: Metal 4 TensorOps kernels

Start with a separate minimal GEMM shader and Apple’s inline ML sample/MPP programming guide [2–3]. Use `matmul2d_descriptor` with `matmul2d` and a suitable execution scope; produce intermediate results in a cooperative tensor when fusion benefits from it.

- Verify SDK and OS gates, tensor descriptors, strides, slice bounds and allowed types for the particular operation.
- All threads in the declared execution scope must participate. Handle partial output tiles without divergent participation.
- Treat cooperative tensor fragment layout as opaque; use documented accessors rather than depending on reverse-engineered lane mappings.
- Evaluate static tile extents, threadgroup size, K accumulation, operand staging and fusion; do not blindly transfer CUDA shared-memory staging or warp tile sizes.
- Reuse the same source across GPU families where the SDK permits it, but allow separate specializations. Keep SIMD-group fallback.
- Evaluate MPP convolution only after GEMM is validated. Compare against implicit GEMM rather than assuming it is faster.
- Do not enable approximate FP32/TF32 or other reduced precision implicitly; numerical behavior may differ between GPU generations.

## 6. Build and distribution

Use Xcode with a compatible macOS SDK and Metal toolchain. Full Xcode may be necessary even if Rust is built via CLI.

```sh
xcodebuild -downloadComponent metalToolchain
xcodebuild -version
xcrun --sdk macosx --show-sdk-version
xcrun --sdk macosx metal --version
```

Example baseline build (adjust language/deployment version to the verified support floor):

```sh
xcrun --sdk macosx metal -std=metal3.1 \
    -mmacosx-version-min=14.0 -c kernels.metal -o kernels.air
xcrun --sdk macosx metal kernels.air -o kernels.metallib
```

Build the MPP library separately with the verified MSL 4.x language/deployment target. Do not assume all TensorOps compile for macOS 26.0: some features require later SDK/OS versions and MSL 4.1 is a separate compatibility target. Check the actual headers and run the probes on the target device. Record the working compiler version, OS and exact flags.

Integrate with the repository's build system; a Rust build script can compile shader libraries on macOS or consume prebuilt artifacts. Embed libraries (e.g. `include_bytes!`) or package them beside the binary, according to existing conventions. Use target-specific Cargo dependencies so Linux/Windows builds require neither Xcode nor Metal.

Metal IR is ordinarily GPU-independent; pipeline creation compiles it to device machine code. Optional offline GPU-specific binary archives can be generated with `metal-tt`, given an appropriate pipeline configuration JSON, and inspected with `metal-lipo -archs`. See [7]. These are optional startup optimizations, not required for M5 compatibility.

Prefer an ahead-of-time shader artifact for releases; optionally provide source compilation for development. Test both if shipping both. Users of prebuilt artifacts should not need the Xcode shader compiler.

## 7. Development on M4 / validation on M5

Development on the current M4:
1. Build and run ordinary MSL and SIMD-group kernels.
2. Probe MPP independently with small FP16 GEMM, non-square sizes and irregular edges.
3. Compare GPU output against a reference; repeat with each precision and tensor layout needed.
4. Implement reusable TensorOps kernels and host dispatch independent of accelerator availability.
5. Compile Metal IR for the target SDK; optionally offline-compile GPU-specific archives for supported M5 targets.
6. Record code paths not executed or features not supported locally.

After obtaining physical M5 access:
1. Confirm eligible GPU family, correct library loading and selection of the targeted path.
2. Run the entire numerical and integration test suite against SIMD-group and TensorOps paths.
3. Verify accelerator use with profiling where counters permit; an Apple10 family check or successful pipeline creation alone does not prove acceleration.
4. Tune tile shapes, execution scope, occupancy, split-K, memory bandwidth and fusion for actual model shapes.
5. Compare reproducible performance against the M5 SIMD-group baseline and MLX/MPS, and enable the accelerated variant only after correctness and stability gates pass.

There is no assumed M5 GPU simulator. Xcode Simulator uses the host GPU. Offline compilation establishes build compatibility, not correctness or performance. Physical M5 validation may use a borrowed or rented bare-metal Mac or a contributor-run test suite.

## 8. Validation and performance criteria

Use deterministic inputs, pinned model weights and explicit precision settings. CPU/high-precision results and existing CUDA outputs are reference points; cross-backend bitwise equality is not a general requirement.

### Correctness

- Test operator shapes from real models plus minimal, odd, non-tile-aligned and non-contiguous cases (where supported).
- Compare max absolute error, relative error with a defined near-zero floor, and RMSE; assert finite outputs for finite test inputs.
- Agree on tolerances per operator/dtype from the existing runtime's precision policy; do not weaken tolerances merely to pass a new backend.
- Compare full-model outputs before image conversion/clamping and after conversion; inspect image quality and tile boundaries (if using tiled inference).
- Test repeated inference, allocation reuse, concurrent requests as supported by existing API, failure propagation and cleanup.
- Test unsupported-feature fallback and forced-path errors, including legacy OS/library loading and builds on non-macOS targets.

### Benchmark

Use identical inputs, weights, output dimensions, tiling, dtype and timing scope across native Metal, existing Vulkan/MoltenVK where available, PyTorch MPS and MLX. Core ML GPU-only is an optional additional baseline if the same model can be exported without semantic changes.

Report device model, macOS, compiler, framework version, precision, selected path and input shape. Separate cold initialization, warm GPU inference, and end-to-end execution (including data movement/layout changes); synchronize before timing is stopped.

Report latency, throughput (MPx/s, specifying input or output pixel denominator), median and p95 over repeated warm runs, and peak memory with measurement method. Do not compare M4 and M5 raw performance as proof of a kernel improvement; compare variants on the same GPU.

## 9. Implementation checklist

- [ ] Inspect repository interfaces; derive supported operators and precision contracts.
- [ ] Add macOS-only Metal dependencies and device/allocator/dispatch plumbing.
- [ ] Establish shader library build, cache and capability reporting.
- [ ] Verify baseline kernels and an end-to-end model on M4.
- [ ] Implement and tune SIMD-group GEMM/convolution and required fused operations.
- [ ] Add isolated MPP probe and TensorOps GEMM path.
- [ ] Validate supported MPP features on base M4; record unsupported ones.
- [ ] Add dispatch controls and reliable fallback.
- [ ] Benchmark representative model shapes against MPS/MLX and Vulkan.
- [ ] Obtain M5 results before marking neural-accelerator path production-ready.
- [ ] Document requirements, unsupported features, benchmarks and license notices.

## 10. References

Primary documentation:

1. [Metal Shading Language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) and [Metal feature set tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf).
2. [Apple: Running inline ML operations in a shader with Metal 4](https://developer.apple.com/documentation/metal/running-inline-ml-operations-in-a-shader-with-metal-4).
3. [Apple: Metal Performance Primitives Programming Guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf).
4. [Rigel: Reverse-Engineering the Metal 4.1 Tensor Compute Path on Apple M4 Max](https://arxiv.org/abs/2606.12765) — independent research, not an Apple compatibility guarantee.
5. [M4 Pro TensorOps observations](https://github.com/antirez/h3.c/issues/17) — community device report.
6. [Tract M5 Neural Accelerator validation discussion](https://github.com/sonos/tract/issues/2548) — example of separating implementation from hardware testing.
7. [Metal libraries](https://developer.apple.com/documentation/metal/metal-libraries), [precompiling shaders](https://developer.apple.com/documentation/metal/building-a-shader-library-by-precompiling-source-files), [offline binary archives](https://developer.apple.com/documentation/metal/compiling-binary-archives-from-a-custom-configuration-script).
8. [objc2-metal Rust API](https://docs.rs/objc2-metal/latest/objc2_metal/) and [metal-rs transition recommendation](https://github.com/gfx-rs/metal-rs/issues/339).
9. [Metal memory working-set API](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize) and [device allocation API](https://developer.apple.com/documentation/metal/mtldevice/currentallocatedsize).
10. [Xcode Metal toolchain installation](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components).

Implementation references (study or selectively adapt; no full framework dependency required):

- [MLX Steel Metal kernels](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal/kernels/steel) and [MLX license](https://github.com/ml-explore/mlx/blob/main/LICENSE) (MIT).
- [Candle Metal integration](https://github.com/huggingface/candle).
- [Tract Metal backend](https://github.com/sonos/tract).
- [MLX precision discussion](https://github.com/ml-explore/mlx/issues/3235) and [example of JIT vs AOT NAX correctness issues](https://github.com/ml-explore/mlx/issues/3797).

Check the license of each adapted source file and its dependencies; preserve copyright notices and compatibility with the repository license. Pin external reference revisions when adapting code.
