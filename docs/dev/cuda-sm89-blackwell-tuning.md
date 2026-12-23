# CUDA tuning for Ada, Turing and Blackwell

Research and measured kernel changes on an RTX 4090 (`sm_89`, 128 SMs, 2.565 GHz,
100 KB shared memory per SM, 72 MiB L2) with CUDA 13.3 and NVRTC 13.3.
Full-model and isolated kernel timings were measured on that GPU. cuDNN 9
was installed during the session, so end-to-end A/B runs also covered GFISRv2,
DAT2, FDAT and GateRV3 plus SPAN and SMoSR. The Linux host still has no PyTorch
or the Windows SSIMULACRA2 executable, so the full-page Torch-FP32 PSNR,
SSIMULACRA2 and VRAM checks required by `docs/dev/adding-new-kernels.md` remain
to be run on a configured reference host. Isolated kernel outputs and
end-to-end outputs were compared directly against the pre-change binaries on
deterministic inputs.

## Hardware and compiler findings

- **Ada (`sm_89`)**: FP16 inputs with FP32 accumulation peak at 165.2 TFLOPS
  (dense), and FP16 accumulation doubles that to 330.3 TFLOPS. FP8 tensor cores
  exist (`mma.sync.m16n8k32` and PTX 8.7 `m16n8k16`) and give another 2x over
  FP16 at the same accumulator type, but 3-bit mantissa quantization is far below
  the fidelity targets of the restoration models. Ada has no TMA
  (`cp.async.bulk`), `stmatrix`, thread-block clusters, `wgmma` or `tcgen05`,
  and there is no `sm_89a` target. `cp.async`, `ldmatrix`, `mma.m16n8k16`,
  `tanh.approx.f32` (11-bit relative accuracy) and `ex2.approx` are available
  from `sm_80+` (`tanh.approx`, WMMA and the `m16n8k8` fallback from `sm_75+`).
- **Blackwell consumer (`sm_120`)**: the published per-SM-per-clock dense FP16
  and FP8 tensor rates match Ada (209.5/419 TFLOPS FP16 on RTX 5090 vs 165.2/330.3
  on RTX 4090, with 170 vs 128 SMs). Baseline `sm_120` adds TMA, `stmatrix` and
  clusters, but `fma.f32x2` lowers to two scalar FFMAs, `tcgen05` is only on
  `sm_100a/f`, and FP6/FP4 `mma.kind` needs `sm_120a/f` and is too coarse for
  this workload. The existing `sm_120` cubin target is the right default; do not
  use `sm_120a` for a general release if 12.1 compatibility matters.
- **Build targets**: the defaults already include `sm_75`, `sm_86`, `sm_89`,
  `sm_120` cubins and `compute_75`/`compute_80` PTX. Hopper and datacenter
  Blackwell (`sm_100`) JIT the `compute_80` PTX today; adding `sm_90`/`sm_100`
  cubins is optional and adds build size/time, not a requirement for 4090/5090.
- **Fast math**: only GateRV3 enables `--use_fast_math`; its kernels already use
  explicit `__expf`/`__fdividef`. The other families keep IEEE math for FP32
  modes and use explicit intrinsics in selected hot paths (`fast_mish` in
  MoESR/MoSR, `fast_silu` in GFISRv2, half/tanh GELU in DAT2/FDAT, `tanh_fast`
  in SPAN). Enabling `--use_fast_math` globally would change FP32 reference
  modes and is not safe; targeted intrinsics per precision are preferred.
- **Shared-memory carveout**: the driver already selected the required carveout
  on `sm_89` in a synthetic 47.6 KB dynamic-shared kernel test (same occupancy
  and timing with and without `PREFERRED_SHARED_MEMORY_CARVEOUT=100`). Keep the
  existing per-family carveout calls for older drivers, but do not expect a
  4090 gain from adding more hints.

## Landed changes

### SMoSR FP16 fast activations

`crates/pemulih-gambar-cuda/cuda/kernels/smosr/kernels.cu`

- Defined `CONV48_FAST_SILU` (so the shared `conv48` epilogue uses
  `tanh.approx` SiLU for FP16 accumulation, matching SPAN).
- Used `tanh_fast` for the `conv_gate_impl` gate only when `HalfAcc` is true.
  The FP32-accumulate (`mixed`) and FP32 sessions keep exact `tanhf`/SiLU.

Measured on the RTX 4090 with the standalone `conv48` fixture (tile 8x16,
128 threads): `conv_gate_f16` at 16x256x256 fell from 0.508 ms to 0.320 ms
(-37%), and `conv_silu_f16` at 16x256x256 fell from 0.232 ms to 0.223 ms (-4%);
the gate becomes bandwidth-bound (about 1.03 TB/s of HBM traffic at 16x256x256).

End-to-end through a Rust session harness on `2x_enhancr_da_smosr_v1.safetensors`:

| Shape | Precision | Before median | After median |
| --- | --- | ---: | ---: |
| 1x256x256 | fp16 | 1.136 ms | 0.974 ms (-14.3%) |
| 1x256x256 | fp16 (repeat) | 1.318 ms | 1.102 ms (-16.4%) |
| 16x128x128 | fp16 | 3.614 ms | 3.523 ms (-2.5%) |
| 1x256x256 | mixed | 1.555 ms | 1.550 ms (bit-identical output) |

The FP16 output difference against the old kernel was 59.01 dB raw PSNR
(max absolute 0.00879) on a 1x256x256 random input. Against the `mixed` output
used as the high-fidelity proxy, PSNR was 59.06 dB before and 59.07 dB after
(max absolute 0.01024 before, 0.00915 after), so the approximate activation
is within the existing FP16 rounding/noise floor. This matches SPAN's existing
FP16 `tanh.approx` tradeoff (handoff-span measured about -0.06 dB on pages).
`tanh.approx.f32` requires `sm_75+`, so the `sm_75`, `sm_86`, `sm_89` and
`sm_120` targets all compile and get a faster or equal epilogue; exact paths
are unchanged.

### GFISRv2 FP32 spectral shared-memory padding

`crates/pemulih-gambar-cuda/cuda/kernels/gfisrv2/kernels.cu`

Padded the transposed FP32 spectral projection buffers (`w[60][64]`,
`a[60][64]`) and the 10x10 FP32 spectral depthwise tile (`tile_in[10*10*64]`)
from 64 to 68 floats. The 68-float row keeps 16-byte alignment for `float4`
loads while changing the transposed-write bank stride from 0 mod 32 banks
(32-way conflict) to 4 mod 32 (4-way).

The padding is gated to `__CUDA_ARCH__ >= 800`: Turing (`sm_75`, 64 KB
shared/SM) compiles the exact original layout, while `sm_86`/`sm_89`/`sm_120`
(100 KB shared/SM) keep 3 blocks/SM (verified on the 4090 with
`cudaOccupancyMaxActiveBlocksPerMultiprocessor`: 3 blocks for both kernels;
ptxas reports 30,720 -> 32,640 B and 28,160 -> 29,760 B static shared on sm_89,
and the original 30,720/28,160 B on sm_75).

Isolated kernel timings on the RTX 4090 (identical outputs bitwise):

| Kernel / shape | Before | After | Change |
| --- | ---: | ---: | ---: |
| `spectral_proj_gelu_unpack_f32` 1x, bins 1024 | 0.0082 ms | 0.0076 ms | -7.3% |
| `spectral_proj_gelu_unpack_f32` 1x, bins 4096 | 0.0084 ms | 0.0079 ms | -6.0% |
| `spectral_proj_gelu_unpack_f32` 2x, bins 4096 | 0.0090 ms | 0.0086 ms | -4.4% |
| `spectral_proj_gelu_unpack_f32` 2x, bins 16384 | 0.0299 ms | 0.0227 ms | -24.1% |
| `spectral_dw_res_nhwc_f32` 1x128x128 | 0.0108 ms | 0.0098 ms | -9.3% |
| `spectral_dw_res_nhwc_f32` 1x256x256 | 0.0335 ms | 0.0301 ms | -10.2% |
| `spectral_dw_res_nhwc_f32` 2x256x256 | 0.0554 ms | 0.0494 ms | -10.8% |

These kernels are FP32/mixed spectral paths (about 9% + 5% of the RTX 3050
mixed profile); the FMA order is unchanged. With cuDNN 9 installed, cached-plan
A/B runs through the Rust session harness on `4x_wtp_MangaScale_GfisrV2`
(`1x256x256`, `mixed`, 30 calls, three alternating rounds) gave bit-identical
output (`PSNR = inf`) and improved median latency from 8.63 / 8.47 / 9.07 ms
(min 8.57 / 8.43 / 8.49) to 8.41 / 8.21 / 8.22 ms (min 8.33 / 8.13 / 8.14),
about 3-5%. FP16 uses the separate F16 spectral kernels and is unchanged.

### DAT2 channel map precomputed sigmoid

`crates/pemulih-gambar-cuda/cuda/kernels/dat2/kernels.cu`

`channel_map` now stores `sigmoid(v)` per batch item, and the FP32
`interaction_impl` and half-mode `stage_interaction` consume the stored value
instead of recomputing `sigmoid` for every token and channel. There are only
`n * 192` values per block type but up to 65,536 tokens per 256x256 tile, so
this removes millions of precise `expf` + divide operations per block. This is
bit-identical to the previous path because the same `sigmoid` is evaluated on
the same FP32 value once; FDAT's channel map already stores the sigmoid this way.

End-to-end with cuDNN 9 cached plans (`1x256x256`, 3 alternating rounds, separate
plan-cache entries because the kernel image changes the cache key): FP16 medians
improved from 25.02 / 24.99 / 25.00 ms to 24.46 / 24.58 / 24.51 ms (about -1.5%
to -2.1%), and mixed medians from 29.73 / 29.65 / 29.75 ms to 29.46 / 29.49 /
29.44 ms (about -0.8% to -1.0%). The end-to-end output difference between
binaries was at the same-binary run-to-run floor (about 77.5 dB raw PSNR mixed
and 62.0 dB FP16, caused by existing DAT2 non-determinism/plan selection); the
kernel change itself is bit-identical by construction and verified on the
isolated `channel_map`/interaction fixture.

### FDAT vectorized Gram partial updates

`crates/pemulih-gambar-cuda/cuda/kernels/fdat/kernels.cu`

`project_gram` now updates the two adjacent Gram/norm floats with one aligned
`float2` load/store. `__align__(16)` on the shared `sums` array and the 8-byte
alignment of `partial` (960-float stride) make this safe for both the shared
H=4 path and the global H=6 path. On the RTX 4090 isolated `fc2_gram_h*_fp16`
fixture, H=4 was unchanged (shared path) while H=6 improved from 0.0734 to
0.0697 ms (fh=128) and 0.1788 to 0.1720 ms (fh=192), about 4-5%, with bitwise
identical partial/attention outputs on deterministic inputs.

End-to-end `4x_IllustrationJaNai_V3detail_FDAT_XL_27k_bf16` (`1x256x256`,
`fp16`, cuDNN cached plans, 4 calls): the kernel change is a small share of the
40 ms tile; baseline medians were 40.19 / 39.86 ms versus 40.11 / 39.57 ms for
the new build (minima 39.80 vs 39.48), consistent with the kernel-level gain but
close to model run noise. H=4 models use the shared path and are unchanged.
The comparison outputs differed at 57.7 dB raw PSNR only because the kernel
image changes the plan-cache key and selected a different cuDNN plan.

### GateRV3 opt-in FP16 fused-Conv3x3 accumulation

`crates/pemulih-gambar-cuda/cuda/kernels/gaterv3/kernels.cu` and
`crates/pemulih-gambar-rt/src/kernels/gaterv3/`

`conv3x3_32_fused_impl` previously hardcoded `Accumulator<false>` (FP32
accumulation) in `conv3x3_32_silu` and `conv3x3_32_span`, even in full-FP16
mode. Added `HalfAcc` instantiations `conv3x3_32_silu_16` and
`conv3x3_32_span_16` and a new opt-in kernel option `fp16_conv_accum` (default
0, only active in `"fp16"` mode; `mixed` and `fp32` are unchanged). With the
option enabled on the RTX 4090, isolated kernel fixtures reached 1.30-1.45x for
the fused 3x3 kernels, and `1x128x128` GateRV3 FP16 batch-1 latency improved
from 1.578 to 1.547 ms (-1.9%); batch-16 latency improved from 5.672 to 5.480 ms
(-3.4%). Raw PSNR against the native FP32 session output on a deterministic
128x128 tile fell from 68.87 dB (default FP16) to 68.06 dB (`fp16_conv_accum=1`),
with max absolute error 0.00248 vs 0.00232; the new output vs default FP16 was
72.49 dB. Because this is a real fidelity tradeoff across every 32-channel 3x3
conv, it defaults off pending page-level PSNR/SSIMULACRA2/VRAM validation on the
reference host. (On by default since the pages were measured; see
[the FP16/mixed pass](cuda-fp16-mixed-pass.md).) This should also improve the 2x-FP16-accumulate GeForce/Ampere
targets (`sm_86`) where the same kernels are used and Tensor Core FP16
accumulation is faster.

### GateRV3 split channel-scale projection (adapted from HIP)

`crates/pemulih-gambar-cuda/cuda/kernels/gaterv3/fp16.cuh`,
`.../gaterv3/kernels.cu`, and
`crates/pemulih-gambar-rt/src/kernels/gaterv3/{plan,forward}.rs`

The GateRV3 HIP port already splits the channel-scale projection (`mean_project`)
into four output channels per workgroup for batch 1 (see
[gaterv3-hip.md](gaterv3-hip.md)), cutting that kernel 0.611 -> 0.192 ms on the
RX 9060 XT. The CUDA path previously launched only `batch` blocks of 256 threads
(one block for batch 1; 16 blocks for batch 16) and serialized all output
channels inside each block. Added `mean_project16_split`,
`mean_project16_dynamic_split` and `mean_project_split` (128 threads, four
output channels per block, grid `batch * ceil(channels/4)`) and switched the
CUDA forward launches to them. The half-precision and float arithmetic, chunk
summing, warp reduction and bias order are unchanged.

Isolated fixtures (`channels` 32/64/128/256, batch 1/16, FP16 and mixed, plus
the dynamic FP16 path) were bitwise identical between the old and split
kernels. End-to-end with an identical cached cuBLASLt/cuDNN plan (the GateRV3
plan key includes the kernel image, so a fresh run on a new binary retunes
candidate plans and can differ by ~10%; compare with the same plan file):

| GateRV3 digital 1x128x128 | Old median | New median | Change | Output |
| --- | ---: | ---: | ---: | --- |
| FP16 batch 1 | 1.587 ms | 1.349 ms | -15.0% | bit-identical |
| FP16 batch 16 | 5.459 ms | 5.239 ms | -4.0% | bit-identical |
| mixed batch 1 | 1.890 ms | 1.652 ms | -12.6% | fixture bit-identical |

The split also helps batch 16 on a 128-SM RTX 4090 because the original grid had
only 16 blocks (and 16/20 SMs on the sm_86 RTX 3050 class means batch 1 was
also serialized to one SM); the mapping is architecture-independent and
bit-identical, so `sm_86`/`sm_120` should gain too without precision changes.
A separate HIP-inspired half2 `depthwise16` vectorization was bit-identical but
showed no measurable RTX 4090 change, so it was reverted.

### FiGSR fused spatial branches (adapted from HIP)

`crates/pemulih-gambar-cuda/cuda/kernels/figsr/kernels.cu` and
`crates/pemulih-gambar-rt/src/kernels/figsr/{mod,plan,forward}.rs`

The FiGSR HIP port fuses the spatial split, 8-to-8 convolution, and spatial gate
for the 13x13, 1x17, and 17x1 branches into `figsr_conv8_fused_h` (see
[figsr-hip.md](figsr-hip.md)). Added the CUDA equivalent `spatial_branch`: a
512-thread shared-halo kernel with 32x16 tiles and `m16n8k16` MMAs that pair
consecutive 8-channel taps into K=16, accumulate in FP32, and keep the split and
gate half-rounding points. It reads either the compact fused-expansion layout or
the full 160-channel expanded layout. It is exposed as the opt-in option
`fuse_spatial_branch` (default 0, `"mixed"`/`"fp16"` only); when enabled the
preparer skips the three spatial cuDNN convolution plans and `fuse_row_gate` is
redundant (disabled with a warning). `fuse_expand_gate` and
`fuse_spatial_branch` combine.

End-to-end through the Rust harness on the RTX 4090, `1x256x256`, 12 calls per
run, alternating off/on runs (`fp16`/`mixed` are separate sessions; plan cache
disabled for FiGSR unless `tune_convolutions=1`):

| FiGSR run | Off medians | On medians | Change |
| --- | ---: | ---: | ---: |
| FP16, default options | 6.307 / 6.201 / 6.261 ms | 5.801 / 5.834 / 5.797 ms | -7.1% |
| FP16, `fuse_expand_gate=1` | 6.188 / 6.208 ms | 5.802 / 5.779 ms | -6.9% |
| mixed, default options | 7.588 / 7.548 / 7.320 ms | 6.377 / 6.378 / 6.363 ms | -14.9% |
| mixed, `fuse_expand_gate=1` | 6.305 / 6.380 ms | 5.356 / 5.249 ms | -16.4% |

The branch accumulation order differs from the cuDNN plans, so the option is
not bit-identical to the default path: at 256x256, `fuse_spatial_branch=1`
output differed from default by 54.39 dB raw PSNR (max absolute 0.0327) in FP16
and 62.68 dB (0.0122) in mixed. Compared with the native FP32 session on the
same deterministic tile, raw PSNR was 55.78 dB for default FP16 versus 56.05 dB
with fusion, and 63.21 versus 63.22 dB for mixed. Odd shapes (`16x16`, `7x9`,
`45x83`, batch-2 `34x50`, compact and full expansion layouts) stayed finite and
within 56.9-62.1 dB (FP16) / 65.2-78.7 dB (mixed) of default. Kept opt-in
pending full-page Torch/SSIMULACRA2/VRAM validation on the reference host.

## Measured candidates not landed

### Wide-GPU Gram split counts (128-SM Ada/170-SM Blackwell)

FDAT `fc2_gram` launches a fixed `CA_SPLITS = 128` blocks. On an RTX 4090 with
128 SMs and batch 1 this is exactly one 384-thread block per SM even though the
kernel is compiled for 2 blocks/SM (`__launch_bounds__(H*64, 2)`). On the
3050's 16 SMs it is 8 blocks/SM, so the underfill was invisible during tuning.
Isolated H=4/H=6 `fc2_gram_h*_fp16` plus `channel_softmax_h*_fp16` timings with
128 vs 256 splits on the RTX 4090:

| Kernel / unshuffled extent | 128 splits (gram + softmax) | 256 splits (gram + softmax) | Change |
| --- | ---: | ---: | ---: |
| H=4, fh=128 (256 windows) | 0.0431 + 0.0055 = 0.0487 ms | 0.0344 + 0.0090 = 0.0434 ms | -10.9% |
| H=4, fh=192 (576 windows) | 0.1015 + 0.0055 = 0.1071 ms | 0.0759 + 0.0089 = 0.0849 ms | -20.7% |
| H=6, fh=128 (256 windows) | 0.0734 + 0.0059 = 0.0793 ms | 0.0578 + 0.0096 = 0.0674 ms | -15.0% |
| H=6, fh=192 (576 windows) | 0.1788 + 0.0058 = 0.1847 ms | 0.1340 + 0.0096 = 0.1436 ms | -22.2% |

This is a clear wide-GPU win, but changing it properly needs the split count
passed at runtime from the device SM count, arena sizing for the maximum split
count, and an unchanged 128-split path for 16-SM RTX 3050-class GPUs (and for
Vulkan/HIP layouts). That runtime plumbing was not landed without cuDNN
end-to-end validation. DAT2's `channel_gram_half` has the same fixed-split
pattern (`GRAM_SPLITS = 32`, 192 blocks = 1.5 blocks/SM on 128 SMs; try 64/128
with the softmax loop cost). FDAT also has the same `Strips::new` threshold
tuned on 16 SMs.

### GateRV3 wide-tile fill

GateRV3's 16x16 fused Conv3x3 block tile gives only 64 blocks for a 128x128
batch-1 tile - half of the 128 SMs idle on a 4090 (fine on a 20-SM 3050).
An 8x16 tile variant would give 128 blocks and could cut batch-1 tile latency on
wide GPUs; it would double weight traffic for large batches, so it would need a
grid-size/SM-count-dependent choice rather than replacing the current tile.
(The full-FP16 half-accumulation idea above was landed as the opt-in
`fp16_conv_accum` option.)

### Other audited candidates (not landed)

- **FiGSR**: `expand_gate`, `row_conv_gate`, `gate_spatial` and `inverse_norm`
  evaluate exact `expf` + division in the per-element SiLU gate, and
  `spectrum_gelu` uses libdevice `erff`. A half-pointwise `__expf`/`__fdividef`
  SiLU was tested: on a 256x256 FP16 tile it produced bit-identical output and
  no measurable speed change on the RTX 4090 (min/median changes inside the
  ~5.8 ms run-to-run noise), so it was dropped; the `erff` GELU replacement and
  precision templating remain candidates for a host where the gate shows up in
  profiles.
- **GFISRv2**: `expand_gate_f16`/`f32` are 38-40% of the tile; the F32 variant
  is at its register cap, and spectral projection/depthwise shared layouts were
  the low-risk wins (now landed). `branch_dw_gate_compact` stride-7 padding was
  bit-identical but showed no measurable RTX 4090 gain, so it was skipped.
  `expand_gate` epilogue/F32 kernels remain the main profile target.
- **MoESR**: `gate_branch_tiled` shared `tile_val` has an 8-float stride;
  padding to 12 floats (48 B, 16-B aligned) removes the 4-way `float4` bank
  conflicts, and `expand_gate`/`project` can consume the missing shared-memory
  carveout hint on older drivers. Also consider prefetch overlap for the three
  branch planes; validate on a cuDNN host.
- **MoSR**: the Rust FP16 planar depthwise kernel still converts FP32 DW weights
  to half in every tile block; host-prepacking `[slice][tap][8]` half weights
  (as the original C++ pass 7 described) would remove that loop and halve weight
  traffic for `mosr-l` k=17. The fused expand/project kernels also lack
  `__launch_bounds__`; measure register/occupancy on Ada/Blackwell before
  changing. See `handoff-mosr.md`.
- **SPAN/SMoSR**: `conv_rgb` (Cin=16 with only 3 real RGB channels) wastes 13/16
  of each `m16n8k16` K-step; a packed 3x3x3=27-tap RGB kernel (K=32) would cut
  the MMA count about 4.5x for the stem. `conv_tail` is FP32-accumulate even in
  FP16 and has Cin=64/Cout=16 (few accumulators). These are the next structural
  wins after the activation fix; `conv_rgb_silu` in SMoSR benefits too.
- **DAT2/FDAT**: precise `expf`/division in softmax/sigmoid and FP32 `erff` GELU
  are hot in some modes; FDAT FP32 `spatial_f32` can share the half kernel's
  `fast_exp2` path and one reciprocal instead of 30 divisions. Key-index
  divisions by `w_sp` (only 32 or 8 in practice) can become shifts/masks.
  Shared stride-30 channel-apply tiles can be padded to stride 32. All need
  parity checks; the zero-risk channel-map and float2 changes are landed.
- **GateRV3 elementwise/indexing**: several kernels (fp32 `ops_f32`, bias,
  shuffle, concat, pack/rgb) perform runtime/64-bit integer divisions per element
  and scalar half loads; a 2D/3D grid mapping or magic multipliers removes that
  ALU overhead. `concat_conv1x1_32_impl` reloads input chunks synchronously; an
  async double buffer may help latency-bound small batches on wide GPUs, though
  the kernel is DRAM-bound at large batches in the standalone fixture.
- **ESRGAN**: the Winograd prototype uses synchronous weight loads in its inner
  frequency loop; converting `load_u_sync` to the existing double-buffered
  `cp.async` pattern and adding an FP32-accumulate instantiation are the clear
  experiments if Winograd is revisited (trunk convs are ~85% of runtime). The
  direct trunk kernels are already tuned; cp.async L2 prefetch hints and
  `ldmatrix` x4 B-fragment pairing were tested on GateRV3/conv48 with no
  measurable change on the 4090 (the kernels are DRAM-roofline limited or the
  load instruction count is not the bottleneck).
- **Tiling kernels**: `extract_tiles` computes `__fdiv_rn(value, 255.0f)` per
  pixel/channel; a 256-entry LUT is bit-identical and removes the divides.

## Rejected / no-op experiments on RTX 4090

- GFISRv2 FP16 8x8 LDS spectral depthwise (adapted from HIP's 8x8 tile that
  replaced its 16x16 tile): replacing CUDA's 16x16 FP16 tile (44 KB shared) with
  the HIP-style 8x8/10x10 halo tile (~15 KB shared) was bit-identical on the
  end-to-end 1x256x256 FP16 output but gave no gain (5.70-5.87 ms before vs
  5.87-5.91 ms after, within or slightly worse than noise), so it was reverted.
  HIP's 8x8 win came from RDNA's shared-memory limit; Ada already fits two 16x16
  blocks per SM.
- GateRV3 8x16 fused Conv3x3 tile: changing the existing 16x16/256-thread tile
  to an 8x16/128-thread tile was bit-identical and improved isolated batch-1
  `1x128x128` from 8.3 to 7.1 us (span 9.1 to 7.9 us, +15%), but regressed
  batch-16 `16x128x128` (38.6 to 39.8 us) and `1x256x256` (13.4 to 14.4 us).
  The full-resolution conv is only ~8 us of the ~1.35 ms GateRV3 tile on the
  4090, so the potential end-to-end gain is under 0.3%; not landed.
- `cp.async.cg ... .L2::128B` hint and dropping `ldmatrix`'s `"memory"` clobber
  in `common/conv48.cuh`: timings unchanged within 0.5% at all tested shapes
  (16x256x256 conv_silu_f16 0.2239 ms vs 0.2240 ms; gate 319.4 vs 319.1 us).
- GateRV3 `ldmatrix.x4` pairing of two output-channel groups in
  `concat_conv1x1_32_impl`, `strided_conv1x1_48_32_impl` and
  `conv3x3_32_fused_impl`: outputs bit-identical on all fixture shapes, timing
  unchanged (e.g. conv3x3_32_silu 16x128 0.0383 vs 0.0384 ms). Do not trade code
  complexity for it.
- GateRV3 `tanh.approx` replacement for the sigmoid/Silu epilogue: fixture
  outputs bit-identical (small inputs), timings within noise; left as exact/fast
  math epilogue.
- SMoSR 16x16 `conv48` tile: `conv_gate` needs 49,536 B static shared (>48 KB
  limit) and would require dynamic opt-in; on batch-16 the gain was <=2% and on
  batch-1 128x128 it halves the 128 SMs used (64 blocks), so the 8x16 tile stays.
- Shared-memory carveout attribute on sm_89: no effect in synthetic occupancy
  and timing tests; driver default already chooses the required carveout.

## Reproduction notes

The end-to-end harness used `cargo build --release -p pemulih-gambar-cli`
plus a small Rust binary linking `pemulih_gambar_rt::InferenceSession` with
`SessionOptions { precision, enable_cuda_graph: true, .. }`; build on this host
needed the CUDA toolkit's NVRTC directory exposed at `lib/libnvrtc.so.13`
(the toolkit itself ships it under `lib64`). Isolated kernel fixtures were
compiled with `nvcc -arch=sm_89 --use_fast_math -O3 -std=c++17` (matching the
family's fast-math setting) and timed with CUDA events after a GPU clock burn-in.
For model-level regression runs, use the commands in the relevant
`handoff-*.md` files on a host with cuDNN 9, and report raw-float PSNR against
Torch FP32, SSIMULACRA2 separately, batch-1 per-tile latencies and batch-16
throughput/VRAM as required by `docs/dev/adding-new-kernels.md`.
