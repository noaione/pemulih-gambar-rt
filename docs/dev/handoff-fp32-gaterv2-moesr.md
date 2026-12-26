# CUDA FP32 for GateRV2 and MoESR handoff

Status: implemented (2026-12-26). Both GateRV2 and MoESR now support strict IEEE `precision="fp32"` on CUDA (no TF32, no half operands). MoESR packages are now schema 2 with FP32 dense weights (single copy; converted to FP16 at load for `fp16`/`mixed`), while schema 1 packages still load in every precision.

## Measured results (RTX 3050 Laptop, 2026-12-26)

| Family | Workload | Total s | Mean batch-1 ms/tile | Pooled PSNR dB | Max abs | SSIMULACRA2 mean | Peak VRAM above bg MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GateRV2 | batch 16, 128×128, `samples/halftone` | 4.195 | 8.99 | 138.70 | 4.35e-6 | 92.55 | 516.0 |
| MoESR (schema 2, `fused_gate=1`) | batch 2, 256×256, `samples/mscale` | 41.031 | 558.57 | 138.36 | 1.04e-5 | 89.51 | 632.9 |
| MoESR (schema 2, `fused_gate=0`) | batch 2, 256×256, `samples/mscale` | 36.682 | 498.51 | 138.32 | 9.30e-6 | 89.47 | 1040.0 |

Notes:
- **MoESR FP32 fused Winograd `F(2×2, 3×3)`** (`fused_gate=1`, default): transforms filters on the fly in shared memory (only +1.0 MiB weights), shrinks `projected` from 340→64 channels (`activations` 359→221 MiB at batch 2), and drops `expand`/`project` cuDNN plans (`workspace` 204.9→56.5 MiB at batch 2). Single-session VRAM drops 359.3→215.8 MiB (batch 1) and 652.6→367.0 MiB (batch 2, −43.8%); dual B1+B2 peak drops 1040.0→632.9 MiB (−39.1%). An initial direct-3×3 fused draft hit 54.7s / 754 ms/tile (135.77 dB); switching to exact IEEE `F(2×2, 3×3)` improved speed by 25% to 41.03s / 558.6 ms/tile and restored 138.36 dB PSNR. `fused_gate=0` keeps cuDNN Winograd available (36.68s, higher VRAM).
- **MoESR `workspace_mib` sweep (batch 1, 256×256, `fused_gate=0` vs `1`):** `fg=1 ws=512`: 765.5 ms / 218.4 MiB; `fg=1 ws=0`: 809.0 ms / 189.9 MiB (direct draft); `fg=0 ws=512`: 497.8 ms / 359.3 MiB; `fg=0 ws=64`: 1171.3 ms / 315.4 MiB; `fg=0 ws=16`: 1462.6 ms / 266.2 MiB; `fg=0 ws=0`: 1518.8 ms / 255.5 MiB.
- **GateRV2 FP32** keeps latent `fc1` tail unfolded in FP32 and adds `local_gate32_fp32` (compile-time C=32) and `inception_gate_aligned_fp32` (`float4`, zero-divergence blocks for `dim % 64 == 0`), improving batch-16 from 4.292s / 9.06 ms/tile to 4.195s / 8.99 ms/tile at 138.70 dB raw PSNR (within 1.17 dB of Vulkan FP32's 139.87 dB; pure IEEE FP32 reduction-order difference). Note: `share_norm=true` aliases `self.norm == self.gated`, so fusing `fc1` into `self.gated` is unsafe without unaliasing (and a prototype was also slower than cuBLASLt: 10.4 vs 9.06 ms/tile).
- GateRV2 stress cases: all 12 finite (104.36 dB on checkerboard, 133.56–151.30 dB on the rest).
- MoESR stress cases: all 13 finite (135.48–161.78 dB).
- MoESR macOS spike tile (`samples/input/page-001.jpg` @ 1408, 128, 128×128): reference range `(-11885.415, 26893.281)`, fused Winograd schema 2 range `(-11885.448, 26893.307)`, finite, max abs error `0.212` (relative ~7.9e-6).
- MoESR schema 1 vs schema 2 section 3 bytes: every dense weight tensor in schema 2 converts via `f16::from_f32` to the exact bytes in schema 1 (0 mismatches).
- Verified for both families: `run` vs `run_tiled` max diff `0.0`, CUDA graph on vs off max diff `0.0` (MoESR) / `3.0e-7` (GateRV2, uncached cuBLASLt plan choice), plan-cache `hit` on second session, `estimate_memory` matches runtime buffers.
- Benchmarks ran with `scripts/benchmark_architectures.py {gaterv2,moesr} native-fp32 --output target/tmp-fp32-bench` (fresh Torch FP32 reference with `.npy` outputs).

Goal: `SessionOptions(precision="fp32")` on CUDA for both, with FP32 NumPy I/O, FP32 weights, activations and accumulation, and no TF32. It is a reference-quality mode, so match Torch CUDA FP32 first and tune speed second.

Start with GateRV2: it needs no package change. MoESR does.

## Where it is rejected

- GateRV2: `Gaterv2Session::open` in `crates/pemulih-gambar-rt/src/kernels/gaterv2/mod.rs` ("Unsupported GateRV2 session precision").
- MoESR: `MoesrSession::open` in `crates/pemulih-gambar-rt/src/kernels/moesr/mod.rs` ("Unsupported MoESR session precision").

## Patterns to copy

- `gaterv3/fp32.rs` with `cuda/kernels/gaterv3/fp32.cuh`: strict FP32 cuBLASLt 1×1 and cuDNN 3×3 plans, one launch per op, none of the FP16 fusions. This is the closest match for GateRV2.
- `mosr/forward_fp32.rs`, `gfisrv2/forward_fp32.rs` and `esrgan/forward_fp32.rs`: a separate FP32 forward pass next to the half-precision one.

Keep the FP32 pass in its own file and leave the `mixed` and `fp16` paths alone. Their output must stay bit-identical.

## GateRV2

- **Package:** no change. Schema 1 section 3 already stores every parameter as FP32.
- **Weights:** `parameter_use` in `gaterv2/weights.rs` uploads FP32 copies only for small kernel parameters (3.9 MB) and FP16 for projections and scale filters (59 MB). FP32 mode should upload everything as FP32 and skip the FP16 buffer.
- **cuBLASLt:** `gemm` in `gaterv2/layers.rs` hard-codes `input_type: CUDA_R_16F` and reads FP16 filters. `fp32_output` only widens the output and bias, so it is not an FP32 path.
- **cuDNN:** `conv3x3` in the same file needs FP32 input, filter and output plans.
- **Kernels:** RMSNorm, `local_gate`, `pool_project`, `inception_gate`, `shuffle_concat` and the input and output convolutions read and write `half` features. The three attention kernels already compute in FP32 but also use `half` features.
- **Plan cache:** include the precision in the cache key. `compute_cache_env` currently takes only an `fp16` flag.
- **History:** an FP32 version existed before `mixed` and `fp16` replaced it (step 1 in the [GateRV2 handoff](handoff-gaterv2.md#improvements-made-in-order)). It reached 146.8 dB on pages.

Numbers to compare with (batch 16, 128×128, `samples/halftone`, RTX 3050 Laptop, recorded 2026-12-13):

| Path | Total s | Batch-1 ms/tile | Pooled PSNR dB |
| --- | ---: | ---: | ---: |
| Torch CUDA FP32 | 8.693 | 43.80 | reference |
| Vulkan FP32 | 4.894 | 11.65 | 139.87 |

## MoESR

**The package blocks this.** `packers/moesr.rs` writes every dense convolution weight as FP16, although the checkpoint stores FP32. Rounding only those weights in the Torch FP32 model gives 84.18, 84.26 and 81.90 dB on the centre 256×256 tile of the three `samples/mscale` pages. That matches the 85.59 dB recorded for Vulkan FP32, so no runtime work can do better with a schema 1 package.

1. **Schema 2 with FP32 dense weights**, following GateRV3: schema 1 packages keep loading in every precision, and the changelog tells users to re-export for exact `fp32`. Places to change:
   - `crates/pemulih-gambar-export/src/packers/moesr.rs`: store `DType::F32`.
   - `crates/pemulih-gambar-common/src/model.rs`: `expected_schema`.
   - `crates/pemulih-gambar-common/src/inspect.rs`: `read_moesr` and `moesr_parameter_sizes` must accept both layouts.
   - `moesr/network.rs`: `Network::dense` assumes 2 bytes per weight.
   - `moesr/weights.rs`: `device_weights`, which `disable_fused_gate` also calls after reopening the package.
   - `moesr/vulkan.rs`: `read_f16_as_f32`. Vulkan FP32 gains accuracy from the same change.
2. Check that `mixed` and `fp16` output from a schema 2 package is bit-identical to schema 1. Rounding FP32 to FP16 at load must give the same bytes the exporter writes today.
3. Add the FP32 forward pass. Begin with cuDNN FP32 NHWC convolutions plus simple depthwise, Mish, gate and LayerNorm kernels. The fused `expand_gate_*` and `project_*` kernels need FP16 operands; their `_f32` suffix means FP32 accumulation only.

Numbers to compare with (batch 2, 256×256, `samples/mscale`, 72 tiles, same GPU):

| Path | Total s | Mean ms/tile | PSNR dB | Peak VRAM above background MiB |
| --- | ---: | ---: | ---: | ---: |
| Torch CUDA FP32 | 72.722 | 528.28 | reference | 862.8 |
| Vulkan FP32 (schema 1) | 43.263 | 598.94 | 85.59 | 862.8 |

- **Why users may need it:** on one macOS test page MoESR activations reached about 26,900 and both Vulkan FP16 and mixed returned non-finite pixels ([details](macos-model-families.md)). Run that page through CUDA FP32 as a stress case.
- **Memory:** the large activations double in size. Check batch 2 at 256×256 on 4 GB.

## Done when

- Both families pass the stress inputs in `scripts/benchmark_architectures.py` with finite output. GateRV2 should be at or above Vulkan FP32's 139.87 dB on pages. MoESR with schema 2 should clearly pass the 85 dB ceiling; record what it reaches.
- `scripts/benchmark_architectures.py {gaterv2,moesr} native-fp32` works. The backend name already exists.
- `run` and `run_tiled` agree, and CUDA graph capture, plan-cache hits and `estimate_memory` work in FP32.
- `docs/quickstart.md` (two places say "every family except GateRV2 and MoESR on CUDA"), the README model table and the changelog are updated.

Benchmark notes: `--native-cache-dir` is CUDA only, and every candidate needs a completed `fp32` run, including its `.npy` files, under the same `--output` folder.
