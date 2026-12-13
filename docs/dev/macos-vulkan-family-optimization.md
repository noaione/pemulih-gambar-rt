# MoltenVK Winograd expansion: FiGSR and SMoSR

2026-12-13; Apple M4, macOS 27.2.1, MoltenVK 1.4.2, Python 3.13.3, Torch 2.15.0 and Resselt 1.4.1. The same checkpoints and image hashes as [the family baseline](macos-model-families.md) were used. Each page uses 128×128 tiles, no overlap, batch 16 for throughput and independently synchronized batch-1 calls for every tile. Model loading, warmup, tiling, rendering and metrics are excluded from inference timing; native timing includes host transfers. Torch MPS FP32 is the matching reference. Raw-float PSNR uses peak 1; SSIMULACRA2 uses rendered PNGs and `/opt/homebrew/bin/ssimulacra2`.

The new kernels handle 32-input-channel convolutions with output blocks of 32 for FiGSR and 48-input-channel convolutions with padded output blocks for SMoSR. They run only on Apple MoltenVK FP16 paths, preserve the existing opt-in FP16 accumulation setting, and fall back to GEMM if transformed weights overflow FP16 or device limits are insufficient. Mixed and FP32 routes are unchanged.

| Model | Variant | Batch-16 total s | Batch-16 input MPx/s | Median image ms | Batch-1 mean ms/tile | Median image mean ms/tile | Raw PSNR dB | SSIMULACRA2 mean | Peak Metal MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| figsr | baseline | 22.061 | 0.382 | 7355.3 | 48.76 | 48.85 | 61.515 | 87.982 | 302.0 |
| figsr | Winograd | 17.828 | 0.473 | 5947.3 | 41.19 | 41.15 | 61.885 | 88.083 | 309.5 |
| figsr | baseline, FP16 accumulation | 20.442 | 0.412 | 6809.8 | 45.70 | 45.71 | 55.852 | 87.458 | 302.0 |
| figsr | Winograd, FP16 accumulation | 17.450 | 0.483 | 5822.7 | 40.09 | 40.06 | 57.253 | 87.806 | 309.5 |
| smosr | baseline | 4.837 | 1.741 | 1616.3 | 10.30 | 10.30 | 66.832 | 89.387 | 208.6 |
| smosr | Winograd | 3.978 | 2.118 | 1328.9 | 8.57 | 8.56 | 67.730 | 89.383 | 212.6 |
| smosr | baseline, FP16 accumulation | 4.161 | 2.024 | 1386.1 | 9.01 | 9.03 | 49.731 | 87.474 | 208.6 |
| smosr | Winograd, FP16 accumulation | 3.846 | 2.190 | 1291.2 | 8.25 | 8.26 | 49.964 | 87.748 | 212.6 |

FP16 accumulation is opt-in and sacrifices considerable PSNR; it was not enabled by default. The Metal process-wide `currentAllocatedSize` baseline was 475,136 bytes before setup; peak samples include both prepared batch-1 and batch-16 sessions and may miss transient peaks while native calls hold the Python GIL. The reported Metal values are not device-wide VRAM.

| Model | Variant | Image | Batch-16 s | Batch-16 input MPx/s | Batch-1 mean ms/tile | Raw PSNR dB | SSIMULACRA2 | Peak Metal MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| figsr | baseline | page-001.jpg | 7.341 | 0.383 | 48.55 | 64.83 | 91.20 | 302.0 |
| figsr | baseline | page-005.jpg | 7.355 | 0.382 | 48.85 | 61.66 | 85.53 | 302.0 |
| figsr | baseline | page-009.jpg | 7.365 | 0.381 | 48.87 | 59.56 | 87.21 | 302.0 |
| figsr | Winograd | page-001.jpg | 5.930 | 0.474 | 41.15 | 64.87 | 91.19 | 309.5 |
| figsr | Winograd | page-005.jpg | 5.951 | 0.472 | 41.13 | 62.55 | 85.62 | 309.5 |
| figsr | Winograd | page-009.jpg | 5.947 | 0.472 | 41.28 | 59.74 | 87.44 | 309.5 |
| smosr | baseline | page-001.jpg | 1.604 | 1.750 | 10.31 | 66.63 | 91.70 | 208.6 |
| smosr | baseline | page-005.jpg | 1.617 | 1.737 | 10.30 | 67.05 | 88.31 | 208.6 |
| smosr | baseline | page-009.jpg | 1.616 | 1.737 | 10.30 | 66.82 | 88.15 | 208.6 |
| smosr | Winograd | page-001.jpg | 1.318 | 2.130 | 8.60 | 67.04 | 91.59 | 212.6 |
| smosr | Winograd | page-005.jpg | 1.331 | 2.109 | 8.56 | 68.79 | 88.41 | 212.6 |
| smosr | Winograd | page-009.jpg | 1.329 | 2.113 | 8.54 | 67.54 | 88.15 | 212.6 |

Full report JSON, individual tile coordinates and timings, images, references, and the benchmark script are under `output/macos-family/<family>/`; the baseline is `vulkan0-fp16`, the accepted run is `vulkan0-fp16-verified`, and accumulation runs use `-accum` and `-accum-winograd`. `output/` is ignored by Git. Run `output/macos-family/benchmark_macos.py <family> vulkan0-fp16 0` with the Vulkan environment in [the GateRV3 handoff](vulkan-macos-improvement.md#reproducing); `UMZI_BENCH_SUFFIX=-verified` selects the output folder and `UMZI_BENCH_FP16_ACCUM=1` opts in to FP16 accumulation.

Five-run batch-16 profiles before/after were 667/541 ms for FiGSR and 145/119 ms for SMoSR. Odd-shaped random inputs (1×17×19 and 2×33×35) matched Torch MPS FP32 at 60 dB or higher. A seven-run GateRV3 profile alternated baseline/current/current/baseline at 157.8/153.9/153.6/154.4 ms; its three-page regression run retained 80.810 dB PSNR and 92.235 mean SSIMULACRA2.

Experiments rejected: forcing uniform 32- or 64-wide GEMM tiles, a narrower GateRV2 1×1 tile, a smaller GateRV2 normalization array, and wider-input MoSR Winograd all failed to improve their profiles. A GFISRv2 48-input prototype reduced its profile from 1,132 to 1,062 ms, but did not resolve its existing severe fidelity problem and worsened the page-009 score, so it was not enabled. GateRV2, MoSR and GFISRv2 retain their existing routes. NVIDIA and KosmicKrisp were not benchmarked for these changes.
