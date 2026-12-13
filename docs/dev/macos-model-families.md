# macOS Vulkan model-family measurements

Apple M4, macOS 27.2.1, Python 3.13.3, Torch 2.15.0, MoltenVK 1.4.2 and KosmicKrisp 1.4.363; 128×128 tiles, no overlap, batch 16, three images in `samples/input/`. Torch MPS FP32 is the reference; native uses the indicated Vulkan device and precision. The checkpoint SHA-256 and image hashes are recorded in each report. Batch throughput is based on source megapixels and synchronized inference time; each batch-1 tile is timed in a separate synchronized call. Native timing includes host transfers; Torch timing excludes them. PSNR is raw float with peak 1, and SSIMULACRA2 compares rendered PNGs. Metal `currentAllocatedSize` is sampled process-wide at 10 ms intervals; native peak includes both prepared batch-1 and batch-16 sessions, and is not a device-wide VRAM measurement. Native calls can block the sampling thread, so transient inference peaks may be missed.

Detailed reports and the benchmark script are in `output/macos-family/` (ignored by Git). Run the script from the repository root with `PYTHONPATH=src` and the Vulkan SDK environment described in [the GateRV3 handoff](vulkan-macos-improvement.md#reproducing), passing family, backend (`torch-fp32`, `vulkan0-fp16`, `vulkan1-fp16`, or `vulkan0-mixed`), and device index. References must run first.

| Family | Backend | Status | Batch-16 total s | Batch-16 MPx/s | Median image ms | Mean batch-1 ms/tile | Median image mean ms/tile | PSNR dB | SSIMULACRA2 | Peak Metal MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mosr | torch-fp32 | complete | 41.662 | 0.202 | 13909.7 | 88.82 | 88.88 | — | — | 2219.0 |
| mosr | vulkan0-fp16 | complete | 33.526 | 0.251 | 11161.4 | 65.22 | 64.97 | 68.31 | 86.23 | 396.0 |
| mosr | vulkan1-fp16 | complete | 37.937 | 0.222 | 12638.8 | 74.18 | 74.24 | 68.30 | 86.21 | 398.1 |
| mosr | vulkan0-mixed | complete | 38.226 | 0.220 | 12719.2 | 74.48 | 74.08 | 68.82 | 86.30 | 396.0 |
| figsr | torch-fp32 | complete | 35.291 | 0.239 | 11767.0 | 77.88 | 77.86 | — | — | 1320.1 |
| figsr | vulkan0-fp16 | complete | 22.061 | 0.382 | 7355.3 | 48.76 | 48.85 | 61.51 | 87.98 | 302.0 |
| figsr | vulkan1-fp16 | complete | 26.704 | 0.315 | 8925.4 | 56.42 | 56.42 | 61.61 | 88.12 | 305.6 |
| figsr | vulkan0-mixed | complete | 25.094 | 0.336 | 8365.7 | 53.82 | 53.81 | 62.33 | 88.10 | 302.0 |
| smosr | torch-fp32 | complete | 4.124 | 2.043 | 1377.5 | 10.40 | 10.44 | — | — | 1102.9 |
| smosr | vulkan0-fp16 | complete | 4.837 | 1.741 | 1616.3 | 10.30 | 10.30 | 66.83 | 89.39 | 208.6 |
| smosr | vulkan1-fp16 | complete | 5.996 | 1.405 | 1999.9 | 12.50 | 12.49 | 67.13 | 89.45 | 209.9 |
| smosr | vulkan0-mixed | complete | 5.291 | 1.592 | 1764.3 | 11.18 | 11.18 | 71.00 | 89.49 | 208.6 |
| gaterv2 | torch-fp32 | complete | 13.516 | 0.623 | 4512.3 | 40.61 | 40.73 | — | — | 1155.5 |
| gaterv2 | vulkan0-fp16 | complete | 4.212 | 2.000 | 1407.7 | 14.74 | 14.73 | 76.20 | 92.05 | 250.7 |
| gaterv2 | vulkan1-fp16 | complete | 4.852 | 1.736 | 1616.8 | 14.19 | 14.19 | 76.23 | 92.07 | 253.8 |
| gaterv2 | vulkan0-mixed | complete | 4.517 | 1.865 | 1503.3 | 15.32 | 15.31 | 79.60 | 92.18 | 250.9 |
| moesr | torch-fp32 | complete | 100.468 | 0.084 | 33724.5 | 219.19 | 219.25 | — | — | 2203.3 |
| moesr | vulkan0-fp16 | nonfinite | 96.156 | 0.088 | 31985.1 | 191.91 | 191.69 | — | — | 622.0 |
| moesr | vulkan1-fp16 | nonfinite | 109.529 | 0.077 | 36525.8 | 216.74 | 216.69 | — | — | 627.0 |
| moesr | vulkan0-mixed | nonfinite | 110.597 | 0.076 | 36507.7 | 216.48 | 215.34 | — | — | 622.1 |
| gfisrv2 | torch-fp32 | complete | 50.238 | 0.168 | 16749.0 | 105.70 | 104.98 | — | — | 2375.2 |
| gfisrv2 | vulkan0-fp16 | complete | 37.746 | 0.223 | 12582.8 | 76.86 | 76.93 | 7.70 | -25.42 | 463.5 |
| gfisrv2 | vulkan1-fp16 | complete | 45.800 | 0.184 | 15268.6 | 93.21 | 93.08 | -1.65 | -220.52 | 466.1 |
| gfisrv2 | vulkan0-mixed | complete | 42.334 | 0.199 | 14081.4 | 86.37 | 86.38 | 7.96 | -24.53 | 463.5 |

Per-image batch times, throughput, measured tile samples with coordinates, raw PSNR, SSIMULACRA2, and sampled memory are in each report. MoESR page 001 produced non-finite native FP16 and mixed outputs; the Torch FP32 reference was finite but ranged from approximately −12,138 to 26,893 on that page. Its rendered quality score is omitted. GFISRv2 FP16 fidelity was poor across all three pages; “complete” means the measurement completed, not that fidelity passed. These measurements do not establish an NVIDIA result or a full-page matched-precision comparison with each family’s pre-port Vulkan runtime.

| Family | Backend | Image | Batch-16 seconds | Batch-16 MPx/s | Batch-1 mean ms/tile | PSNR dB | SSIMULACRA2 | Metal peak MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| mosr | torch-fp32 | page-001.jpg | 13.781 | 0.204 | 88.89 | — | — | 2219.0 |
| mosr | torch-fp32 | page-005.jpg | 13.972 | 0.201 | 88.70 | — | — | 2219.0 |
| mosr | torch-fp32 | page-009.jpg | 13.910 | 0.202 | 88.88 | — | — | 2219.0 |
| mosr | vulkan0-fp16 | page-001.jpg | 11.220 | 0.250 | 64.97 | 65.90 | 88.85 | 396.0 |
| mosr | vulkan0-fp16 | page-005.jpg | 11.161 | 0.252 | 64.97 | 71.70 | 85.34 | 396.0 |
| mosr | vulkan0-fp16 | page-009.jpg | 11.145 | 0.252 | 65.73 | 69.28 | 84.51 | 396.0 |
| mosr | vulkan1-fp16 | page-001.jpg | 12.639 | 0.222 | 74.01 | 65.87 | 88.84 | 398.1 |
| mosr | vulkan1-fp16 | page-005.jpg | 12.673 | 0.222 | 74.30 | 71.73 | 85.27 | 398.1 |
| mosr | vulkan1-fp16 | page-009.jpg | 12.626 | 0.222 | 74.24 | 69.27 | 84.52 | 398.1 |
| mosr | vulkan0-mixed | page-001.jpg | 12.719 | 0.221 | 73.99 | 66.23 | 88.85 | 396.0 |
| mosr | vulkan0-mixed | page-005.jpg | 12.688 | 0.221 | 74.08 | 72.55 | 85.46 | 396.0 |
| mosr | vulkan0-mixed | page-009.jpg | 12.818 | 0.219 | 75.37 | 70.01 | 84.58 | 396.0 |
| figsr | torch-fp32 | page-001.jpg | 11.756 | 0.239 | 77.86 | — | — | 1308.1 |
| figsr | torch-fp32 | page-005.jpg | 11.768 | 0.239 | 77.70 | — | — | 1320.1 |
| figsr | torch-fp32 | page-009.jpg | 11.767 | 0.239 | 78.07 | — | — | 1308.1 |
| figsr | vulkan0-fp16 | page-001.jpg | 7.341 | 0.383 | 48.55 | 64.83 | 91.20 | 302.0 |
| figsr | vulkan0-fp16 | page-005.jpg | 7.355 | 0.382 | 48.85 | 61.66 | 85.53 | 302.0 |
| figsr | vulkan0-fp16 | page-009.jpg | 7.365 | 0.381 | 48.87 | 59.56 | 87.21 | 302.0 |
| figsr | vulkan1-fp16 | page-001.jpg | 8.837 | 0.318 | 56.49 | 64.85 | 91.27 | 305.6 |
| figsr | vulkan1-fp16 | page-005.jpg | 8.925 | 0.315 | 56.35 | 62.02 | 85.71 | 305.6 |
| figsr | vulkan1-fp16 | page-009.jpg | 8.942 | 0.314 | 56.42 | 59.53 | 87.38 | 305.6 |
| figsr | vulkan0-mixed | page-001.jpg | 8.360 | 0.336 | 53.98 | 65.87 | 91.33 | 302.0 |
| figsr | vulkan0-mixed | page-005.jpg | 8.368 | 0.336 | 53.81 | 62.89 | 85.66 | 302.0 |
| figsr | vulkan0-mixed | page-009.jpg | 8.366 | 0.336 | 53.66 | 60.08 | 87.31 | 302.0 |
| smosr | torch-fp32 | page-001.jpg | 1.362 | 2.062 | 10.44 | — | — | 1102.9 |
| smosr | torch-fp32 | page-005.jpg | 1.377 | 2.038 | 11.07 | — | — | 1091.1 |
| smosr | torch-fp32 | page-009.jpg | 1.384 | 2.029 | 9.70 | — | — | 1091.1 |
| smosr | vulkan0-fp16 | page-001.jpg | 1.604 | 1.750 | 10.31 | 66.63 | 91.70 | 208.6 |
| smosr | vulkan0-fp16 | page-005.jpg | 1.617 | 1.737 | 10.30 | 67.05 | 88.31 | 208.6 |
| smosr | vulkan0-fp16 | page-009.jpg | 1.616 | 1.737 | 10.30 | 66.82 | 88.15 | 208.6 |
| smosr | vulkan1-fp16 | page-001.jpg | 1.990 | 1.411 | 12.49 | 67.02 | 91.72 | 209.7 |
| smosr | vulkan1-fp16 | page-005.jpg | 2.000 | 1.404 | 12.52 | 67.43 | 88.49 | 209.9 |
| smosr | vulkan1-fp16 | page-009.jpg | 2.006 | 1.400 | 12.47 | 66.96 | 88.15 | 209.9 |
| smosr | vulkan0-mixed | page-001.jpg | 1.760 | 1.595 | 11.19 | 70.86 | 91.69 | 208.6 |
| smosr | vulkan0-mixed | page-005.jpg | 1.764 | 1.592 | 11.16 | 71.55 | 88.56 | 208.6 |
| smosr | vulkan0-mixed | page-009.jpg | 1.766 | 1.590 | 11.18 | 70.64 | 88.23 | 208.6 |
| gaterv2 | torch-fp32 | page-001.jpg | 4.512 | 0.622 | 40.31 | — | — | 1155.5 |
| gaterv2 | torch-fp32 | page-005.jpg | 4.513 | 0.622 | 40.80 | — | — | 1155.5 |
| gaterv2 | torch-fp32 | page-009.jpg | 4.490 | 0.625 | 40.73 | — | — | 1155.5 |
| gaterv2 | vulkan0-fp16 | page-001.jpg | 1.396 | 2.011 | 14.73 | 75.03 | 94.14 | 250.7 |
| gaterv2 | vulkan0-fp16 | page-005.jpg | 1.408 | 1.994 | 14.72 | 77.69 | 90.77 | 250.7 |
| gaterv2 | vulkan0-fp16 | page-009.jpg | 1.408 | 1.995 | 14.78 | 76.27 | 91.24 | 250.7 |
| gaterv2 | vulkan1-fp16 | page-001.jpg | 1.613 | 1.741 | 14.19 | 75.05 | 94.24 | 253.8 |
| gaterv2 | vulkan1-fp16 | page-005.jpg | 1.622 | 1.731 | 14.16 | 77.72 | 90.79 | 253.8 |
| gaterv2 | vulkan1-fp16 | page-009.jpg | 1.617 | 1.737 | 14.22 | 76.31 | 91.18 | 253.8 |
| gaterv2 | vulkan0-mixed | page-001.jpg | 1.503 | 1.868 | 15.39 | 78.21 | 94.24 | 250.9 |
| gaterv2 | vulkan0-mixed | page-005.jpg | 1.503 | 1.868 | 15.31 | 81.42 | 90.90 | 250.9 |
| gaterv2 | vulkan0-mixed | page-009.jpg | 1.511 | 1.858 | 15.25 | 79.76 | 91.38 | 250.9 |
| moesr | torch-fp32 | page-001.jpg | 32.928 | 0.085 | 219.25 | — | — | 2203.3 |
| moesr | torch-fp32 | page-005.jpg | 33.815 | 0.083 | 218.80 | — | — | 2203.3 |
| moesr | torch-fp32 | page-009.jpg | 33.724 | 0.083 | 219.52 | — | — | 2203.3 |
| moesr | vulkan0-fp16 | page-001.jpg | 32.242 | 0.087 | 192.61 | non-finite | — | 622.0 |
| moesr | vulkan0-fp16 | page-005.jpg | 31.928 | 0.088 | 191.44 | 71.16 | 85.04 | 622.0 |
| moesr | vulkan0-fp16 | page-009.jpg | 31.985 | 0.088 | 191.69 | 70.55 | 84.35 | 622.0 |
| moesr | vulkan1-fp16 | page-001.jpg | 36.452 | 0.077 | 216.64 | non-finite | — | 626.1 |
| moesr | vulkan1-fp16 | page-005.jpg | 36.526 | 0.077 | 216.89 | 71.10 | 84.94 | 627.0 |
| moesr | vulkan1-fp16 | page-009.jpg | 36.551 | 0.077 | 216.69 | 70.53 | 84.29 | 627.0 |
| moesr | vulkan0-mixed | page-001.jpg | 37.995 | 0.074 | 219.50 | non-finite | — | 622.1 |
| moesr | vulkan0-mixed | page-005.jpg | 36.508 | 0.077 | 215.34 | 71.44 | 84.92 | 622.1 |
| moesr | vulkan0-mixed | page-009.jpg | 36.094 | 0.078 | 214.60 | 71.11 | 84.30 | 622.1 |
| gfisrv2 | torch-fp32 | page-001.jpg | 16.704 | 0.168 | 104.98 | — | — | 2375.2 |
| gfisrv2 | torch-fp32 | page-005.jpg | 16.785 | 0.167 | 107.88 | — | — | 2371.2 |
| gfisrv2 | torch-fp32 | page-009.jpg | 16.749 | 0.168 | 104.25 | — | — | 2371.2 |
| gfisrv2 | vulkan0-fp16 | page-001.jpg | 12.583 | 0.223 | 76.93 | 3.09 | -57.32 | 463.5 |
| gfisrv2 | vulkan0-fp16 | page-005.jpg | 12.572 | 0.223 | 76.61 | 25.84 | 18.49 | 463.5 |
| gfisrv2 | vulkan0-fp16 | page-009.jpg | 12.591 | 0.223 | 77.03 | 17.93 | -37.43 | 463.5 |
| gfisrv2 | vulkan1-fp16 | page-001.jpg | 15.196 | 0.185 | 92.96 | -5.43 | -484.84 | 466.1 |
| gfisrv2 | vulkan1-fp16 | page-005.jpg | 15.269 | 0.184 | 93.08 | 4.80 | -67.45 | 466.1 |
| gfisrv2 | vulkan1-fp16 | page-009.jpg | 15.335 | 0.183 | 93.60 | 2.45 | -109.27 | 466.1 |
| gfisrv2 | vulkan0-mixed | page-001.jpg | 14.066 | 0.200 | 86.38 | 3.36 | -56.35 | 463.5 |
| gfisrv2 | vulkan0-mixed | page-005.jpg | 14.081 | 0.199 | 86.11 | 25.90 | 18.89 | 463.5 |
| gfisrv2 | vulkan0-mixed | page-009.jpg | 14.187 | 0.198 | 86.64 | 18.10 | -36.13 | 463.5 |

## Targeted FP32 diagnostics

On page 001, a single 128×128 tile was chosen from a sampled reference extreme. These are diagnostic single-tile results, not full-page benchmarks.

- GFISRv2 at top 256, left 128: Torch MPS versus Torch CPU FP32 reached 86.18 dB raw PSNR; MoltenVK FP32 versus CPU reached 86.83 dB. KosmicKrisp FP32 versus CPU was −6.27 dB. Both reference implementations remained finite.
- MoESR at top 1408, left 128: Torch CPU and MPS FP32 were finite, with maxima 26,891 and 26,893 respectively. MoltenVK FP32 remained finite but its maximum absolute error versus CPU was 472; reduced precision produced non-finite output on all values of this tile on both drivers.

The full comparison, including each driver and precision, is saved as `output/macos-family/<family>/tile-diagnostics.json`.

## Pre-port microbenchmark

The common pre-port snapshot `ea49d9a` and current build were run on the same 16 tiles from page 001 on MoltenVK. Values are medians of three synchronized host-to-host batch-16 calls after one warmup. The legacy `mixed` route uses FP32 activations; the current `mixed` route uses FP16 storage. This is a precision and implementation change, and this microbenchmark does not replace a full-page matched-precision comparison.

| Family | Build | Batch-16 median ms | Input MPx/s | Finite output |
|---|---|---:|---:|---|
| smosr | legacy | 2464.05 | 0.106 | True |
| smosr | current | 159.85 | 1.640 | True |
| figsr | legacy | 11136.81 | 0.024 | True |
| figsr | current | 734.47 | 0.357 | True |
| gaterv2 | legacy | 1417.92 | 0.185 | True |
| gaterv2 | current | 135.77 | 1.931 | True |
| mosr | legacy | 25165.10 | 0.010 | True |
| mosr | current | 1157.51 | 0.226 | True |
| moesr | legacy | — | — | Timed out after 180 seconds |
| moesr | current | 3358.10 | 0.078 | False |
| gfisrv2 | legacy | 22410.18 | 0.012 | True |
| gfisrv2 | current | 1330.87 | 0.197 | True |

## Checkpoints

| Family | Checkpoint | SHA-256 |
|---|---|---|
| mosr | `4x_umzi_digital_art_mosr_v2.pth` | `79bd38e39bd308e223443b3cb7a935428941cbe81a52d9ad4291ff0e53a52839` |
| figsr | `2x_enhancr_da_figsr.safetensors` | `74f74147ef8b586a67d21d53adbfa99644678d344bb64b48558aef82f209b5e1` |
| smosr | `2x_enhancr_da_smosr_v1.safetensors` | `4efe1771547cdf44b0fa85ef9a3e37ccaa4db18758698dd5e6f0691be6209b7f` |
| gaterv2 | `1x_umzi_dehalftone_gater2_v1_smooth.safetensors` | `4330419414db1b5d16d58a682dde8e9378cb912e98f357c891b7a7183ec106e1` |
| moesr | `4x_dwtp_ds_moesr_v2.pth` | `d43df68fbd6543c47e41b6dc5ca95da82794521b26108269f75ce533d100ee65` |
| gfisrv2 | `4x_wtp_MangaScale_GfisrV2.pth` | `343617d7177f33f13bbafa7f1a1ee5c64fd0fd065c64dd55055bec2dba4748fd` |

One warmup call was made for each batch shape. Torch used two CPU threads; reference and native image outputs were stitched from the same tiles. Each native run prepared batch-1 and batch-16 sessions before timing. The microbenchmark used the same 16 page-001 tiles in both builds; the 180-second legacy MoESR timeout includes setup, warmup, and three timed calls.

Resselt version was 1.4.1. The input image SHA-256 values were:

| Image | SHA-256 |
|---|---|
| page-001.jpg | `3d1ed058cb9ca7899276d1f061831977119a288dfd37d04c70c3ff1154032670` |
| page-005.jpg | `ccdec45af63db7c17b735d05f3e7c23fc58b2b93daf3454f83e1ddae87a2dd2a` |
| page-009.jpg | `ef2f8521887b4b2047bd6c1038811657004644db440bce5038ecb5b754e840be` |
