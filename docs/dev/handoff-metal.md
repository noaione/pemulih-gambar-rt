# Metal backend handoff

Updated 2026-12-26 on branch `metallurgy` (HEAD `0320a11`). Native Metal compute backend (`crates/pemulih-gambar-metal` + `crates/pemulih-gambar-rt`) tested on Apple M4 (`Apple9`, `supports_metal4 = true`, `maxThreadgroupMemoryLength = 32,768 B`).

## 1. Status Overview

| Kernel | MSL 3.1 Metal | Optimized | Metal 4 MPP (`tensor_ops=1`) | Latest commit |
| --- | :---: | :---: | :---: | --- |
| `gaterv3` | Done | Done | Done | `8e61732` (MPP: `b7268e8`, split: `d4554c8`) |
| `smosr` | Done | Done (incl. FP32 SG) | Done | `757484b` (MPP: `2f68fd7`, split: `d4554c8`) |
| `figsr` | Done | Done | Done | `a51f8c5` (opt: `4cf16c1`) |
| `span` | Done | Done | Done | `36b8c46` (opt: `757484b`) |
| `esrgan` | Done | Done | Done | `36b8c46` (opt: `2958358`) |
| `moesr` | Done | Done | Done | `97d5436` + MPP |
| `mosr` | Done | Done | Done | `0c5a3f5` + MPP |
| `gaterv2` | Done | Done | Done | `c417b00` + opt/MPP |
| `gfisrv2` | Done | Done | Done | `b06d72a` + MPP |
| `fdat` | Done | Done | Done | `e0a658e` + opt |
| `dat2` | Done | Done | Done | `e0a658e` + opt |

Supporting infrastructure committed on `metallurgy`:
- `e8c9d31` — Scaffold `pemulih-gambar-metal` crate and runtime wiring.
- `5161967` — Manual CI workflow to build Metal CLI binary.
- `f2a4311` / `8e61732` — Single-encoder Metal GPU page tiler, GPU zero-fill, LUT cache, fused extract/copy.
- `e2be294` — Vulkan and Metal VRAM query + `estimate_memory` API.
- `d4554c8` — Split Metal 4 MPP shaders into `shaders/<model>/mpp.metal` with shared `shaders/mpp/common.h`.
- `736a06c` — Auto-stub `pemulih-gambar-cuda` on macOS with `KERNELS_STUBBED` flag (no `PGRT_SKIP_NVRTC` needed).
- `4a7f952` — Auto-stub `pemulih-gambar-hip` on macOS with `KERNELS_STUBBED` flag (no `PGRT_SKIP_HIP` needed).
- `0320a11` — Replaced `build.rs` with `scripts/compile_metal_shaders.py` and committed `metallib/{shaders,mpp}.metallib` + `shaders.rs`.
- Metal macOS CI folded into `.github/workflows/build.yml` (`build-metal.yml` removed), building `metal,vulkan` with `MACOSX_DEPLOYMENT_TARGET=14.0`.

## 2. Verified Apple M4 Benchmarks (Metal vs MoltenVK)

All timings are end-to-end `pemulih-gambar-cli run` median/mean wall time on Apple M4, input-pixel MPx/s. Accuracy is PSNR / max pixel diff against the matching MoltenVK FP32 render (8-bit PNG). MoltenVK FP16 runs use `--kernel-option fp16_accumulation=1`.

### FiGSR (`2x_enhancr_da_figsr.safetensors`, `9798855404661.png` `1733×2600 → 3466×5200`, `tile=256, batch=1, ov=0`)
Commits `4cf16c1` / `a51f8c5`:

| Precision | MoltenVK | Metal v1 (`a691593`) | Metal opt (`4cf16c1`) | Speedup vs VK | Metal PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 19,511.77 ms (`0.23 MPx/s`) | 23,059.95 ms | **10,869.74 ms** (`0.41 MPx/s`) | **1.80×** | 86.76 dB (`1.0/255`) |
| Mixed | 12,965.12 ms (`39.0/255, 61.16 dB`) | 12,632.04 ms | **7,624.00 ms** (`0.59 MPx/s`) | **1.70×** | 61.08 dB (`24.0/255`) |
| FP16 | 9,375.09 ms (`41.0/255, 60.43 dB`) | 12,983.94 ms | **7,342.14 ms** (`0.61 MPx/s`) | **1.28×** | 61.09 dB (`31.0/255`) |
| MPP (`tensor_ops=1`) | — | — | FP16: 9,635.25 ms / Mixed: 9,779.09 ms | — | 61.08 / 61.09 dB |

- `ov=16`: Metal FP16 `8,557.91 ms` vs VK `10,491.86 ms` (`61.17 dB`, `46.0/255`).
- GPU alloc (`ov=0`): FP16 `128.0 MB` (arena `47.9 MB`), FP32 `182.1 MB` (arena `95.7 MB`).
- Profile (`93.11 ms/tile` FP16, `136.53 ms/tile` FP32): `expand` `34.3/41.5 ms`, `project` `17.3/27.8 ms`, `spatial 13×13` `12.6/~23 ms`, `MulBranchesInPlace` `8.3/17.0 ms`, `FFT` `10.0/10.5 ms`.
- FP32 occupancy pass: `project_f32` K-tiled (`KT=16`, `10.5 KB`) → `11,147.78 → 10,130.14 ms` (`1.10×`, same-session baseline; `project` `28.14 → 19.03 ms/tile`). `expand_f32` K-tiling (`KT=16`, `10.5 KB`) regressed (`42.05 → 45.06 ms/tile`) and was reverted; it stays at `21.0 KB`.

### SPAN (`2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors`, `9798855404661.png`, `tile=256, batch=1, ov=32`)
Commits `9a995ea` / `757484b` / `36b8c46`:

| Precision | MoltenVK | Metal v1 (`9a995ea`) | Metal opt (`757484b`) | Speedup vs VK | Metal PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 4,481.45 ms (`0.99 MPx/s`) | 3,132.63 ms | **1,749.91 ms** (`2.57 MPx/s`) | **2.56×** | 91.51 dB (`1.0/255`) |
| Mixed | 3,304.09 ms (`1.0/255, 62.20 dB`) | 1,159.43 ms | **1,132.38 ms** (`3.97 MPx/s`) | **2.92×** | 61.49 dB (`1.0/255`) |
| FP16 | 2,571.03 ms (`4.0/255, 53.84 dB`) | 1,150.14 ms | **1,134.90 ms** (`3.96 MPx/s`) | **2.27×** | 61.49 dB (`1.0/255`) |
| MPP (`tensor_ops=1`) | — | — | FP16: 1,947.03 ms / Mixed: 1,936.80 ms | — | 61.50 / 61.49 dB (`1.0/255`) |

- Effective Winograd throughput: **1.46 TFLOPS** FP32 (`15.73 ms/tile`), **2.24 TFLOPS** FP16 (`10.23 ms/tile`).
- `ov=0` (before `757484b`): Metal FP16 `943.82 ms` (`4.79 MPx/s`).
- GPU alloc (`ov=32`): FP16 `134.4 MB` (arena `37.0 MB`, tiler `91.6 MB`), FP32 `172.8 MB` (arena `74.0 MB`).
- Profile (`11.46 ms/tile` FP16, `17.84 ms/tile` FP32): `winograd48` `10.23/15.73 ms` (`89.2%/88.1%`), `span_winograd_up` `0.40/1.00 ms`, `span_mix_add48` `0.42/0.64 ms`, `conv_1` `0.38/0.42 ms`.
- FP32 occupancy pass: `winograd48_f32` + `span_winograd_up_f32` K-tiled (`KT=24`, `15.7 KB`) → `1,795.03 → 1,430.82 ms` (`1.25×`, same-session baseline). Profile (`26.70 → 14.73 ms/tile`): `winograd48` `scratch=1` `12.75 → 8.05 ms`, `scratch=2` `7.51 → 4.35 ms`, `scratch=0` `0.95 → 0.66 ms`, `span_winograd_up` `1.12 → 0.53 ms`.

### SMoSR FP32 (`2x_enhancr_da_smosr_v1.safetensors`, `9798855404661.png`, `tile=256, batch=1, ov=0`)
Commit `757484b` (inherited `simdgroup_float8x8` upgrade in `shaders/common/winograd_48.metal`):

| Precision | MoltenVK | Metal v1 | Metal opt (`757484b`) | Speedup vs VK | Metal PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 4,678.31 ms (`0.96 MPx/s`) | 2,593.74 ms | **1,870.73 ms** (`2.41 MPx/s`) | **2.50×** | 91.33 dB (`1.0/255`) |

- FP32 occupancy pass: `winograd48_f32` K-tiled (`KT=24`, `15.7 KB`) → `1,826.48 → 1,563.31 ms` (`1.17×`, same-session baseline). Profile (`22.98 → 19.84 ms/tile`): `winograd48_96_tanh` `10.67 → 9.01 ms`, `winograd48` `9.32 → 7.98 ms`.

### ESRGAN (`models/mjn/`, `samples/mscale/lb-page-003.png` `900×1350`, `tile=256, batch=1`, even tiling)
Commits `9de12f0` / `2958358` / `36b8c46`:

**`2x-1300` (`overlap=32`)**

| Precision | MoltenVK | Metal v1 (`9de12f0`) | Metal opt (`2958358`) | Speedup vs VK | Metal PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 12,327.20 ms (`0.10 MPx/s`) | 4,526.92 ms | **4,063.13 ms** (`0.30 MPx/s`) | **3.03×** | 93.80 dB (`1.0/255`) |
| Mixed | 7,538.13 ms (`0.16 MPx/s`, `65.79 dB`) | 3,396.49 ms | **3,172.09 ms** (`0.38 MPx/s`) | **2.38×** | 65.35 dB (`2.0/255`) |
| FP16 | 6,262.41 ms (`0.19 MPx/s`, `52.72 dB`) | 3,368.03 ms | **3,181.13 ms** (`0.38 MPx/s`) | **1.97×** | 65.35 dB (`2.0/255`) |
| MPP (`tensor_ops=1`) | — | — | FP16: 4,417.55 ms / Mixed: 4,401.07 ms | — | 65.35 dB (`2.0/255`) |

- Effective Winograd throughput (`260.7 GFLOPs/tile`, body `240.8` + tail `19.9`): **1.54 TFLOPS** FP32 (`169.3 ms/tile`), **1.97 TFLOPS** FP16 (`132.2 ms/tile`).
- `ov=0` copy path (before `2958358`): Metal FP16 `2,974.67 ms` (`0.41 MPx/s`).
- Profile (before `2958358`): 23 RRDB blocks (`wino32` + `wino64`) are `92.2%` of tile time; tail `wino64` is `4.6%`, `hr_conv1` is `1.9%`.

**`4x-1300` (`overlap=48`)**

| Precision | MoltenVK | Metal v1 (`9de12f0`) | Metal opt (`2958358`) | Speedup vs VK | Metal PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 57,143.17 ms (`0.02 MPx/s`) | 21,277.45 ms | **18,531.77 ms** (`0.07 MPx/s`) | **3.08×** | 94.17 dB (`1.0/255`) |
| Mixed | — | 16,638.79 ms | **14,524.82 ms** (`0.08 MPx/s`) | — | 63.36 dB (`40.0/255`) |
| FP16 | — | 16,953.81 ms | **14,593.25 ms** (`0.08 MPx/s`) | — | 63.36 dB (`40.0/255`) |
| MPP (`tensor_ops=1`) | — | — | FP16: 20,099.46 ms (`0.06 MPx/s`) | — | 63.36 dB (`36.0/255`) |

- Note: `4x-1300` allocates full `tail_a`/`tail_b` (`250.2 MB` arena FP16, `429.8 MB` alloc at `240×224`).

### MoESR (`models/4x_dwtp_ds_moesr_v2.pth`, `samples/4x-test/image_001.jpg` `900×1350`, `tile=256, batch=1, ov=0`, even tiling)
Commits `5f62fcb` / `97d5436`:

| Precision | MoltenVK | Metal v1 (`5f62fcb`) | Metal opt (`97d5436`) | Speedup vs VK | Metal PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 25,780.35 ms (`0.05 MPx/s`) | 10,916.44 ms | **9,980.50 ms** (`0.12 MPx/s`) | **2.58×** | 94.50 dB (`1.0/255`) |
| Mixed | 16,648.75 ms (`0.07 MPx/s`, `43.20 dB`) | 8,670.54 ms | **8,566.91 ms** (`0.14 MPx/s`, warm `8,411 ms`) | **1.94×** | 42.66 dB (`mean 0.0326/255`) |
| FP16 | 13,413.18 ms (`0.09 MPx/s`, `35.50 dB`) | 8,678.32 ms | **8,315.60 ms** (`0.15 MPx/s`, best `8,283 ms`) | **1.61×** | **43.44 dB** (`mean 0.0303/255`) |
| MPP (`tensor_ops=1`) | — | — | FP16: 11,660.76 ms / Mixed: 11,643.69 ms | — | 41.97 / 41.95 dB (`mean 0.035/255`, `46.99 dB` vs MSL 3.1 FP16) |

*(MoESR's extreme FP16 outliers cap both VK and Metal around 42.5–43.4 dB; Metal FP16 beats VK FP16 by **+7.94 dB** because of FP32 `simdgroup_float8x8` accumulation.)*
- GPU arena (`240×240` FP16): `108.1 MB → 74.7 MB` after fused plain `MishGate` (before slight bump for `176→192` pad).
- Profile before `176→192` pad (`381.2 ms/tile` FP16): `64→352` `190.16 ms` (`49.9%`), `176→64` `106.06 ms` (`k16`, replaced by `192→64` `k32`), `gate_mish` dropped **`25.85 → 4.55 ms` (`5.68×`)**, `64→192` `18.86 ms`, `96→64` `9.46 ms`, `norm` `8.28 ms`, `64→256` `8.05 ms`, `gate_fused` `4.16 ms`.
- Effective throughput: ~`1.80 TFLOPS` FP16 / ~`1.50 TFLOPS` FP32.

### MoSR (`mosr_v2`, `mosr_l` k=17, `mosr_t` dim=48 DySample; `image_001.png` `900×1350`, `tile=512, batch=1, ov=0`)
All 3 variants fold the 8× GPS ensemble into one `3*s*s` conv, fuse `fc1` Winograd + `gate_split k0` via interleaved 4-ch `(g, v)` pairs, fuse `gate_split k1` directly into `mosr_dw_conv` (4-ch `half2` SoA FP16 / 2-ch `float2` `k=17` FP32 with `< 15 KB` TG mem), and use `simd_shuffle_xor` for LayerNorm.

| Model | Precision | MoltenVK | Metal v1 (`e05cf1a`) | Metal opt | Speedup vs VK | Metal PSNR vs VK FP32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mosr_v2` (`k=7, gps`) | FP32 | 13,130.47 ms | 5,661.29 ms | **4,276.28 ms** (`0.28 MPx/s`) | **3.07×** | 98.34 dB (`1.0/255`) |
| `mosr_v2` (`k=7, gps`) | Mixed | 7,192.24 ms | 3,871.96 ms | **3,332.23 ms** (`0.36 MPx/s`) | **2.16×** | 66.13 dB (`2.0/255`) |
| `mosr_v2` (`k=7, gps`) | FP16 | 5,706.86 ms | 4,041.06 ms | **3,386.40 ms** (`0.36 MPx/s`, best `3,345 ms`) | **1.68×** | 66.12 dB (`2.0/255`) |
| `mosr_l` (`k=17, gps`) | FP32 | — | 7,735.51 ms | **4,743.44 ms** (`0.26 MPx/s`) | — | 97.14 dB (`1.0/255`) |
| `mosr_l` (`k=17, gps`) | Mixed | 7,622.94 ms (`0.16 MPx/s`, `65.17 dB`) | 4,474.04 ms | **3,655.72 ms** (`0.33 MPx/s`) | **2.09×** | 64.54 dB (`3.0/255`) |
| `mosr_l` (`k=17, gps`) | FP16 | 6,583.53 ms | 4,534.12 ms | **3,660.93 ms** (`0.33 MPx/s`) | **1.80×** | 64.54 dB (`2.0/255`) |
| `mosr_t` (`k=7, dys`) | FP32 | 1,881.66 ms | 974.26 ms | **824.51 ms** (`1.47 MPx/s`, best `788 ms`) | **2.28×** | 100.68 dB (`1.0/255`) |
| `mosr_t` (`k=7, dys`) | Mixed | 1,239.58 ms (`0.98 MPx/s`, `70.77 dB`) | 732.32 ms | **701.94 ms** (`1.73 MPx/s`) | **1.77×** | 70.57 dB (`1.0/255`) |
| `mosr_t` (`k=7, dys`) | FP16 | 1,040.20 ms | 731.31 ms | **707.25 ms** (`1.72 MPx/s`, best `689 ms`) | **1.47×** | 70.57 dB (`1.0/255`) |

- Metal 4 MPP (`tensor_ops=1`, `shaders/mosr/mpp.metal` + `moesr_mpp_winograd_*`): `mosr_v2` FP16 `4,463.29 ms` / Mixed `4,511.08 ms` (`66.12/66.14 dB`, `2.0/255`), `mosr_l` FP16 `4,854.21 ms` / Mixed `4,794.61 ms` (`64.55/64.53 dB`, `3.0/255`), `mosr_t` FP16 `1,157.92 ms` / Mixed `1,148.38 ms` (`70.54/70.60 dB`, `1.0/255`).

- Key kernel wins (512×512 tile): `mosr_dw_conv_k17_f32` `517.39 → 143.85 ms` (**3.60×**, `1.62 TFLOPS`), `mosr_dw_conv_k17_f16` `144.95 → 92.57 ms` (**1.57×**, `2.51 TFLOPS`), `mosr_dw_conv_k7_f32` `106.81 → 65.50 ms` (**1.63×**), `mosr_winograd_fc1_k32_f16` `313.95 → 303.46 ms` (scalar `mish_f`), and both `mosr_gate_split` passes (`78 ms/tile` FP16, `157–163 ms/tile` FP32) eliminated completely.
- `mosr_v2` FP16 profile (`558.11 ms/tile`): `fc1` `303.46 ms` (`54.4%`), `fc2` `142.78 ms` (`25.6%`), `dw_k7` `34.41 ms` (`6.2%`), `norm` `32.22 ms` (`5.8%`, `~95 GB/s` DRAM-bound).
- Bug fixed in `e05cf1a`: `mosr/metal.rs::push_1x1` now checks exact divisibility (`cout % bn == 0 && m % bm == 0 && cin % 8 == 0`) before dispatching `gaterv3_gemm_direct_*`, falling back to `gaterv3_conv_*` for `mosr_t` `tail2` (`cout=48`) and non-multiple edge tiles.

### GateRV2 (`gater2_smooth` / `gater2_sharp`, `page-001.jpg` `1404×2000`, `tile=512, batch=1, ov=0`)
Commit `c417b00` + opt/MPP: reuses `gaterv3_gemm_direct_*` for 1×1 convs, `moesr_winograd_*` for all 8 `3×3` `scale_w` convs (`89.67 → 10.45 ms/tile` FP16, **8.58×**), dedicated FP32 pool/attention buffer, coalesced 8-SG `gaterv2_pool_project` (`22.17 → <5.3 ms/tile`), register-reduced `gaterv2_local_gate` (`12.07 → 7.41 ms/tile` FP16, **1.63×**), branchless unrolled `gaterv2_inception` (`19.28 → 19.08 ms/tile`), and `gaterv2_gemm_slice_f32_out_f16` (`6.28 → 2.46 ms/tile`, **2.55×**).

| Precision | MoltenVK | Metal v1 | Metal opt | Speedup vs VK | Metal PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 2,585.47 ms (`1.09 MPx/s`) | 3,200.29 ms | **2,280.61 ms** (`1.23 MPx/s`; `c417b00`: `2,276.49 ms`) | **1.13×** | 93.34 dB (`1.0/255`) |
| Mixed | 1,819.25 ms (`1.54 MPx/s`, `64.53 dB`) | 2,391.89 ms | **1,295.69 ms** (`2.17 MPx/s`; `c417b00`: `1,380.79 ms`) | **1.40×** | 64.51 dB (`1.0/255`) |
| FP16 | 1,690.28 ms (`1.66 MPx/s`, `62.99 dB`) | 2,403.19 ms | **1,289.21 ms** (`2.18 MPx/s`; `c417b00`: `1,390.16 ms`) | **1.31×** | 64.59 dB (`1.0/255`) |
| MPP (`tensor_ops=1`) | — | — | Mixed: 1,406.03 ms / FP16: 1,406.55 ms (`2.00 MPx/s`) | — | 64.50 / 64.59 dB (`1.0/255`) |

- `ov=16, tile=256` FP16 vs VK FP32: `64.72 dB` (`1.0/255`). `gater2_sharp` FP16 vs VK FP32: `64.65 dB` (`1.0/255`).
- FP16 profile (`120.0 → 108.60 ms/tile`): `inception` `19.08 ms` (`17.6%`), `moesr_winograd_k32` `10.34 ms` (`9.5%`), `local_gate` `7.41 ms` (`6.8%`), `norm k1` `6.51 ms` (`6.0%`), `512→1536` `6.18 ms` (`5.7%`), `pool_project` `5.26 ms` (`4.8%`), `gemm_slice_f32_out` `2.46 ms` (`2.3%`).
- MPP reuses `moesr_mpp_winograd_{k32,k16}_{f16,mixed}` (3×3) and `gaterv3_mpp_gemm_{64x128,64x64,64x32}_{f16,mixed}` (1×1) — zero new `.metal` files.

### GFISRv2 (`4x_wtp_MangaScale_GfisrV2.pth`, `image_001.png` `900×1350 → 3600×5400`, `tile=256, batch=1, ov=0`)
Commit `b06d72a` + MPP: reuses `fft_run_stockham` (with `packed_inverse` boundary parity), `moesr_winograd_*` for all 3×3 convs, and splits `gfisrv2_spectral` (`245.91 ms/tile`, `30.4 KB` TG mem, uncached inner-loop `param4`) into `gfisrv2_spec_norm` (`simd_shuffle_xor`) + `gfisrv2_spec_dw_gemm` (`simdgroup_float8x8`, `16 KB` TG mem, `6.26 ms/tile`).

| Precision | MoltenVK | Metal v1 | Metal opt | Speedup vs VK | Metal PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 10,652.25 ms (`0.11 MPx/s`) | 10,606.18 ms | **5,274.12 ms** (`0.23 MPx/s`) | **2.02×** | 77.80 dB (`6.0/255`, `mean 0.0011`) |
| Mixed | 7,547.51 ms (`0.16 MPx/s`, `43.21 dB`) | 9,970.13 ms | **4,602.74 ms** (`0.26 MPx/s`) | **1.64×** | 43.14 dB (`mean 0.2756`) |
| FP16 | 6,798.88 ms (`0.18 MPx/s`, `42.18 dB`) | 10,129.54 ms | **4,596.93 ms** (`0.26 MPx/s`) | **1.48×** | 43.13 dB (`mean 0.2760`) |
| MPP (`tensor_ops=1`) | — | — | Mixed: 6,980.96 ms / FP16: 7,044.94 ms (`0.17 MPx/s`) | — | 42.95 / 43.10 dB (`mean 0.2791 / 0.2769`) |

- FP16 profile (`198.42 ms/tile`): `48→256` Winograd `94.78 ms` (`47.8%`), `128→48` Winograd `39.88 ms` (`20.1%`), `gfisrv2_gate_f16` `20.96 ms` (`10.6%`), `gfisrv2_spec_dw_gemm` `6.26 ms` (`3.2%`).
- MPP reuses `moesr_mpp_winograd_{k32,k16}_{f16,mixed}` for all 3×3 convs — zero new `.metal` files.

### FDAT (`fdat_m_4x`, `fdat_m_2x` unshuffle, `fdat_xl_4x` 6 heads; `crop512.png` `512×512 → 2048×2048`, `tile=256, batch=1, ov=0`)
Shares `shaders/common/token_ops.metal` with DAT2 (1-simdgroup-per-token `simd_sum` LayerNorm and channel interact, coalesced spatial interact, 16×8 halo `token_depthwise` with 4-row/2-row vertical reuse at 11.52 KB TG mem, `simdgroup_matrix` `token_gram` and `fdat_window_attn` at 12.0 KB TG mem, clamped `tanh(clamp(z, -10, 10))` in `common/math.h::fast_gelu_f`). Reuses `gaterv3_gemm_direct_*` (with fused GELU / residual add for FFN `fc1`/`fc2`) and `gaterv3_mpp_gemm_*` (1×1), plus `moesr_winograd_*` / `moesr_mpp_winograd_*` (3×3 including folded transposed `up0`/`up1`).

| Precision | MoltenVK | Metal v1 (`e0a658e`) | Metal opt | Speedup vs VK | Metal PSNR vs VK FP32 | VK PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 3,217.77 ms (`0.08 MPx/s`) | 2,469.22 ms | **2,049.49 ms** (`0.13 MPx/s`) | **1.57×** | 80.96 dB (`1.0/255`) | ref |
| Mixed | 2,250.35 ms (`0.12 MPx/s`) | 1,356.30 ms | **1,110.28 ms** (`0.24 MPx/s`) | **2.03×** | 64.14 dB (`2.0/255`) | 64.16 dB (`2.0/255`) |
| FP16 | 2,009.60 ms (`0.13 MPx/s`) | 1,366.87 ms | **1,130.12 ms** (`0.23 MPx/s`) | **1.78×** | 64.13 dB (`2.0/255`) | 58.72 dB (`4.0/255`) |
| MPP (`tensor_ops=1`) | — | FP16: 1,483.37 ms | FP16: **1,363.30 ms** (`0.19 MPx/s`) | — | 64.14 dB (`2.0/255`) | — |

- Parity on `crop256.png` (`tile=128, ov=0`): `fdat_m_2x` (unshuffle) FP32 `79.63 dB` (`1.0/255`), FP16 `64.12 dB` (`1.0/255`); `fdat_xl_4x` (6 heads) FP32 `79.01 dB` (`1.0/255`), FP16 `62.99 dB` (`2.0/255`).
- FP16 profile (`tile=256`, `391.00 ms/tile` profiled / `~283 ms/tile` batched): `128→128` `105.91 ms` (`27.1%`), `128→256` `55.13 ms` (`14.1%`), `256→128` `50.64 ms` (`13.0%`), `token_depthwise` `32.88 ms` (`8.4%`, down from `41.49 ms`), `moesr_winograd_k32 128→128` `29.19 ms` (`7.5%`), `up0 128→512` `20.20 ms` (`5.2%`), `token_norm` `18.53 ms` (`4.7%`), `fdat_window_attn` `17.10 ms` (`4.4%`, down from `23.51 ms`), `token_apply` `14.76 ms` (`3.8%`), `token_gram` `5.84 ms` (`1.5%`).
- Checked `n64` vs `n128` for FDAT 1×1 direct GEMM: `n128` won (`1,110.28 / 1,130.12 ms` vs `1,126.43 / 1,145.82 ms`).

### DAT2 (`dat2_4x`, `crop256.png` `256×256 → 1024×1024`, `tile=128, batch=1, ov=0`)
Shares `shaders/common/token_ops.metal` with FDAT, adds `shaders/dat2/ops.metal` (FlashAttention-style `simdgroup_matrix` `8×32`/`32×8` shifted/unshifted window attention with `sg_p` aliased into `sg_s` and single KV buffer in FP32 to hold TG mem at **12.0 KB** in both FP16 and FP32, plus coalesced `simd_sum` `dat2_interact`). Fuses `dat2_gate` directly into `token_depthwise` (`op.offsets.y >= 0`), GELU into `fc1`, and scaled residual add into `proj` (`bi > 0`) / `fc2`. Reuses `gaterv3_gemm_direct_*` / `gaterv3_mpp_gemm_*` (1×1) and `moesr_winograd_*` / `moesr_mpp_winograd_*` (3×3). Uses `RESIDUAL_SCALE = 64.0` so Mixed/FP16 residuals fit in FP16.

| Precision | MoltenVK | Metal v1 (`e0a658e`) | Metal opt | Speedup vs VK | Metal PSNR vs VK FP32 | VK PSNR vs VK FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 2,253.51 ms (`0.03 MPx/s`) | 2,042.90 ms | **1,523.61 ms** (`0.04 MPx/s`) | **1.48×** | 87.62 dB (`1.0/255`) | ref |
| Mixed | 1,569.18 ms (`0.04 MPx/s`) | 1,052.96 ms | **848.00 ms** (`0.08 MPx/s`) | **1.85×** | 63.61 dB (`2.0/255`) | 64.19 dB (`2.0/255`) |
| FP16 | 1,415.06 ms (`0.05 MPx/s`) | 1,064.37 ms | **838.52 ms** (`0.08 MPx/s`) | **1.69×** | 63.62 dB (`2.0/255`) | 57.68 dB (`3.0/255`) |
| MPP (`tensor_ops=1`) | — | Mixed: 1,063.84 ms / FP16: 1,061.92 ms | FP16: **926.28 ms** (`0.07 MPx/s`) | — | 63.59 dB (`2.0/255`) | — |

- FP16 profile (`tile=128`, `210.30 ms/tile`, down from `224.17 ms`): `gaterv3_gemm_direct_n64 192→192 ×252` `102.25 ms` (`48.6%`, ~`2.98 TFLOPS`), `dat2_window_attn` `29.78 ms` (`14.2%`, down from `35.43 ms` after dropping `16.25 → 12.0 KB` TG mem), `moesr_winograd_k32 192→192` `15.54 ms` (`7.4%`), `token_depthwise` `14.08 ms` (`6.7%`, absorbed `7.59 ms` `dat2_gate`), `token_norm` `12.18 ms` (`5.8%`), `dat2_interact` `10.53 ms` (`5.0%`), `token_apply` `5.48 ms` (`2.6%`), `token_gram` `4.78 ms` (`2.3%`).
- Solid-tile check (`s0, s128, s255`): all finite and accurate after clamping `tanh` input in `common/math.h::fast_gelu_f` to `[-10.0, 10.0]`.

## 3. Optimizations Applied (What Worked)

1. **`simdgroup_float8x8` for FP32 Winograd** (`4cf16c1`, `757484b`):
   - Beat manual `float4` `dot()` and outer-product FMA handily on M4:
     - FiGSR `expand_f32`: `62.75 → 41.48 ms` (**1.51×**); `project_f32`: `40.11 → 27.80 ms` (**1.44×**).
     - SPAN `winograd48_f32`: `27.55 → 15.73 ms` (**1.75×**).
     - SMoSR FP32: `2,593.74 → 1,870.73 ms` (**1.39×**).
2. **10.5 KB (`≤ 16 KB`) threadgroup-memory occupancy sweet spot** (`2958358`, `5f62fcb`, `97d5436`):
   - Apple M1 (`Apple7`), M2 (`Apple8`), M3, and M4 (`Apple9`) all report `maxThreadgroupMemoryLength = 32 KB`. Crossing `16 KB` (`21–31.5 KB`) drops occupancy sharply on M4 (and lacks Dynamic Caching on M1/M2).
   - ESRGAN `KT` sweep (`2x-1300`):
     - FP16: `KT=16` (`5.2 KB`) = `3,938 ms`, **`KT=32` (`10.5 KB`) = `3,168 ms`**, `KT=64` (`21.0 KB`) = `5,376 ms`.
     - FP32: **`KT=16` (`10.5 KB`) = `4,051 ms`**, `KT=32` (`21.0 KB`) = `4,497 ms`.
   - MoESR `176→192` pad in FP16/Mixed: moving `project_full` from branchless `KT=16` (`5.2 KB`) to branchless `KT=32` (`10.5 KB`) dropped FP16 `9,047 → 8,316 ms` (`-8%`).
3. **4 SGs (`128` threads) × `N_BLOCKS=2` for `COUT=64` Winograd** (`2958358`):
   - ESRGAN `wino64` went from 8 SGs (256 threads, half idle during `B^T d B`) to 4 SGs sharing `V` loads across 2 `N=8` blocks: `-200 ms` (`-6%`) FP16/Mixed, `-30 ms` FP32.
4. **4-corner epilogue staging** (`2958358`, `36b8c46`):
   - Reuses `patch_raw` (and `V_raw` in MPP) to stage 4 corners per barrier instead of 1 (cuts epilogue barriers 4×).
5. **Zero-copy channel layouts & fused gates**:
   - FiGSR (`4cf16c1`): split `expand` output + fused `SiLU` + `OP_MUL_BRANCHES` eliminated `PackBranches`/`branches`/`gate`.
   - ESRGAN (`9de12f0`): reads `x[64]` and 32-ch growth planes directly with zero concat copy; fuses LeakyReLU / RDB / RRDB / body residuals.
   - MoESR (`97d5436`): fused plain `MishGate` directly into `moesr_winograd` epilogue (`exp_buf` `352 → 48` ch, `gate_mish` `25.85 → 4.55 ms`, `-33 MB` arena, `-936 ms` FP32).
6. **SPAN Winograd upsampler** (`757484b`): `span_winograd_up` (`48→16`, 2 SGs / 64 threads, zero 32-ch padding).
7. **Always-on GPS ensemble folding** (`mosr/metal.rs`, uncommitted): folds 8× ensemble `384→48` into one `3*s*s` conv.

### FP32 occupancy pass (K-tiling to ≤ 16 KB)
All FP16/Mixed kernels were already `≤ 15.7 KB`; the remaining FP32 Winograd kernels exceeded `16 KB` TG memory. Splitting the input channels into `KT`-channel passes (accumulating the inverse transform per pass, which is linear) brings them under `16 KB`:
- `common/winograd_48.metal` FP32 (SPAN & SMoSR): `31.5 KB` → `KT=24` (`15.7 KB`). SMoSR `1,826.48 → 1,563.31 ms` (`1.17×`), SPAN `1,795.03 → 1,430.82 ms` (`1.25×`).
- `span/ops.metal` `span_winograd_up_f32`: `31.5 KB` → `KT=24` (`15.7 KB`); `1.12 → 0.53 ms/tile`.
- `figsr/winograd.metal` `project_f32`: `26.2 KB` → `KT=16` (`10.5 KB`, 5 passes); `28.14 → 19.03 ms/tile`, FiGSR FP32 `11,147.78 → 10,130.14 ms` (`1.10×`).
- `figsr/winograd.metal` `expand_f32`: `21.0 KB`; `KT=16` (`10.5 KB`) regressed (`42.05 → 45.06 ms/tile`) and was reverted.
- `winograd48_f32` `KT=16` (`10.5 KB`, 3 passes) regressed vs `KT=24` (SMoSR `1,554 → 1,627 ms`), so `KT=24` is kept.
- `figsr_spatial_conv_f32` (`24.5 KB`) was left as-is: it already runs near the measured M4 FP32 peak (~`3.4 TFLOPS`), so occupancy is not the bottleneck.

## 4. Rejected Experiments (Do NOT Retry)

- **Manual `float4` `dot()` / outer-product FMA for FP32 Winograd**: ~`1.0 TFLOPS` vs `1.46–1.65+ TFLOPS` with `simdgroup_float8x8` on M4.
- **`KT=64` on ESRGAN FP16**: `21.0 KB` TG mem + lost unrolling → `3,168 → 5,376 ms` (**1.70× slower**).
- **`KT=16` on ESRGAN FP16**: `5.2 KB` TG mem, too many barriers/reloads → `3,168 → 3,938 ms`.
- **`4×6` tiles (`M_BLOCKS=3`, `15.1 KB`) on ESRGAN**: regressed both FP16 (`3,168 → 3,561 ms`) and FP32 (`4,051 → 4,409 ms`).
- **Nested `acc[N_BLOCKS][M_BLOCKS]` / `ms[4]` loops in ESRGAN Winograd**: regressed FP16 `3,168 → 3,751 ms` vs flat `acc0, acc1, m0..m3`.
- **`N_TILE=64` (`N_BLOCKS=2`) with `if (v1)` inside unrolled K loop in MoESR Winograd**: regressed FP16 `8,678 → 10,967 ms` and FP32 `10,916 → 13,995 ms`.
- **`TailK` branch (`if (k0 + k < cin)`) inside unrolled K loop in MoESR `176→64`**: regressed `106.06 → 124.04 ms`. Padding `176→192` to use branchless `KT=32` won cleanly instead.
- **`PROJ_KT=20` before `simdgroup_float8x8` on FiGSR `project_f32`**: regressed `47.46 → 63.08 ms` (under old non-SG path).
- **`KT=16` on FiGSR `expand_f32`**: `10.5 KB` TG mem, but 2 K-passes double the transform latency and barrier count → `42.05 → 45.06 ms/tile`. Keep `expand_f32` at `21.0 KB`.
- **`KT=16` on `winograd48_f32`**: `10.5 KB` TG mem, 3 passes → SMoSR `1,554 → 1,627 ms` vs `KT=24` (`15.7 KB`, 2 passes).
- **8 SGs on FiGSR `project_f16`**: `17.22 → 21.71 ms` (doubled `U` loads).
- **Removing `mv[]` array in FiGSR `expand_f16`**: `33.32 → 35.92 ms`.
- **FP16 accumulation (`simdgroup_half8x8` or non-`simdgroup_matrix` `half4`/`half2` ALU)**: M4 (`Apple9`) `simdgroup_half8x8` accumulators were **4.3× slower** (`155.62` vs `36.30 ms/batch` on GateRV3), and raw M4 vector ALU peak is effectively **1:1** (`peak_f32` `3.72 TFLOPS` vs `peak_f16` `3.89` / `peak_f16_x16` `3.92 TFLOPS`; `half4` GEMM matched `sg_n64` within 0–4% on DAT2/FDAT shapes while sacrificing 5–12 dB PSNR).
- **Auto-enabling `tensor_ops` when `supports_metal4 == true`**: `Apple9` (M4) reports `supports_metal4 = true` yet has no M5 neural accelerators, making MPP 1.3–1.7× slower on M4. Keep `metal:tensor_ops=1` opt-in until verified on `apple_family >= Some(10)` (M5+).

## 5. Key Architectural Decisions

- **Separate `mpp.metallib` from MSL 3.1 `shaders.metallib`**: base library targets `-std=metal3.1 -mmacosx-version-min=14.0`; MPP library targets `-std=metal4.0 -mmacosx-version-min=26.0` (writes empty placeholder with `cargo:warning` if unavailable).
- **Per-model MPP layout**: `shaders/<model>/mpp.metal` sharing `shaders/mpp/common.h`. All MPP kernels reuse the exact `U[16, Cout, Cin]` FP16 Winograd weight layout.
- **Keep `tensor_ops` opt-in**: parsed via `parse_tensor_ops` / validated via `check_tensor_ops` in `kernels/metal/winograd.rs` (default `false`).
- **Metal 3.1 vs Metal 4 MSL syntax**: Metal 3.1 rejects C++ lambdas (`error: lambda expressions are not supported in Metal`); use `static inline` helper functions in `.metal` files compiled under MSL 3.1.
- **Every `threadgroup_barrier` must stay outside simdgroup-varying `if (sg_valid)` returns** (fixed an early-return deadlock/corruption bug on MoESR `cout=16, 48`).
- **macOS CUDA/HIP auto-stubbing**: both crates compile cleanly on macOS with `KERNELS_STUBBED = true` and short-circuit runtime loading, so `cargo clippy` / `cargo test` work with `--no-default-features --features cuda,hip,vulkan,metal` and zero `PGRT_SKIP_*` env vars.
- **Profiling convention**: keep opt-in `PGRT_METAL_PROFILE=1` blocks in Metal sessions (`figsr`, `span`, `esrgan`, `moesr`). Note that per-op `submit_and_time` inflates totals ~15–20% over batched runtime due to CB boundary overhead.
- **FP16 accumulation**: deliberately NOT enabled by default for Metal Winograd because VK tests showed substantial accuracy loss (`SPAN`: `53.84 dB` vs Metal `61.49 dB`, `ESRGAN 2x`: `52.72 dB` vs Metal `65.35 dB`, `MoESR`: `35.50 dB` vs Metal `43.44 dB`).
- **Commit style**: short imperative sentence-case subject, no Conventional Commits prefix.

## 6. Environment & Commands

```bash
# Clippy & unit tests (no PGRT_SKIP_* env vars needed on macOS)
cargo clippy --no-default-features --features cuda,hip,vulkan,metal --all-targets
cargo test -p pemulih-gambar-rt --no-default-features --features cuda,hip,vulkan,metal --lib

# Release CLI build (Vulkan + Metal)
cargo build --release -p pemulih-gambar-cli --no-default-features --features vulkan,metal

# MoltenVK runtime env
export VULKAN_SDK="$HOME/VulkanSDK/1.4.363.1/macOS"
export DYLD_LIBRARY_PATH="$VULKAN_SDK/lib"
export XDG_DATA_HOME="$(mktemp -d)"

# Run notes: CLI expects PNG input and uses --tile-size / --batch-size
./target/release/pemulih-gambar-cli run --backend metal --precision fp16 \
  --kernel-option metal:tensor_ops=1 \
  --model <model.ummodel> --input <input.png> --output <out.png> \
  --tile-size 256 --batch-size 1 --overlap 0 --tiling even --warmup 1 --runs 2
```

Note: `output/` was wiped clean (~1.6 GB reclaimed) on 2026-12-26; source images remain under `samples/` (`samples/2x-test/9798855404661.jpg`, `samples/4x-test/image_001.jpg`, `samples/mscale/lb-page-003.png`).

## 7. Next Steps

1. ~~**Build, verify, benchmark, and optimize MoSR Metal** (done: `e05cf1a`, `0c5a3f5`, MPP `316c467`):~~
   - ~~Export `models/4x_umzi_digital_art_mosr_v2.pth`, `models/4x_umzi_digital_art_mosr_l.pth` (`k=17`), and `models/2x_umzi_digital_art_mosr_t.pth` (`dim=48, dys`).~~
   - ~~Run Metal vs MoltenVK (`fp32, mixed, fp16`, `tile=512, batch=1, overlap=0` on `samples/4x-test/image_001.jpg` → PNG) and verify PSNR.~~
   - ~~Check `mosr_dw_conv` (`k=7, k=17`) and `fc1` (`64→192`) / `fc2` (`96→64`) profile; consider fusing plain `MishGate` into `fc1` like MoESR (`97d5436`) if `gate_split` shows up hot.~~
   - ~~Add `shaders/mosr/mpp.metal` if desired.~~
2. ~~**Optional FP32 occupancy pass** on older kernels (`winograd_48` `KT=24`, `span_winograd_up_f32`, `figsr/winograd` `KT=16/20`) (done: see §3).~~
3. ~~**Add `shaders/moesr/mpp.metal`** for M5 if testing MoESR on M5 (done: `316c467`).~~
4. ~~**Remaining kernels**: `fdat`, `gaterv2`, `gfisrv2`, `dat2` (done: `c417b00`, `b06d72a`, `b69afbf`, `e0a658e`, `dcff71c`).~~
