# SMoSR implementation and baseline

Current state: CUDA `mixed` and `fp16` run fused Tensor Core kernels, described
in [the last section](#fused-tensor-core-convolutions-on-cuda) with current
CUDA and Vulkan numbers. Everything before it is history: the C++ paths under
`native/`, the cuDNN tuning of `mixed` and `fp16`, and the `tune_convolutions`,
`fuse_silu`, `--fuse-silu`, and `--native-library` recipes no longer apply.

The benchmark tables below preserve the measured results. The SMoSR output
directories and caches were removed after this round, so paths in the
historical sections mark where those runs wrote their artifacts. The
follow-up mixed-precision recipe exports a fresh package and regenerates
the reference, reports, and plan cache.

## Workload

Use `models/2x_enhancr_da_smosr_v1.safetensors` with batch size 1 and 256×256
input tiles. Use the three images in `samples/2x-test` for benchmarking and
testing. The baseline uses zero overlap and replicate padding on incomplete
tiles. Rendered pages are cropped to twice the source width and height.

## Checkpoint and implementation

Resselt 1.4.1 recognized the checkpoint as `SMoSR`. A CUDA FP32 forward on
`(1, 3, 256, 256)` returned finite `(1, 3, 512, 512)` output. The model has 48
feature channels, six multiplicative residual blocks arranged as 2 + 3 + 1,
and a 2× direct pixel-shuffle tail.

The exporter calls Resselt's FP32 eval-mode weight folding and writes family
5, schema 2. The weight section stores 22 padded OHWI filters and their biases
in FP32, each starting on a 256-byte boundary. The architecture and checkpoint
SHA-256 are separate sections. Legacy schema 1 packages stored FP16 weights
with FP32 biases and still run in mixed and FP16 sessions.

The native session in `native/kernels/smosr/` reflects two input pixels on each
edge, runs the RGB shortcut and six convolutional blocks, adds the skip over
the middle three blocks, concatenates the RGB shortcut with the final body
projection, then pixel-shuffles and crops. It uses the shared cuDNN graph
planner, selecting the first supported plan within its workspace cap. The
session supports host I/O, CUDA device enqueue, and optional CUDA graphs. The
reflection border is internal, so the session reports zero external tile
context and returns exactly `2H × 2W`.

Mixed mode uses FP32 RGB I/O, FP16 convolution weights and activation
storage, and FP32 convolution accumulation, biases, and pointwise
intermediates. The FP16 mode uses FP16 RGB I/O and convolution accumulation,
and rounds biases and separate pointwise intermediates to FP16. The optimized
FP16 session precomputes the rounded SiLU and tanh outputs from FP32 evaluations.
Reflection padding requires input height and width of at least three.

## Reproduce the baseline

Run from the repository root. This build used the local CUDA 13.0 NVRTC wheel
already extracted under `output/nvrtc-13.0`. If CUDA 13.0 NVRTC is installed in
the build environment, the `--nvrtc-root` argument is unnecessary.

```powershell
$env:PYTHONPATH = 'src'
$smosrPython = 'C:/Python314/python.exe'
$smosrModel = 'output/smosr-session/smosr.ummodel'
$smosrLibrary = 'output/smosr-session/native-win-final/umzi_native.dll'
& $smosrPython -m pemulih_gambar export models/2x_enhancr_da_smosr_v1.safetensors -o $smosrModel --kernel smosr
& $smosrPython scripts/build_native.py --arch sm_86 --nvrtc-root output/nvrtc-13.0/nvidia/cu13 --output output/smosr-session/native-win-final
& $smosrPython scripts/validate_smosr_session.py --model $smosrModel --library $smosrLibrary
foreach ($backend in @('fp32', 'inductor', 'rtx')) {
    & $smosrPython scripts/benchmark_architectures.py smosr $backend
}
foreach ($backend in @('native-mixed', 'native-fp16')) {
    & $smosrPython scripts/benchmark_architectures.py smosr $backend --native-model $smosrModel --native-library $smosrLibrary
}
```

The Windows sandbox could not read the file's inherited private tempfile
permissions after export. The benchmark used a byte-identical copy in the
same output directory named `smosr-benchmark.ummodel`. Both copies have
package digest `44dd41ad9af18d87774fc35ab4f6e140fac7ab538d320e3f16be5aebe8824f00`.

## Measurements

Reports and renders live in `output/architecture-baselines/smosr/batch-1/`.
Each report records checkpoint and image hashes and synchronized wall time
for every device-resident forward. Per-image latency is the sum of the tile
calls. Its ms/tile value is the mean of the individual calls. Each median is
across the three images. Host transfers, loading, compilation, warmup, and
rendering are outside the timed forward region. Native graph timing includes
its device-to-device staging copies.

PSNR uses raw RGB values before quantization with peak value 1. Pooled PSNR
uses the pixel-weighted mean squared error. SSIMULACRA2 compares the rendered
8-bit RGB PNGs. NVML samples device-wide usage at a requested 5 ms interval
during page inference. Its peak includes other GPU activity and can miss
shorter transients. WDDM did not expose per-process VRAM through NVIDIA SMI
on this machine. The JSON also records the background before backend setup,
PyTorch allocator peaks, and the native session's buffer sizes.

Measured on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB), driver 610.62,
Python 3.14.5, Resselt 1.4.1, Torch 2.15.0+cu132 with cuDNN 9.26,
Triton-Windows 3.9.0.post30, ONNX 1.23.2, ONNX Runtime 1.31.1, and TensorRT-RTX
provider 0.5.0. The RTX run used a fixed
batch-1 graph. The ORT execution profile showed only
`NvTensorRTRTXExecutionProvider`, with CPU and Python fallback disabled.
The early `samples/input` reports are archived separately under
`output/architecture-baselines/smosr-input-preliminary/`.

### Summary

| Backend | Total ms | Median ms/image | Median ms/tile | Pooled PSNR (dB) | Mean SSIMULACRA2 | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch CUDA FP32 | 6504.79 | 2092.00 | 26.96 | Reference | Reference | 1598.52 |
| TorchInductor FP16 | 2883.72 | 920.28 | 11.94 | 70.41 | 88.97 | 1575.58 |
| TensorRT-RTX FP16 | 1767.18 | 567.03 | 7.28 | 59.23 | 88.43 | 1603.45 |
| Native mixed | 2821.13 | 910.71 | 11.63 | 72.53 | 89.15 | 1520.06 |
| Native FP16 | 1879.52 | 599.82 | 7.77 | 61.80 | 88.69 | 1526.93 |

The native session reports 53.21 MiB of allocated inference buffers for mixed
precision and 51.34 MiB for FP16, including weights, activations, workspace,
and RGB staging buffers.

### Per image

| Image | Tiles | Backend | Inference ms | ms/tile | PSNR (dB) | SSIMULACRA2 | Peak VRAM (MiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `9798855404661.jpg` | 77 | Torch CUDA FP32 | 2092.00 | 27.17 | Reference | Reference | 1596.33 |
| `9798855404661.jpg` | 77 | TorchInductor FP16 | 912.69 | 11.85 | 70.28 | 87.78 | 1575.58 |
| `9798855404661.jpg` | 77 | TensorRT-RTX FP16 | 560.29 | 7.28 | 58.65 | 87.34 | 1603.45 |
| `9798855404661.jpg` | 77 | Native mixed | 895.71 | 11.63 | 72.23 | 88.04 | 1520.06 |
| `9798855404661.jpg` | 77 | Native FP16 | 598.52 | 7.77 | 61.31 | 87.56 | 1526.93 |
| `9798855424195.jpg` | 77 | Torch CUDA FP32 | 2040.65 | 26.50 | Reference | Reference | 1596.33 |
| `9798855424195.jpg` | 77 | TorchInductor FP16 | 920.28 | 11.95 | 71.46 | 89.32 | 1523.70 |
| `9798855424195.jpg` | 77 | TensorRT-RTX FP16 | 567.03 | 7.36 | 59.51 | 88.69 | 1603.45 |
| `9798855424195.jpg` | 77 | Native mixed | 910.71 | 11.83 | 73.58 | 89.53 | 1520.06 |
| `9798855424195.jpg` | 77 | Native FP16 | 599.82 | 7.79 | 62.31 | 89.00 | 1524.43 |
| `9798855444216.jpg` | 88 | Torch CUDA FP32 | 2372.14 | 26.96 | Reference | Reference | 1598.52 |
| `9798855444216.jpg` | 88 | TorchInductor FP16 | 1050.76 | 11.94 | 69.71 | 89.81 | 1523.70 |
| `9798855444216.jpg` | 88 | TensorRT-RTX FP16 | 639.86 | 7.27 | 59.57 | 89.26 | 1602.86 |
| `9798855444216.jpg` | 88 | Native mixed | 1014.72 | 11.53 | 71.96 | 89.87 | 1520.06 |
| `9798855444216.jpg` | 88 | Native FP16 | 681.18 | 7.74 | 61.84 | 89.52 | 1524.43 |

The synthetic checkerboard had the lowest PSNR of the stress tests. It scored
60.06 dB with Inductor, 48.31 dB with TensorRT-RTX, 49.89 dB with native mixed
precision, and 37.44 dB with native FP16.

## Verification

The session check compares a 65×79 crop from `9798855404661.jpg` against
Torch CUDA FP32, then checks bitwise equality between host, device,
direct, captured, and alternate-stream execution. It measured 69.25 dB in
mixed precision and 59.80 dB in FP16 for that crop. The standalone native CLI
matched the Python host path bit for bit in both modes. The session check
also verifies rejection of an input too small for reflection padding.

The benchmark covers all three full images, their center tiles, rectangular
tensors, flat values, border impulses, noise, and a checkerboard. TensorRT-RTX
checks use its fixed 256×256 input shape. The same Windows DLL also ran
GateRV3 and GFISRv2 smoke tests through the shared session API.

## Original native call trace

`Runner.measure` moves the tile to CUDA before timing. `DeviceSession`
describes the output, allocates an output tensor, and sends the two device
pointers and current Torch stream through `umzi_session_enqueue`.
`Session::prepare` returns after waiting for any prior submission when the
shape is already prepared. The captured path copies the input into its
staging buffer, replays `Session::forward`, and copies the output back to the
caller's device buffer. Direct dispatch binds the caller's pointers and
launches `forward` on the same stream. The host API uses the same forward
with host-to-device and device-to-host transfers at its boundary.

The forward packs and reflects input to NHWC, runs two shortcut convolutions
and six three-convolution blocks, runs the end projection and tail
convolution, then shuffles and crops. Each tile runs 22 cuDNN convolutions,
12 bias-plus-SiLU kernels, six gated residual kernels, and one middle skip
copy. See [session code](../../native/kernels/smosr/runner.cpp) and
[call adapter](../../scripts/reference/native_session.py).

### VRAM attribution

The trace used a 256×256 center tile from each of the three `samples/2x-test`
images. Each precision and dispatch mode ran in a fresh process. The same
NVML sampler as the baseline measured device-wide peaks at a requested
5 ms interval over 48 synchronized forward calls. Windows' per-process
dedicated memory counter was read at setup and after warming the tiles,
matched to the CUDA adapter by LUID. See the [NVML device queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
and [Windows GPU memory counter definitions](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/).

| CUDA Graph process or device measurement | Native FP16 (MiB) | Native mixed (MiB) |
| --- | ---: | ---: |
| NVML device-wide before CUDA initialization | 1361.70 | 1359.82 |
| NVML device-wide peak during forwards | 1514.32 | 1522.32 |
| Process dedicated after CUDA initialization | 62.67 | 62.67 |
| Process dedicated after shape preparation | 132.67 | 138.67 |
| Process dedicated after warming the tiles | 154.67 | 162.67 |
| Native session buffers | 51.34 | 53.21 |
| PyTorch allocator reserved after warming the tiles | 22.00 | 24.00 |

Dedicated process snapshots matched between graph and direct dispatch in
each precision. The native session counters account for weights,
activations, workspace, and RGB staging. The startup and warmed snapshots
also include CUDA and cuDNN resources and the benchmark caller.

### Activation buffer reuse

A 256×256 tile becomes 260×260 internally. All eight NHWC activations use
half storage and occupy 48.48 MiB in both precision modes. The 96-channel
projection alone occupies 12.38 MiB. The selected cuDNN plans require zero
workspace here. The 256 MiB plan-search cap is an upper bound on candidate
workspace.

The live buffers during a middle block's last convolution are the RGB
shortcut (16 channels), saved skip (48), current state (48), convolution
input (48), and projection output (96). They total 256 channels or
33.01 MiB. The existing allocations total 376 channels.

A liveness check confirmed that one 256-channel arena can hold the same
forward schedule. Packed RGB input can use the second SiLU buffer before
it is needed. The first SiLU and gate projection can use the same storage
because the second convolution finishes reading the first SiLU before the
gate projection begins. The tail concat can span the adjacent saved skip
and state slots after the end convolution finishes reading them.

The resulting estimate is **15.47 MiB saved per prepared session** at this
shape, lowering total native buffers to about 37.74 MiB mixed and 35.86 MiB
FP16. This is an allocation-layout estimate. The first implementation can
keep the same arithmetic and launches, then check graph/direct, host/device,
odd shapes, and bitwise baseline fidelity. That makes buffer reuse suitable
as the default once those checks pass.

### Latency targets

Low-overhead wall timings were collected with the profiler disabled. A
separate run traced 12 forwards per mode using CUPTI through Torch Profiler.
The raw per-call timings, Windows memory snapshots, NVML peaks, summary
JSON, and Chrome traces are under `output/smosr-session/trace/`. The local
probe used `output/smosr-session/profile_smosr_trace.py` with `PYTHONPATH`
set to `src;scripts` and arguments `<mixed|fp16> <graph|direct>`.

| CUDA Graph stage | Native FP16 (ms/tile) | Native mixed (ms/tile) |
| --- | ---: | ---: |
| Median synchronized wall time | 7.82 | 11.49 |
| cuDNN convolutions in CUPTI trace | 5.80 | 11.13 |
| Bias and SiLU in CUPTI trace | 1.40 | 1.46 |
| Gated residual in CUPTI trace | 0.93 | 0.95 |
| Middle skip copy in CUPTI trace | 0.07 | 0.07 |
| Graph input and output staging in CUPTI trace | 0.02 | 0.05 |

CUPTI rows are averages from instrumented calls, collected separately
from the wall measurements. The 12 48→48 and six 48→96 3×3 convolutions
account for about 94–95% of cuDNN time in both precisions. Those shapes are
the first targets for timing alternate cuDNN plans under a workspace cap.
Bias and SiLU fusion is the next steady-state target, with checks for the
existing rounding and the checkerboard case. Staging and the skip copy
account for roughly 0.1 ms combined on this GPU.

Cold plan setup for the captured sessions took 1.73 s in FP16 and 2.36 s
in mixed precision. The shared planner gathers and deduplicates every
supported candidate even though SMoSR selects the first one. An early exit
after finding that plan is the first cold-start experiment. See [plan selection](../../native/kernels/smosr/runner.cpp#L117)
and [candidate enumeration](../../native/common/cudnn_conv_plan.h#L130).

## Optimization runs

Keep the original Windows DLL and Torch FP32 output as controls. Implement
activation reuse, remove the middle skip copy by swapping state buffers, and
stop at the first heuristic plan on the default path. Test packed half2
pointwise kernels against the original native outputs. Benchmark optional
plan tuning for the 48→48 and 48→96 convolutions with zero and bounded
workspace. Keep any measured precision or workspace tradeoff explicit.

The first tile screen retained the original output with the arena and
half2 kernels. Timing was 7.68 → 7.28 ms for FP16 and 11.25 → 10.96 ms for
mixed. Timing zero-workspace convolution candidates reduced mixed to
9.36 ms and changed its checkerboard PSNR from 49.89 to 49.78 dB. The same
search in FP16 took 7.54 ms and raised checkerboard PSNR to 44.25 dB.
Caps of 32, 64, 128, and 256 MiB increased tuning scratch without a further
speedup in this screen. The raw results are in
`output/smosr-session/screen-native-optimized.json`.

The second build fused the final middle skip into the gate and packed concat
in half2 pairs. It used FP16 SiLU and tanh tables generated with the original
device functions for all 65,536 half bit patterns. The tables cost 256 KiB per
FP16 session and keep half rounding at the same points. Both precisions
matched the original outputs on the three center tiles and checkerboard in
`output/smosr-session/screen-native-lut.json`. The final build explicitly
rounds the FP16 gated product before adding the middle skip.

The default planner returns its first supported plan before serializing or
timing candidates. `tune_convolutions=1` stays opt-in since it adds setup time
and can select a plan with different rounding. The shipped tuner searches
only zero-workspace engines for the 48→48 and 48→96 convolutions. See the
[cuDNN engine heuristics and autotuning documentation](https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html).

### Reproduce the optimized run

From the repository root, use the exported package and original Windows
DLL from the baseline. The benchmark keeps its matching Torch FP32 reference
and writes separate reports for each native tag.

```powershell
$env:PYTHONPATH = 'src'
$smosrPython = 'C:/Python314/python.exe'
$smosrModel = 'output/smosr-session/smosr-benchmark.ummodel'
$controlLibrary = 'output/smosr-session/native-win-final/umzi_native.dll'
$optimizedLibrary = 'output/smosr-session/native-optimized-final/umzi_native.dll'
& $smosrPython scripts/build_native.py --arch sm_86 --nvrtc-root output/nvrtc-13.0/nvidia/cu13 --output output/smosr-session/native-optimized-final
& $smosrPython scripts/validate_smosr_session.py --model $smosrModel --library $optimizedLibrary --baseline-library $controlLibrary
foreach ($backend in @('native-fp16', 'native-mixed')) {
    & $smosrPython scripts/benchmark_architectures.py smosr $backend --native-model $smosrModel --native-library $controlLibrary --native-tag control
    & $smosrPython scripts/benchmark_architectures.py smosr $backend --native-model $smosrModel --native-library $optimizedLibrary --native-tag optimized
}
& $smosrPython scripts/benchmark_architectures.py smosr native-mixed --native-model $smosrModel --native-library $optimizedLibrary --native-tag optimized-tuned --tune-convolutions
```

### Final full-page results

FP16 and mixed defaults matched the original native build byte for byte on
all 242 image tiles and all stress fixtures. Host, direct, captured, and
alternate-stream checks passed. Every benchmark used the same three
`samples/2x-test` images, batch 1, 256×256 tiles, and zero overlap.

| Variant | Total ms | Median ms/image | Median ms/tile | PSNR (dB) | Mean SSIMULACRA2 | First plans (ms) | Native buffers (MiB) | NVML peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 control | 1890.42 | 601.25 | 7.81 | 61.80 | 88.69 | 1776.95 | 51.34 | 1532.82 |
| FP16 optimized | 1804.30 | 578.09 | 7.44 | 61.80 | 88.69 | 109.15 | 36.11 | 1504.63 |
| Mixed control | 2828.26 | 904.06 | 11.70 | 72.53 | 89.15 | 2384.31 | 53.21 | 1533.19 |
| Mixed optimized | 2725.85 | 896.22 | 11.31 | 72.53 | 89.15 | 191.80 | 37.74 | 1511.94 |
| Mixed optimized + tuning | 2227.71 | 717.50 | 9.26 | 72.53 | 89.12 | 1452.63 | 37.74 | 1507.19 |

Default tile latency dropped 4.7% in FP16 and 3.4% in mixed.
The tuned mixed run cut tile latency 20.9% from the control and kept zero
cuDNN workspace. The activation arena is 33.01 MiB in both precisions.
The FP16 native buffer total includes the 256 KiB of activation tables.
NVML peaks represent device-wide usage during page inference.

The tuned mixed run used a different engine and changed the checkerboard
from 49.89 to 49.78 dB. It retained essentially the same page PSNR and
SSIMULACRA2 on this set. Tuning happens at shape preparation and adds cold
latency, so the default is the faster startup path.

| Image | Variant | Inference ms | ms/tile | PSNR (dB) | SSIMULACRA2 | NVML peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `9798855404661.jpg` | FP16 control | 600.56 | 7.80 | 61.31 | 87.56 | 1532.82 |
| `9798855404661.jpg` | FP16 optimized | 571.58 | 7.42 | 61.31 | 87.56 | 1504.63 |
| `9798855404661.jpg` | Mixed control | 894.35 | 11.61 | 72.23 | 88.04 | 1533.19 |
| `9798855404661.jpg` | Mixed optimized | 834.62 | 10.84 | 72.23 | 88.04 | 1511.94 |
| `9798855404661.jpg` | Mixed optimized + tuning | 695.40 | 9.03 | 72.23 | 88.06 | 1507.19 |
| `9798855424195.jpg` | FP16 control | 601.25 | 7.81 | 62.31 | 89.00 | 1532.63 |
| `9798855424195.jpg` | FP16 optimized | 578.09 | 7.51 | 62.31 | 89.00 | 1504.63 |
| `9798855424195.jpg` | Mixed control | 904.06 | 11.74 | 73.58 | 89.53 | 1533.19 |
| `9798855424195.jpg` | Mixed optimized | 896.22 | 11.64 | 73.58 | 89.53 | 1505.19 |
| `9798855424195.jpg` | Mixed optimized + tuning | 717.50 | 9.32 | 73.58 | 89.47 | 1507.19 |
| `9798855444216.jpg` | FP16 control | 688.62 | 7.83 | 61.84 | 89.52 | 1532.63 |
| `9798855444216.jpg` | FP16 optimized | 654.63 | 7.44 | 61.84 | 89.52 | 1504.63 |
| `9798855444216.jpg` | Mixed control | 1029.86 | 11.70 | 71.96 | 89.87 | 1533.19 |
| `9798855444216.jpg` | Mixed optimized | 995.01 | 11.31 | 71.96 | 89.87 | 1505.19 |
| `9798855444216.jpg` | Mixed optimized + tuning | 814.81 | 9.26 | 71.96 | 89.83 | 1507.19 |

The full reports and rendered outputs are under
`output/architecture-baselines/smosr/batch-1/`. Each report includes
the original checkpoint and library hashes, the first shape preparation
times, and every synchronized tile timing and coordinate.

### Optimized FP16 trace

The final build's CUPTI rerun measured 1.02 ms per tile for SiLU and 0.10 ms
for concat, down from 1.40 ms and 0.20 ms in the original trace. The middle
skip copy and separate add are gone. The two dominant convolution shapes
still account for most GPU time. Windows dedicated memory for the warmed
trace process was 126.67 MiB, down from 154.67 MiB in the original trace.
The raw trace and summary are under `output/smosr-session/trace/` with the
prefix `fp16-graph-native-optimized-final`.

## Pickup

Use the optimized default as the bitwise control for further changes. The
largest remaining latency target is the FP16 48→48 and 48→96 3×3 convolution
pair. The engine sweep gave no FP16 speed gain. A convolution epilogue that
applies SiLU at the same rounding points is the next fusion experiment.

## Native FP32 and further optimization

Export the folded weights as FP32 in SMoSR schema 2. Preserve inference from
schema 1 in mixed and FP16, and convert schema 2 weights at session open for
those two modes. Use the same activation arena and forward schedule with
FP32 storage and cuDNN engines that preserve FP32 inputs and accumulation.
Measure this baseline before testing alternate engine selection and fusion.

The initial NHWC native FP32 baseline ran at 26.89 ms/tile, scored 141.90 dB
raw PSNR, and reserved 37.73 MiB of cuDNN workspace. Timing only zero-workspace
engines for the two hot convolution shapes slowed it to 51.83 ms/tile.
Those full runs are `native-fp32-strict` and `native-fp32-strict-tuned` under
`output/architecture-baselines/smosr/batch-1/`.

The NCHW layout, following the GFISRv2 FP32 path, reached 20.56 ms/tile
in the center-tile screen and used 0.44 MiB of workspace. Timing FP32 engines
within the heuristic workspace budget took 20.86 ms/tile. The final FP32
path uses the NCHW heuristic plans and rejects engines marked as Tensor Core,
input down-conversion, or reduced-precision reduction. See the [cuDNN engine
numerical notes](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html).

Bias and SiLU fusion found no zero-workspace FP32 plan. Mixed fusion ran at
11.43 ms/tile versus 10.92 ms unfused. With convolution tuning active, it
ran at 10.18 ms versus 9.26 ms unfused. The fused experiment and FP32 tuning
are recorded in `output/smosr-session/screen-native-fp32-nchw.json`.

### Reproduce the native FP32 run

Run from the repository root with the same Torch FP32 reference from the
original benchmark. The `--baseline-model` argument points at the original
schema 1 package for bytewise validation of mixed and FP16.

```powershell
$env:PYTHONPATH = 'src'
$smosrPython = 'C:/Python314/python.exe'
$model = 'output/smosr-session/smosr-schema2.ummodel'
$legacyModel = 'output/smosr-session/smosr-benchmark.ummodel'
$library = 'output/smosr-session/native-fp32-final/umzi_native.dll'
$legacyLibrary = 'output/smosr-session/native-optimized-final/umzi_native.dll'
& $smosrPython -m pemulih_gambar export models/2x_enhancr_da_smosr_v1.safetensors -o $model --kernel smosr
& $smosrPython scripts/build_native.py --arch sm_86 --nvrtc-root output/nvrtc-13.0/nvidia/cu13 --output output/smosr-session/native-fp32-final
& $smosrPython scripts/validate_smosr_session.py --model $model --library $library --baseline-model $legacyModel --baseline-library $legacyLibrary
& $smosrPython scripts/benchmark_architectures.py smosr native-fp32 --native-model $model --native-library $library --native-tag nchw
```

In the Windows sandbox, testing used the byte-identical copy
`output/smosr-session/smosr-schema2-benchmark.ummodel`. The package digest is
`5719c5a1ebb6eb06752a51542655e98531f327c5eca60d0b7f8cd7700df90181`.

### Full-page FP32 results

All runs used the same three `samples/2x-test` images, batch 1, 256×256
input tiles, and zero overlap. The final native NCHW session used strictly
FP32 convolution and pointwise math. Its raw output had zero error on all
three pages and its rendered PNG files were byte-identical to the Torch
FP32 renders.

| Backend | Total ms | Median ms/image | Median ms/tile | PSNR (dB) | Mean SSIMULACRA2 | cuDNN workspace (MiB) | Native buffers (MiB) | NVML peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch CUDA FP32 | 6504.79 | 2092.00 | 26.96 | Reference | Reference | — | — | 1598.52 |
| Native FP32 NHWC control | 6508.67 | 2083.34 | 26.89 | 141.90 | 90.91 | 37.73 | 109.45 | 1566.94 |
| Native FP32 NCHW | 4969.09 | 1589.23 | 20.52 | ∞ (zero error) | 100.00 | 0.44 | 72.16 | 1553.50 |

The NCHW path reduced median tile latency 23.7% from the NHWC control.
On the 8-bit PNGs, the NHWC control differed from Torch in 507–682 pixels
per image, each by at most one channel level. Raw PSNR and rendered
SSIMULACRA2 use separate representations.

| Image | NCHW inference ms | NCHW ms/tile | PSNR (dB) | SSIMULACRA2 | NVML peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `9798855404661.jpg` | 1574.15 | 20.44 | ∞ (zero error) | 100.00 | 1553.50 |
| `9798855424195.jpg` | 1589.23 | 20.64 | ∞ (zero error) | 100.00 | 1553.50 |
| `9798855444216.jpg` | 1805.71 | 20.52 | ∞ (zero error) | 100.00 | 1553.50 |

The graph, direct, host, and alternate-stream paths agreed on the 65×79
crop. The 3×3 minimum input returned a 6×6 image. The three center tiles and
checkerboard matched Torch byte for byte with `NVIDIA_TF32_OVERRIDE` unset.
Mixed and FP16 from schema 2 matched the prior native schema 1
build bitwise on all 242 benchmark tiles and all stress fixtures.
The 128×160 FP32 stress tensor scored 131.95 dB. See
`output/architecture-baselines/smosr/batch-1/native-fp32-nchw/report.json`
for every tile timing, per-image scores, and plan setup measurements.

## Matched TensorRT-RTX comparison

Compare native and TensorRT-RTX FP32 and FP16 on the same three 2× test pages.
Use CUDA Graphs, synchronized device-resident tiles, and fresh cache paths
for the FP32 engine. Build the FP32 ONNX graph from the original weights with
`NVIDIA_TF32_OVERRIDE=0`, verify TensorRT-RTX node placement, and keep the
Torch FP32 raw arrays and PNGs as the fidelity reference.

The RTX FP32 graph has FLOAT inputs, outputs, and weights. The exported
graph was also checked for reduced-precision casts and constants. ONNX
Runtime profiled every executed node on `NvTensorRTRTXExecutionProvider`.
The FP32 comparison disables TF32 before creating either CUDA session.
See [NVIDIA's precision controls](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html).

Both backends reuse their device input and output. The timer includes
graph replay and synchronization. Native graph staging still copies to and
from its fixed CUDA graph addresses inside that interval.

### FP16 optimization

The CUPTI trace attributed about 4.9 ms per tile to cuDNN convolutions,
0.94 ms to the 12 SiLU kernels, and 0.92 ms to the six gated residuals.
The default FP16 path now uses 128-thread blocks and read-only lookup loads
for those two pointwise kernels. It retains the same lookup bits and half
arithmetic, so the change needs no kernel option.

128-bit vector loads made SiLU faster and the gate slower, saving roughly
0.01 ms/tile across the three pages. Approximate SiLU and tanh saved about
0.06 ms/tile across those pages and changed numeric output. With readback
over three passes, approximate activations measured 7.123 ms/tile by median
page average, versus 7.179 for the lookup build and 7.213 for TensorRT-RTX.
The speed difference was too small to add a precision option. The timing
and fidelity are in
`output/smosr-session/paired-native-fp16-vector/report.json` and
`output/smosr-session/paired-native-fast-activations-readback/report.json`.

An interleaved full-page run rotated the starting backend each tile. It
used the same prepared inputs for TensorRT-RTX, the new FP16 kernel, and
the previous native binary. Each cell shows summed inference time and the
mean of the independently synchronized tile calls.

| Image | Tiles | TensorRT-RTX FP16 ms / ms per tile | Previous native FP16 ms / ms per tile | New native FP16 ms / ms per tile |
| --- | ---: | ---: | ---: | ---: |
| `9798855404661.jpg` | 77 | 553.63 / 7.190 | 550.64 / 7.151 | 549.07 / 7.131 |
| `9798855424195.jpg` | 77 | 562.50 / 7.305 | 555.80 / 7.218 | 551.34 / 7.160 |
| `9798855444216.jpg` | 88 | 637.08 / 7.239 | 630.63 / 7.166 | 627.55 / 7.131 |
| Median | | 562.50 / 7.239 | 555.80 / 7.166 | 551.34 / 7.131 |

Across all 242 calls, median tile latency was 7.167 ms for TensorRT-RTX,
7.093 ms for the previous native kernel, and 7.085 ms for the new kernel.
The trace and every tile sample are under
`output/smosr-session/paired-native-fp16-lookup/`.

With output readback and the usual NVML sampler, three interleaved passes
were effectively tied. TensorRT-RTX and native measured 7.048 and 7.055
ms/tile by median page average, and 6.972 and 6.984 ms by median of all
726 tile calls per backend. This follow-up is under
`output/smosr-session/paired-native-fp16-lookup-readback/`.

A second vector experiment used 128-bit SiLU and 64-bit gate loads. In
three interleaved passes with readback, it took 7.109 ms/tile by median
page average, versus 7.107 for the simpler lookup build and 7.186 for
TensorRT-RTX. In separate processes, the vector build took 7.393 ms/tile
and RTX took 7.247. The simpler lookup build remains the default.
See `output/smosr-session/paired-native-fp16-wide-readback/report.json`
and the `native-fp16-wide-match` and `rtx-after-wide` reports.

### Full-page fidelity, latency, and GPU memory

These separate runs used an RTX 3050 Laptop GPU with driver 610.62 and
the ONNX Runtime TensorRT-RTX plugin 0.5.0. Each image contributes its 77
or 88 independently timed batch-1 calls. The image median covers each
page's summed inference time. The tile median covers all 242 samples.
The NVML peak is device-wide. The peak delta uses the CUDA-initialized
snapshot taken just before setting up each backend.

| Backend | Total ms | Median ms/image | Median ms/tile | Median page mean ms/tile | PSNR (dB) | Mean SSIMULACRA2 | NVML peak MiB | Peak delta MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TensorRT-RTX FP32 | 9655.43 | 3091.76 | 39.55 | 40.12 | 100.64 | 89.39 | 1512.50 | 202 |
| Native FP32 | 4998.44 | 1602.65 | 20.37 | 20.68 | ∞ (zero error) | 100.00 | 1403.13 | 102 |
| TensorRT-RTX FP16 | 1708.47 | 550.32 | 6.75 | 7.03 | 59.23 | 88.43 | 1471.25 | 160 |
| Native FP16 | 1768.78 | 565.05 | 7.00 | 7.31 | 61.80 | 88.69 | 1374.82 | 72 |

| Image | Backend | Inference ms | Mean ms/tile | Median ms/tile | PSNR (dB) | SSIMULACRA2 | NVML peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `9798855404661.jpg` | TensorRT-RTX FP32 | 3032.74 | 39.39 | 39.26 | 99.73 | 88.30 | 1512.50 |
| `9798855404661.jpg` | Native FP32 | 1575.85 | 20.47 | 20.29 | ∞ | 100.00 | 1403.13 |
| `9798855404661.jpg` | TensorRT-RTX FP16 | 541.19 | 7.03 | 6.77 | 58.65 | 87.34 | 1471.25 |
| `9798855404661.jpg` | Native FP16 | 562.87 | 7.31 | 6.98 | 61.31 | 87.56 | 1374.82 |
| `9798855424195.jpg` | TensorRT-RTX FP32 | 3091.76 | 40.15 | 39.65 | 100.91 | 89.74 | 1509.88 |
| `9798855424195.jpg` | Native FP32 | 1602.65 | 20.81 | 20.41 | ∞ | 100.00 | 1403.13 |
| `9798855424195.jpg` | TensorRT-RTX FP16 | 550.32 | 7.15 | 6.73 | 59.51 | 88.69 | 1462.82 |
| `9798855424195.jpg` | Native FP16 | 565.05 | 7.34 | 7.08 | 62.31 | 89.00 | 1374.82 |
| `9798855444216.jpg` | TensorRT-RTX FP32 | 3530.93 | 40.12 | 39.65 | 101.41 | 90.13 | 1509.88 |
| `9798855444216.jpg` | Native FP32 | 1819.94 | 20.68 | 20.38 | ∞ | 100.00 | 1401.38 |
| `9798855444216.jpg` | TensorRT-RTX FP16 | 616.97 | 7.01 | 6.74 | 59.57 | 89.26 | 1462.82 |
| `9798855444216.jpg` | Native FP16 | 640.86 | 7.28 | 7.00 | 61.84 | 89.52 | 1373.13 |

Native FP32 reduced median page-average tile latency by 48.5%. The
separate FP16 run favored TensorRT-RTX by 0.28 ms/tile. Native FP16 matched
the previous native DLL byte for byte on all 242 tiles and stress inputs.
The FP16 advantage varied by run order and timing protocol.

### Reproduce the separate runs

Use the same schema 2 package and untouched Torch FP32 results as above.
The RTX runs each export a fixed-shape ONNX graph. The FP32 engine uses a
separate cache from the FP16 engine. `--tag` saves each run separately.

```powershell
$env:PYTHONPATH = 'src'
$smosrPython = 'C:/Python314/python.exe'
$model = 'output/smosr-session/smosr-schema2-benchmark.ummodel'
$library = 'output/smosr-session/native-fp16-lookup/umzi_native.dll'
& $smosrPython scripts/build_native.py --arch sm_86 --nvrtc-root output/nvrtc-13.0/nvidia/cu13 --output output/smosr-session/native-fp16-lookup
& $smosrPython scripts/benchmark_architectures.py smosr rtx-fp32
& $smosrPython scripts/benchmark_architectures.py smosr rtx --tag matched
& $smosrPython scripts/benchmark_architectures.py smosr native-fp32 --native-model $model --native-library $library --tag matched
& $smosrPython scripts/benchmark_architectures.py smosr native-fp16 --native-model $model --native-library $library --tag matched
```

## 512 and 1024 tile sweep

Use batch 1, zero overlap, and the same three `samples/2x-test` images.
Keep the 256-pixel runs as the comparison point. Generate a Torch CUDA FP32
reference at each new size before benchmarking TorchInductor FP16,
TensorRT-RTX FP16 and FP32, and the native FP32, FP16, and mixed modes.
Include the existing opt-in mixed convolution tuner. Use the same native
library and schema 2 package as in the 256-pixel comparison.

Fidelity uses the same-size Torch FP32 output. Compare the three Torch
references separately to see how the tile grid affects the rendered page.
Record synchronized forward latency, native buffer totals, and NVML peak
above the pre-setup snapshot. Save reports and graphs in separate
`tile-512` and `tile-1024` directories under `batch-1`.

The two 1733×2600 images and the 1812×2600 image used 77, 77, and 88 tiles
at 256. They each use 24 tiles at 512 and six at 1024. Both larger sizes
submit 18.87 million input pixels across the set, 19.0% more than the 256
grid's 15.86 million, because the benchmark pads the right and bottom tiles
to the fixed input size.

Native FP16 finished at both sizes. The median page took 668 ms at 512
and 670 ms at 1024, versus 565 ms at 256. Native buffers grew from
36.11 MiB at 256 to 138.74 MiB at 512 and 547.24 MiB at 1024. The 1024
native FP32 run fit in the GPU's memory and produced small raw differences
from same-size Torch FP32. See the fidelity scores below.

### Results

GeForce RTX 3050 Laptop GPU, 4 GiB, driver 610.62. The timer measures
synchronized forward calls. The page median uses summed inference time
from each image, and the tile median uses all 72 or 18 individual calls.
NVML reports the device-wide page peak and its increase above the
CUDA-initialized reading before backend setup. Native buffers are the
sum of weights, activations, workspace, and RGB staging from the session.

| Tile | Backend | Total ms | Median ms/image | Median ms/tile | Median page mean ms/tile | PSNR (dB) | Mean SSIMULACRA2 | NVML peak MiB | NVML delta MiB | Native buffer MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Torch CUDA FP32 | 7114.59 | 2372.26 | 98.27 | 98.84 | Ref. | Ref. | 1676.04 | 452 | — |
| 512 | TorchInductor FP16 | 3163.25 | 1053.39 | 42.26 | 43.89 | 70.41 | 88.97 | 1425.97 | 204 | — |
| 512 | TensorRT-RTX FP16 | 1751.98 | 586.09 | 23.90 | 24.42 | 59.26 | 88.51 | 1518.16 | 296 | — |
| 512 | TensorRT-RTX FP32 | 11124.29 | 3718.85 | 152.91 | 154.95 | 100.64 | 89.45 | 1695.97 | 474 | — |
| 512 | Native FP16 | 1996.92 | 668.02 | 27.26 | 27.83 | 61.79 | 88.72 | 1398.16 | 176 | 138.74 |
| 512 | Native mixed | 3060.27 | 1026.07 | 41.63 | 42.75 | 72.52 | 89.10 | 1402.16 | 180 | 145.99 |
| 512 | Native mixed, tuned | 2549.84 | 849.25 | 34.69 | 35.39 | 72.52 | 89.04 | 1404.16 | 182 | 145.99 |
| 512 | Native FP32 | 5593.80 | 1861.90 | 77.25 | 77.58 | ∞ | 100.00 | 1528.16 | 306 | 278.49 |
| 1024 | Torch CUDA FP32 | 7051.37 | 2348.09 | 390.10 | 391.35 | Ref. | Ref. | 2907.97 | 1686 | — |
| 1024 | TorchInductor FP16 | 3058.43 | 1030.46 | 165.71 | 171.74 | 70.41 | 88.98 | 2378.39 | 798 | — |
| 1024 | TensorRT-RTX FP16 | OOM | — | — | — | — | — | — | — | — |
| 1024 | TensorRT-RTX FP32 | OOM | — | — | — | — | — | — | — | — |
| 1024 | Native FP16 | 2011.53 | 670.11 | 110.56 | 111.69 | 61.93 | 88.72 | 1877.97 | 656 | 547.24 |
| 1024 | Native mixed | 2994.35 | 1004.74 | 162.66 | 167.46 | 72.52 | 89.08 | 1871.97 | 650 | 576.99 |
| 1024 | Native mixed, tuned | 2577.62 | 863.14 | 139.94 | 143.86 | 72.52 | 89.05 | 2204.02 | 704.93 | 576.99 |
| 1024 | Native FP32 | 5575.96 | 1862.98 | 307.97 | 310.50 | 129.68 | 90.21 | 2387.72 | 1165.62 | 1100.02 |

Each completed run contains per-image timing, fidelity, and VRAM, plus
each tile's duration and coordinates, in its `report.json`.
The native 1024-pixel FP32 maximum raw error was 2.26e-6. In the PNGs,
1,627 to 3,001 pixels per page differed by at most one channel level.

Against the 256-pixel Torch reference renders, the 512-pixel Torch outputs
scored 52.80–60.31 dB and 85.78–88.10 SSIMULACRA2. The 1024-pixel Torch
outputs scored 50.79–58.77 dB and 85.12–87.64. These scores measure the
effect of changing the grid. The table compares each backend against the
Torch reference at the same size.

Both TensorRT-RTX 1024-pixel engines failed during creation with CUDA
`OutOfMemory` and provider `EPFail`. Fresh runs with 128 and 32 MiB
workspace caps also failed. A standalone 32 MiB builder that reused the ONNX
graphs before initializing Torch CUDA failed for both precisions. See the
`rtx*-workspace-*` reports and `rtx*-standalone-32.log` files in `tile-1024`.
The 512-pixel profiles confirmed exclusive TensorRT-RTX node placement.

### Reproduce the sweep

Use the schema 2 package and DLL from the matched 256-pixel run.

```powershell
$env:PYTHONPATH = 'src'
$smosrPython = 'C:/Python314/python.exe'
$model = 'output/smosr-session/smosr-schema2-benchmark.ummodel'
$library = 'output/smosr-session/native-fp16-lookup/umzi_native.dll'
foreach ($tile in @(512, 1024)) {
    & $smosrPython scripts/benchmark_architectures.py smosr fp32 --tile $tile
    foreach ($backend in @('native-fp16', 'native-mixed', 'native-fp32')) {
        & $smosrPython scripts/benchmark_architectures.py smosr $backend --tile $tile --native-model $model --native-library $library
    }
    & $smosrPython scripts/benchmark_architectures.py smosr native-mixed --tile $tile --native-model $model --native-library $library --tag tuned --tune-convolutions
    foreach ($backend in @('rtx', 'rtx-fp32', 'inductor')) {
        & $smosrPython scripts/benchmark_architectures.py smosr $backend --tile $tile
    }
}
```

## Further mixed and FP16 tuning

Use the original batch-1 256×256 workload and the matched native DLL as
the control. Keep Torch FP32 untouched. The six 48→96 projections and
the twelve 48→48 convolutions account for most of the forward time.

A screen of additional cuDNN heuristic B configurations returned the same
74 mixed and 83 FP16 zero-workspace candidates. The tuned mixed medians
were 8.889 and 8.886 ms/tile before and after the extra heuristic. FP16 was
7.124 ms/tile by default and 7.284 ms/tile after expanded tuning. Approximate
mixed SiLU saved at most 0.04 ms/tile and changed numeric output. Both
experiments were dropped. See `output/smosr-session/screen-plan-b-silu.json`
and [cuDNN engine heuristics](https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html).

Test whether the existing 48→48 plan can compute the value and gate in
separate outputs faster than the 48→96 plan. This keeps the same weights,
projection buffer size, and elementwise arithmetic.

The split was slower in the interleaved screen. Mixed went from 11.133
to 11.198 ms/tile by default and from 8.892 to 9.508 ms/tile with tuning.
FP16 went from 7.019 to 7.449 ms/tile, and strict FP32 went from 20.347
to 22.388 ms/tile. See `output/smosr-session/screen-split-projection.json`.

The next experiment keeps the original projection and tests up to nine
combinations of the heuristic plan and the fastest zero-workspace plans
found by isolated convolution timing. Score them by replaying the complete
captured CUDA Graph at the same shape, then benchmark the winner on images.

Whole-graph tuning recovered the FP16 heuristic plan's 7.12 ms/tile and
added setup work. Mixed measured 8.971 ms/tile with graph ranking and
8.864 with the existing tuner. See `output/smosr-session/screen-graph-tune.json`.
The existing tuner remains the control.

The accumulation screen keeps each mode's existing I/O and pointwise math.
Within the hot 3×3 layers it flips accumulation precision for the 48→48
group, the 48→96 group, or both. Screen each with and without the existing
zero-workspace tuner. Changing accumulation is a numeric trade-off and
belongs behind an option if it improves the page runs.

The interleaved accumulation screen returned 7.065 ms/tile for mixed
with both groups accumulating in FP16, versus 9.169 ms/tile for the
existing tuned mixed control. The three center tiles scored 67.18–71.96 dB
against Torch FP32, compared with 60.56–62.20 dB for native FP16. The
one-group variants were slower. Applying FP32 accumulation to either
group in native FP16 also slowed it down. See
`output/smosr-session/screen-hybrid-accumulation.json` for each trial.

Use `SessionOptions(precision="mixed", kernel_options={"fp16_accumulation": 1})`
to select FP16 accumulation for 48-input 3×3 convolutions. This includes
the 48→48 and 48→96 plans. Mixed I/O, bias, pointwise math, and the other
convolutions retain their original precision. The original mixed mode is
the default. `tune_convolutions=1` can be used with either mixed mode.

### Full-page results

All five runs use batch 1, 256×256 tiles, zero overlap, and the same 242
tiles on the RTX 3050 Laptop GPU. Fidelity compares to Torch FP32.
The tile median uses all individual synchronized calls. Image times sum
the calls for each page. Additional VRAM is the NVML peak over the reading
before backend setup.

| Mode | Total ms | Median ms/image | Median ms/tile | Median page mean ms/tile | PSNR (dB) | Mean SSIMULACRA2 | NVML peak MiB | Additional MiB | Native buffers MiB | First plans ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 2680.82 | 853.66 | 10.72 | 11.09 | 72.53 | 89.15 | 1462.79 | 72.00 | 37.74 | 195.91 |
| Mixed, tuned | 2242.77 | 709.33 | 8.98 | 9.21 | 72.53 | 89.12 | 1464.79 | 80.94 | 37.74 | 1427.48 |
| Mixed with FP16 accumulation | 1806.08 | 585.34 | 7.17 | 7.47 | 69.58 | 89.05 | 1456.10 | 72.00 | 37.74 | 198.31 |
| Mixed with FP16 accumulation, tuned | 1773.30 | 572.35 | 7.13 | 7.31 | 69.58 | 89.05 | 1464.79 | 74.00 | 37.74 | 1207.70 |
| FP16 | 1777.50 | 572.17 | 7.03 | 7.33 | 61.80 | 88.69 | 1461.04 | 70.25 | 36.11 | 108.08 |

The opt-in mode reduced median tile latency by 20.2% and median page
latency by 17.5% against the tuned mixed control. Adding convolution
tuning to the new mode saved about 13 ms per median page in this run and
added roughly one second to first plan setup. Its measured page latency
was within 0.2 ms of native FP16 and its PSNR was 7.78 dB higher.

The defaults matched the previous native DLL byte for byte on all 242
tiles and the stress fixtures in all three precisions. The new option's
host, direct, captured, and alternate-stream outputs agreed for schema 1
and schema 2 on the rectangular sample. Invalid option values and
selecting the option in FP16 or FP32 were rejected. The new option was
benchmarked at 256×256.

Report directories under `output/architecture-baselines/smosr/batch-1/`
are `native-mixed-accum-control`, `native-mixed-accum-control-tuned`,
`native-mixed-fp16-accum`, `native-mixed-fp16-accum-tuned`, and
`native-fp16-accum-control`. Their `report.json` files contain per-image
PSNR, SSIMULACRA2, observed NVML peak, and all tile timings and coordinates.

### Reproduce the opt-in run

```powershell
$env:PYTHONPATH = 'src'
$smosrPython = 'C:/Python314/python.exe'
$model = 'output/smosr-session/smosr-schema2-benchmark.ummodel'
$library = 'output/smosr-session/native-mixed-fp16-accumulation/umzi_native.dll'
& $smosrPython scripts/build_native.py --arch sm_86 --nvrtc-root output/nvrtc-13.0/nvidia/cu13 --output output/smosr-session/native-mixed-fp16-accumulation
& $smosrPython scripts/benchmark_architectures.py smosr native-mixed --native-model $model --native-library $library --tag fp16-accum --mixed-fp16-accumulation
& $smosrPython scripts/benchmark_architectures.py smosr native-mixed --native-model $model --native-library $library --tag fp16-accum-tuned --mixed-fp16-accumulation --tune-convolutions
```

## Final backend comparison

Run the seven backends sequentially on the same three `samples/2x-test`
images, with batch 1, 256×256 input tiles, and zero overlap. Rebuild the
Torch eager FP32 reference and export both TensorRT-RTX graphs in a fresh
report directory. Use the validated DLL and package from the mixed tuning
run. Select native mixed with `fp16_accumulation=1` and
`tune_convolutions=1`, native FP16 with the default cuDNN plans, and strict
native FP32 with the NCHW path.

All seven runs completed on the RTX 3050 Laptop GPU with driver 610.62,
Torch 2.15.0+cu132, cuDNN 9.26, ORT 1.31.1, and TensorRT-RTX EP plugin
0.5.0. TF32 was disabled. Both TensorRT-RTX placement profiles showed
exclusive RTX provider execution. The timed sessions enabled CUDA Graph
replay. The exported FP16 and FP32 graphs used their corresponding input
and output dtypes.

| Backend | Total ms | Median ms/image | Median ms/tile | Median page mean ms/tile | PSNR (dB) | Mean SSIMULACRA2 | NVML peak MiB | Additional MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch eager FP32 | 6442.50 | 2112.88 | 26.25 | 26.29 | Reference | Reference | 1564.50 | 170.44 |
| TorchInductor FP16 | 2863.20 | 909.00 | 11.41 | 11.81 | 70.41 | 88.97 | 1488.94 | 84.75 |
| TensorRT-RTX FP16 | 1736.75 | 563.94 | 6.78 | 7.14 | 59.23 | 88.43 | 1568.82 | 169.97 |
| TensorRT-RTX FP32 | 9683.66 | 3092.33 | 39.60 | 40.16 | 100.64 | 89.39 | 1609.25 | 200.44 |
| Native FP32 | 4942.23 | 1576.96 | 20.14 | 20.48 | ∞ | 100.00 | 1509.25 | 102.00 |
| Native FP16 | 1768.09 | 573.10 | 7.01 | 7.27 | 61.80 | 88.69 | 1479.25 | 72.00 |
| Native mixed, FP16 accumulation and tuning | 1791.71 | 589.22 | 7.15 | 7.38 | 69.58 | 89.05 | 1481.25 | 74.00 |

Tile medians use the 242 individual synchronized calls. Image times sum
the calls within each image. Additional VRAM uses the sampled NVML peak
minus the reading before backend setup. Native buffers total 72.16 MiB
for FP32, 36.11 MiB for FP16, and 37.74 MiB for the selected mixed mode.
Native FP32 matched the Torch reference at every page pixel in raw float.

| Backend | `9798855404661.jpg` | `9798855424195.jpg` | `9798855444216.jpg` |
| --- | ---: | ---: | ---: |
| Torch eager FP32 | 2112.88 | 2024.51 | 2305.12 |
| TorchInductor FP16 | 908.85 | 909.00 | 1045.35 |
| TensorRT-RTX FP16 | 544.85 | 563.94 | 627.97 |
| TensorRT-RTX FP32 | 3049.39 | 3092.33 | 3541.94 |
| Native FP32 | 1562.40 | 1576.96 | 1802.87 |
| Native FP16 | 573.10 | 559.90 | 635.08 |
| Native mixed, FP16 accumulation and tuning | 553.09 | 589.22 | 649.41 |

The per-image table shows inference time in milliseconds. Every tile
duration and coordinate, per-image fidelity and VRAM, and backend setup
details are in `output/smosr-final-matrix/smosr/batch-1/<backend>/report.json`.

To repeat the comparison, use a fresh output directory.

```powershell
$env:PYTHONPATH = 'src'
$smosrPython = 'C:/Python314/python.exe'
$model = 'output/smosr-session/smosr-schema2-benchmark.ummodel'
$library = 'output/smosr-session/native-mixed-fp16-accumulation/umzi_native.dll'
$reportRoot = 'output/smosr-final-matrix-repeat'
foreach ($backend in @('fp32', 'inductor', 'rtx', 'rtx-fp32', 'native-fp32', 'native-fp16', 'native-mixed')) {
    $runArgs = @('scripts/benchmark_architectures.py', 'smosr', $backend, '--batch', '1', '--tile', '256', '--overlap', '0', '--input', 'samples/2x-test', '--output', $reportRoot)
    if ($backend -like 'native-*') { $runArgs += @('--native-model', $model, '--native-library', $library) }
    if ($backend -eq 'native-mixed') { $runArgs += @('--mixed-fp16-accumulation', '--tune-convolutions') }
    & $smosrPython @runArgs
    if ($LASTEXITCODE) { throw "Benchmark failed for $backend" }
}
```

## FP16 convolution and SiLU fusion

Reused the batch-1, 256×256 workload and the validated final DLL. A fresh
three-pass interleaved run with output readback gave 6.983 ms/tile for
native FP16 and 6.975 ms/tile for TensorRT-RTX. The median measured image
times were 546.00 and 545.29 ms. The original seven-backend run ranked
whole pages in separate processes. The interleaved run is recorded in
`output/smosr-session/paired-native-mixed-fp16-accumulation-readback/`.

The new experiment fuses convolution, bias, and SiLU using half bias and
half virtual tensors at the existing precision boundaries. A cuDNN probe
found 18 zero-workspace plans for 8→48 and 17 for 48→48. Its fastest isolated
48→48 fused plan took 0.254 ms, versus 0.240 ms for convolution alone.
The first fused plan took 0.383 ms. Select plans by timing, then measure
the complete native pipeline and check fidelity against Torch FP32.
The probe timings are in `output/smosr-session/probe_fp16_fusion_timing.log`.

The full three-pass interleaved prototype beat both controls on all nine
page comparisons. The CUPTI trace showed zero standalone SiLU launches
with fusion, versus twelve launches totaling 0.957 ms/tile in the
unfused path. Center-tile PSNR differed from unfused FP16 by at most
0.01 dB. The checkerboard score was 37.43 dB with fusion and 37.44 dB
without it.

| Backend | Median image ms | Median tile ms | Total ms over three passes |
| --- | ---: | ---: | ---: |
| TensorRT-RTX FP16 | 567.52 | 7.213 | 5335.40 |
| Native FP16 | 560.39 | 7.121 | 5266.47 |
| Native FP16 with convolution and SiLU fusion | 501.74 | 6.293 | 4667.27 |

The paired trace and 726 samples per backend are in
`output/smosr-session/paired-native-fp16-silu-fusion-readback/`. The
`fuse_silu=1` FP16 session option times zero-workspace fused cuDNN plans
at shape preparation. The unfused plans cover shapes with no supported
fused plan. The packed half bias bank costs 1,152 bytes.

### Full-page result

The final DLL used fusion for both shapes and timed 35 candidates. Its
first shape plan setup took 24.68 s. Preparing the fixed tile size again
after the rectangular stress cases took 24.17 s. The per-image NVML peak includes
resources retained by cuDNN after setup. The native session buffers were
36.11 MiB and the selected plans used zero workspace.

| Backend | Total ms | Median image ms | Median tile ms | PSNR (dB) | Mean SSIMULACRA2 | NVML peak MiB | Additional MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native FP16 with fusion | 1585.60 | 515.48 | 6.38 | 61.80 | 88.66 | 1413.58 | 115.03 |

| Image | Inference ms | Mean ms/tile | PSNR (dB) | SSIMULACRA2 | NVML peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `9798855404661.jpg` | 496.13 | 6.44 | 61.31 | 87.52 | 1413.33 |
| `9798855424195.jpg` | 515.48 | 6.69 | 62.31 | 89.00 | 1413.58 |
| `9798855444216.jpg` | 573.99 | 6.52 | 61.84 | 89.48 | 1408.89 |

The separate run's additional VRAM was 43 MiB higher than unfused native
FP16 and 55 MiB lower than the last measured TensorRT-RTX FP16 run. The
latency gain applies to warmed sessions at this tile size. Plan compilation
and tuning are excluded from forward latency. The startup cost and slight
numeric change motivate keeping fusion opt-in.

### Reproduce the fused run

```powershell
$env:PYTHONPATH = 'src'
$smosrPython = 'C:/Python314/python.exe'
$model = 'output/smosr-session/smosr-schema2-benchmark.ummodel'
$library = 'output/smosr-session/native-fp16-silu-fusion-final/umzi_native.dll'
& $smosrPython scripts/build_native.py --arch sm_86 --nvrtc-root output/nvrtc-13.0/nvidia/cu13 --output output/smosr-session/native-fp16-silu-fusion-final
& $smosrPython scripts/benchmark_architectures.py smosr native-fp16 --native-model $model --native-library $library --tag fused-silu --fp16-fuse-silu
```

The full-page `report.json` is under
`output/architecture-baselines/smosr/batch-1/native-fp16-fused-silu/`.

### Cache the fused plans

Pass the existing `cache_dir` option to a fused FP16 session.

```python
options = SessionOptions(
    precision="fp16",
    kernel_options={"fuse_silu": 1},
    cache_dir="output/plan-cache",
)
```

SMoSR saves the two selected fused cuDNN plans as checked `.umplan`
files. Each key includes the package, selected CUDA kernel image, GPU,
driver, cuDNN version, and convolution dimensions. A new process restores
the selected zero-workspace plan and verifies it executes before capture.
A corrupt entry triggers timing and replacement for that convolution
shape. See [cuDNN execution plan serialization](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.26.1/api/cudnn-graph-library.html).

| Fresh-process check | Shape preparation | Plans timed |
| --- | ---: | ---: |
| Empty cache | 25,961 ms | 35 |
| Cache hit | 162 ms | 0 |
| One corrupt cache entry | 12,473 ms | 18 |
| Cache hit after repair | 141 ms | 0 |

Both cache hits matched the original fused output bit for bit on the
checked 256×256 tile. Cache measurements and the corruption fixture live
under `output/smosr-session/silu-cache-check/`. Unfused defaults passed
bitwise validation across all 242 tiles and the stress inputs. Fused
schema 1 and schema 2 passed the direct, graph, host, alternate-stream,
and minimum-size checks.

## Variable edge tiles

The current benchmark replicates the bottom and right edges of each crop
to fill the nominal tile. SMoSR separately adds two pixels of reflection
padding per side inside the model. Keep that model padding in the
experiment. Compare the fixed-size control with actual rectangular edge
crops at the same tile origins. Keep the same stitching and crop the
stitched page to 2× the source dimensions. Validate each output against
twice the submitted height and width. SMoSR requires both input dimensions
to be at least three. Apply only enough edge padding to meet that minimum
if a future sample has a smaller remainder.

Start with the three established `samples/2x-test` images, batch 1,
256×256 nominal tiles, and zero overlap. Their dimensions give these
input shapes before SMoSR's reflection padding.

| Height × width | Calls across the three pages |
| --- | ---: |
| 256×256 | 190 |
| 256×197 | 20 |
| 256×20 | 10 |
| 40×256 | 19 |
| 40×197 | 2 |
| 40×20 | 1 |

Cut each tile to `min(tile, height - top) × min(tile, width - left)`.
For a 2600×1733 page, the 512-pixel grid's last tile starts at row 2560
and column 1536, giving a 40×197 crop. Stitch each rectangular output at
its original origin multiplied by two.

| Nominal tile | Calls | Distinct shapes | Fixed input pixels | Variable input pixels | Reduction | Fixed pixels after SMoSR padding | Variable pixels after SMoSR padding |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 242 | 6 | 15,859,712 | 13,722,800 | 13.47% | 16,359,200 | 14,187,704 |
| 512 | 72 | 6 | 18,874,368 | 13,722,800 | 27.29% | 19,170,432 | 13,975,424 |

SMoSR's reflection pad adds 3.39% at 256 and 1.84% at 512 to the
variable grid's submitted area.

Prescan the inputs for every distinct shape, prepare each shape, run a
synchronized warmup forward, and keep those prepared runners resident
throughout the timed page run. Start with one native session per shape.
A native SMoSR session keeps one prepared shape. Changing shape releases
the CUDA Graph, bound buffers, and in-memory plans. Calling `prepare()`
with several shapes on one session would leave only the last shape warm.

For fused FP16, use a consistent `cache_dir` and check the cache status
and candidate count for each prepared shape. The disk cache restores
compatible fused cuDNN plans per shape. Buffer allocation, binding, and
CUDA Graph capture still occur when that shape is prepared in a session.
Record cache-miss setup, cache-hit setup, and the NVML peak with all
shape-specific runners resident. Where TensorRT-RTX is included in the
comparison, build and warm one fixed-profile session per shape and verify
RTX provider placement for each session.

Time the fixed control and variable run sequentially. Save the submitted
shape, tile coordinates, and synchronized latency for every call. Report
per-image and median latency, total inference time, and peak NVML usage.
Use matching Torch FP32 renders for backend PSNR and SSIMULACRA2. Also
compare the fixed and variable Torch FP32 renders to quantify changes
from edge handling. The active comparison covers 256 and 512 using Torch
CUDA FP32 references and native FP16. The 1024 runs ended before the stop
request. Their reports remain archived under `tile-1024`.

### Native FP16 without fusion

All six shapes stayed resident throughout each variable run. Additional
VRAM is the sampled device-wide peak during page inference above the
pre-setup reading. Each layout uses its own Torch FP32 output for the
backend fidelity scores.

| Nominal tile | Edges | Median ms/image | Median ms/tile | Additional VRAM (MiB) | PSNR (dB) | Mean SSIMULACRA2 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 256 | Fixed | 619.25 | 7.94 | 72.00 | 61.80 | 88.69 |
| 256 | Variable | 560.73 | 7.55 | 222.59 | 61.80 | 88.69 |
| 512 | Fixed | 688.47 | 28.24 | 103.91 | 61.79 | 88.72 |
| 512 | Variable | 519.99 | 27.88 | 347.84 | 61.79 | 88.71 |

At 512, the variable grid reduced median image latency by 24.5%. The 45
full-size calls out of 72 dominated the tile median, so the image totals
better show the gain from cutting edges. The 512 variable run peaked at
2,013.88 MiB device-wide. Torch FP32 median image latency fell from
2,507.90 to 1,900.61 ms at 512 and from 2,141.87 to 1,929.00 ms at 256.

### Native FP16 with SiLU fusion and a shape cache

At 512, fixed padding with fusion took 607.80 ms per median image. The
variable run took 466.47 ms, a 23.3% reduction. A fresh process with all
six cache hits measured 463.30 ms and the same 61.56 dB PSNR and 88.72 mean
SSIMULACRA2. Its additional NVML peak was 358.25 MiB. The 512×512 plan
was already cached from the fixed control. The other five shapes took
25.27–26.38 s each to prepare on the first run and 42–60 ms each on the
cache-hit run. All six sessions used both fused convolution shapes and
timed zero candidates on the cache-hit run.

| Nominal tile | Edges | Median ms/image | Median ms/tile | Additional VRAM (MiB) | PSNR (dB) | Mean SSIMULACRA2 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | Fixed | 569.01 | 7.02 | 83.59 | 61.80 | 88.66 |
| 256 | Variable, cache hit | 488.24 | 6.89 | 134.00 | 61.80 | 88.66 |
| 512 | Fixed | 607.80 | 25.36 | 178.03 | 61.54 | 88.69 |
| 512 | Variable, cache hit | 463.30 | 24.79 | 358.25 | 61.56 | 88.72 |

The saved PNGs from cold and cache-hit variable runs are byte-identical
at both sizes. The six native sessions allocated 83.38 MiB of buffers
at 256 and 295.57 MiB at 512. The cold variable 256 run recorded a negative
NVML delta after device-wide background usage fell during setup. Use the
fresh cache-hit repeat for that row's VRAM comparison.

Comparing the fixed and variable Torch FP32 page outputs directly gave
58.63–66.03 dB PSNR and 91.32–92.90 SSIMULACRA2 at 256, and 58.62–66.01 dB
and 91.40–93.00 at 512. The crop reaches the real image edge, which moves
where SMoSR's reflection padding starts. Backend fidelity in the tables
uses the matching Torch FP32 layout.

### Reproduce the active sweep

`output/smosr-variable-tiles/` contains the per-image and per-tile JSON,
the per-shape warmup and cache status, and `torch-layout-fidelity.json`.
The benchmark accepts `--variable-edge-tiles` for zero-overlap batch-1
SMoSR with native backends or Torch FP32. This sweep used the native FP16
default and the fused option. For a fresh 512 comparison, run these
commands once per layout. Repeat the variable command with a different
report tag and the same cache directory to measure cache-hit preparation.

```powershell
$env:PYTHONPATH = 'src'
$smosrPython = 'C:/Python314/python.exe'
$reportRoot = 'output/smosr-variable-tiles-repeat'
$model = 'output/smosr-session/smosr-schema2-benchmark.ummodel'
$library = 'output/smosr-session/native-fp16-silu-cache/umzi_native.dll'
$common = @('--batch', '1', '--tile', '512', '--overlap', '0', '--input', 'samples/2x-test', '--output', $reportRoot)
$native = @('--native-model', $model, '--native-library', $library)
$fused = @('--fp16-fuse-silu', '--native-cache-dir', "$reportRoot/native-cache", '--tag', 'fused')
& $smosrPython scripts/benchmark_architectures.py smosr fp32 @common
& $smosrPython scripts/benchmark_architectures.py smosr fp32 @common --variable-edge-tiles
& $smosrPython scripts/benchmark_architectures.py smosr native-fp16 @common @native @fused
& $smosrPython scripts/benchmark_architectures.py smosr native-fp16 @common @native @fused --variable-edge-tiles
```

## Follow-up tuning on fixed 256×256 tiles

Use batch 1, zero overlap, and the three `samples/2x-test` pages on the
NVIDIA RTX 3050 Laptop GPU. Run mixed precision first, then strict FP32,
then FP16. Use the tuned mixed path with FP16 body accumulation, the strict
NCHW FP32 path, and the fused FP16 path as the respective controls. Compare
each candidate with warmed, interleaved control runs and check full-page
fidelity against a fresh Torch CUDA FP32 reference with TF32 disabled.
Report synchronized image and tile latency, NVML device peak and increase
over background, raw PSNR, and SSIMULACRA2. Keep any winning path behind a
kernel option when it costs fidelity, workspace, or startup time. Variable
edge tiles remain a separate experiment.

### Mixed precision

The mixed `fuse_silu=1` experiment describes the convolution output and
fused output as FP16, with FP32 bias, bias sum, and SiLU math. It uses the
existing FP32 bias bank and stores fused plans under keys separate from
FP16 and from the other mixed accumulation mode. At 256×256 with
`fp16_accumulation=1` and `tune_convolutions=1`, cuDNN selected fused plans
for both 8→48 and 48→48. The center-tile screen gave 8.06 vs 7.12 ms
by median of the three tile medians. The candidate's center-tile PSNR
against Torch ranged from 67.21 to 71.96 dB. Output changed slightly,
including a 0.13 dB PSNR drop on the checkerboard stress input. See
`output/smosr-final-tuning/screen-mixed.json`.

The fused path won all nine paired page comparisons over three passes.
Median image latency fell from 616.39 to 543.37 ms, and the median of all
726 tile calls fell from 8.066 to 7.167 ms. The median page mean was 7.911
vs 7.051 ms/tile. Paired timings are in `paired-mixed.json` under the same
output root.

Separate runs provide the fidelity and device-wide NVML measurements.
Peak increase is relative to each run's pre-setup device usage.

| Mixed configuration | Total ms | Median image ms | Median tile ms | PSNR (dB) | Mean SSIMULACRA2 | NVML peak MiB | Peak increase MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned FP16 body accumulation | 1891.16 | 604.12 | 7.674 | 69.585 | 89.050 | 1494.72 | 74.44 |
| Tuned FP16 body accumulation with SiLU fusion | 1637.56 | 521.49 | 6.585 | 69.585 | 88.924 | 1565.38 | 141.41 |

The paired run is the latency comparison. The fused plan search took
26.92 s including unfused plan timing, versus 1.04–1.29 s with a cache hit.
The latter still times the 83 unfused candidates. Permanent session
buffers stayed at 37.74 MiB including weights and RGB staging, with zero
convolution workspace. The startup and fidelity tradeoffs warrant
keeping `fuse_silu=1` opt-in. Full per-image metrics and per-tile samples
are in `smosr/batch-1/native-mixed-{control,fused}/report.json` below
`output/smosr-final-tuning/`.

A fresh-process check on the final library prepared only 256×256. Both
modes peaked at 1540.54 MiB device-wide and 72.00 MiB over baseline, and
reproduced the same PSNR and SSIMULACRA2 as above. The extra VRAM in the
earlier fused run was observed after rectangular stress tests. The fixed
control and fused runs measured 585.79 and 506.74 ms median per image and
7.123 and 6.271 ms median per tile. The fused cache loaded both plans with
a 1.27 s plan stage including unfused tuning. See the
`native-mixed-fixed-{control,fused}` reports in the same directory.

Enable the tested combination through `SessionOptions` with
`precision="mixed"`, `kernel_options={"fp16_accumulation": 1,
"tune_convolutions": 1, "fuse_silu": 1}`, and a persistent `cache_dir`.
Omit `fuse_silu` or set it to `0` to keep the unfused mixed path. The commands
below rebuild the native library and reproduce the two full-page reports.

```powershell
$env:PYTHONPATH = 'src'
$env:CUDA_VISIBLE_DEVICES = '0'
$smosrPython = 'C:/Python314/python.exe'
$reportRoot = 'output/smosr-final-tuning-repeat'
$model = "$reportRoot/smosr-schema2.ummodel"
$library = "$reportRoot/native/umzi_native.dll"
New-Item -ItemType Directory -Path $reportRoot -Force | Out-Null
& $smosrPython -m pemulih_gambar export models/2x_enhancr_da_smosr_v1.safetensors -o $model --kernel smosr
& $smosrPython scripts/build_native.py --arch sm_86 --nvrtc-root output/nvrtc-13.0/nvidia/cu13 --output "$reportRoot/native"
& $smosrPython scripts/benchmark_architectures.py smosr fp32 --output $reportRoot
$native = @('--output', $reportRoot, '--native-model', $model, '--native-library', $library, '--mixed-fp16-accumulation', '--tune-convolutions')
& $smosrPython scripts/benchmark_architectures.py smosr native-mixed @native --tag control
& $smosrPython scripts/benchmark_architectures.py smosr native-mixed @native --tag fused --fuse-silu --native-cache-dir "$reportRoot/plan-cache"
```

### Strict FP32

The cuDNN FMA probe queried all eight legacy algorithms on the padded
260×260 3×3 convolution shapes and timed the supported algorithms within
the workspace limit. Winograd was fastest on the 48→48 and
48→96 shapes and matched the Torch convolution bitwise in that probe.
The native control's CUPTI trace also showed Winograd on the body layers.
The nonfused Winograd variants requested 891.5 and 1337.4 MiB respectively,
above the 256 MiB workspace limit. Neither direct nor untiled FFT was
supported on these shapes. See `probe_fp32_conv.json`.

An exact `float4` SiLU and gate prototype won seven of nine paired page
measurements. The median image was 1583.34 vs 1578.21 ms and the median
tile was 20.370 vs 20.284 ms. The fixed-shape stress and center tiles
matched the control and Torch bitwise. The CUPTI trace put the control's
Winograd kernels at about 17 ms/tile. The under-0.5% wall-time gain did
not warrant retaining the new dispatch path. Keep the strict FP32 control.
See `screen-fp32.json` and its two CUDA traces.

### FP16 gate

The cuDNN probe put the 48→96 FP16 projection, bias, channel slices,
tanh, residual add, and multiply into one operation graph. cuDNN 9.26
returned zero plans within a 64 MiB cap. It returned 25 zero-workspace plans
for projection plus bias alone. The fastest took 0.420 ms versus 0.417 ms for the
existing projection, and still needed a separate gate. See
`output/smosr-final-tuning/probe_fp16_gate.log`.

The next prototype replaced the tanh lookup with hardware FP16 tanh and
prepacked the projection biases as halves. Both paired configurations used
the same cached SiLU-fused convolution plans. The gate kernel sum fell from
0.955 to 0.900 ms/tile in the CUPTI trace, but the median of all 726 forward
calls moved from 6.236 to 6.227 ms. Median image latency was 489.44 vs
489.16 ms. The approximate path won five of nine page comparisons and
changed outputs. Keep the existing fused FP16 path. See `paired-fp16.json`
and its two traces.

### Full-page fidelity of the FP32 and FP16 prototypes

Use the paired timing for the performance decision. These separate
processes measure fidelity and NVML for each configuration.

| Configuration | Median image ms | Median tile ms | PSNR (dB) | Mean SSIMULACRA2 | NVML peak MiB | Peak increase MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict FP32 control | 1575.20 | 20.113 | ∞ | 100.00 | 1560.13 | 102.00 |
| Strict FP32 `float4` prototype | 1580.27 | 20.062 | ∞ | 100.00 | 1560.13 | 102.00 |
| SiLU-fused FP16 control | 513.33 | 6.187 | 61.801 | 88.664 | 1522.28 | 72.09 |
| SiLU-fused FP16 with hardware tanh | 508.46 | 6.149 | 61.903 | 88.725 | 1509.09 | 72.00 |

The individual page scores, NVML peaks, and synchronized tile samples
are in the `native-fp32-{control,vector}` and
`native-fp16-{fused-control,approx-gate}` reports under
`output/smosr-final-tuning/smosr/batch-1/`.

### Final validation and cleanup

The final SM 8.6 library matched the previous native library bitwise on
all 242 tiles and the stress fixtures in each of the three default
precision modes. The mixed fusion option passed CUDA graph, direct, host,
and alternate-stream calls on schema 2 at 256×256 and schema 1 at 65×79.
Both cases restored two fused plans, and the direct outputs matched the
graph outputs bitwise. Both returned finite 6×6 output for 3×3 input.
See `output/smosr-final-tuning/validation.json`.

The cleanup removed the SMoSR-specific baseline, session, final matrix,
follow-up tuning, and variable-tiling output directories. This included
generated packages, DLLs, per-image and per-tile JSON, profiles, images,
NumPy references, and plan caches. The checkpoint and input samples are
available for a fresh run.

## Vulkan NHWC backend

SMoSR now runs on the shared NHWC Vulkan runtime
(`crates/pemulih-gambar-rt/src/kernels/vulkan/nhwc.rs`,
`crates/pemulih-gambar-rt/src/kernels/smosr/vulkan.rs`,
`crates/pemulih-gambar-vulkan/shaders/common/`, `crates/pemulih-gambar-vulkan/shaders/smosr/ops.comp`)
supporting `fp16`, `mixed`, and `fp32` precisions, `run` and `run_tiled`,
GPU timestamp profiling (`profile=1`), and cross-vendor `VK_KHR_cooperative_matrix`
with portable `conv_gemm` fallback (`cooperative_matrix=0`) and opt-in
`fp16_accumulation=1`.

Measured on NVIDIA GeForce RTX 3050 Laptop GPU (driver 610.62, Vulkan SDK
1.4.363.1, Python 3.14, Torch 2.15.0+cu132, ORT 1.31.1 with
`onnxruntime-ep-webgpu` over Dawn Vulkan) on `samples/2x-test` (256×256 tiles,
batch 1, overlap 0, 242 tiles total) via `scripts/benchmark_architectures.py`:

| Backend | Total s | ms/tile | MPx/s | Pooled PSNR (dB) | Mean SSIMULACRA2 | Peak VRAM (MiB) | Peak above bg (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch CUDA FP32 (ref) | 6.894 | 28.49 | 1.990 | — | — | 1499.8 | 150.0 |
| TorchInductor FP16 | 2.960 | 12.23 | 4.636 | 70.41 | 88.969 | 1431.2 | 144.8 |
| CUDA Native FP16 | 1.988 | 8.21 | 6.903 | 61.85 | 88.723 | 1391.7 | 42.0 |
| ORT WebGPU FP16 (Dawn Vulkan) | 12.590 | 52.02 | 1.090 | 69.00 | 88.974 | 1475.2 | 192.0 |
| Vulkan FP16 (default, FP32 accum) | 2.463 | 10.18 | 5.571 | 72.27 | 89.043 | 1335.8 | 52.5 |
| Vulkan FP16 (`fp16_accumulation=1`) | 1.916 | 7.92 | 7.161 | 70.05 | 88.985 | 1277.4 | 52.5 |
| Vulkan FP16 (`cooperative_matrix=0`) | 5.918 | 24.45 | 2.319 | 69.78 | 89.000 | 1335.2 | 52.0 |
| Vulkan Mixed (FP16 storage, FP32 math) | 7.297 | 30.15 | 1.881 | 72.91 | 89.064 | 1421.7 | 51.3 |
| Vulkan FP32 | 7.082 | 29.27 | 1.938 | 129.15 | 90.121 | 1419.4 | 106.9 |

Portable GEMM fallback (`conv_gemm`) was also verified on Intel(R) UHD Graphics
(`device_id=1`, `FP16`, finite output, max diff 0.0059 vs NVIDIA Vulkan FP16 on
a 64×64 crop) and `run_tiled` matched `run` bit-for-bit (`max diff: 0.0`) on a
256×256 crop.

## Fused Tensor Core convolutions on CUDA

The Vulkan backend had become faster than CUDA for SMoSR. Both use the same
Tensor Cores. The gap came from the CUDA path: all 22 convolutions were stock
cuDNN plans, followed by separate SiLU, gate, and concat passes that wrote and
reread every feature map. Vulkan ran its own 3×3 halo kernel with bias and SiLU
fused in.

`mixed` and `fp16` on CUDA now use hand-written kernels
(`crates/pemulih-gambar-cuda/cuda/kernels/smosr/kernels.cu`):

- Each block is three kernels: conv+SiLU, conv+SiLU, and the 48→96 projection
  fused with the gate, residual, and middle skip. The 96-channel projection
  is never stored.
- The stem fuses reflection padding with both 1×1 projections. The tail fuses
  the last convolution with the pixel shuffle and crop.
- Every kernel covers 8×16 pixels with four warps. 48-channel inputs stream one
  filter tap at a time so the widest tile fits in static shared memory.
- The first, end, and tail convolutions always accumulate in FP32. Letting them
  round in FP16 cost about 8 dB, mostly in the tail, whose error reaches the
  image directly. The FP32 versions cost no measurable time here.

`fp32` still uses cuDNN and its output is bit-identical to the previous build. `tune_convolutions` and `fuse_silu` are accepted with a
warning and do nothing. The cuDNN results for `mixed` and `fp16` earlier in this
file describe code that is no longer in the tree.

Before and after builds in separate processes, three 256×256 tiles, host input
and output. Each process interleaved all configurations, so the unchanged Vulkan
rows show the drift between the two runs:

| Configuration | Before ms/tile | After ms/tile | Before dB | After dB |
| --- | ---: | ---: | ---: | ---: |
| CUDA `fp16` | 8.43 | 5.57 | 60.71 | 69.45 |
| CUDA `mixed`, `fp16_accumulation=1` | 9.35 | 6.15 | 68.98 | 70.69 |
| CUDA `mixed` | 13.61 | 8.04 | 71.64 | 75.35 |
| Vulkan `fp16`, `fp16_accumulation=1` | 7.55 | 7.70 | 69.65 | 69.65 |
| Vulkan `fp16` (FP32 accumulation) | 9.96 | 9.91 | 71.78 | 71.78 |

Compare CUDA `fp16` with Vulkan `fp16_accumulation=1`, and CUDA `mixed` with
Vulkan's default `fp16`: those pairs accumulate in the same precision.

Full `samples/2x-test` pages (242 tiles, batch 1, overlap 0) on the RTX 3050
Laptop GPU. Tile latency is from individual synchronized calls:

| Backend | Total s | Mean ms/tile | Median ms/tile | PSNR (dB) | Mean SSIMULACRA2 | Peak above bg (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA `fp32` (unchanged) | 5.465 | 22.58 | 22.01 | 137.64 | 90.602 | 78.0 |
| CUDA `fp16` | 1.484 | 6.13 | 5.76 | 69.86 | 89.017 | 34.0 |
| CUDA `mixed`, `fp16_accumulation=1` | 1.560 | 6.45 | 6.12 | 71.03 | 89.090 | 36.0 |
| CUDA `mixed` | 2.101 | 8.68 | 8.59 | 75.88 | 89.147 | 36.4 |
| Vulkan `fp16`, `fp16_accumulation=1` | 1.808 | 7.47 | 7.14 | 70.05 | 88.985 | 53.5 |
| Vulkan `fp16` | 2.351 | 9.72 | 9.30 | 72.27 | 89.043 | 52.5 |

Per image: inference time, PSNR against Torch FP32, SSIMULACRA2.

| Backend | `9798855404661.jpg` | `9798855424195.jpg` | `9798855444216.jpg` |
| --- | ---: | ---: | ---: |
| CUDA `fp32` (unchanged) | 1779.1 ms, 136.93 dB, 89.67 | 1758.4 ms, 139.21 dB, 90.94 | 1927.0 ms, 137.16 dB, 91.20 |
| CUDA `fp16` | 461.1 ms, 70.09 dB, 87.92 | 487.9 ms, 71.38 dB, 89.35 | 535.4 ms, 68.62 dB, 89.78 |
| CUDA `mixed`, `fp16_accumulation=1` | 498.4 ms, 71.30 dB, 88.04 | 514.6 ms, 72.96 dB, 89.44 | 547.4 ms, 69.56 dB, 89.79 |
| CUDA `mixed` | 624.8 ms, 75.90 dB, 88.07 | 726.4 ms, 76.89 dB, 89.46 | 749.8 ms, 75.08 dB, 89.92 |
| Vulkan `fp16`, `fp16_accumulation=1` | 573.6 ms, 70.44 dB, 87.84 | 577.3 ms, 71.60 dB, 89.34 | 656.7 ms, 68.69 dB, 89.77 |
| Vulkan `fp16` | 745.9 ms, 72.30 dB, 87.92 | 751.5 ms, 73.36 dB, 89.37 | 853.8 ms, 71.41 dB, 89.84 |

The kernels compile for `sm_75`, `sm_86`, `sm_89`, `sm_120`, `compute_75`, and
`compute_80`, but only the RTX 3050 has been timed.

Repeat with:

```powershell
pemulih-gambar-cli export models/2x_enhancr_da_smosr_v1.safetensors -o output/native/smosr_2x.ummodel --kernel smosr
& C:/Python314/python.exe scripts/benchmark_architectures.py smosr native-fp16 --native-model output/native/smosr_2x.ummodel --tag fused
cargo test --release -p pemulih-gambar-rt tensor_core_paths -- --ignored --nocapture
```

## FP16 fast activations (2026-12-17)

`crates/pemulih-gambar-cuda/cuda/kernels/smosr/kernels.cu` now defines
`CONV48_FAST_SILU` and uses `tanh_fast` in `conv_gate_impl` when `HalfAcc` is
true (FP16 mode or `fp16_accumulation=1`). `mixed` and FP32 sessions keep exact
SiLU/`tanhf`. On the RTX 4090 (`sm_89`, CUDA 13.3):

- Isolated `conv48` fixture: `conv_gate_f16` 16x256x256 0.508 -> 0.320 ms
  (-37%), `conv_silu_f16` 0.232 -> 0.223 ms (-4%).
- End-to-end `2x_enhancr_da_smosr_v1.safetensors` median: 1x256x256 `fp16`
  1.136 -> 0.974 ms (-14%) and repeat 1.318 -> 1.102 ms (-16%);
  16x128x128 `fp16` 3.614 -> 3.523 ms (-2.5%); `mixed` output bit-identical.
- FP16 output vs the previous build was 59.01 dB raw PSNR (max 0.00879) on a
  random 256x256 input; against the `mixed` proxy PSNR was 59.06 dB before and
  59.07 dB after (max 0.01024 -> 0.00915), within the FP16 rounding floor.
  `tanh.approx.f32` works from `sm_75+`, so `sm_75`/`sm_86`/`sm_89`/`sm_120`
  all compile with the faster path (matching SPAN's existing FP16 tradeoff);
  the handoff-span fast-tanh change measured ~4% page time on the RTX 3050
  (`sm_86`), so this should also improve the sm_86 FP16 numbers. Full page
  SSIMULACRA2 still needs a cuDNN-enabled reference host run. See
  [CUDA Ada/Blackwell tuning](cuda-sm89-blackwell-tuning.md).
