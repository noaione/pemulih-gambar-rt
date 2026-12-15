# GateRV3 Python inference

The Python package lives in `src/pemulih_gambar/`: the Rust runtime is the
`pemulih_gambar._native` extension, built from `crates/pemulih-gambar-py`, and the
optional exporter is `src/umzi_native/exporter/`. The CUDA kernels live in
`crates/pemulih-gambar-cuda/cuda/`, starting with `kernels/gaterv3/`. Benchmark
scripts use a Resselt-backed Torch reference with GateRV3 spatial attention.

`pemulih_gambar` runs packed `.ummodel` files with NumPy through that
extension. It uses the familiar ONNX Runtime pattern of opening a session,
inspecting named inputs and outputs, and calling `run` with an input
dictionary. The package depends only on NumPy. The runtime needs the CUDA
driver, cuBLASLt 13 and cuDNN 9, which the package does not ship.
[ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html#load-and-run-a-model)

## Install

### GateRV3 checkpoints

| Checkpoint | Intended use | Padding alignment |
| --- | --- | ---: |
| `1x_umzi_digital_decompress_gaterv3_1.pth` | 1× Digital Decompression | 16 |
| `1x_umzi_idc_gaterv3.safetensors` | 1× Digital Decompression, fine-tuned for specific images | 8 |

Both export as `gaterv3` model packages. IDC uses three encoder levels and
Inception depthwise convolutions in its latent blocks. The package records
its required padding alignment.

The [export guide](../export.md) covers every supported family, including
GateRV2 and MoESR. Use the `exporter` extra to turn a checkpoint into a `.ummodel`. It installs
Resselt and its dependencies, including Torch. Export runs on the CPU and
accepts `.safetensors`, `.pth`, `.pt`, and `.ckpt` tensor state dictionaries.
From the checkout, install `.[exporter]` for the source build. For a published
wheel, install `pemulih-gambar-rt[exporter]` from your configured index.

```powershell
$py = 'C:\Python314\python.exe'
& $py -m pip install ".[exporter]"
& $py -m pemulih_gambar export --help
& $py -m pemulih_gambar export models/1x_umzi_idc_gaterv3.safetensors -o output/native/idc.ummodel
& $py -m pemulih_gambar export models/1x_umzi_digital_decompress_gaterv3_1.pth -o output/native/gaterv3.ummodel
```

The Python equivalent is `umzi_native.exporter.export_model(checkpoint, output)`.
It returns the package's `ModelInfo`. Export detects the kernel family by
default. Pass `--kernel gaterv3` or `kernel="gaterv3"` to require that match.
The base install can read and run either package. Resselt is imported only
when you export.

Pass the resulting `.ummodel` path to `InferenceSession`. Use a runtime
built with 8-pixel alignment support for this package. The original
GateRV3 model still uses the same v1 payload and 16-pixel alignment.

On Windows, the IDC shape suite verified both precisions against the
matching Torch CUDA FP32 checkpoint. It covered batch 1 and 16, odd
rectangles, tiny tiles, CUDA Graph and direct dispatch, device buffers,
and cache recovery. A batch of seven 65×79 tiles padded to 72×80 and
scored 71.22 dB in mixed precision and 65.86 dB in FP16. The original
checkpoint passed the same checks with its own padding, and its export
was byte-identical to the previous package.
[IDC shape report](../../output/gaterv3-idc-support/idc-shapes/shapes.json) ·
[Original checkpoint regression report](../../output/gaterv3-idc-support/baseline-shapes/shapes.json)

The installed Windows wheel improved the original single-tile 65×79
probe from 35.44 to 71.49 dB in mixed precision and from 35.47 to 65.56 dB
in FP16. Both models kept their own alignment when open simultaneously,
and the installed IDC session matched the CLI bit for bit in both
precisions.
[Same-input comparison](../../output/gaterv3-idc-support/same-input-probe.json) ·
[Installed wheel check](../../output/gaterv3-idc-support/wheel-check.json)

Building from source compiles the Rust extension and its CUDA kernels; see
[Building from source](../setup.md#building-from-source).

### Library loading

The runtime is built into the extension, so there is no separate library to find.
The wrapper does not search NVIDIA installations or change `PATH` or
`LD_LIBRARY_PATH`. Get cuBLASLt and cuDNN into the process one of two ways:

- Import CUDA PyTorch first. PyTorch 2.15 with CUDA 13.2 loads cuBLASLt 13
  and cuDNN 9.26 from `torch/lib`, and the session library binds to them.
- Call `pemulih_gambar.load_cuda_libraries(cublas_dir, cudnn_dir)`, or pass
  the same directories as `SessionOptions(dll_dirs=[...])`. It loads
  cuBLASLt and its sibling CUDA libraries, then cuDNN and every cuDNN
  component, from the first listed directory that contains each one.

```python
import pemulih_gambar as pg

site = r"C:\Python314\Lib\site-packages\nvidia"
pg.load_cuda_libraries(rf"{site}\cu13\bin\x86_64", rf"{site}\cudnn\bin")
```

Without either, opening a session raises `OSError` that names the missing
libraries and both remedies.
[Native build and deployment](gaterv3-native-refactor.md#target-usage) ·
[NVIDIA cuDNN runtime dependencies](https://docs.nvidia.com/cudnn/installation/build-run-cudnn/)

## Inspect a model package

`peek_model` reads a `.ummodel` file without loading the native library or
CUDA. It checks the container, checksum, kernel family, payload schema and
declared architecture against what this build accepts, then returns the
model information as a `ModelInfo`.

```python
import pemulih_gambar as pg

info = pg.peek_model("output/native/gaterv3.ummodel")
info.supported  # True when a session can open the package
info.family_name  # "gaterv3"
info.payload.alignment  # required padding alignment
info.payload.operations  # 400
info.payload.op_kinds  # {"Pack": 1, "Conv": 142, ...}
```

`problems` explains why a well-formed package is unsupported, such as an
unknown kernel family, a newer payload schema or an unsupported
architecture. A file that is not a well-formed package, including a
truncated file or a checksum mismatch, raises `ValueError`. `sections` lists
the section table, and `payload.checkpoint` repeats the source checkpoint
digest when the exporter recorded one.

The same report is available from the command line. It exits non-zero when
any package is unsupported or unreadable.

```powershell
$py = 'C:\Python314\python.exe'
& $py -m pemulih_gambar read --help
& $py -m pemulih_gambar read output/native/gaterv3.ummodel output/native/idc.ummodel
& $py -m pemulih_gambar read --json output/native/idc.ummodel
```

The older `python -m pemulih_gambar MODEL` syntax also opens the package reader.

Peeking checks the operation table's structure but not every operation
against shapes. The native runtime performs the full validation when a
session opens the model.

## Run your first inference

The quickstart shows how to restore a tile from an image, save it as a PNG,
and run batches of equal-size tiles. [Inference tutorial](../quickstart.md#1-run-your-first-inference)

## Session options

The quickstart lists the defaults, describes each GateRV3 switch, and
shows how to read diagnostics. [Session and kernel options](../quickstart.md#3-session-options-sessionoptions)

## Historical verification

The reports and commands in this section describe the previous GateRV3
DLL and package names.


`scripts/check_python_session.py` needs only NumPy and the package under
test. For each precision it runs a 1×3×128×128 tile and a 3×3×65×79 batch
of odd tiles, then opens a second session on the same plan cache. Every
output must be finite and match the native CLI bit for bit. The first
session must report a cache miss, the second a hit with identical output.
The report records which GateRV3, cuBLASLt and cuDNN files the process
loaded. The model was copied to `output/python-loader-check/model dir 日本/`,
which has no library beside it.

Every wheel below was built by the Hatch hook in an isolated
`pip wheel . --no-deps`, with `UMZI_NATIVE_BUILD_DIR` set so the CLI for the
bitwise comparison came from the same build. Each wheel was installed with
`pip install --no-deps --target` into a scratch directory. A separate check
ran `pip install --no-cache-dir` on the sdist in a new virtual environment.
pip built the DLL from source, installed NumPy and the package, and did not
install any NVIDIA wheels. The session check passed there with `dll_dirs`.

| Platform | CUDA libraries | Result |
| --- | --- | --- |
| Windows, `import torch` first | `torch/lib` cuBLASLt and cuDNN | All checks passed |
| Windows, `dll_dirs` | `nvidia/cu13/bin/x86_64` and `nvidia/cudnn/bin` | All checks passed |
| Windows, sdist into a new venv, `dll_dirs` | Same as above | Session checks passed; no CLI comparison |
| Windows, neither | None loaded | `OSError` with both remedies |
| WSL Ubuntu 24.04, `dll_dirs` | Staged `cu13/lib` and `cudnn/lib` | All checks passed |
| WSL Ubuntu 24.04, neither | None loaded | `OSError` naming `libcublasLt.so.13` |

Both precisions padded the odd batch to 3×3×80×80. All runs loaded the
library from the installed package directory. The WSL run used Python
3.12 without PyTorch.
[Loader check reports](../../output/python-loader-check/)

The session uses the best cubin for the device's compute capability.
It falls back to `compute_86` PTX on GPUs with compute capability 8.6 or
higher when a compatible cubin is unavailable. Devices below 8.6 fail
with a clear error. The fallback requires a CUDA 13-capable driver with
PTX JIT support. To exercise it on an RTX 3050 Laptop, build with
`--arch sm_89` so the device has no compatible cubin.
[CUDA code compatibility](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)
· [CUDA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)

On Windows with NVIDIA driver 610.62, the `sm_89`-only build emitted
PTX ISA 9.0 and passed mixed and FP16 inference through the fallback on
the RTX 3050 Laptop. Both precisions matched the CLI bit for bit for
128×128 input and a batch of three odd tiles, and hit the disk cache on
reopen. The default wheel passed the same checks with its `sm_86` cubin.
[Forced PTX report](../../output/windows-ptx-fix/forced-ptx.json)
· [Default wheel report](../../output/windows-ptx-fix/default-wheel.json)

An alternating batch-16 smoke test on the same GPU compared cubins built
with NVRTC 13.4 and 13.0 on a single synthetic 128×128 batch. Median CUDA
Graph replay time was 61.32 ms and 60.98 ms in mixed precision and 58.72 ms
and 56.23 ms in FP16, respectively.
[Batch-16 smoke timings](../../output/windows-ptx-fix/batch16-smoke.json)

An earlier pass of the previous Windows wrapper also checked strided input
views, independent output arrays, concurrent calls on one session, and
recovery after a rejected oversized allocation. The session code for those
paths is unchanged.
[Previous Python session check](../../output/python-runtime-validation/python-session-check.json)

Build and check the Linux wheel from WSL. pip downloads the CUDA build
wheels into its isolated environment. The OpenSSL headers come from the
staged `libssl-dev` package, and NumPy from the staged `python` directory:

```bash
B=/tmp/umzi-native-linux-build
export UMZI_OPENSSL_INCLUDE=$B/ssl/headers/usr/include:$B/ssl/headers/usr/include/x86_64-linux-gnu
export UMZI_NATIVE_BUILD_DIR=$PWD/output/umzi-native-linux-wheel
python3 -m pip wheel . --no-deps -w output/python-loader-check/wheels-linux
python3 -m pip install --no-deps --target /tmp/umzi-loader-site output/python-loader-check/wheels-linux/*.whl
PYTHONPATH=/tmp/umzi-loader-site:$B/python python3 scripts/check_python_session.py \
  --model output/native-refactor/gaterv3.gtmodel --cli output/umzi-native-linux-wheel/gaterv3 \
  --cuda-dir $B/cuda/nvidia/cu13/lib --cuda-dir $B/cuda/nvidia/cudnn/lib \
  --output output/python-loader-check/linux-explicit.json
```

## Open items

- The `sm_89` and `sm_120` cubins have not run on matching hardware.
- A full install of the `dev` extra into a clean environment has not
  been run.
- The Hatch build has not run on a Windows machine without Visual Studio,
  or on a Linux distribution other than WSL Ubuntu 24.04. A Linux build
  without the OpenSSL headers fails at compile time.
- The Linux path has not been checked with CUDA PyTorch imported first,
  because the WSL Python has no PyTorch.
