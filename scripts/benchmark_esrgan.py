"""Benchmark ESRGAN, DAT2, SPAN and FDAT checkpoints with even tiling and centered overlap."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import traceback
from contextlib import ExitStack
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from benchmark import IMAGE_EXTS, ROOT, image_tensor
from benchmark_architectures import (
    BACKENDS,
    HIP_BACKENDS,
    NATIVE_BACKENDS,
    RTX_BACKENDS,
    VULKAN_BACKENDS,
    comparison,
    digest,
    read_image,
    ssimulacra2,
    summarize,
    torch_runners,
)
from PIL import Image
from reference.nvml import Nvml, NvmlSampler
from torch import Tensor
from torch.nn import functional

from pemulih_gambar import InferenceSession, SessionOptions, peek_model, vulkan_devices

SHAPE_BUCKET = 16


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


@dataclass(frozen=True)
class Preset:
    checkpoint: str
    model_class: str
    samples: str
    scale: int
    tile: int
    batch: int
    overlap: int


PRESETS: dict[str, Preset] = {
    "2x-1300": Preset(
        checkpoint="mjn/2x_MangaJaNai_1300p_V1_ESRGAN_75k.pth",
        model_class="RRDBNet",
        samples="mscale",
        scale=2,
        tile=256,
        batch=1,
        overlap=32,
    ),
    "4x-1300": Preset(
        checkpoint="mjn/4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth",
        model_class="RRDBNet",
        samples="mscale",
        scale=4,
        tile=256,
        batch=1,
        overlap=48,
    ),
    "2x-2048": Preset(
        checkpoint="mjn/2x_MangaJaNai_2048p_V1_ESRGAN_95k.pth",
        model_class="RRDBNet",
        samples="mscale-big",
        scale=2,
        tile=256,
        batch=1,
        overlap=32,
    ),
    "dat2-4x": Preset(
        checkpoint="illustjanai/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors",
        model_class="DAT",
        samples="4x-test",
        scale=4,
        tile=256,
        batch=1,
        overlap=32,
    ),
    "fdat-m-2x": Preset(
        checkpoint="illustjanai/2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors",
        model_class="FDAT",
        samples="2x-test",
        scale=2,
        tile=256,
        batch=1,
        overlap=32,
    ),
    "fdat-m-4x": Preset(
        checkpoint="illustjanai/4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors",
        model_class="FDAT",
        samples="4x-test",
        scale=4,
        tile=256,
        batch=1,
        overlap=32,
    ),
    "fdat-xl-4x": Preset(
        checkpoint="illustjanai/4x_IllustrationJaNai_V3detail_FDAT_XL_27k_bf16.safetensors",
        model_class="FDAT",
        samples="4x-test",
        scale=4,
        tile=256,
        batch=1,
        overlap=32,
    ),
    "span-2x": Preset(
        checkpoint="illustjanai/2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors",
        model_class="SPAN",
        samples="2x-test",
        scale=2,
        tile=256,
        batch=1,
        overlap=32,
    ),
}


def tile_count(length: int, overlap: int, step: int) -> int:
    if length <= overlap:
        return 1
    return 1 + (length - overlap - 1) // step


def even_tile_size(length: int, count: int, overlap: int, maximum: int, alignment: int = SHAPE_BUCKET) -> int:
    covered = length + (count - 1) * overlap
    needed = max(1, (covered + count - 1) // count)
    if alignment <= 1:
        return needed
    aligned = ((needed + alignment - 1) // alignment) * alignment
    return aligned if aligned <= maximum else needed


def tile_origin(index: int, count: int, length: int, core: int, scale: int = 1) -> int:
    if count > 1:
        return (index * ((length - core) // scale)) // (count - 1) * scale
    return 0


def centered_ramp_1d(core: int, overlap: int, scale: int, *, reverse: bool) -> Tensor:
    band = overlap if scale > overlap // 16 else 16 * scale
    start = (overlap - band) // 2
    dist = torch.arange(core, dtype=torch.float32)
    if reverse:
        dist = core - 1 - dist
    weight = torch.ones(core, dtype=torch.float32)
    weight[dist < start] = 0.0
    mid = (dist >= start) & (dist - start < band)
    weight[mid] = ((dist[mid] - start) + 0.5) / float(band)
    return weight


def even_feather_1d(index: int, count: int, length: int, core: int, scale: int) -> Tensor:
    origin = tile_origin(index, count, length, core, scale)
    before = torch.ones(core, dtype=torch.float32)
    after = torch.ones(core, dtype=torch.float32)
    if index > 0:
        prev = tile_origin(index - 1, count, length, core, scale)
        before = centered_ramp_1d(core, core - (origin - prev), scale, reverse=False)
    if index + 1 < count:
        nxt = tile_origin(index + 1, count, length, core, scale)
        after = centered_ramp_1d(core, core - (nxt - origin), scale, reverse=True)
    return torch.minimum(before, after)


def extract_clamped(image: Tensor, top: int, left: int, tile_h: int, tile_w: int) -> Tensor:
    _, _, height, width = image.shape
    crop = image[:, :, top : min(height, top + tile_h), left : min(width, left + tile_w)]
    pad_bottom = max(0, tile_h - crop.shape[-2])
    pad_right = max(0, tile_w - crop.shape[-1])
    if pad_bottom or pad_right:
        return functional.pad(crop, (0, pad_right, 0, pad_bottom), mode="replicate")
    return crop


def plan_even_grid(
    height: int, width: int, tile: int, overlap: int
) -> tuple[int, int, int, int, list[tuple[int, int, int, int]]]:
    step = tile - overlap
    cols = tile_count(width, overlap, step)
    rows = tile_count(height, overlap, step)
    tile_h = even_tile_size(height, rows, overlap, tile, SHAPE_BUCKET)
    tile_w = even_tile_size(width, cols, overlap, tile, SHAPE_BUCKET)
    coords = []
    for r in range(rows):
        top = tile_origin(r, rows, height, tile_h, 1)
        for c in range(cols):
            left = tile_origin(c, cols, width, tile_w, 1)
            coords.append((r, c, top, left))
    return rows, cols, tile_h, tile_w, coords


def timed_even_page(
    image: Tensor,
    label: str,
    runners: dict[tuple[int, int, int], Any],
    scale: int,
    tile: int,
    overlap: int,
    batch: int,
) -> tuple[dict[str, Any], Tensor]:
    height, width = image.shape[-2:]
    rows, cols, tile_h, tile_w, coords = plan_even_grid(height, width, tile, overlap)
    out_h, out_w = height * scale, width * scale
    core_h, core_w = tile_h * scale, tile_w * scale
    sums = torch.zeros((1, 3, out_h, out_w), dtype=torch.float32)
    weights = torch.zeros((out_h, out_w), dtype=torch.float32)
    wy_cache = [even_feather_1d(r, rows, out_h, core_h, scale) for r in range(rows)]
    wx_cache = [even_feather_1d(c, cols, out_w, core_w, scale) for c in range(cols)]

    calls: list[float] = []
    batch_runner = runners[batch, tile_h, tile_w]
    single_runner = runners[1, tile_h, tile_w]
    for start in range(0, len(coords), batch):
        group = coords[start : start + batch]
        inputs = [extract_clamped(image, top, left, tile_h, tile_w) for _, _, top, left in group]
        sample = torch.cat([*inputs, *([inputs[-1]] * (batch - len(group)))])
        prediction, elapsed = batch_runner.measure(sample)
        if prediction.shape != (batch, 3, core_h, core_w):
            raise ValueError(f"Incorrect page tile output shape {list(prediction.shape)}")
        calls.append(elapsed)
        prediction = prediction.to(device="cpu", dtype=torch.float32)
        for part, (r, c, top, left) in zip(prediction[: len(group)], group, strict=True):
            oy = top * scale
            ox = left * scale
            rh = min(core_h, out_h - oy)
            rw = min(core_w, out_w - ox)
            w2d = wy_cache[r][:rh, None] * wx_cache[c][None, :rw]
            sums[0, :, oy : oy + rh, ox : ox + rw] += part[:, :rh, :rw] * w2d[None, :, :]
            weights[oy : oy + rh, ox : ox + rw] += w2d

    output = sums / weights.clamp_min(1e-12)[None, None, :, :]

    latencies: list[dict[str, Any]] = []
    for index, (_, _, top, left) in enumerate(coords):
        if batch == 1:
            elapsed = calls[index]
        else:
            _, elapsed = single_runner.measure(extract_clamped(image, top, left, tile_h, tile_w))
        latencies.append({
            "image": label,
            "tile_index": index,
            "top": top,
            "left": left,
            "milliseconds": elapsed * 1000,
            "input_hw": (tile_h, tile_w),
        })

    seconds = sum(calls)
    tile_ms = [item["milliseconds"] for item in latencies]
    return {
        "image": label,
        "height": height,
        "width": width,
        "even_tile_hw": [tile_h, tile_w],
        "grid_rc": [rows, cols],
        "input_pixels": height * width,
        "submitted_input_pixels": len(calls) * batch * tile_h * tile_w,
        "real_tiles": len(coords),
        "submitted_tiles": len(calls) * batch,
        "batch_inference_seconds": seconds,
        "image_inference_ms": seconds * 1000,
        "batch_input_mpx_per_second": height * width / seconds / 1e6,
        "batch_call_seconds": calls,
        "average_batch1_tile_latency_ms": statistics.mean(tile_ms),
        "median_batch1_tile_latency_ms": statistics.median(tile_ms),
        "batch1_tile_latency": latencies,
    }, output


def png_psnr_metrics(fp32_dir: Path, stem: str, candidate_png: Path) -> dict[str, float | None]:
    """Compute 8-bit PNG PSNR against saved FP32 PNG and raw float32 .npy outputs."""
    with Image.open(candidate_png) as im:
        cand = np.transpose(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
    metrics: dict[str, float | None] = {}
    ref_png = fp32_dir / f"{stem}.png"
    if ref_png.is_file():
        with Image.open(ref_png) as im:
            ref = np.transpose(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
        metrics["psnr_vs_fp32_png_db"] = comparison(cand, ref)["psnr_db"]
    ref_npy = fp32_dir / f"{stem}.npy"
    if ref_npy.is_file():
        raw = np.clip(np.load(ref_npy, mmap_mode="r"), 0.0, 1.0)
        metrics["psnr_vs_fp32_npy_db"] = comparison(cand, raw)["psnr_db"]
    return metrics


def session_options(args: argparse.Namespace, kernel_options: dict[str, int]) -> SessionOptions:
    vulkan = args.backend in VULKAN_BACKENDS
    device_id = 0
    if vulkan:
        devices = vulkan_devices()
        if args.vulkan_device is not None:
            adapter = next((d for d in devices if d["index"] == args.vulkan_device), None)
            if adapter is None:
                raise RuntimeError(f"Unavailable Vulkan device index {args.vulkan_device}")
        else:
            adapter = next((d for d in devices if d["vendor_id"] == 0x10DE), None)
            if adapter is None:
                raise RuntimeError("The CUDA reference benchmark requires an NVIDIA Vulkan device")
        device_id = adapter["index"]
    backend = "vulkan" if vulkan else "hip" if args.backend in HIP_BACKENDS else "cuda"
    return SessionOptions(
        backend=backend,
        device_id=device_id,
        precision=args.backend.split("-", 1)[1],
        cache_dir=args.native_cache_dir,
        kernel_options=kernel_options,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=sorted(PRESETS))
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--tile", type=int)
    parser.add_argument("--overlap", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "output/esrgan-baselines")
    parser.add_argument("--native-model", type=Path)
    parser.add_argument("--native-cache-dir", type=Path)
    parser.add_argument("--tag")
    parser.add_argument(
        "--fp32-dir",
        type=Path,
        help="Optional completed FP32 reference directory (validates checkpoint and inputs when tile differs).",
    )
    parser.add_argument("--gpu-tiled", action="store_true", help="Benchmark native GPU run_tiled end-to-end")
    parser.add_argument(
        "--timing-only",
        action="store_true",
        help="Record speed and VRAM only: no images, SSIMULACRA2 or PSNR. Use for every round after the first.",
    )
    parser.add_argument(
        "--vulkan-device",
        type=int,
        help="Override the Vulkan device index (default picks the NVIDIA adapter)",
    )
    parser.add_argument(
        "--kernel-option",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Pass a native kernel option (e.g. rdb_mode=1). Repeatable.",
    )
    args = parser.parse_args()
    if args.timing_only and args.backend == "fp32":
        parser.error("--timing-only cannot produce the FP32 reference")

    kernel_options: dict[str, int] = {}
    for entry in args.kernel_option:
        name, sep, val = entry.partition("=")
        if not name or not sep:
            parser.error(f"Expected KEY=VAL for --kernel-option, got {entry!r}")
        kernel_options[name] = int(val)

    preset = PRESETS[args.preset]
    if args.tile is not None:
        preset = replace(preset, tile=args.tile)
    if args.overlap is not None:
        preset = replace(preset, overlap=args.overlap)
    batch = preset.batch if args.batch is None else args.batch
    native = args.backend in NATIVE_BACKENDS

    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    inputs_dir = ROOT / "samples" / preset.samples
    paths = sorted(p for p in inputs_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    checkpoint = ROOT / "models" / preset.checkpoint

    # Discover all unique (tile_h, tile_w) shapes required by even tiling across the image set
    even_shapes: set[tuple[int, int]] = set()
    for path in paths:
        with Image.open(path) as im:
            w, h = im.size
        _, _, th, tw, _ = plan_even_grid(h, w, preset.tile, preset.overlap)
        even_shapes.add((th, tw))

    base = args.output.resolve() / args.preset / f"batch-{batch}"
    suffix = "-tiled" if args.gpu_tiled else ""
    dir_name = f"{args.backend}{suffix}-{args.tag}" if args.tag else f"{args.backend}{suffix}"
    directory = base / dir_name
    directory.mkdir(parents=True, exist_ok=True)

    signature = {
        "preset": args.preset,
        "checkpoint": preset.checkpoint,
        "checkpoint_sha256": digest(checkpoint),
        "batch": batch,
        "tile": preset.tile,
        "overlap": preset.overlap,
        "scale": preset.scale,
        "even_shapes": sorted([list(s) for s in even_shapes]),
        "images": {path.name: digest(path) for path in paths},
        "tiling": "even tiling (16px bucket), centered overlap feathering",
    }

    report: dict[str, Any] = {
        "config": signature,
        "backend": args.backend,
        "status": "running",
        "setup": {},
        "pages": [],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "resselt": package_version("resselt"),
            "onnx": package_version("onnx"),
            "ort": package_version("onnxruntime-gpu"),
            "ort_rtx_plugin": package_version("onnxruntime-ep-nv-tensorrt-rtx-cu13"),
            "device": torch.cuda.get_device_name(0),
            "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "vram": {"free_before_bytes": torch.cuda.mem_get_info()[0]},
    }
    reference = args.backend == "fp32"
    stack = ExitStack()

    def save() -> None:
        path = directory / "report.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    save()
    try:
        device_uuid = str(torch.cuda.get_device_properties(0).uuid)
        nvml = Nvml(device_uuid if device_uuid.startswith("GPU-") else f"GPU-{device_uuid}")
        stack.callback(nvml.close)
        background = nvml.read()
        report["vram"]["before_backend_setup"] = background

        fp32_dir = args.fp32_dir.resolve() if args.fp32_dir else (base / "fp32")
        if not reference:
            prev = json.loads((fp32_dir / "report.json").read_text(encoding="utf-8"))
            if args.fp32_dir is None:
                if prev["status"] != "complete" or prev["config"] != signature:
                    raise ValueError("Completed FP32 reference must match checkpoint, inputs, and tiling")
            else:
                prev_cfg = prev["config"]
                if (
                    prev["status"] != "complete"
                    or prev_cfg.get("checkpoint_sha256") != signature["checkpoint_sha256"]
                    or prev_cfg.get("images") != signature["images"]
                ):
                    raise ValueError("External FP32 reference must match checkpoint and input images")

        runners: dict[tuple[int, int, int], Any] = {}
        if args.backend in RTX_BACKENDS:
            dtype = torch.float32 if args.backend == "rtx-fp32" else torch.float16
            for th, tw in sorted(even_shapes):
                for count in sorted({1, batch}):
                    stage = report["setup"].setdefault(f"b{count}-{th}x{tw}", {"input_shape": [count, 3, th, tw]})
                    # Use prepare_onnx_graph logic for rectangular shapes
                    import onnx

                    onnx_path = directory / f"b{count}-{th}x{tw}.onnx"
                    from reference.checkpoint import load_checkpoint

                    model, _ = load_checkpoint(checkpoint)
                    model.eval().to(device="cuda", dtype=dtype)
                    sample = torch.zeros((count, 3, th, tw), dtype=dtype, device="cuda")
                    t0 = time.perf_counter()
                    torch.onnx.export(
                        model,
                        (sample,),
                        str(onnx_path),
                        dynamo=False,
                        opset_version=20,
                        input_names=["input"],
                        output_names=["output"],
                    )
                    graph = onnx.load(onnx_path, load_external_data=False)
                    out_shape = (count, 3, th * preset.scale, tw * preset.scale)
                    for axis, extent in zip(graph.graph.output[0].type.tensor_type.shape.dim, out_shape, strict=True):
                        axis.dim_value = extent
                    onnx.checker.check_model(graph, full_check=True)
                    onnx.save_model(graph, onnx_path)
                    stage["export_seconds"] = time.perf_counter() - t0
                    stage["graph"] = onnx_path.name
                    stage["graph_sha256"] = digest(onnx_path)
                    del model
                    torch.cuda.empty_cache()

                    # Create ORT TRT-RTX session with fixed rectangular profile
                    import onnxruntime as ort
                    import onnxruntime_ep_nv_tensorrt_rtx as rtx  # pyrefly: ignore[missing-import]
                    from benchmark_architectures import RTX_WORKSPACE_BYTES, profile_placement

                    ort.disable_telemetry_events()
                    ep = rtx.get_ep_name()
                    devices = [d for d in ort.get_ep_devices() if d.ep_name == ep]
                    if not devices:
                        ort.register_execution_provider_library(ep, rtx.get_library_path())
                        devices = [d for d in ort.get_ep_devices() if d.ep_name == ep]
                    cache_dir = directory / f"cache-b{count}-{th}x{tw}"
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    profile_str = f"input:{count}x3x{th}x{tw}"
                    cfg = {
                        "enable_cuda_graph": "0",
                        "nv_max_workspace_size": str(RTX_WORKSPACE_BYTES),
                        "nv_detailed_build_log": "0",
                        "nv_runtime_cache_path": str(cache_dir.resolve()),
                        "nv_profile_min_shapes": profile_str,
                        "nv_profile_opt_shapes": profile_str,
                        "nv_profile_max_shapes": profile_str,
                    }
                    opts = ort.SessionOptions()
                    opts.log_severity_level = 3
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
                    opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                    opts.add_provider_for_devices([devices[0]], cfg)
                    opts.enable_profiling = True
                    opts.profile_file_prefix = str(directory / f"placement-b{count}-{th}x{tw}")
                    prof_sess = ort.InferenceSession(str(onnx_path), sess_options=opts, enable_fallback=0)
                    if ep not in prof_sess.get_providers():
                        raise RuntimeError(f"TensorRT-RTX did not activate: {prof_sess.get_providers()}")
                    np_dtype = np.float32 if dtype == torch.float32 else np.float16
                    prof_sess.run(None, {"input": np.zeros((count, 3, th, tw), dtype=np_dtype)})
                    prof_path = Path(prof_sess.end_profiling())
                    placement = profile_placement(prof_path)
                    stage["node_placement"] = placement
                    del prof_sess
                    if list(placement) != ["NvTensorRTRTXExecutionProvider"]:
                        raise RuntimeError(f"Unexpected TensorRT-RTX node placement: {placement}")

                    cfg["enable_cuda_graph"] = "1"
                    opts2 = ort.SessionOptions()
                    opts2.log_severity_level = 3
                    opts2.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
                    opts2.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                    opts2.add_provider_for_devices([devices[0]], cfg)
                    sess = ort.InferenceSession(str(onnx_path), sess_options=opts2, enable_fallback=0)

                    # Bind rectangular output via RtxRunner-like wrapper
                    class RectRtxRunner:
                        def __init__(self, s, b, h, w, sc, dt):
                            self.session = s
                            self.dtype = dt
                            self.inp = torch.empty((b, 3, h, w), dtype=dt, device="cuda")
                            self.out = torch.empty((b, 3, h * sc, w * sc), dtype=dt, device="cuda")
                            et = np.float32 if dt == torch.float32 else np.float16
                            self.binding = s.io_binding()
                            self.binding.bind_input("input", "cuda", 0, et, tuple(self.inp.shape), self.inp.data_ptr())
                            self.binding.bind_output(
                                "output", "cuda", 0, et, tuple(self.out.shape), self.out.data_ptr()
                            )

                        def measure(self, host: Tensor) -> tuple[Tensor, float]:
                            self.inp.copy_(host.to(dtype=self.dtype))
                            torch.cuda.synchronize()
                            t_s = time.perf_counter()
                            self.session.run_with_iobinding(self.binding)
                            torch.cuda.synchronize()
                            return self.out, time.perf_counter() - t_s

                    runner = RectRtxRunner(sess, count, th, tw, preset.scale, dtype)
                    zero = torch.zeros((count, 3, th, tw))
                    stage["first_call_seconds"] = runner.measure(zero)[1]
                    stage["warm_call_seconds"] = runner.measure(zero)[1]
                    runners[count, th, tw] = runner
        elif args.gpu_tiled:
            if not native or not args.native_model:
                raise ValueError("--gpu-tiled requires a native backend and --native-model")
            packaged = peek_model(args.native_model)
            if (
                not packaged.supported
                or getattr(packaged.payload, "checkpoint", None) != signature["checkpoint_sha256"]
            ):
                raise ValueError("Native package does not match checkpoint")
            opts = session_options(args, kernel_options)
            sess = stack.enter_context(InferenceSession(args.native_model, opts))
            with Image.open(paths[0]) as im0:
                rgb0 = np.ascontiguousarray(im0.convert("RGB"), dtype=np.uint8)
            t0 = time.perf_counter()
            sess.run_tiled(
                rgb0,
                tile_size=preset.tile,
                batch_size=batch,
                overlap=preset.overlap,
                tiling="even",
                overlap_method="centered",
            )
            report["setup"]["warmup_seconds"] = time.perf_counter() - t0
            report["setup"]["session_info"] = sess.get_session_info()
            save()
            for path in paths:
                with Image.open(path) as im:
                    rgb = np.ascontiguousarray(im.convert("RGB"), dtype=np.uint8)
                h, w, _ = rgb.shape
                _, _, th, tw, coords = plan_even_grid(h, w, preset.tile, preset.overlap)
                with NvmlSampler(nvml) as memory:
                    t_s = time.perf_counter()
                    out_u8 = sess.run_tiled(
                        rgb,
                        tile_size=preset.tile,
                        batch_size=batch,
                        overlap=preset.overlap,
                        tiling="even",
                        overlap_method="centered",
                    )
                    elapsed = time.perf_counter() - t_s
                quality: dict[str, float | None] = {}
                if not args.timing_only:
                    png = directory / f"{path.stem}.png"
                    Image.fromarray(out_u8, "RGB").save(png)
                    quality = {
                        "ssimulacra2": ssimulacra2(fp32_dir / png.name, png),
                        **png_psnr_metrics(fp32_dir, path.stem, png),
                    }
                vram = memory.report(background["used_mib"])
                vram["peak_above_setup_background_mib"] = vram.pop("peak_above_pre_context_background_mib")
                row = {
                    "image": path.name,
                    "height": h,
                    "width": w,
                    "even_tile_hw": [th, tw],
                    "real_tiles": len(coords),
                    "total_page_seconds": elapsed,
                    "page_ms": elapsed * 1000,
                    "input_mpx_per_second": h * w / elapsed / 1e6,
                    **quality,
                    "vram": vram,
                }
                report["pages"].append(row)
                print(
                    f"  {path.name}: {elapsed:.3f}s ({row['input_mpx_per_second']:.3f} MPx/s)"
                    + (f", SSIM2={quality['ssimulacra2']:.2f}" if quality else ""),
                    flush=True,
                )
                save()
            total_s = sum(p["total_page_seconds"] for p in report["pages"])
            total_px = sum(p["height"] * p["width"] for p in report["pages"])
            report["summary"] = {
                "total_page_seconds": total_s,
                "input_mpx_per_second": total_px / total_s / 1e6,
                "median_page_ms": statistics.median(p["page_ms"] for p in report["pages"]),
                "peak_page_device_used_mib": max(p["vram"]["device_peak_mib"] for p in report["pages"]),
            }
            if not args.timing_only:
                scores = [p["ssimulacra2"] for p in report["pages"]]
                report["summary"].update(ssimulacra2_mean=statistics.mean(scores), ssimulacra2_min=min(scores))
            report["status"] = "complete"
            save()
            print(f"complete: {directory / 'report.json'}", flush=True)
            return
        elif native:
            if not args.native_model:
                raise ValueError("--native-model is required for native backends")
            packaged = peek_model(args.native_model)
            if (
                not packaged.supported
                or getattr(packaged.payload, "checkpoint", None) != signature["checkpoint_sha256"]
            ):
                raise ValueError("Native package does not match checkpoint")
            from benchmark_architectures import NativeRunner

            for th, tw in sorted(even_shapes):
                for count in sorted({1, batch}):
                    opts = session_options(args, kernel_options)
                    sess = stack.enter_context(InferenceSession(args.native_model, opts))
                    sess.prepare((count, 3, th, tw))
                    runner = NativeRunner(sess)
                    zero = torch.zeros((count, 3, th, tw))
                    runner.measure(zero)
                    report["setup"][f"b{count}-{th}x{tw}"] = sess.get_session_info()
                    runners[count, th, tw] = runner
        else:
            # Torch FP32 or TorchInductor FP16
            from benchmark_architectures import Family

            fam = Family(
                preset.checkpoint, preset.model_class, preset.samples, preset.scale, preset.tile, batch, preset.overlap
            )
            # Warmup for each even shape
            for th, tw in sorted(even_shapes):
                sub_fam = replace(fam, tile=th) if th == tw else fam
                base_runners = torch_runners(checkpoint, sub_fam, batch, args.backend, report)
                for count in sorted({1, batch}):
                    if (th, tw) != (preset.tile, preset.tile):
                        # Re-warmup rectangular shape
                        base_runners[count].measure(torch.zeros((count, 3, th, tw)))
                        base_runners[count].measure(torch.zeros((count, 3, th, tw)))
                    runners[count, th, tw] = base_runners[count]

        save()
        for path in paths:
            image = read_image(path)
            with NvmlSampler(nvml) as memory:
                row, output = timed_even_page(
                    image, path.name, runners, preset.scale, preset.tile, preset.overlap, batch
                )
            row["vram"] = memory.report(background["used_mib"])
            row["vram"]["peak_above_setup_background_mib"] = row["vram"].pop("peak_above_pre_context_background_mib")
            png = directory / f"{path.stem}.png"
            if reference:
                if not torch.isfinite(output).all():
                    raise ValueError(f"Non-finite FP32 page {path.name}")
                np.save(directory / f"{path.stem}.npy", output.numpy())
            else:
                raw = np.load(fp32_dir / f"{path.stem}.npy", mmap_mode="r")
                row.update(comparison(output.numpy(), raw))
            if reference or (row["finite"] and not args.timing_only):
                image_tensor(output).save(png)
            if not reference and row["finite"] and not args.timing_only:
                row["ssimulacra2"] = ssimulacra2(fp32_dir / png.name, png)
                row.update(png_psnr_metrics(fp32_dir, path.stem, png))
            report["pages"].append(row)
            print(
                f"  {path.name}: {row['batch_inference_seconds']:.3f}s"
                f" ({row['batch_input_mpx_per_second']:.3f} MPx/s), "
                f"{row['average_batch1_tile_latency_ms']:.3f}ms/tile"
                + (f", PSNR={row['psnr_db']:.2f}dB, SSIM2={row['ssimulacra2']:.2f}" if "ssimulacra2" in row else ""),
                flush=True,
            )
            save()

        report["summary"] = summarize(report["pages"])
        report["status"] = "complete"
    except Exception as error:
        report.update(status="blocked", error_type=type(error).__name__, error=str(error))
        traceback.print_exc()
    finally:
        report["vram"].update(
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            free_after_bytes=torch.cuda.mem_get_info()[0],
        )
        stack.close()
        save()
        print(f"{report['status']}: {directory / 'report.json'}", flush=True)
    if report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
