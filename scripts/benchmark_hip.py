"""Compare native GateRV3 HIP and Vulkan on the same host-tiled workload."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event, Thread
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

TILE = 128
ALIGNMENT = 16
BATCH = 16
Array = NDArray[np.float32]
Runner = Callable[[Array], Array]


def open_runner(args: argparse.Namespace) -> tuple[Runner, dict[str, Any]]:
    if args.backend == "torch":
        import torch
        from reference.model import load_model

        if not torch.cuda.is_available():
            msg = "The FP32 reference requires GPU PyTorch"
            raise RuntimeError(msg)
        device = torch.device("cuda", args.device)
        model, config = load_model(args.checkpoint, device=device, dtype=torch.float32)

        @torch.inference_mode()
        def infer(sample: Array) -> Array:
            result = model(torch.from_numpy(sample).to(device))
            return result.cpu().numpy()

        return infer, {
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "device": torch.cuda.get_device_name(device),
            "architecture": config.describe(),
        }

    from pemulih_gambar import InferenceSession, SessionOptions, vulkan_devices

    kernel_options: dict[str, int] = {}
    for entry in args.kernel_options:
        name, separator, raw = entry.partition("=")
        if not separator or not name:
            msg = f"Expected NAME=VALUE for --kernel-option, got {entry!r}"
            raise ValueError(msg)
        try:
            kernel_options[name] = int(raw)
        except ValueError as error:
            msg = f"Kernel option {name!r} needs an integer value, got {raw!r}"
            raise ValueError(msg) from error
    session = InferenceSession(
        args.model,
        sess_options=SessionOptions(
            backend=args.backend,
            precision=args.precision,
            device_id=args.device,
            kernel_options=kernel_options,
        ),
    )
    active = session.get_backend()
    if active != args.backend:
        msg = f"Requested {args.backend}, got {active}"
        raise RuntimeError(msg)

    def infer(sample: Array) -> Array:
        return np.asarray(session.run(None, {"input": sample})[0], dtype=np.float32)

    return infer, {
        "backend": active,
        "precision": args.precision,
        "device_index": args.device,
        "kernel_options": kernel_options,
        "vulkan_devices": vulkan_devices(),
    }


def even_axis(length: int) -> tuple[int, int]:
    # Same zero-overlap Even layout as common::tiling::plan_tiles for GateRV3.
    count = math.ceil(length / TILE)
    tile = math.ceil(math.ceil(length / count) / ALIGNMENT) * ALIGNMENT
    return count, tile


def page_tiles(path: Path) -> tuple[Array, list[tuple[int, int]], tuple[int, int]]:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255)
    h, w = rgb.shape[:2]
    rows, th = even_axis(h)
    cols, tw = even_axis(w)
    ext = np.pad(rgb, ((0, rows * th - h), (0, cols * tw - w), (0, 0)), mode="edge")
    origins = [(x * tw, y * th) for y in range(rows) for x in range(cols)]
    tiles = np.stack([ext[y : y + th, x : x + tw].transpose(2, 0, 1) for x, y in origins])
    return np.ascontiguousarray(tiles), origins, (h, w)


def assemble(outputs: Array, origins: list[tuple[int, int]], size: tuple[int, int]) -> Array:
    h, w = size
    page = np.empty((h, w, 3), dtype=np.float32)
    for output, (x, y) in zip(outputs, origins, strict=True):
        dh, dw = min(output.shape[1], h - y), min(output.shape[2], w - x)
        if dh > 0 and dw > 0:
            page[y : y + dh, x : x + dw] = output[:, :dh, :dw].transpose(1, 2, 0)
    return page


def read_vram(path: Path) -> int:
    return int(path.read_text().strip())


def benchmark(args: argparse.Namespace) -> None:
    directory = args.output / (args.backend if args.precision == "fp16" else f"{args.backend}-{args.precision}")
    directory.mkdir(parents=True, exist_ok=True)
    background = read_vram(args.vram_path)
    samples = sorted(p for p in args.inputs.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not samples:
        msg = f"No input images in {args.inputs}"
        raise ValueError(msg)
    infer, runner_info = open_runner(args)
    images: list[dict[str, Any]] = []
    all_tiles: list[dict[str, Any]] = []
    prepared: set[tuple[int, ...]] = set()
    sum_squared_error = 0.0

    def warm(sample: Array) -> None:
        if sample.shape not in prepared:
            for _ in range(args.warmup):
                infer(sample)
            prepared.add(sample.shape)

    for path in samples:
        tiles, origins, size = page_tiles(path)
        th, tw = tiles.shape[-2:]
        pixel_count = size[0] * size[1]
        # Pad the last call to keep all throughput samples at batch 16.
        padding = (-len(tiles)) % BATCH
        padded = np.pad(tiles, ((0, padding), (0, 0), (0, 0), (0, 0)), mode="edge") if padding else tiles
        batches = padded.reshape(-1, BATCH, 3, th, tw)
        batch_ms: list[float] = []
        outputs: list[Array] = []
        stop = Event()
        memory = [read_vram(args.vram_path)]

        def sample_vram(stop: Event, memory: list[int]) -> None:
            while not stop.wait(0.005):
                memory.append(read_vram(args.vram_path))

        sampler = Thread(target=sample_vram, args=(stop, memory))
        sampler.start()
        try:
            warm(batches[0])
            for batch in batches:
                start = time.perf_counter()
                output = infer(batch)
                batch_ms.append((time.perf_counter() - start) * 1000)
                outputs.append(output)
        finally:
            stop.set()
            sampler.join()
        memory.append(read_vram(args.vram_path))

        warm(tiles[:1])
        timings: list[float] = []
        for index, (x, y) in enumerate(origins):
            sample = tiles[index : index + 1]
            start = time.perf_counter()
            infer(sample)
            elapsed = (time.perf_counter() - start) * 1000
            timings.append(elapsed)
            all_tiles.append({"image": path.name, "tile_index": index, "x": x, "y": y, "elapsed_ms": elapsed})

        page = assemble(np.concatenate(outputs)[: len(tiles)], origins, size)
        if not np.all(np.isfinite(page)):
            msg = f"{args.backend} produced nonfinite output for {path}"
            raise ValueError(msg)
        np.save(directory / (path.stem + ".npy"), page)
        rendered = directory / (path.stem + ".png")
        Image.fromarray(np.rint(np.clip(page, 0, 1) * 255).astype(np.uint8)).save(rendered)

        elapsed_ms = sum(batch_ms)
        avg_tile_ms = statistics.mean(timings)
        record: dict[str, Any] = {
            "image": path.name,
            "pixels": pixel_count,
            "tiles": len(tiles),
            "tile_width": tw,
            "tile_height": th,
            "batch16_inference_ms": elapsed_ms,
            "batch16_call_ms": batch_ms,
            "batch16_mpx_per_s": pixel_count / elapsed_ms / 1000,
            "batch1_mean_tile_ms": avg_tile_ms,
            "batch16_peak_device_vram_bytes": max(memory),
        }
        if args.backend != "torch":
            ref = args.output / "torch" / path.stem
            diff = page.astype(np.float64) - np.load(ref.with_suffix(".npy"))
            error = float(np.square(diff).sum())
            sum_squared_error += error
            record["raw_psnr_db"] = -10 * math.log10(error / diff.size) if error else None
            score = subprocess.check_output([args.ssimulacra2, str(ref.with_suffix(".png")), str(rendered)], text=True)
            record["ssimulacra2"] = float(score.strip())
        images.append(record)
        print(
            f"{args.backend} {path.name}: {record['batch16_mpx_per_s']:.3f} MPx/s, {avg_tile_ms:.3f} ms/tile",
            flush=True,
        )

    total_ms = sum(img["batch16_inference_ms"] for img in images)
    pixels = sum(img["pixels"] for img in images)
    summary = {
        "batch16_total_inference_ms": total_ms,
        "batch16_median_image_ms": statistics.median(img["batch16_inference_ms"] for img in images),
        "batch16_mpx_per_s": pixels / total_ms / 1000,
        "batch1_mean_tile_ms": statistics.mean(row["elapsed_ms"] for row in all_tiles),
        "batch1_median_image_mean_tile_ms": statistics.median(img["batch1_mean_tile_ms"] for img in images),
        "batch16_peak_device_vram_bytes": max(img["batch16_peak_device_vram_bytes"] for img in images),
    }
    if args.backend != "torch":
        summary["raw_psnr_db"] = -10 * math.log10(sum_squared_error / (pixels * 3)) if sum_squared_error else None
        summary["ssimulacra2_mean"] = statistics.mean(img["ssimulacra2"] for img in images)
        summary["ssimulacra2_min"] = min(img["ssimulacra2"] for img in images)
    with args.checkpoint.open("rb") as checkpoint:
        checkpoint_digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    report = {
        "runner": runner_info,
        "checkpoint_sha256": checkpoint_digest,
        "input_directory": str(args.inputs),
        "tiling": "even",
        "overlap": 0,
        "batch_size": BATCH,
        "warmup": args.warmup,
        "background_device_vram_bytes": background,
        "images": images,
        "batch1_tile_samples": all_tiles,
        "summary": summary,
    }
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("torch", "vulkan", "hip"))
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--model", type=Path, default=Path("output/hip/original.ummodel"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/1x_umzi_digital_decompress_gaterv3_1.pth"))
    parser.add_argument("--inputs", type=Path, default=Path("samples/input"))
    parser.add_argument("--output", type=Path, default=Path("output/hip"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--vram-path", type=Path, default=Path("/sys/class/drm/card0/device/mem_info_vram_used"))
    parser.add_argument("--ssimulacra2", default="ssimulacra2")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--kernel-option",
        action="append",
        default=[],
        dest="kernel_options",
        metavar="NAME=VALUE",
        help="native session kernel_options entry; may be repeated",
    )
    benchmark(parser.parse_args())
